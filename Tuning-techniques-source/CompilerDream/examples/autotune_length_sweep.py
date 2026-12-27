import json
import os
import pathlib
import random
import sys
import tempfile
import traceback

import numpy as np
import ruamel.yaml as yaml
import torch

_env_lib = str(pathlib.Path(sys.executable).resolve().parent.parent / "lib")
os.environ["LD_LIBRARY_PATH"] = _env_lib + (
    ":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""
)

sys.path.append(str(pathlib.Path(__file__).parent))
sys.path.append(str(pathlib.Path(__file__).parent.parent))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))

from study_protocol import TuningRun
import wmlib
import wmlib.agents as agents
import wmlib.envs as envs
import wmlib.utils as utils
from autotune_project_evaluator import (
    evaluate_candidate_with_baseline,
    measure_baseline,
)
from sweep_utils import (
    PROJECT_BUDGET,
    dump_json,
    evaluate_prefixes,
    load_metadata,
    load_results,
    project_key,
    sweep_directory,
    sweep_objective,
    write_summary,
)
from test_autotune_fast_sequence import (
    CANONICAL_FLAGS_PATH,
    MODEL_FLAGS_PATH,
    CanonicalFlagSubset,
    _load_canonical_tuning_flags,
    _load_clang_tuning_flags,
    _make_action_mask,
    _neutralize_runtime_fields,
    _parse_int_list_env,
    _source_ir_path_from_uri,
    _to_torch_obs,
)


def _generate_prefixes(run, subset, obs, agent, device, dtype, action_mask,
                       search_mode, max_length, actor_seq):
    state = None
    for _ in range(max_length):
        if run.expired():
            return
        torch_obs = _to_torch_obs(obs, device, dtype)
        remaining_mask = subset.remaining_action_mask(device, action_mask)
        if float(remaining_mask.sum().item()) <= 0:
            return
        actions, state = agent.policy(
            torch_obs, state, action_mask=remaining_mask, mode=search_mode
        )
        action_id = int(actions["action"][0].argmax().item())
        if float(remaining_mask[0, action_id].item()) <= 0:
            valid_ids = torch.nonzero(remaining_mask[0] > 0.0).flatten()
            action_id = int(valid_ids[torch.randint(len(valid_ids), (1,), device=device)].item())
        if run.expired():
            return
        actor_seq.append(action_id)
        obs, _, _, _ = subset.select_and_materialize(action_id, expired=run.expired)
        obs = _neutralize_runtime_fields(obs)
        yield subset.ordered_flags


def main():
    default_config = pathlib.Path(__file__).resolve().parents[1] / "configs" / "dreamerv2.yaml"
    config_path = pathlib.Path(os.environ.get("AUTOTUNE_CONFIG_PATH", default_config))
    configs = yaml.safe_load(config_path.expanduser().read_text())
    parsed, remaining = utils.Flags(configs=["defaults"]).parse(known_only=True)
    config = utils.Config(configs["defaults"])
    for name in parsed.configs:
        config = config.update(configs[name])
    config = utils.Flags(config).parse(remaining)
    if "TUNING_SEED" in os.environ:
        config = config.update(seed=int(os.environ["TUNING_SEED"]))

    metric, constrained = sweep_objective()
    logdir = sweep_directory(config.logdir)
    load_logdir = pathlib.Path(config.load_logdir).expanduser()
    if not (logdir / "config.yaml").exists():
        config.save(logdir / "config.yaml")
    result_path = logdir / "length_sweep_results.json"
    results = load_results(result_path)

    assert torch.cuda.is_available(), "No GPU found."
    assert config.precision in (16, 32), config.precision
    if config.precision == 16:
        wmlib.ENABLE_FP16 = True
    device = torch.device("cuda")
    torch.set_num_threads(1)

    seed = config.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True

    metadata = load_metadata()
    search_mode = os.environ.get("AUTOTUNE_SEARCH_MODE", "eval").lower()
    if search_mode not in ("eval", "explore", "train"):
        raise ValueError(f"AUTOTUNE_SEARCH_MODE must be eval/explore/train, got {search_mode!r}")

    flags = _load_clang_tuning_flags()
    canonical_flags = _load_canonical_tuning_flags()
    if len(flags) != 124:
        raise ValueError(f"Expected 124 model flags, found {len(flags)} in {MODEL_FLAGS_PATH}")
    allowed_flags_path = os.environ.get("AUTOTUNE_ALLOWED_FLAGS_PATH", CANONICAL_FLAGS_PATH)
    action_mask = _make_action_mask(flags, allowed_flags_path, device)
    max_enabled = int(action_mask.sum().item()) if action_mask is not None else len(canonical_flags)
    requested = _parse_int_list_env("AUTOTUNE_TARGET_LENGTHS")
    if any(length <= 0 for length in requested):
        raise ValueError("AUTOTUNE_TARGET_LENGTHS must be positive")
    max_target_length = min(max(requested, default=max_enabled), max_enabled,
                            int(config.time_limit), int(config.compilergym.max_step))
    target_lengths = list(range(1, max_target_length + 1))

    def make_env(entry):
        suite, task = config.task.split("_", 1)
        if suite != "compilergym":
            raise NotImplementedError(suite)
        cg_config = envs.CompilerGymConfig() \
            .set_dataset(config.test_dataset) \
            .update(**config.compilergym)
        cg_config.rew_space = "IrInstructionCount"
        cg_config.runtime_force_runnable = False
        cg_config.runtime_benchmark_kind = "autotune_ll_input"
        with tempfile.NamedTemporaryFile("w", suffix=".json", dir=logdir) as metadata_file:
            json.dump([entry], metadata_file)
            metadata_file.flush()
            cg_config.file_dataset_metadata_name = str(pathlib.Path(metadata_file.name).resolve())
            env = envs.CompilerGym(config.seed, cg_config, mode="test")
        env = envs.OneHotAction(env)
        env = envs.TimeLimit(env, config.time_limit)
        return env

    probe_env = make_env(metadata[0])
    obs_space = probe_env.obs_space
    act_space = probe_env.act_space
    probe_env.close()

    agnt = agents.DreamerV2(config, obs_space, act_space, utils.Counter(0)).to(device)
    agnt.init_optimizers()
    for name in ("variables_best_val.pt", "variables_best_eval.pt", "variables.pt"):
        ckpt = load_logdir / name
        if ckpt.exists():
            break
    else:
        raise FileNotFoundError(f"No checkpoint found in {load_logdir}")
    print("Load agent.", ckpt)
    agnt.load_state_dict(torch.load(ckpt))

    dtype = torch.float16 if wmlib.ENABLE_FP16 else torch.float32
    print(
        f"Length sweep: benchmarks={len(metadata)} metric={metric} constrained={constrained} "
        f"mode={search_mode} seed={seed} "
        f"lengths={target_lengths} repeat={int(config.compilergym.runtime_repeat)}"
    )

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=wmlib.ENABLE_FP16):
        for index, entry in enumerate(metadata, 1):
            key = project_key(entry)
            if results.get(key, {}).get("status") == "ok":
                print(f"[{index}/{len(metadata)}] skip {key}")
                continue
            run = TuningRun(key, "CompilerDream", "clang", metric,
                            budget=PROJECT_BUDGET, constrained=constrained)
            env = None
            actor_seq = []
            length_results = {}
            record = {
                "entry": entry,
                "metric": metric,
                "constrained": constrained,
                "seed": seed,
                "search_mode": search_mode,
                "target_lengths": target_lengths,
                "model_actions": actor_seq,
                "length_results": length_results,
                "flag_order_file": CANONICAL_FLAGS_PATH,
            }
            try:
                env = make_env(entry)
                canonical_subset = CanonicalFlagSubset(env, flags, canonical_flags)
                obs = _neutralize_runtime_fields(canonical_subset.reset())
                benchmark = env.get_instance_id()
                source_ir = _source_ir_path_from_uri(benchmark)
                if project_key(source_ir) != key:
                    raise RuntimeError(f"Expected {entry}, got {source_ir}")
                record.update(benchmark=benchmark, source_ir=str(source_ir))
                print(f"\n[{index}/{len(metadata)}] {key} {benchmark}")
                options = dict(
                    clang_path=os.environ.get("CLANG_PATH", config.compilergym.runtime_clang_path),
                    build_timeout=config.compilergym.runtime_build_timeout,
                    run_timeout=config.compilergym.runtime_run_timeout,
                    remaining=lambda: PROJECT_BUDGET - run.elapsed(),
                )
                baseline = measure_baseline(
                    source_ir, metric, repeats=int(config.compilergym.runtime_repeat),
                    constrained=constrained, **options,
                )
                prefixes = _generate_prefixes(
                    run, canonical_subset, obs, agnt, device, dtype, action_mask,
                    search_mode, max_target_length, actor_seq,
                )

                def measure(prefix):
                    return evaluate_candidate_with_baseline(source_ir, prefix, baseline, **options)

                evaluate_prefixes(run, prefixes, measure, length_results)
            except Exception as exc:
                record["error"] = traceback.format_exc()
                print(f"  PROJECT STOPPED {key}: {exc}")
            finally:
                measured = any(v["status"] in ("ok", "infeasible") for v in length_results.values())
                result = run.finish(measurement_failed=not measured)
                record.update(num_model_decisions=len(actor_seq), model_flags=[flags[i] for i in actor_seq])
                best = run.best
                if best is None:
                    record["status"] = "no_feasible" if result["status"] == "no_feasible" else "failed"
                    record.setdefault("error", "No feasible measurement within the project budget")
                else:
                    length = len(best["flags"])
                    measurement = length_results[str(length)]
                    record.update(
                        status="ok", best_length=length, best_score=best["ratio"],
                        best_secondary_ratio=best.get("secondary_ratio"), best_elapsed=best["elapsed"],
                        best_baseline_value=measurement["baseline_value"],
                        best_candidate_value=measurement["candidate_value"],
                        best_enabled_flags=measurement["enabled_flags"],
                    )
                    print(f"  BEST length={length} score={best['ratio']:.6f}")
                results[key] = record
                dump_json(result_path, results)
                if env is not None:
                    env.close()

    summary = write_summary(logdir, results)
    print("\nSummary")
    print(json.dumps(summary, indent=2))
    print("results", result_path)


if __name__ == "__main__":
    __spec__ = "ModuleSpec(name='builtins', loader=<class '_frozen_importlib.BuiltinImporter'>)"
    main()
