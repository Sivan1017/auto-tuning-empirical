import json
import math
import os
import pathlib
import random
import sys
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

import wmlib
import wmlib.agents as agents
import wmlib.envs as envs
import wmlib.utils as utils

from test_autotune_fast_sequence import (
    CANONICAL_FLAGS_PATH,
    MODEL_FLAGS_PATH,
    CanonicalFlagSubset,
    _load_canonical_tuning_flags,
    _load_clang_tuning_flags,
    _make_action_mask,
    _measure_o3_runtime,
    _neutralize_runtime_fields,
    _parse_int_list_env,
    _runtime_observation,
    _source_ir_path_from_uri,
    _to_torch_obs,
)
from autotune_project_evaluator import evaluate_pipeline


def _stem(entry):
    return pathlib.Path(entry).stem


def _has_result(results, entry):
    stem = _stem(entry)
    value = next((v for k, v in results.items() if stem in k), None)
    return value is not None and value.get("status", "ok") == "ok"


def _drop_failed_for_entry(results, entry):
    stem = _stem(entry)
    for key in list(results):
        value = results[key]
        if value.get("status") == "failed" and (stem in key or stem in value.get("benchmark", "")):
            del results[key]


def _geomean(values):
    values = [v for v in values if v > 0 and math.isfinite(v)]
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else float("nan")


def main():
    configs = yaml.safe_load(
        (pathlib.Path(sys.argv[0]).parent.parent / "configs" / "dreamerv2.yaml").read_text()
    )
    parsed, remaining = utils.Flags(configs=["defaults"]).parse(known_only=True)
    config = utils.Config(configs["defaults"])
    for name in parsed.configs:
        config = config.update(configs[name])
    config = utils.Flags(config).parse(remaining)
    if "TUNING_SEED" in os.environ:
        seed = int(os.environ["TUNING_SEED"])
        config = config.update(seed=seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        np.random.seed(seed)
        random.seed(seed)

    logdir = pathlib.Path(config.logdir).expanduser()
    load_logdir = pathlib.Path(config.load_logdir).expanduser()
    result_path = logdir / "fast_sequence_results.json"
    logdir.mkdir(parents=True, exist_ok=True)

    results = json.load(open(result_path)) if result_path.exists() else {}
    metadata_name = os.environ.get("AUTOTUNE_RESUME_METADATA", "metadata_autotune.json")
    metadata_path = pathlib.Path("/data/ningran/auto-tuning-dataset/ll_input") / metadata_name
    metadata = json.load(open(metadata_path))
    missing = [entry for entry in metadata if not _has_result(results, entry)]
    print("existing_ok", len(metadata) - len(missing))
    print("missing", len(missing), missing)
    if not missing:
        return

    assert torch.cuda.is_available(), "No GPU found."
    device = torch.device("cuda")
    torch.set_num_threads(1)
    dtype = torch.float16 if config.precision == 16 else torch.float32
    if config.precision == 16:
        wmlib.ENABLE_FP16 = True

    step = utils.Counter(0)
    flags = _load_clang_tuning_flags()
    canonical_flags = _load_canonical_tuning_flags()
    if len(flags) != 124:
        raise ValueError(f"Expected 124 model flags, found {len(flags)} in {MODEL_FLAGS_PATH}")
    if len(canonical_flags) != 117:
        raise ValueError(
            f"Expected 117 canonical flags, found {len(canonical_flags)} in {CANONICAL_FLAGS_PATH}"
        )
    allowed_flags_path = os.environ.get("AUTOTUNE_ALLOWED_FLAGS_PATH", CANONICAL_FLAGS_PATH)
    action_mask = _make_action_mask(flags, allowed_flags_path, device)
    search_mode = os.environ.get("AUTOTUNE_SEARCH_MODE", "eval").lower()
    if search_mode not in ("eval", "explore", "train"):
        raise ValueError(
            f"AUTOTUNE_SEARCH_MODE must be eval/explore/train, got {search_mode!r}"
        )
    target_lengths = _parse_int_list_env("AUTOTUNE_TARGET_LENGTHS")
    max_enabled = int(action_mask.sum().item()) if action_mask is not None else len(canonical_flags)
    if target_lengths:
        bad_lengths = [length for length in target_lengths if length <= 0]
        if bad_lengths:
            raise ValueError(f"AUTOTUNE_TARGET_LENGTHS must be positive: {bad_lengths}")
        target_lengths = [min(length, int(config.time_limit), max_enabled) for length in target_lengths]
    print(
        f"Search generation: mode={search_mode} time_limit={int(config.time_limit)} "
        f"target_lengths={target_lengths or '[time_limit]'}"
    )

    def make_env(metadata_name):
        suite, task = config.task.split("_", 1)
        assert suite == "compilergym", suite
        cg_config = envs.CompilerGymConfig() \
            .set_dataset(config.test_dataset) \
            .update(**config.compilergym)
        cg_config.rew_space = "IrInstructionCount"
        cg_config.runtime_force_runnable = False
        cg_config.runtime_benchmark_kind = "autotune_ll_input"
        cg_config.file_dataset_metadata_name = metadata_name
        env = envs.CompilerGym(config.seed, cg_config, mode="test")
        env = envs.OneHotAction(env)
        env = envs.TimeLimit(env, config.time_limit)
        return env

    dataset_root = pathlib.Path("/data/ningran/auto-tuning-dataset/ll_input")
    probe_meta = dataset_root / "_probe_one_metadata.json"
    probe_meta.write_text(json.dumps([missing[0]]))
    probe_env = make_env(probe_meta.name)
    obs_space = probe_env.obs_space
    act_space = probe_env.act_space
    probe_env.close()

    agnt = agents.DreamerV2(config, obs_space, act_space, step).to(device)
    agnt.init_optimizers()
    for name in ("variables_best_val.pt", "variables_best_eval.pt", "variables.pt"):
        ckpt = load_logdir / name
        if ckpt.exists():
            break
    else:
        raise FileNotFoundError(load_logdir)
    print("Load agent.", ckpt)
    agnt.load_state_dict(torch.load(ckpt))

    with torch.no_grad(), torch.cuda.amp.autocast(enabled=wmlib.ENABLE_FP16):
        for index, entry in enumerate(missing, 1):
            one_meta = dataset_root / "_resume_one_metadata.json"
            one_meta.write_text(json.dumps([entry]))
            env = None
            try:
                env = make_env(one_meta.name)
                canonical_subset = CanonicalFlagSubset(env, flags, canonical_flags)
                obs = _neutralize_runtime_fields(canonical_subset.reset())
                benchmark = env.get_instance_id()
                print(f"\n[{index}/{len(missing)}] {benchmark}")
                state = None
                actor_seq = []
                actor_pass_seq = []
                ignored_actor_flags = []
                target_length = (
                    target_lengths[(index - 1) % len(target_lengths)]
                    if target_lengths else int(config.time_limit)
                )
                for _ in range(target_length):
                    torch_obs = _to_torch_obs(obs, device, dtype)
                    remaining_mask = canonical_subset.remaining_action_mask(
                        device, action_mask
                    )
                    if float(remaining_mask.sum().item()) <= 0:
                        break
                    actions, state = agnt.policy(
                        torch_obs, state, action_mask=remaining_mask, mode=search_mode
                    )
                    action = {k: np.array(actions[k][0]) for k in actions}
                    action_id = int(action["action"].argmax())
                    if float(remaining_mask[0, action_id].item()) <= 0:
                        valid_ids = torch.nonzero(remaining_mask[0] > 0.0).flatten()
                        action_id = int(
                            valid_ids[
                                torch.randint(len(valid_ids), (1,), device=device)
                            ].item()
                        )
                    actor_seq.append(action_id)
                    actor_pass_seq.append(flags[action_id])
                    obs, actor_flag, accepted, _ = \
                        canonical_subset.select_and_materialize(action_id)
                    if not accepted:
                        ignored_actor_flags.append(actor_flag)
                    obs = _neutralize_runtime_fields(obs)
                metric = os.environ.get("AUTOTUNE_METRIC", "time").lower()
                measurement = evaluate_pipeline(
                    _source_ir_path_from_uri(benchmark),
                    canonical_subset.ordered_flags,
                    metric=metric,
                    repeats=int(config.compilergym.runtime_repeat),
                    clang_path=config.compilergym.runtime_clang_path,
                    build_timeout=config.compilergym.runtime_build_timeout,
                    run_timeout=config.compilergym.runtime_run_timeout,
                )
                result = {
                    "status": "ok",
                    "benchmark": benchmark,
                    "metric": metric,
                    "baseline": measurement["baseline"],
                    "baseline_value": measurement["baseline_value"],
                    "candidate_value": measurement["candidate_value"],
                    "score": measurement["score"],
                    "num_model_decisions": len(actor_seq),
                    "target_length": target_length,
                    "search_mode": search_mode,
                    "model_actions": actor_seq,
                    "model_flags": actor_pass_seq,
                    "num_enabled_flags": len(canonical_subset.ordered_flags),
                    "enabled_actions": canonical_subset.ordered_action_ids,
                    "enabled_flags": canonical_subset.ordered_flags,
                    "ignored_model_flags": ignored_actor_flags,
                    "num_steps": len(canonical_subset.ordered_flags),
                    "actions": canonical_subset.ordered_action_ids,
                    "passes": canonical_subset.ordered_flags,
                    "flag_order_file": CANONICAL_FLAGS_PATH,
                }
                if metric == "time":
                    result.update({
                        "o3_runtime_sec": measurement["baseline_value"],
                        "final_runtime_sec": measurement["candidate_value"],
                        "speedup_vs_o3": measurement["score"],
                    })
                else:
                    result.update({
                        "oz_size_bytes": measurement["baseline_value"],
                        "final_size_bytes": measurement["candidate_value"],
                        "size_reduction_vs_oz": measurement["score"],
                    })
                _drop_failed_for_entry(results, entry)
                results[benchmark] = result
                print("  score", result["score"])
            except Exception as exc:
                key = f"failed://{entry}"
                results[key] = {
                    "status": "failed",
                    "benchmark": entry,
                    "error": repr(exc),
                    "traceback": traceback.format_exc(),
                }
                print("  failed", entry, repr(exc))
            finally:
                if env is not None:
                    env.close()
                with open(result_path, "w") as f:
                    json.dump(results, f, indent=2)

    ok = [v["score"] for v in results.values()
          if v.get("status", "ok") == "ok" and "score" in v]
    failed = [k for k, v in results.items() if v.get("status") == "failed"]
    print("ok_count", len(ok))
    print("failed_count", len(failed))
    print("score_geomean", _geomean(ok))
    print("results", result_path)


if __name__ == "__main__":
    main()
