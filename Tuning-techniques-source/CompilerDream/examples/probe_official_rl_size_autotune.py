import collections
import json
import logging
import os
import pathlib
import random
import sys
import time
import warnings

try:
    import rich.traceback
    rich.traceback.install()
except ImportError:
    pass

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"
logging.getLogger().setLevel("ERROR")
warnings.filterwarnings("ignore", ".*box bound precision lowered.*")

os.environ["MKL_SERVICE_FORCE_INTEL"] = "1"
os.environ["MUJOCO_GL"] = "egl"
_env_lib = str(pathlib.Path(sys.executable).resolve().parent.parent / "lib")
if pathlib.Path(_env_lib).is_dir():
    os.environ["LD_LIBRARY_PATH"] = _env_lib + (
        ":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""
    )

sys.path.append(str(pathlib.Path(__file__).parent))
sys.path.append(str(pathlib.Path(__file__).parent.parent))

import numpy as np
import ruamel.yaml as yaml
import torch

import wmlib
import wmlib.agents as agents
import wmlib.envs as envs
import wmlib.utils as utils
from autotune_flags import CLANG_FLAGS_PATH, canonical_flags as _load_canonical_flags
from autotune_project_evaluator import evaluate_pipeline
from wmlib.envs.compilergym_bed.llvm_env import AUTOTUNE_LL_INPUT_ROOT


AUTOPHASE_FLAGS = [
    "-adce",
    "-break-crit-edges",
    "-constmerge",
    "-correlated-propagation",
    "-deadargelim",
    "-dse",
    "-early-cse",
    "-functionattrs",
    "-functionattrs",
    "-globaldce",
    "-globalopt",
    "-gvn",
    "-indvars",
    "-inline",
    "-instcombine",
    "-ipsccp",
    "-jump-threading",
    "-lcssa",
    "-licm",
    "-loop-deletion",
    "-loop-idiom",
    "-loop-reduce",
    "-loop-rotate",
    "-loop-simplify",
    "-loop-unroll",
    "-loop-unswitch",
    "-lower-expect",
    "-loweratomic",
    "-lowerinvoke",
    "-lowerswitch",
    "-mem2reg",
    "-memcpyopt",
    "-partial-inliner",
    "-prune-eh",
    "-reassociate",
    "-sccp",
    "-simplifycfg",
    "-sink",
    "-sroa",
    "-strip",
    "-strip-nondebug",
    "-tailcallelim",
]


DEFAULT_PROBE_BENCHMARKS = [
    "polybench/polybench__2mm.ll",
    "polybench/polybench__atax.ll",
    "polybench/polybench__bicg.ll",
    "cbench/cbench__telecom_CRC32.ll",
    "cbench/cbench__security_sha.ll",
    "cbench/cbench__network_dijkstra.ll",
]


def _to_torch_obs(obs, device, dtype):
    obs = {
        k: torch.from_numpy(np.stack([v])).float() if k != "programl" else [v]
        for k, v in obs.items()
    }
    return {
        k: v.to(device=device, dtype=dtype) if k != "programl" else v
        for k, v in obs.items()
    }


def _benchmark_path_from_uri(uri):
    prefix = "benchmark://file-v0"
    if uri.startswith(prefix):
        return uri[len(prefix):]
    raise ValueError(f"Unsupported benchmark uri: {uri}")


def _source_ir_path_from_uri(uri):
    path = pathlib.Path(_benchmark_path_from_uri(uri))
    if path.parent.name == ".compilerdream_bc" and path.suffix == ".bc":
        return path.parent.parent / (path.stem + ".ll")
    return path


def _parse_benchmark_list(value):
    if not value:
        return list(DEFAULT_PROBE_BENCHMARKS)
    if value == "all":
        return None
    return [item.strip() for item in value.split(",") if item.strip()]


def _canonicalize_passes(passes, canonical_flags):
    canonical_set = set(canonical_flags)
    selected = set(passes) & canonical_set
    return [flag for flag in canonical_flags if flag in selected]


def _write_metadata(logdir, benchmarks):
    if benchmarks is None:
        return None
    metadata_name = f"metadata_probe_official_rl_size_{os.getpid()}.json"
    metadata_path = pathlib.Path(AUTOTUNE_LL_INPUT_ROOT) / metadata_name
    with open(metadata_path, "w") as f:
        json.dump(benchmarks, f, indent=2)
    print("Probe metadata", metadata_path)
    return metadata_name


def _one_hot(action_id, size):
    action = np.zeros(size, dtype=np.float32)
    action[action_id] = 1.0
    return {"action": action}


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
        config = config.update(seed=int(os.environ["TUNING_SEED"]))

    logdir = pathlib.Path(config.logdir).expanduser()
    load_logdir = pathlib.Path(config.load_logdir).expanduser()
    logdir.mkdir(parents=True, exist_ok=True)
    config.save(logdir / "config.yaml")

    message = "No GPU found. Official RL inference expects CUDA."
    assert torch.cuda.is_available(), message
    assert config.precision in (16, 32), config.precision
    if config.precision == 16:
        wmlib.ENABLE_FP16 = True

    seed = config.seed
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.cuda.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = True
    torch.set_num_threads(1)

    requested_benchmarks = _parse_benchmark_list(
        os.environ.get("AUTOTUNE_PROBE_BENCHMARKS", "")
    )
    metadata_name = _write_metadata(logdir, requested_benchmarks)
    num_episodes = int(config.test_eps)
    if metadata_name:
        num_episodes = len(requested_benchmarks)

    wall_time = float(os.environ.get("AUTOTUNE_WALL_TIME", "60"))
    p_random = float(os.environ.get("AUTOTUNE_P_RANDOM", "0.05"))
    search_mode = os.environ.get("AUTOTUNE_SEARCH_MODE", "explore")
    metric = os.environ.get("AUTOTUNE_METRIC", "size")
    canonical_flags_path = str(CLANG_FLAGS_PATH)
    canonical_flags = _load_canonical_flags()
    random_length_min = int(os.environ.get("AUTOTUNE_RANDOM_LENGTH_MIN", "0"))
    random_length_max = int(os.environ.get("AUTOTUNE_RANDOM_LENGTH_MAX", "0"))
    if bool(random_length_min) != bool(random_length_max):
        raise ValueError("Set both AUTOTUNE_RANDOM_LENGTH_MIN and AUTOTUNE_RANDOM_LENGTH_MAX")
    if random_length_min and random_length_min > random_length_max:
        raise ValueError("AUTOTUNE_RANDOM_LENGTH_MIN must be <= AUTOTUNE_RANDOM_LENGTH_MAX")
    if metric != "size":
        raise ValueError("This script is for size probes; set AUTOTUNE_METRIC=size")

    print(config, "\n")
    print("Logdir", logdir)
    print(
        f"Official RL size search: action_space=Autophase actions={len(AUTOPHASE_FLAGS)} "
        f"time_limit={config.time_limit} wall_time={wall_time}s p_random={p_random} "
        f"mode={search_mode}"
    )
    if random_length_min:
        print(
            f"Random rollout length cap: [{random_length_min}, {random_length_max}] "
            f"(env time_limit should be >= {random_length_max})."
        )
    print(
        f"Evaluation canonicalization: selected Autophase passes are treated as "
        f"an enabled set and executed in {canonical_flags_path} order "
        f"({len(canonical_flags)} canonical flags)."
    )

    def make_env(mode):
        suite, task = config.task.split("_", 1)
        if suite != "compilergym":
            raise NotImplementedError(suite)
        cg_config = envs.CompilerGymConfig() \
            .set_dataset(task if mode != "test" else config.test_dataset) \
            .update(**config.compilergym)
        cg_config.rew_space = "IrInstructionCount"
        cg_config.act_space = "Autophase"
        cg_config.runtime_force_runnable = False
        cg_config.runtime_benchmark_kind = "autotune_ll_input"
        if metadata_name:
            cg_config.file_dataset_metadata_name = metadata_name
        env = envs.CompilerGym(config.seed, cg_config, mode=mode)
        env = envs.OneHotAction(env)
        env = envs.TimeLimit(env, config.time_limit)
        return env

    test_env = make_env("test")
    obs_space = test_env.obs_space
    act_space = test_env.act_space
    if act_space["action"].n != len(AUTOPHASE_FLAGS):
        raise ValueError(
            f"Expected 42 Autophase actions, got {act_space['action'].n}"
        )

    step = utils.Counter(0)
    agnt = agents.DreamerV2(config, obs_space, act_space, step)
    agnt = agnt.to(torch.device("cuda"))
    agnt.init_optimizers()

    for ckpt_name in ("variables_best_val.pt", "variables_best_eval.pt", "variables.pt"):
        ckpt = load_logdir / ckpt_name
        if ckpt.exists():
            break
    else:
        raise FileNotFoundError(f"No checkpoint found in {load_logdir}")
    print("Load agent.", ckpt)
    agnt.load_state_dict(torch.load(ckpt))

    dtype = torch.float16 if wmlib.ENABLE_FP16 else torch.float32
    results = collections.OrderedDict()

    with torch.cuda.amp.autocast(enabled=wmlib.ENABLE_FP16):
        with torch.no_grad():
            for episode in range(num_episodes):
                benchmark = None
                started = time.time()
                try:
                    obs = test_env.reset(switch_benchmark=True)
                    benchmark = test_env.get_instance_id()
                except Exception as exc:
                    result_key = f"episode_{episode + 1}"
                    results[result_key] = {
                        "status": "failed",
                        "error": f"reset failed: {exc}",
                        "elapsed_sec": time.time() - started,
                    }
                    with open(logdir / "official_rl_size_results.json", "w") as f:
                        json.dump(results, f, indent=2)
                    print(f"\n[{episode + 1}/{num_episodes}] reset failed: {exc}")
                    continue
                print(f"\n[{episode + 1}/{num_episodes}] {benchmark}")
                try:
                    best = {
                        "search_reduction": 0.0,
                        "cum_reward": float("-inf"),
                        "actions": [],
                        "passes": [],
                    }
                    rollouts = 0

                    while time.time() - started < wall_time:
                        obs = test_env.reset(switch_benchmark=False)
                        state = None
                        seq = []
                        target_length = (
                            int(np.random.randint(random_length_min, random_length_max + 1))
                            if random_length_min else int(config.time_limit)
                        )
                        cum_reward = 0.0
                        while (
                            not obs["is_last"]
                            and len(seq) < target_length
                            and time.time() - started < wall_time
                        ):
                            torch_obs = _to_torch_obs(obs, torch.device("cuda"), dtype)
                            actions, state = agnt.policy(
                                torch_obs, state, action_mask=None, mode=search_mode
                            )
                            action_id = int(np.array(actions["action"][0]).argmax())
                            if np.random.rand() < p_random:
                                action_id = int(np.random.choice(act_space["action"].n))
                            seq.append(action_id)
                            try:
                                obs = test_env.step(_one_hot(action_id, act_space["action"].n))
                            except Exception as exc:
                                print("  step failed:", exc)
                                break
                            cum_reward += float(obs["reward"])
                            reduction = float(obs["reduction"])
                            if cum_reward > best["cum_reward"]:
                                best = {
                                    "search_reduction": reduction,
                                    "cum_reward": cum_reward,
                                    "actions": list(seq),
                                    "passes": [AUTOPHASE_FLAGS[i] for i in seq],
                                    "target_length": target_length,
                                }
                        rollouts += 1

                    evaluated_passes = _canonicalize_passes(best["passes"], canonical_flags)
                    ignored_passes = sorted(set(best["passes"]) - set(canonical_flags))
                    measurement = evaluate_pipeline(
                        _source_ir_path_from_uri(benchmark),
                        evaluated_passes,
                        metric="size",
                        repeats=1,
                        clang_path=config.compilergym.runtime_clang_path,
                        build_timeout=config.compilergym.runtime_build_timeout,
                        run_timeout=config.compilergym.runtime_run_timeout,
                    )
                    result = {
                        "status": "ok",
                        "benchmark": benchmark,
                        "metric": "size",
                        "baseline": measurement["baseline"],
                        "baseline_value": measurement["baseline_value"],
                        "candidate_value": measurement["candidate_value"],
                        "score": measurement["score"],
                        "oz_size_bytes": measurement["baseline_value"],
                        "final_size_bytes": measurement["candidate_value"],
                        "size_reduction_vs_oz": measurement["score"],
                        "search_reduction_proxy": best["search_reduction"],
                        "cum_reward": best["cum_reward"],
                        "num_rollouts": rollouts,
                        "num_model_steps": len(best["actions"]),
                        "best_target_length": best.get("target_length"),
                        "random_length_min": random_length_min or None,
                        "random_length_max": random_length_max or None,
                        "model_actions": best["actions"],
                        "model_passes": best["passes"],
                        "num_steps": len(evaluated_passes),
                        "actions": [],
                        "passes": evaluated_passes,
                        "num_enabled_117_flags": len(evaluated_passes),
                        "enabled_117_flags": evaluated_passes,
                        "ignored_model_passes_not_in_117": ignored_passes,
                        "canonical_flags_path": canonical_flags_path,
                        "elapsed_sec": time.time() - started,
                    }
                except Exception as exc:
                    result = {
                        "status": "failed",
                        "benchmark": benchmark,
                        "error": str(exc),
                        "elapsed_sec": time.time() - started,
                    }
                results[benchmark] = result
                if result["status"] == "ok":
                    print(
                        f"  score={result['score']:.6f} Oz={result['baseline_value']} "
                        f"candidate={result['candidate_value']} steps={result['num_steps']} "
                        f"model_steps={result['num_model_steps']} rollouts={rollouts}"
                    )
                else:
                    print(f"  failed: {result['error']}")
                with open(logdir / "official_rl_size_results.json", "w") as f:
                    json.dump(results, f, indent=2)

    scores = [value["score"] for value in results.values() if value.get("status") == "ok"]
    print("\nSummary")
    print("count", len(scores))
    print("failed", sum(1 for value in results.values() if value.get("status") != "ok"))
    if scores:
        print("score_geomean", utils.geom_mean(scores))
        print("score_mean", float(np.mean(scores)))
        print("score_min", float(np.min(scores)))
        print("score_max", float(np.max(scores)))
    print("results", logdir / "official_rl_size_results.json")


if __name__ == "__main__":
    __spec__ = "ModuleSpec(name='builtins', loader=<class '_frozen_importlib.BuiltinImporter'>)"
    main()
