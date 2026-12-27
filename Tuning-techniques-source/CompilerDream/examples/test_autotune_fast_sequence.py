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
os.environ["LD_LIBRARY_PATH"] = _env_lib + (
    ":" + os.environ["LD_LIBRARY_PATH"] if os.environ.get("LD_LIBRARY_PATH") else ""
)

sys.path.append(str(pathlib.Path(__file__).parent))
sys.path.append(str(pathlib.Path(__file__).parent.parent))

import numpy as np
import ruamel.yaml as yaml
import torch
import compiler_gym
from func_timeout import FunctionTimedOut, func_timeout

import wmlib
import wmlib.agents as agents
import wmlib.envs as envs
import wmlib.utils as utils
from wmlib.envs.compilergym_bed.llvm_env import make_autotune_runtime_benchmark
from wmlib.envs.compilergym_bed.wrappers import ClangTuningActionSpace
from autotune_flags import CLANG_FLAGS_PATH, canonical_flags as _load_canonical_tuning_flags, load_flags
from autotune_project_evaluator import evaluate_pipeline


MODEL_FLAGS_PATH = ClangTuningActionSpace.FLAGS_PATH
CANONICAL_FLAGS_PATH = str(CLANG_FLAGS_PATH)


def _load_clang_tuning_flags():
    return load_flags(MODEL_FLAGS_PATH)


def _make_action_mask(flags, allowed_flags_path, device):
    if not allowed_flags_path:
        return None
    allowed = set(load_flags(allowed_flags_path))
    unknown = sorted(allowed - set(flags))
    if unknown:
        raise ValueError(f"Allowed flags not in base action set: {unknown}")
    allowed.intersection_update(_load_canonical_tuning_flags())
    mask = torch.tensor(
        [1.0 if flag in allowed else 0.0 for flag in flags],
        dtype=torch.float32,
        device=device,
    )
    if float(mask.sum().item()) <= 0:
        raise ValueError(f"No allowed actions loaded from {allowed_flags_path}")
    disabled = [(i, flag) for i, flag in enumerate(flags) if flag not in allowed]
    print(
        f"Action mask enabled: allowed={int(mask.sum().item())}/{len(flags)} "
        f"source={allowed_flags_path}"
    )
    print("Disabled actions:", disabled)
    return mask.unsqueeze(0)


def _parse_int_list_env(name):
    value = os.environ.get(name, "").strip()
    if not value:
        return []
    values = []
    for item in value.split(","):
        item = item.strip()
        if item:
            values.append(int(item))
    return values


class CanonicalFlagSubset:

    def __init__(self, env, model_flags, canonical_flags):
        if len(model_flags) != len(set(model_flags)):
            raise ValueError("Model flag list contains duplicates")
        if len(canonical_flags) != len(set(canonical_flags)):
            raise ValueError("Canonical flag list contains duplicates")
        unknown = [flag for flag in canonical_flags if flag not in model_flags]
        if unknown:
            raise ValueError(f"Canonical flags missing from model action space: {unknown}")
        self.env = env
        self.model_flags = list(model_flags)
        self.canonical_flags = list(canonical_flags)
        self.canonical_set = set(canonical_flags)
        self.model_index = {flag: i for i, flag in enumerate(model_flags)}
        self.selected = set()

    @property
    def ordered_flags(self):
        return [flag for flag in self.canonical_flags if flag in self.selected]

    @property
    def ordered_action_ids(self):
        return [self.model_index[flag] for flag in self.ordered_flags]

    def remaining_action_mask(self, device, base_mask=None):
        if base_mask is None:
            mask = torch.tensor(
                [1.0 if flag in self.canonical_set else 0.0
                 for flag in self.model_flags],
                dtype=torch.float32,
                device=device,
            ).unsqueeze(0)
        else:
            mask = base_mask.clone()
        for flag in self.selected:
            mask[0, self.model_index[flag]] = 0.0
        return mask

    def reset(self, switch_benchmark=True):
        self.selected.clear()
        return self.env.reset(switch_benchmark=switch_benchmark)

    def select_and_materialize(self, actor_action_id, expired=None):
        actor_flag = self.model_flags[actor_action_id]
        accepted = actor_flag in self.canonical_set
        newly_enabled = accepted and actor_flag not in self.selected
        if accepted:
            self.selected.add(actor_flag)

        obs = self.env.reset(switch_benchmark=False)
        for action_id in self.ordered_action_ids:
            if expired is not None and expired():
                raise TimeoutError("Project budget exhausted during flag replay")
            action = np.zeros(len(self.model_flags), dtype=np.float32)
            action[action_id] = 1.0
            obs = self.env.step({"action": action})
        return obs, actor_flag, accepted, newly_enabled


def _to_torch_obs(obs, device, dtype):
    obs = {
        k: torch.from_numpy(np.stack([v])).float() if k != "programl" else [v]
        for k, v in obs.items()
    }
    return {
        k: v.to(device=device, dtype=dtype) if k != "programl" else v
        for k, v in obs.items()
    }


def _neutralize_runtime_fields(obs):
    obs = dict(obs)
    obs["reward"] = np.array(0.0, dtype=np.float32)
    obs["reduction"] = np.array(1.0, dtype=np.float32)
    obs["is_terminal"] = np.array(False)
    return obs


def _runtime_observation(env, timeout=None):
    def observe():
        return float(np.median(env.env.observation["Runtime"]))

    if timeout is None:
        return observe()
    try:
        return func_timeout(timeout, observe)
    except FunctionTimedOut:
        raise TimeoutError(f"Runtime observation timed out after {timeout}s")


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


def _measure_o3_runtime(benchmark_uri, config):
    bench_path = _benchmark_path_from_uri(benchmark_uri)
    bench = make_autotune_runtime_benchmark(
        bench_path,
        clang_path=config.compilergym.runtime_clang_path,
        build_timeout=config.compilergym.runtime_build_timeout,
        run_timeout=config.compilergym.runtime_run_timeout,
        compile_args=["-O3"],
    )
    env = compiler_gym.make("llvm-v0", observation_space="Autophase", disable_env_checker=True)
    try:
        env.runtime_observation_count = config.compilergym.runtime_repeat
        env.runtime_warmup_runs_count = 0
        env.reset(benchmark=bench)
        timeout = config.compilergym.runtime_timeout
        try:
            return func_timeout(timeout, lambda: float(np.median(env.observation["Runtime"])))
        except FunctionTimedOut:
            raise TimeoutError(f"O3 Runtime observation timed out after {timeout}s")
    finally:
        env.close()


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
    print(config, "\n")
    print("Logdir", logdir)

    message = "No GPU found. This script follows the original inference scripts and expects CUDA."
    assert torch.cuda.is_available(), message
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

    step = utils.Counter(0)

    def make_env(mode):
        suite, task = config.task.split("_", 1)
        if suite != "compilergym":
            raise NotImplementedError(suite)
        cg_config = envs.CompilerGymConfig() \
            .set_dataset(task if mode != "test" else config.test_dataset) \
            .update(**config.compilergym)

        cg_config.rew_space = "IrInstructionCount"
        cg_config.runtime_force_runnable = False
        cg_config.runtime_benchmark_kind = "autotune_ll_input"

        env = envs.CompilerGym(config.seed, cg_config, mode=mode)
        env = envs.OneHotAction(env)
        env = envs.TimeLimit(env, config.time_limit)
        return env

    test_env = make_env("test")
    obs_space = test_env.obs_space
    act_space = test_env.act_space
    flags = _load_clang_tuning_flags()
    canonical_flags = _load_canonical_tuning_flags()
    if len(flags) != 124:
        raise ValueError(f"Expected 124 model flags, found {len(flags)} in {MODEL_FLAGS_PATH}")
    if len(canonical_flags) != 117:
        raise ValueError(
            f"Expected 117 canonical flags, found {len(canonical_flags)} in {CANONICAL_FLAGS_PATH}"
        )
    canonical_subset = CanonicalFlagSubset(test_env, flags, canonical_flags)
    print(
        f"Canonical subset semantics: model_actions={len(flags)} "
        f"canonical_flags={len(canonical_flags)} order={CANONICAL_FLAGS_PATH}"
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
    repeat_same_benchmark = os.environ.get("AUTOTUNE_REPEAT_SAME_BENCHMARK", "0") == "1"
    print(
        f"Search generation: mode={search_mode} time_limit={int(config.time_limit)} "
        f"target_lengths={target_lengths or '[time_limit]'} "
        f"repeat_same_benchmark={repeat_same_benchmark}"
    )

    agnt = agents.DreamerV2(config, obs_space, act_space, step)
    agnt = agnt.to(device)
    agnt.init_optimizers()

    if (load_logdir / "variables_best_val.pt").exists():
        ckpt = load_logdir / "variables_best_val.pt"
    elif (load_logdir / "variables_best_eval.pt").exists():
        ckpt = load_logdir / "variables_best_eval.pt"
    elif (load_logdir / "variables.pt").exists():
        ckpt = load_logdir / "variables.pt"
    elif (logdir / "variables.pt").exists():
        ckpt = logdir / "variables.pt"
    else:
        raise FileNotFoundError(f"No checkpoint found in {load_logdir} or {logdir}")
    print("Load agent.", ckpt)
    agnt.load_state_dict(torch.load(ckpt))

    dtype = torch.float16 if wmlib.ENABLE_FP16 else torch.float32
    results = collections.OrderedDict()

    with torch.cuda.amp.autocast(enabled=wmlib.ENABLE_FP16):
        with torch.no_grad():
            for episode in range(int(config.test_eps)):
                switch_benchmark = not (repeat_same_benchmark and episode > 0)
                obs = _neutralize_runtime_fields(
                    canonical_subset.reset(switch_benchmark=switch_benchmark)
                )
                benchmark = test_env.get_instance_id()
                print(f"\n[{episode + 1}/{config.test_eps}] {benchmark}")
                st = time.time()
                state = None
                actor_seq = []
                actor_pass_seq = []
                ignored_actor_flags = []
                target_length = (
                    target_lengths[episode % len(target_lengths)]
                    if target_lengths else int(config.time_limit)
                )
                for t in range(target_length):
                    torch_obs = _to_torch_obs(obs, device, dtype)
                    remaining_mask = canonical_subset.remaining_action_mask(
                        device, action_mask
                    )
                    if float(remaining_mask.sum().item()) <= 0:
                        print("  all allowed canonical flags have been enabled")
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

                    obs, actor_flag, accepted, newly_enabled = \
                        canonical_subset.select_and_materialize(action_id)
                    if not accepted:
                        ignored_actor_flags.append(actor_flag)
                    obs = _neutralize_runtime_fields(obs)
                    print(
                        f"  decision {t + 1:02d}: action={action_id:3d} flag={actor_flag} "
                        f"accepted={accepted} newly_enabled={newly_enabled} "
                        f"enabled={len(canonical_subset.ordered_flags)}"
                    )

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
                elapsed = time.time() - st
                result = {
                    "benchmark": benchmark,
                    "metric": metric,
                    "baseline": measurement["baseline"],
                    "baseline_value": measurement["baseline_value"],
                    "candidate_value": measurement["candidate_value"],
                    "score": measurement["score"],
                    "num_model_decisions": len(actor_seq),
                    "model_actions": actor_seq,
                    "model_flags": actor_pass_seq,
                    "num_enabled_flags": len(canonical_subset.ordered_flags),
                    "target_length": target_length,
                    "search_mode": search_mode,
                    "enabled_actions": canonical_subset.ordered_action_ids,
                    "enabled_flags": canonical_subset.ordered_flags,
                    "ignored_model_flags": ignored_actor_flags,
                    "num_steps": len(canonical_subset.ordered_flags),
                    "actions": canonical_subset.ordered_action_ids,
                    "passes": canonical_subset.ordered_flags,
                    "flag_order_file": CANONICAL_FLAGS_PATH,
                    "elapsed_sec": elapsed,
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
                result_key = benchmark
                if result_key in results:
                    result_key = f"{benchmark}#candidate{episode + 1}"
                results[result_key] = result
                print(
                    f"  metric={metric} baseline={measurement['baseline']} "
                    f"baseline_value={measurement['baseline_value']:.6f} "
                    f"candidate_value={measurement['candidate_value']:.6f} "
                    f"score={measurement['score']:.6f} "
                    f"model_decisions={len(actor_seq)} "
                    f"enabled_flags={len(canonical_subset.ordered_flags)} elapsed={elapsed:.1f}s"
                )

                with open(logdir / "fast_sequence_results.json", "w") as f:
                    json.dump(results, f, indent=2)

    scores = [v["score"] for v in results.values()]
    print("\nSummary")
    print("count", len(scores))
    print("score_geomean", utils.geom_mean(scores))
    print("score_mean", float(np.mean(scores)))
    print("score_min", float(np.min(scores)))
    print("score_max", float(np.max(scores)))
    print("results", logdir / "fast_sequence_results.json")


if __name__ == "__main__":
    __spec__ = "ModuleSpec(name='builtins', loader=<class '_frozen_importlib.BuiltinImporter'>)"
    main()
