import hashlib
import json
import os
import time
from typing import List, Optional

from agent_r1.tool.tools.comiler_autotuning.raw_tool.get_instrcount import (
    get_instrcount,
    get_overOz,
)
from agent_r1.tool.tools.comiler_autotuning.raw_tool.get_exectime import get_exectime

_BASELINE_PASS = {
    "size": ["-Oz"],
    "time": ["-O3"],
}


def get_baseline_pass(metric_type: str) -> List[str]:
    if metric_type not in _BASELINE_PASS:
        raise ValueError(f"Unknown metric_type '{metric_type}'. Choose from: {list(_BASELINE_PASS)}")
    return _BASELINE_PASS[metric_type]


_SENTINEL_FALLBACK = ["-Oz"]

_TIME_CACHE_DIR = os.environ.get(
    "TIME_METRIC_CACHE_DIR",
    "/tmp/compiler_r1_time_metric_cache",
)


def _apply_time_sentinel(pass_list: List[str], metric_type: str) -> List[str]:
    if metric_type == "time" and list(pass_list) == _SENTINEL_FALLBACK:
        return ["-O3"]
    return pass_list


def _time_metric_cache_key(ll_code: str, pass_list: List[str], llvm_tools_path: str) -> str:
    payload = {
        "ll_sha256": hashlib.sha256(ll_code.encode("utf-8", errors="surrogatepass")).hexdigest(),
        "pass_list": list(pass_list),
        "llvm_tools_path": os.path.abspath(llvm_tools_path),
        "metric_type": "time",
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def _read_time_metric_cache(key: str) -> Optional[float]:
    path = os.path.join(_TIME_CACHE_DIR, f"{key}.json")
    try:
        with open(path, "r") as f:
            data = json.load(f)
        value = data.get("value")
        return float(value) if value is not None else None
    except Exception:
        return None


def _write_time_metric_cache(key: str, value: float) -> None:
    try:
        os.makedirs(_TIME_CACHE_DIR, exist_ok=True)
        path = os.path.join(_TIME_CACHE_DIR, f"{key}.json")
        tmp_path = f"{path}.{os.getpid()}.tmp"
        with open(tmp_path, "w") as f:
            json.dump({"value": value}, f)
        os.replace(tmp_path, path)
    except Exception:
        pass


def _debug_time_metric(pass_list: List[str], elapsed: float, value: Optional[float], cache_hit: bool) -> None:
    if os.environ.get("TIME_METRIC_DEBUG") != "1":
        return
    status = "hit" if cache_hit else "miss"
    print(
        f"[TIME_METRIC] cache={status} passes={pass_list} "
        f"value={value} elapsed_s={elapsed:.3f}",
        flush=True,
    )


def get_metric(
    ll_code: str,
    pass_list: List[str],
    metric_type: str,
    llvm_tools_path: str,
) -> Optional[float]:
    pass_list = _apply_time_sentinel(pass_list, metric_type)

    if metric_type == "size":
        return get_instrcount(ll_code, *pass_list, llvm_tools_path=llvm_tools_path)
    elif metric_type == "time":
        key = _time_metric_cache_key(ll_code, pass_list, llvm_tools_path)
        start = time.perf_counter()
        cached = _read_time_metric_cache(key)
        if cached is not None:
            _debug_time_metric(pass_list, time.perf_counter() - start, cached, cache_hit=True)
            return cached

        value = get_exectime(ll_code, *pass_list, llvm_tools_path=llvm_tools_path)
        if value is not None:
            _write_time_metric_cache(key, value)
        _debug_time_metric(pass_list, time.perf_counter() - start, value, cache_hit=False)
        return value
    else:
        raise ValueError(f"Unknown metric_type '{metric_type}'")


def get_improvement_over_baseline(
    ll_code: str,
    pass_list: List[str],
    metric_type: str,
    llvm_tools_path: str,
) -> float:
    pass_list = _apply_time_sentinel(pass_list, metric_type)

    if metric_type == "size":
        return get_overOz(ll_code, pass_list, llvm_tools_path=llvm_tools_path)
    elif metric_type == "time":
        current_time = get_metric(ll_code, pass_list, metric_type, llvm_tools_path)
        baseline_time = get_metric(ll_code, ["-O3"], metric_type, llvm_tools_path)
        if current_time is None or baseline_time is None or baseline_time == 0.0:
            return 0.0
        return (baseline_time - current_time) / baseline_time
    else:
        raise ValueError(f"Unknown metric_type '{metric_type}'")
