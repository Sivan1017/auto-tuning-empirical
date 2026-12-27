import functools
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[2]))
from study_protocol import CLANG_FLAGS_PATH


def load_flags(path):
    with open(path, encoding="utf-8") as stream:
        lines = (line.strip() for line in stream)
        return ["-" + flag.lstrip("-") for flag in lines if flag and not flag.startswith("#")]


@functools.lru_cache(maxsize=1)
def canonical_flags():
    flags = load_flags(CLANG_FLAGS_PATH)
    if len(flags) != 117 or len(set(flags)) != len(flags):
        raise ValueError(f"Expected 117 distinct canonical flags in {CLANG_FLAGS_PATH}")
    return tuple(flags)


def canonical_sequence(flags):
    selected = {"-" + flag.lstrip("-") for flag in flags}
    unknown = selected.difference(canonical_flags())
    if unknown:
        raise ValueError(f"Flags outside the canonical Clang vocabulary: {sorted(unknown)}")
    return [flag for flag in canonical_flags() if flag in selected]
