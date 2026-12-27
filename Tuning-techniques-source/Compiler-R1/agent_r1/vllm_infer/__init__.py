import sys
from pathlib import Path

_study_root = str(Path(__file__).resolve().parents[3])
if _study_root not in sys.path:
    sys.path.insert(0, _study_root)
