"""Repository-relative paths."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"      # summary files (json / small pickles)
RAW = RESULTS / "raw"            # per-instance archives
FIGURES = ROOT / "figures"
for _p in (RESULTS, RAW, FIGURES):
    _p.mkdir(parents=True, exist_ok=True)
