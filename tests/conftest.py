"""Put the repository root on sys.path so the suite runs without installing.

`pip install -e .` is still the supported way to work in the repo; this only
means `pytest tests/` works straight after a clone.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
