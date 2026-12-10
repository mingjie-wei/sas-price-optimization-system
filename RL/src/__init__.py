"""Daily hotel pricing experiments with a bundled simulator."""

import sys
from pathlib import Path

_SIMULATOR = Path(__file__).resolve().parents[1] / "simulator"
_loaded = sys.modules.get("deeppace_sim")
if (
    _loaded is not None
    and Path(_loaded.__file__).resolve().parent != _SIMULATOR / "deeppace_sim"
):
    raise RuntimeError(
        "A different simulator is loaded. Start a fresh Python process for RL."
    )
if str(_SIMULATOR) not in sys.path:
    sys.path.insert(0, str(_SIMULATOR))
