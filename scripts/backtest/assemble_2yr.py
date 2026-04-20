"""Thin wrapper: run ``assemble_backtest_dataset.py`` against ``full_2yr/``.

Invokes the main assembler with a preset ``--data-root`` /
``--output-root`` pointing at the 2-year backfill tree and the 15 KB4
core stations / 2024-04-20..2026-04-20 window. Any CLI args passed
through on the command line override the defaults (e.g. ``--only obs``
or ``--dry-run``).

Usage::

    python scripts/backtest/assemble_2yr.py              # full assembly
    python scripts/backtest/assemble_2yr.py --dry-run    # plan-only
    python scripts/backtest/assemble_2yr.py --only obs   # one source
"""

from __future__ import annotations

# The main orchestrator is a script rather than a package module; load it
# via importlib so we don't require ``scripts/`` on sys.path.
import importlib.util
import sys
from pathlib import Path

_ASSEMBLER_PATH = Path(__file__).resolve().parent / "assemble_backtest_dataset.py"
_MODULE_NAME = "kb4_assemble_backtest"
_spec = importlib.util.spec_from_file_location(_MODULE_NAME, _ASSEMBLER_PATH)
assert _spec is not None and _spec.loader is not None
_assembler = importlib.util.module_from_spec(_spec)
# Register before exec_module so dataclass reflection in the loaded module
# can find itself via sys.modules (Python 3.12 requirement).
sys.modules[_MODULE_NAME] = _assembler
_spec.loader.exec_module(_assembler)


# Canonical KB4 2yr preset. Keep in sync with scripts/backtest/full_2yr/README.md
# and the _run_2yr_*.sh driver scripts.
STATIONS_2YR = "KNYC,KMDW,KHOU,KPHX,KDFW,KDEN,KATL,KLAX,KSFO,KMIA,KBOS,KSEA,KDCA,KMSP,KLAS"
START_2YR = "2024-04-20"
END_2YR = "2026-04-20"
DATA_ROOT_2YR = "data/backtest/full_2yr"
OUTPUT_ROOT_2YR = "data/backtest/full_2yr/consolidated"


def _preset_argv() -> list[str]:
    return [
        "--stations",
        STATIONS_2YR,
        "--start",
        START_2YR,
        "--end",
        END_2YR,
        "--data-root",
        DATA_ROOT_2YR,
        "--output-dir",
        OUTPUT_ROOT_2YR,
    ]


def main(argv: list[str] | None = None) -> int:
    extra = list(argv) if argv is not None else sys.argv[1:]
    # User-supplied flags win: argparse uses last-occurrence for repeated
    # flags, so placing preset args first and user args second lets any
    # explicit override take effect.
    full_argv = [*_preset_argv(), *extra]
    return int(_assembler.main(full_argv))


if __name__ == "__main__":
    raise SystemExit(main())
