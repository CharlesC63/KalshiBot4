"""Import-smoke check for CI.

Imports every module under ``src/kalshibot4/`` and every top-level
``scripts/backtest/*.py`` file to catch missing runtime dependencies
(undeclared in ``pyproject.toml``) before the heavier pytest job runs.

Exits non-zero on any import failure. See GitHub issue #24.
"""

from __future__ import annotations

import importlib
import importlib.util
import sys
import time
import traceback
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src"
PKG_ROOT = SRC_ROOT / "kalshibot4"
BACKTEST_DIR = REPO_ROOT / "scripts" / "backtest"


def _iter_package_modules(pkg_root: Path, src_root: Path) -> list[str]:
    """Yield dotted module names for every .py file under pkg_root."""
    names: list[str] = []
    for path in sorted(pkg_root.rglob("*.py")):
        if "__pycache__" in path.parts:
            continue
        rel = path.relative_to(src_root).with_suffix("")
        parts = list(rel.parts)
        if parts[-1] == "__init__":
            parts = parts[:-1]
        if not parts:
            continue
        names.append(".".join(parts))
    return names


def _iter_backtest_scripts(backtest_dir: Path) -> list[Path]:
    """Yield paths of top-level scripts under scripts/backtest/."""
    if not backtest_dir.is_dir():
        return []
    return sorted(
        p
        for p in backtest_dir.glob("*.py")
        if "__pycache__" not in p.parts and not p.name.startswith("test_")
    )


def _import_module_by_name(modname: str) -> None:
    importlib.import_module(modname)


def _import_script(path: Path) -> None:
    # Use a synthetic, non-colliding module name so scripts don't overwrite
    # each other in sys.modules if they share top-level names.
    modname = f"_import_smoke_backtest_{path.stem}"
    spec = importlib.util.spec_from_file_location(modname, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"could not build spec for {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[modname] = module
    try:
        spec.loader.exec_module(module)
    finally:
        sys.modules.pop(modname, None)


def main() -> int:
    start = time.perf_counter()
    failures: list[tuple[str, str]] = []
    total = 0

    for modname in _iter_package_modules(PKG_ROOT, SRC_ROOT):
        total += 1
        try:
            _import_module_by_name(modname)
        except BaseException as exc:
            failures.append((modname, f"{type(exc).__name__}: {exc}"))
            print(f"FAIL {modname}: {type(exc).__name__}: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)

    for path in _iter_backtest_scripts(BACKTEST_DIR):
        total += 1
        label = f"scripts/backtest/{path.name}"
        try:
            _import_script(path)
        except BaseException as exc:
            failures.append((label, f"{type(exc).__name__}: {exc}"))
            print(f"FAIL {label}: {type(exc).__name__}: {exc}", file=sys.stderr)
            traceback.print_exc(file=sys.stderr)

    elapsed = time.perf_counter() - start
    print(
        f"Imported {total} modules, {len(failures)} failed in {elapsed:.2f}s"
    )
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
