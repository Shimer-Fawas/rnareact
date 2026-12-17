"""Check the environment is internally consistent before a long run.

Specifically: whether numpy still comes from conda. A stray `pip install` that
pulls numpy 2.x over conda's 1.26 breaks the binary interface of pandas, scipy,
pyarrow and mdtraj, which were compiled against numpy 1.x. The failure mode is
either an import error or, worse, silently wrong arrays -- so check before
spending hours on an annotation run.

    python scripts/doctor.py
"""
from __future__ import annotations

import importlib
import sys
from pathlib import Path

REQUIRED = ["numpy", "scipy", "pandas", "pyarrow", "biotite", "pkg_resources"]
OPTIONAL = {
    "mdtraj": "needed by barnaba",
    "barnaba": "Leontis-Westhof annotation (or use x3dna-dssr)",
    "Bio": "biopython",
    "torch": "training steps only",
}


def installer(mod) -> str:
    """conda or pip, inferred from whether a dist-info METADATA exists."""
    path = Path(getattr(mod, "__file__", "") or "")
    for parent in path.parents:
        if parent.name == "site-packages":
            name = mod.__name__.split(".")[0]
            for d in parent.glob(f"{name}-*.dist-info"):
                if (d / "INSTALLER").exists():
                    return (d / "INSTALLER").read_text().strip()
            return "conda"
    return "unknown"


def main() -> int:
    print(f"python {sys.version.split()[0]}  at {sys.executable}")
    problems: list[str] = []

    versions: dict[str, str] = {}
    for name in REQUIRED:
        try:
            m = importlib.import_module(name)
        except Exception as exc:  # noqa: BLE001
            print(f"  MISSING  {name:10s} {type(exc).__name__}: {exc}")
            problems.append(f"{name} will not import")
            continue
        v = getattr(m, "__version__", "?")
        versions[name] = v
        print(f"  ok       {name:10s} {v:12s} ({installer(m)})")

    for name, why in OPTIONAL.items():
        try:
            m = importlib.import_module(name)
            print(f"  ok       {name:10s} {getattr(m, '__version__', '?'):12s} "
                  f"({installer(m)})")
        except Exception:  # noqa: BLE001
            print(f"  absent   {name:10s} -- {why}")

    # pkg_resources vanished from setuptools 81+. mdtraj and barnaba both
    # import it, so its absence shows up as "mdtraj absent" and every
    # annotation failing, which looks like two unrelated problems.
    try:
        import pkg_resources  # noqa: F401
    except ImportError:
        problems.append(
            "pkg_resources is missing (setuptools 81+ dropped it); mdtraj and "
            "barnaba will not import"
        )

    # The check this script exists for.
    np_version = versions.get("numpy", "")
    if np_version.startswith("2."):
        try:
            import numpy as np
            import pandas as pd
            pd.DataFrame({"x": np.arange(3)}).to_numpy()
            print("\n  numpy 2.x present and pandas interoperates")
        except Exception as exc:  # noqa: BLE001
            problems.append(
                f"numpy {np_version} is incompatible with the installed "
                f"pandas/scipy build ({type(exc).__name__}: {exc})"
            )
    elif np_version:
        print(f"\n  numpy {np_version} (1.x ABI, matches the conda stack)")

    if problems:
        print("\nPROBLEMS:")
        for p in problems:
            print(f"  - {p}")
        if any("numpy" in p for p in problems):
            print(
                "\nnumpy looks wrong for this stack.\n"
                "\nIf numpy will not import at all, conda's package record and the\n"
                "files on disk have gone out of step: pip removed the files, but\n"
                "conda still believes it installed numpy, so a plain\n"
                "`conda install numpy=1.26.4` is a no-op. Force it:\n"
                "  conda install -n rnareact -c conda-forge --force-reinstall \\\n"
                "      numpy=1.26.4 mdtraj=1.9.9\n"
                "  pip install --no-deps barnaba\n"
                "\nIf that still fails, rebuild from scratch, which is faster than\n"
                "unpicking it:\n"
                "  conda deactivate && conda env remove -n rnareact -y\n"
                "  bash env/setup.sh\n"
            )
        elif any("pkg_resources" in p for p in problems):
            print(
                "\nFix with:\n"
                "  conda install -n rnareact -c conda-forge 'setuptools<81'\n"
            )
        else:
            print(
                "\nInstall what is missing from conda, not pip, so the binary\n"
                "interface stays consistent:\n"
                "  conda install -n rnareact -c conda-forge <package>\n"
            )
        return 1

    print("\nenvironment looks consistent")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
