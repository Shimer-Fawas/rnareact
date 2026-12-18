#!/usr/bin/env python3
"""Shim so the entry point can be launched as a script or via torchrun."""
from rnareact.train.entry import main

if __name__ == "__main__":
    raise SystemExit(main())
