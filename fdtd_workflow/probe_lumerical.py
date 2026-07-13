# -*- coding: utf-8 -*-
"""Read-only capability probe for the installed Ansys Lumerical FDTD."""

import importlib.util
from pathlib import Path


LUMAPI_PATH = Path(r"C:\Program Files\ANSYS Inc\v252\Lumerical\api\python\lumapi.py")


def load_lumapi():
    spec = importlib.util.spec_from_file_location("lumapi", LUMAPI_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load lumapi from {LUMAPI_PATH}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def main():
    lumapi = load_lumapi()
    with lumapi.FDTD(hide=True) as fdtd:
        print("=== Installed materials ===")
        print(fdtd.getmaterial())
        try:
            fdtd.eval("deleteall; addcone;")
            print("=== addcone: supported ===")
        except Exception as exc:
            print(f"=== addcone: unsupported ({exc}) ===")


if __name__ == "__main__":
    main()
