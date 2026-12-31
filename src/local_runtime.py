"""Explicit early TensorFlow initialization for the tested local CPU fallback.

Examples: python3 -m src.local_runtime -m src.train --help
          python3 -m src.local_runtime scripts/finalize_run.py --help
"""

from __future__ import annotations

import os
import runpy
import sys
from pathlib import Path


def main(argv: list[str] | None = None) -> None:
    arguments = list(sys.argv[1:] if argv is None else argv)
    if not arguments or arguments == ["--help"]:
        print("Usage: python3 -m src.local_runtime [-m MODULE | SCRIPT.py] [arguments...]")
        return
    if arguments[0] == "-m":
        if len(arguments) < 2:
            raise SystemExit("-m requires a module name.")
        target, forwarded = arguments[1], arguments[2:]
        is_module = True
    else:
        target, forwarded = arguments[0], arguments[1:]
        if not Path(target).is_file():
            raise SystemExit(f"Script does not exist: {target}")
        is_module = False

    # Deliberately before application imports (including pandas/scikit-learn).
    # Warmup and eager input execution preserve the actual resize operations.
    import tensorflow as tf

    tf.image.resize(tf.ones((12, 12, 3)), (8, 8), antialias=True).numpy()
    tf.data.experimental.enable_debug_mode()
    os.environ["SKIN_CANCER_TF_DATA_DEBUG"] = "1"
    print("Local CPU fallback: early TensorFlow initialization and synchronous datasets.", flush=True)
    sys.argv = [target, *forwarded]
    if is_module:
        runpy.run_module(target, run_name="__main__", alter_sys=True)
    else:
        runpy.run_path(target, run_name="__main__")


if __name__ == "__main__":
    main()
