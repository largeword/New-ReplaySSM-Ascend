"""Start a candidate directly from source, including nested vLLM workers."""

import sys

from . import _launched_variant

if __name__ == "__main__":
    from .serve import run_candidate

    sys.exit(run_candidate(sys.argv[1:]))
elif __name__ == "__mp_main__" and _launched_variant() == "candidate":
    # spawn runs the parent's main module before unpickling EngineCore or
    # worker targets. fork already inherits the registered import finder.
    from .plugin import register

    register()
