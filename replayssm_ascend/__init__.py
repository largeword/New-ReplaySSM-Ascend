"""ReplaySSM activation shared by the launcher and its worker processes."""

import os

# vLLM discovers general plugins even during an ordinary upstream launch.
# Only the live project launcher sets this flag. Plans never export it.
_LAUNCH_ENV = "_REPLAYSSM_ASCEND_LAUNCH"


def _launched_variant() -> str:
    if os.environ.get(_LAUNCH_ENV) != "1":
        return "native"
    return os.environ.get("REPLAYSSM_VARIANT", "native")
