# source dev/env.sh: the tt-metal Python environment and the device settings of the test PC runs.
source "$HOME/tt-metal/python_env/bin/activate"
export TT_METAL_HOME="$HOME/tt-metal" TT_LOGGER_LEVEL=error LOGURU_LEVEL=WARNING TT_DISPATCH_CORE_TYPE=worker
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/code${PYTHONPATH:+:$PYTHONPATH}"
