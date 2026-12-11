# Source this before running anything: keeps every cache inside the workspace.
WS=/home/user1/CSI_Classifier
export PIP_CACHE_DIR=$WS/.cache/pip
export HF_HOME=$WS/.cache/huggingface
export TORCH_HOME=$WS/.cache/torch
export XDG_CACHE_HOME=$WS/.cache
export TRITON_CACHE_DIR=$WS/.cache/triton
export MPLCONFIGDIR=$WS/.cache/matplotlib
source $WS/.venv/bin/activate
