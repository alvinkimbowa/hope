# Source from the medseg directory: paths are relative to it.
MEDSEG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export nnUNet_raw="$MEDSEG_DIR/../../xtinyunet/data/nnUNet_raw"
export nnUNet_preprocessed="$MEDSEG_DIR/../../xtinyunet/data/nnUNet_preprocessed"
export nnUNet_results="$MEDSEG_DIR/results/nnUNet_results"
export nnUNet_compile=false
export PYTHON="$MEDSEG_DIR/../../xtinyunet/.venv/bin/python"
