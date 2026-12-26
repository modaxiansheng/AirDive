# source env_policy.sh NAME CARD : environment of one policy process; L = its private temporary folder (set before). NAME: pi05 | oft-r | oft-s | xvla | smolvla
D_="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; H="${FIVE_HOME:?set FIVE_HOME, see install.md}"
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP LD_PRELOAD LD_LIBRARY_PATH DISPLAY MUJOCO_EGL_DEVICE_ID LIBERO_SUFFIX LIBERO_PERTURBATION LIBERO_ROBOT_BASE
export HOME="$L/home" XDG_CACHE_HOME="$L/cache" MPLCONFIGDIR="$L/mpl" NUMBA_CACHE_DIR="$L/numba" TORCH_HOME="$L/torch" TMPDIR="$L" HF_HOME="$L/hf"; mkdir -p "$HOME" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 WANDB_MODE=disabled TOKENIZERS_PARALLELISM=false PYTHONHASHSEED=0 TF_CPP_MIN_LOG_LEVEL=2
export OMP_NUM_THREADS=2 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID
case "$1" in
  pi05|oft-r)
    export NUMBA_NUM_THREADS=1 MALLOC_ARENA_MAX=4 ROBOT_PLATFORM=LIBERO JAX_PLATFORMS=cpu XLA_PYTHON_CLIENT_PREALLOCATE=false LIBERO_TYPE=standard
    export OPENPI_DATA_HOME="$H/openpi" LIBERO_CONFIG_PATH="$H/src_rlinf/libero_cfg" RPENT_ROOT="$H/src_rlinf/RPent" XFER_DATA="$L"
    PY="$H/env_rlinf/bin/python"; _p="$RPENT_ROOT"; [[ $1 == oft-r ]] && _p="$H/src_rlinf/pkgs_oft:$H/src_rlinf/shim:$_p";;
  oft-s) export LIBERO_CONFIG_PATH="$H/src_oft/libero_cfg"; PY="$H/env_oft/bin/python"; _p="$H/src_oft/openvla-oft:$H/src_oft/LIBERO";;
  xvla|smolvla) export LIBERO_CONFIG_PATH="$H/env_lerobot/libero_cfg"; PY="$H/env_lerobot/bin/python"; _p=;;
  *) echo "unknown policy $1"; exit 2;;
esac
export PYTHONPATH="$D_${_p:+:$_p}" CUDA_VISIBLE_DEVICES="$2"
