# source env.sh TMP mesa|CARD : environment of one simulator process. TMP: private folder of the process below FIVE_HOME. Afterwards run "$PY" script.py
R="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"; S="${FIVE_HOME:?set FIVE_HOME, see install.md}/env_sim"; _t="$1"
unset PYTHONPATH PYTHONHOME PYTHONSTARTUP LD_PRELOAD DISPLAY CUDA_VISIBLE_DEVICES MUJOCO_EGL_DEVICE_ID SIM_CARD __EGL_VENDOR_LIBRARY_FILENAMES
export HOME="$_t/home" XDG_CACHE_HOME="$_t/cache" MPLCONFIGDIR="$_t/mpl" NUMBA_CACHE_DIR="$_t/numba" TMPDIR="$_t"; mkdir -p "$HOME" "$XDG_CACHE_HOME" "$MPLCONFIGDIR" "$NUMBA_CACHE_DIR"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED="${HASHSEED:-0}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMBA_NUM_THREADS=1 MALLOC_ARENA_MAX=4
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl CUDA_DEVICE_ORDER=PCI_BUS_ID LIBERO_CONFIG_PATH="$S/config" XFER_DATA="$_t"
if [[ -d "$S/magick/usr" ]]; then export MAGICK_HOME="$S/magick/usr" LD_LIBRARY_PATH="$S/magick/usr/lib/x86_64-linux-gnu" MAGICK_CONFIGURE_PATH="$S/magick/etc/ImageMagick-6"; fi   # else the ImageMagick 6 of the system
export PYTHONPATH="$R/env:$R/env/xfer:$R/env/xfer/src:$S/LIBERO-plus"
if [[ "$2" == mesa ]]; then export SIM_CARD=mesa LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe EGL_PLATFORM=surfaceless __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/50_mesa.json LP_NUM_THREADS=2 MESA_SHADER_CACHE_DISABLE=true
else export SIM_CARD="$2" __EGL_VENDOR_LIBRARY_FILENAMES="${NVIDIA_EGL:-/usr/share/glvnd/egl_vendor.d/10_nvidia.json}"; fi   # world.py finds the EGL device
PY="$S/venv/bin/python"
