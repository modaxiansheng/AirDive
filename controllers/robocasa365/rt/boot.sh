# Sourced by every script here. Own loader, glibc and Mesa from rt/lib, Python packages from ../env: the image of the worker does not matter.
set -euo pipefail; umask 077
export RT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; export CASA="$(dirname "$RT")"
unset PYTHONPATH PYTHONHOME PYTHONOPTIMIZE PYTHONSTARTUP LD_PRELOAD LD_LIBRARY_PATH BASH_ENV DISPLAY CDPATH RT_ENV RT_PYTHONPATH
export RT_WS="$RT/ws" RT_LIBS="$RT/lib" CASA540_PROJECT="$RT/ws/AirDive_20261217"
D="$CASA540_PROJECT/pairs194"; export PYTHONPATH="$RT/site:$D/src:$D"
# values of env.sh of the sealed packages on the first server
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 PYTHONHASHSEED=0 PYTHONUTF8=1 LC_ALL=C TZ=Asia/Singapore
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false LP_NUM_THREADS="${LP_NUM_THREADS:-1}"
export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe EGL_PLATFORM=surfaceless MUJOCO_GL=egl PYOPENGL_PLATFORM=egl OPENCV_OPENCL_RUNTIME=disabled
export __EGL_VENDOR_LIBRARY_FILENAMES="$RT/egl/50_mesa.json" LP_NATIVE_VECTOR_WIDTH="${LP_NATIVE_VECTOR_WIDTH:-256}" GALLIVM_PERF="${GALLIVM_PERF:-no_aos_sampling}"
# 256 bits: same pictures as 128 to the last bit, faster. no_aos_sampling: closest to the pictures of the first server on all five compared starts
export CUDA_VISIBLE_DEVICES="" NVIDIA_VISIBLE_DEVICES=void AIRDIVE_DEVICE=cpu CUDA_DEVICE_ORDER=PCI_BUS_ID
export MESA_SHADER_CACHE_DISABLE=true MESA_GLSL_CACHE_DISABLE=true
