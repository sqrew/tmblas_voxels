#!/usr/bin/env bash
# build.sh -- Build tmblas_voxels Browser WebGPU Flagship (Carp -> C99 src/main.c -> WASM + WebGPU)

set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
CARP_FORK_DIR="${CARP_FORK_DIR:-/home/sqrew/Desktop/Carp-fork}"
PARENS_CHECKER="${PARENS_CHECKER:-/home/sqrew/Desktop/carp-parens-checker/out/carp-parens-checker}"
EMSDK_DIR="${EMSDK_DIR:-/home/sqrew/Programs/emsdk}"

echo "=== 1. Checking Carp Parentheses ==="
if [ -x "$PARENS_CHECKER" ]; then
    "$PARENS_CHECKER" "$SCRIPT_DIR"/src/*.carp
fi

echo "=== 2. Generating Standalone C99 (src/main.c) from Carp ==="
CARP_BIN="${CARP:-/home/sqrew/.local/bin/carp}"
CARP_DIR="$CARP_FORK_DIR" "$CARP_BIN" -b --optimize --generate-only "$SCRIPT_DIR/src/main.carp"
cp out/main.c "$SCRIPT_DIR/src/main.c"
rm -rf out
echo "Generated standalone C99: $SCRIPT_DIR/src/main.c"

echo "=== 3. Compiling C99 to WebAssembly + WebGPU ==="
source "$EMSDK_DIR/emsdk_env.sh"

emcc -O3 -c "$SCRIPT_DIR/src/main.c" \
  -I"$SCRIPT_DIR/src" \
  -I"$SCRIPT_DIR/../carp-slab" \
  -I"$SCRIPT_DIR/../carp-blas" \
  -I"$SCRIPT_DIR/../carp-tlas" \
  -I"$SCRIPT_DIR/../carp-coords" \
  -I"$SCRIPT_DIR/../carp-mlas" \
  -I"$SCRIPT_DIR/../carp-blas-physics" \
  -I"$SCRIPT_DIR/../carp-fvm" \
  -I"$SCRIPT_DIR/../carp-lbm" \
  -I"$SCRIPT_DIR/../carp-sdf-blas" \
  -I"$SCRIPT_DIR/../carp-pde" \
  -I"$SCRIPT_DIR/../carp-tmblas" \
  -I"$SCRIPT_DIR/../carp-math" \
  -I"$CARP_FORK_DIR/core/" \
  --use-port=emdawnwebgpu \
  -o "$SCRIPT_DIR/src/main.o"

em++ -O3 "$SCRIPT_DIR/src/main.o" \
  --use-port=emdawnwebgpu \
  -sUSE_GLFW=3 \
  -sASYNCIFY=1 \
  -sASYNCIFY_STACK_SIZE=65536 \
  -sSTACK_SIZE=4194304 \
  -sINITIAL_MEMORY=67108864 \
  -sALLOW_MEMORY_GROWTH=1 \
  -sEXPORTED_FUNCTIONS=_main,_tmv_set_param,_tmv_trigger_cmd,_tmv_resize_canvas,_tmv_shutdown_wgpu,_malloc,_free \
  -sEXPORTED_RUNTIME_METHODS=UTF8ToString,stringToUTF8,lengthBytesUTF8 \
  -o "$SCRIPT_DIR/index.js"

rm -f "$SCRIPT_DIR/src/main.o"
echo "=== tmblas_voxels Build Succeeded! ==="
echo "Serve locally: cd $SCRIPT_DIR && python3 -m http.server 8015"
