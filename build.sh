#!/usr/bin/env bash
# build.sh -- Build tmblas_voxels Browser WebGPU Flagship via `carp-wgpu-kit/build-wasm.sh`
set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXTRA_EXPORTS=",_tmv_set_param,_tmv_trigger_cmd,_tmv_resize_canvas,_tmv_shutdown_wgpu" \
  "$SCRIPT_DIR/../carp-wgpu-kit/build-wasm.sh" "$SCRIPT_DIR" "$SCRIPT_DIR/src/main.carp" "$SCRIPT_DIR/index.js"
echo "Serve locally: cd $SCRIPT_DIR && python3 -m http.server 8015"
