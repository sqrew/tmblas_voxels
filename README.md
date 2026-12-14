# tmblas_voxels

Flagship Multiscale `TMBLAS` WebGPU Voxel Engine built directly on the modular Carp library stack (`carp-coords`, `carp-tmblas`, `carp-tlas`, `carp-mlas`, `carp-blas`, `carp-slab`, `carp-csg`).

## Stage 1 — "The Nested Geode" Multiscale Diorama

- **4 Nested Scale Pockets (`64 m` $\to$ `8 m` $\to$ `16 mm` $\to$ `10^-6 m`)**:
  1. **Macro Geode Orbit (`1.0 m` voxel scale)**: `64 m` cracked hollow basalt geode + central Rift Core + 3 fractured moonlet shards orbiting under live **`MLAS` Barnes–Hut gravity**.
  2. **Alchemical Grotto (`0.125 m` voxel scale)**: `8 m` obsidian & cyan-crystal chamber nested inside the hollow geode.
  3. **Co-Moving Shard Micro-Vault (`0.25 mm` voxel scale)**: `16 mm` emerald filigree cathedral riding inside **Orbiting Shard #0** via co-moving `InfinitePos.shift-frame` + quaternion rotation.
  4. **Micron Gyro-Astrolabe Sanctuary (`10^-6 m` / `1 µm` voxel scale)**: ~8 octaves inside the `0.25 mm` Micro-Vault so you can scroll-zoom continuously between them while both render simultaneously with zero `f32` jitter via `InfinitePos` + `InfiniteScale` camera rebasing.
- **Cross-Octave Sculpting**: `LMB` carves and `RMB` stamps materials across whichever scale pocket `TmblasWorld.raycast-pyramids` hits, automatically unfolding and re-folding `FOLD_BIT` bricks in the shared `RingPool`.

## Build & Run (Browser WebGPU)

```bash
./build.sh
python3 -m http.server 8015
```
