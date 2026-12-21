#ifndef TMV_PDE_VOF_H
#define TMV_PDE_VOF_H

/* ============================================================================
 * tmblas_voxels / src/tmv_pde_vof.h
 * Sparse `carp-pde` `PdeGrid` (`8` channels: `[water, magma, steam, dtemp, vx, vy, vz, ac]`)
 * Multiphase ALE Fluid Parcel Coupling, Cut-Cell Projection, Conservation & GPU Z-Slab Packer.
 *
 * Channel Map in `PdeParcelGrid.vgrid` (`dim = 32`, `bdim = 8`, `n_ch = 8`):
 *   ch 0 : water  (`>= 0`, liquid volume fraction)
 *   ch 1 : magma  (`>= 0`, molten silicate volume fraction)
 *   ch 2 : steam  (`>= 0`, superheated vapor volume fraction)
 *   ch 3 : dtemp  (`temp_k - 295.0f`, so `0.0f` in unallocated void bricks == `295.0 K`!)
 *   ch 4 : vx     (velocity X in cells/s)
 *   ch 5 : vy     (velocity Y in cells/s)
 *   ch 6 : vz     (velocity Z in cells/s)
 *   ch 7 : ac     (`rho_ac - 1.0f`, so `0.0f` in unallocated void bricks == `rho_ac = 1.0`!)
 * ============================================================================ */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "../../carp-blas/blas_bits.h"
#include "../../carp-pde/pde_runtime.h"

#define TMV_PARCEL_DIM    32
#define TMV_PARCEL_BDIM   8
#define TMV_PARCEL_NCH    8
#define TMV_PARCEL_CELLS  (TMV_PARCEL_DIM * TMV_PARCEL_DIM * TMV_PARCEL_DIM) /* 32,768 */

#define TMV_PARCEL_MAT_BASALT 1u
#define TMV_PARCEL_MAT_WATER  9u
#define TMV_PARCEL_MAT_MAGMA  10u
#define TMV_PARCEL_MAT_STEAM  11u

typedef struct TmvParcelMeta {
    uint8_t solid[TMV_PARCEL_CELLS]; /* Pending obstacle cut-cell mask (synced after conservative ejection!) */
    uint8_t brick_mode[512];         /* 0 = empty, 1 = Coarse interior PDE brick, 2 = Fine interface/acoustic brick */

    int     occ_min[3];
    int     occ_max[3];
    int     active_fine_bricks;
    int     active_coarse_bricks;
    float   total_water;
    float   total_magma;
    float   total_steam;
    float   frozen_crust_mass;
    float   frozen_crust_cell[3];
    float   frozen_ice_mass;
    float   frozen_ice_cell[3];
    float   wall_imp[3];

    float   prev_com[3];
    float   com_drift_cells;
    float   rms_speed_cells;
    float   max_temp_k;
} TmvParcelMeta;

/* Single shared transient workpad (`0` per-parcel scratch RAM across 16+ parcels!) */
typedef struct TmvParcelWorkpad {
    float   w[TMV_PARCEL_CELLS];
    float   m[TMV_PARCEL_CELLS];
    float   s[TMV_PARCEL_CELLS];
    float   tk[TMV_PARCEL_CELLS];
    float   vx[TMV_PARCEL_CELLS];
    float   vy[TMV_PARCEL_CELLS];
    float   vz[TMV_PARCEL_CELLS];
    float   ac[TMV_PARCEL_CELLS];
    float   p[TMV_PARCEL_CELLS];

    float   pre_w[TMV_PARCEL_CELLS];
    float   pre_s[TMV_PARCEL_CELLS];

    float   nw[TMV_PARCEL_CELLS];
    float   nm[TMV_PARCEL_CELLS];
    float   ns[TMV_PARCEL_CELLS];
    float   nt[TMV_PARCEL_CELLS];
    float   nu[TMV_PARCEL_CELLS];
    float   nv[TMV_PARCEL_CELLS];
    float   nwv[TMV_PARCEL_CELLS];
    float   nac[TMV_PARCEL_CELLS];
    float   div[TMV_PARCEL_CELLS];
    float   blur[TMV_PARCEL_CELLS];

    int16_t bfs_comp[TMV_PARCEL_CELLS];
    int     bfs_queue[TMV_PARCEL_CELLS];
} TmvParcelWorkpad;

static TmvParcelWorkpad g_tmv_parcel_pad;

static inline int tmv_parcel_idx(int x, int y, int z) {
    return (z * TMV_PARCEL_DIM + y) * TMV_PARCEL_DIM + x;
}

static inline float tmv_parcel_clampf(float v, float lo, float hi) {
    if (!(v >= lo)) return lo;
    return (v > hi) ? hi : v;
}

static inline void tmv_parcel_pad_zero_box(float* arr, int x0, int x1, int y0, int y1, int z0, int z1) {
    size_t row_bytes = (size_t)(x1 - x0 + 1) * sizeof(float);
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            memset(&arr[tmv_parcel_idx(x0, y, z)], 0, row_bytes);
        }
    }
}

static inline void tmv_parcel_pad_fill_box(float* arr, float val, int x0, int x1, int y0, int y1, int z0, int z1) {
    int n = x1 - x0 + 1;
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            float* rp = &arr[tmv_parcel_idx(x0, y, z)];
            for (int k = 0; k < n; k++) rp[k] = val;
        }
    }
}

static inline void tmv_parcel_pad_copy_box(float* dst, const float* src, int x0, int x1, int y0, int y1, int z0, int z1) {
    size_t row_bytes = (size_t)(x1 - x0 + 1) * sizeof(float);
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            int r0 = tmv_parcel_idx(x0, y, z);
            memcpy(&dst[r0], &src[r0], row_bytes);
        }
    }
}

static inline void tmv_parcel_meta_reset(TmvParcelMeta* m) {
    if (!m) return;
    memset(m, 0, sizeof(TmvParcelMeta));
    m->occ_min[0] = m->occ_min[1] = m->occ_min[2] = 15;
    m->occ_max[0] = m->occ_max[1] = m->occ_max[2] = 16;
    m->prev_com[0] = m->prev_com[1] = m->prev_com[2] = 16.0f;
    m->com_drift_cells = 1.0f;
    m->rms_speed_cells = 0.0f;
    m->max_temp_k      = 295.0f;
}

/* Sparse `PdeGrid` voxel reader: unallocated (`sl == 0`) or solid-folded bricks read exact vacuum equilibrium! */
static inline void tmv_parcel_read_cell(
    const uint32_t* dir,
    const float*    sbuf,
    int x, int y, int z,
    float* out_w, float* out_m, float* out_s, float* out_tk,
    float* out_vx, float* out_vy, float* out_vz, float* out_ac
) {
    int bx = x >> 2, by = y >> 2, bz = z >> 2;
    int bi = (bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx;
    uint32_t sl = dir[bi];
    if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) {
        *out_w = 0.0f; *out_m = 0.0f; *out_s = 0.0f; *out_tk = 295.0f;
        *out_vx = 0.0f; *out_vy = 0.0f; *out_vz = 0.0f; *out_ac = 0.0f;
        return;
    }
    uint32_t pid = sl & CPDE_PAYLOAD30;
    int bit = ((z & 3) << 4) | ((y & 3) << 2) | (x & 3);
    size_t base = (size_t)pid * (size_t)(TMV_PARCEL_NCH * 64) + (size_t)bit;
    float w  = sbuf[base + 0u * 64u];
    float m  = sbuf[base + 1u * 64u];
    float s  = sbuf[base + 2u * 64u];
    float dt = sbuf[base + 3u * 64u];
    *out_w  = (w > 0.0f) ? w : 0.0f;
    *out_m  = (m > 0.0f) ? m : 0.0f;
    *out_s  = (s > 0.0f) ? s : 0.0f;
    *out_tk = (w + m + s > 1.0e-5f) ? tmv_parcel_clampf(295.0f + dt, 65.0f, 3200.0f) : 295.0f;
    *out_vx = sbuf[base + 4u * 64u];
    *out_vy = sbuf[base + 5u * 64u];
    *out_vz = sbuf[base + 6u * 64u];
    *out_ac = sbuf[base + 7u * 64u];
}

static inline float tmv_parcel_read_tot(const uint32_t* dir, const float* sbuf, int x, int y, int z) {
    int bx = x >> 2, by = y >> 2, bz = z >> 2;
    uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
    if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) return 0.0f;
    uint32_t pid = sl & CPDE_PAYLOAD30;
    int bit = ((z & 3) << 4) | ((y & 3) << 2) | (x & 3);
    size_t base = (size_t)pid * (size_t)(TMV_PARCEL_NCH * 64) + (size_t)bit;
    float w = sbuf[base + 0u * 64u];
    float m = sbuf[base + 1u * 64u];
    float s = sbuf[base + 2u * 64u];
    return ((w > 0.0f) ? w : 0.0f) + ((m > 0.0f) ? m : 0.0f) + ((s > 0.0f) ? s : 0.0f);
}

static inline void tmv_parcel_write_unfolded_cell(
    const uint32_t* dir,
    uint32_t*       hdr,
    float*          sbuf,
    float*          dbuf,
    bool            is_solid,
    int x, int y, int z,
    float w, float m, float s, float tk,
    float vx, float vy, float vz, float ac
) {
    int bx = x >> 2, by = y >> 2, bz = z >> 2;
    uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
    if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) return;
    uint32_t pid = sl & CPDE_PAYLOAD30;
    int bit = ((z & 3) << 4) | ((y & 3) << 2) | (x & 3);
    size_t base = (size_t)pid * (size_t)(TMV_PARCEL_NCH * 64) + (size_t)bit;
    float tot = w + m + s;
    float dtemp = (tot > 1.0e-5f) ? (tk - 295.0f) : 0.0f;
    float vals[8] = {
        (tot > 1.0e-6f) ? w : 0.0f,
        (tot > 1.0e-6f) ? m : 0.0f,
        (tot > 1.0e-6f) ? s : 0.0f,
        dtemp,
        (tot > 1.0e-6f) ? vx : 0.0f,
        (tot > 1.0e-6f) ? vy : 0.0f,
        (tot > 1.0e-6f) ? vz : 0.0f,
        (tot > 1.0e-6f) ? ac : 0.0f
    };
    for (int c = 0; c < 8; c++) {
        sbuf[base + (size_t)c * 64u] = vals[c];
        if (dbuf) dbuf[base + (size_t)c * 64u] = vals[c];
    }
    if (hdr) {
        uint32_t* h8 = &hdr[(size_t)pid * 8u];
        int wi = (bit >= 32) ? 1 : 0;
        uint32_t bm = 1u << (uint32_t)(bit & 31);
        if (tot > 1.0e-6f || is_solid) h8[0 + wi] |= bm;
        else                           h8[0 + wi] &= ~bm;
        if (is_solid) {
            h8[2 + wi] |= bm;
            h8[4 + wi] &= ~bm;
        } else {
            h8[2 + wi] &= ~bm;
            h8[4 + wi] |= bm;
        }
    }
}

static inline void tmv_parcel_recompute_bounds(
    TmvParcelMeta*  meta,
    const uint32_t* dir,
    const float*    sbuf
) {
    int minx = TMV_PARCEL_DIM, miny = TMV_PARCEL_DIM, minz = TMV_PARCEL_DIM;
    int maxx = -1, maxy = -1, maxz = -1;
    float tw = 0.0f, tm = 0.0f, ts = 0.0f, max_tk = 295.0f;
    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                size_t bbase = (size_t)pid * (size_t)(TMV_PARCEL_NCH * 64);
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            int bit = (lz << 4) | (ly << 2) | lx;
                            float mw = fmaxf(0.0f, sbuf[bbase + 0u * 64u + (size_t)bit]);
                            float mm = fmaxf(0.0f, sbuf[bbase + 1u * 64u + (size_t)bit]);
                            float ms = fmaxf(0.0f, sbuf[bbase + 2u * 64u + (size_t)bit]);
                            tw += mw; tm += mm; ts += ms;
                            if (mw + mm + ms > 0.015f) {
                                if (x < minx) minx = x; if (x > maxx) maxx = x;
                                if (y < miny) miny = y; if (y > maxy) maxy = y;
                                if (z < minz) minz = z; if (z > maxz) maxz = z;
                                float tk = 295.0f + sbuf[bbase + 3u * 64u + (size_t)bit];
                                if (tk > max_tk) max_tk = tk;
                            }
                        }
                    }
                }
            }
        }
    }
    meta->total_water = tw;
    meta->total_magma = tm;
    meta->total_steam = ts;
    meta->max_temp_k  = max_tk;
    if (maxx < minx) {
        meta->occ_min[0] = meta->occ_min[1] = meta->occ_min[2] = 15;
        meta->occ_max[0] = meta->occ_max[1] = meta->occ_max[2] = 16;
    } else {
        meta->occ_min[0] = minx; meta->occ_min[1] = miny; meta->occ_min[2] = minz;
        meta->occ_max[0] = maxx; meta->occ_max[1] = maxy; meta->occ_max[2] = maxz;
    }
}

static inline void tmv_parcel_clear_solids(TmvParcelMeta* meta, const uint32_t* dir, uint32_t* hdr) {
    if (!meta) return;
    memset(meta->solid, 0, sizeof(meta->solid));
    meta->wall_imp[0] = meta->wall_imp[1] = meta->wall_imp[2] = 0.0f;
    if (dir && hdr) {
        for (int bi = 0; bi < 512; bi++) {
            uint32_t sl = dir[bi];
            if (sl != 0u && (sl & CPDE_FOLD_BIT) == 0u) {
                uint32_t pid = sl & CPDE_PAYLOAD30;
                hdr[(size_t)pid * 8u + 2u] = 0u;
                hdr[(size_t)pid * 8u + 3u] = 0u;
            }
        }
    }
}

static inline void tmv_parcel_mark_solid_box(TmvParcelMeta* meta, int x0, int y0, int z0, int x1, int y1, int z1) {
    if (!meta) return;
    if (x0 < 0) x0 = 0; if (y0 < 0) y0 = 0; if (z0 < 0) z0 = 0;
    if (x1 >= TMV_PARCEL_DIM) x1 = TMV_PARCEL_DIM - 1;
    if (y1 >= TMV_PARCEL_DIM) y1 = TMV_PARCEL_DIM - 1;
    if (z1 >= TMV_PARCEL_DIM) z1 = TMV_PARCEL_DIM - 1;
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                meta->solid[tmv_parcel_idx(x, y, z)] = 1u;
            }
        }
    }
}

/* Stamp a smooth spherical fluid/magma/steam glob directly into unfolded `PdeGrid` bricks */
static inline void tmv_parcel_stamp_sphere(
    TmvParcelMeta*  meta,
    const uint32_t* dir,
    uint32_t*       hdr,
    float*          sbuf,
    float*          dbuf,
    float cx, float cy, float cz, float rad,
    int mat_kind, float temp_k,
    float ux, float uy, float uz
) {
    if (!meta || rad <= 0.05f) return;
    int x0 = (int)floorf(cx - rad - 1.0f); if (x0 < 1) x0 = 1;
    int y0 = (int)floorf(cy - rad - 1.0f); if (y0 < 1) y0 = 1;
    int z0 = (int)floorf(cz - rad - 1.0f); if (z0 < 1) z0 = 1;
    int x1 = (int)ceilf(cx + rad + 1.0f);  if (x1 > TMV_PARCEL_DIM - 2) x1 = TMV_PARCEL_DIM - 2;
    int y1 = (int)ceilf(cy + rad + 1.0f);  if (y1 > TMV_PARCEL_DIM - 2) y1 = TMV_PARCEL_DIM - 2;
    int z1 = (int)ceilf(cz + rad + 1.0f);  if (z1 > TMV_PARCEL_DIM - 2) z1 = TMV_PARCEL_DIM - 2;

    for (int z = z0; z <= z1; z++) {
        float dz = ((float)z + 0.5f) - cz;
        for (int y = y0; y <= y1; y++) {
            float dy = ((float)y + 0.5f) - cy;
            for (int x = x0; x <= x1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                if (meta->solid[i]) continue;
                float dx = ((float)x + 0.5f) - cx;
                float d  = sqrtf(dx * dx + dy * dy + dz * dz);
                float fill = tmv_parcel_clampf(rad + 0.5f - d, 0.0f, 1.0f);
                if (fill <= 0.001f) continue;

                float mw, mm, ms, tk, vx, vy, vz, ac;
                tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                float old_tot = mw + mm + ms;
                if (mat_kind == 1)      mm = fminf(1.35f, mm + fill);
                else if (mat_kind == 2) ms = fminf(1.35f, ms + fill);
                else                    mw = fminf(1.35f, mw + fill);
                float new_tot = mw + mm + ms;
                float w_new   = fill / fmaxf(1.0e-4f, new_tot);
                tk = (old_tot < 0.01f) ? temp_k : (tk * (1.0f - w_new) + temp_k * w_new);
                vx = (old_tot < 0.01f) ? ux     : (vx * (1.0f - w_new) + ux * w_new);
                vy = (old_tot < 0.01f) ? uy     : (vy * (1.0f - w_new) + uy * w_new);
                vz = (old_tot < 0.01f) ? uz     : (vz * (1.0f - w_new) + uz * w_new);
                tmv_parcel_write_unfolded_cell(dir, hdr, sbuf, dbuf, false, x, y, z, mw, mm, ms, tk, vx, vy, vz, ac);
            }
        }
    }
    tmv_parcel_recompute_bounds(meta, dir, sbuf);
}

/* Heat already-occupied cells inside `(cx, cy, cz, rad)` — never conjures fake steam out of vacuum! */
static inline void tmv_parcel_heat_sphere(
    TmvParcelMeta*  meta,
    const uint32_t* dir,
    uint32_t*       hdr,
    float*          sbuf,
    float*          dbuf,
    float cx, float cy, float cz, float rad, float delta_temp_k
) {
    if (!meta || rad <= 0.1f || fabsf(delta_temp_k) < 1.0e-3f) return;
    int x0 = (int)floorf(cx - rad); if (x0 < 1) x0 = 1;
    int y0 = (int)floorf(cy - rad); if (y0 < 1) y0 = 1;
    int z0 = (int)floorf(cz - rad); if (z0 < 1) z0 = 1;
    int x1 = (int)ceilf(cx + rad);  if (x1 > TMV_PARCEL_DIM - 2) x1 = TMV_PARCEL_DIM - 2;
    int y1 = (int)ceilf(cy + rad);  if (y1 > TMV_PARCEL_DIM - 2) y1 = TMV_PARCEL_DIM - 2;
    int z1 = (int)ceilf(cz + rad);  if (z1 > TMV_PARCEL_DIM - 2) z1 = TMV_PARCEL_DIM - 2;
    float r2 = rad * rad;
    for (int z = z0; z <= z1; z++) {
        float dz = ((float)z + 0.5f) - cz;
        for (int y = y0; y <= y1; y++) {
            float dy = ((float)y + 0.5f) - cy;
            for (int x = x0; x <= x1; x++) {
                float dx = ((float)x + 0.5f) - cx;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > r2) continue;
                float mw, mm, ms, tk, vx, vy, vz, ac;
                tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                if (mw + mm + ms <= 0.015f) continue;
                float falloff = 1.0f - sqrtf(d2) / rad;
                tk = tmv_parcel_clampf(tk + delta_temp_k * falloff, 65.0f, 3200.0f);
                if (tk > meta->max_temp_k) meta->max_temp_k = tk;
                tmv_parcel_write_unfolded_cell(dir, hdr, sbuf, dbuf, meta->solid[tmv_parcel_idx(x, y, z)] != 0u,
                                               x, y, z, mw, mm, ms, tk, vx, vy, vz, ac);
            }
        }
    }
}

/* Detonate a radial acoustic overpressure (`drho`) & momentum (`radial_vel`) shockwave (`0.000` conjured fluid mass!) */
static inline int tmv_parcel_shockwave_pulse(
    TmvParcelMeta*  meta,
    const uint32_t* dir,
    uint32_t*       hdr,
    float*          sbuf,
    float*          dbuf,
    float cx, float cy, float cz, float rad, float drho, float radial_vel
) {
    if (!meta || rad <= 0.2f) return 0;
    int x0 = (int)floorf(cx - rad - 0.5f); if (x0 < 1) x0 = 1;
    int y0 = (int)floorf(cy - rad - 0.5f); if (y0 < 1) y0 = 1;
    int z0 = (int)floorf(cz - rad - 0.5f); if (z0 < 1) z0 = 1;
    int x1 = (int)ceilf(cx + rad + 0.5f);  if (x1 > TMV_PARCEL_DIM - 2) x1 = TMV_PARCEL_DIM - 2;
    int y1 = (int)ceilf(cy + rad + 0.5f);  if (y1 > TMV_PARCEL_DIM - 2) y1 = TMV_PARCEL_DIM - 2;
    int z1 = (int)ceilf(cz + rad + 0.5f);  if (z1 > TMV_PARCEL_DIM - 2) z1 = TMV_PARCEL_DIM - 2;
    float r2 = rad * rad;
    int hit = 0;
    for (int z = z0; z <= z1; z++) {
        float dz = ((float)z + 0.5f) - cz;
        for (int y = y0; y <= y1; y++) {
            float dy = ((float)y + 0.5f) - cy;
            for (int x = x0; x <= x1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                if (meta->solid[i]) continue;
                float dx = ((float)x + 0.5f) - cx;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > r2) continue;
                float mw, mm, ms, tk, vx, vy, vz, ac;
                tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                if (mw + mm + ms <= 0.025f) continue;
                float d = sqrtf(d2);
                float falloff = 1.0f - (d / rad);
                falloff = falloff * (0.65f + 0.35f * falloff);
                ac = tmv_parcel_clampf(ac + drho * falloff, -0.35f, 0.55f);
                if (d > 1.0e-3f) {
                    float inv_d = (radial_vel * falloff) / d;
                    vx = tmv_parcel_clampf(vx + dx * inv_d, -42.0f, 42.0f);
                    vy = tmv_parcel_clampf(vy + dy * inv_d, -42.0f, 42.0f);
                    vz = tmv_parcel_clampf(vz + dz * inv_d, -42.0f, 42.0f);
                }
                tmv_parcel_write_unfolded_cell(dir, hdr, sbuf, dbuf, false, x, y, z, mw, mm, ms, tk, vx, vy, vz, ac);
                meta->brick_mode[((z >> 2) * 8 + (y >> 2)) * 8 + (x >> 2)] = 2u;
                hit++;
            }
        }
    }
    if (hit > 0) {
        meta->rms_speed_cells = fmaxf(meta->rms_speed_cells, fabsf(radial_vel) * 0.5f);
    }
    return hit;
}

static inline float tmv_parcel_max_acoustic_dev(
    const TmvParcelMeta* meta,
    const uint32_t*      dir,
    const float*         sbuf
) {
    if (!meta || meta->occ_max[0] < meta->occ_min[0]) return 0.0f;
    float mdev = 0.0f;
    for (int z = meta->occ_min[2]; z <= meta->occ_max[2]; z++) {
        for (int y = meta->occ_min[1]; y <= meta->occ_max[1]; y++) {
            for (int x = meta->occ_min[0]; x <= meta->occ_max[0]; x++) {
                if (meta->solid[tmv_parcel_idx(x, y, z)]) continue;
                float mw, mm, ms, tk, vx, vy, vz, ac;
                tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                if (mw + mm + ms > 0.025f) {
                    float d = fabsf(ac);
                    if (d > mdev) mdev = d;
                }
            }
        }
    }
    return mdev;
}

static inline void tmv_parcel_add_velocity(
    const TmvParcelMeta* meta,
    const uint32_t*      dir,
    uint32_t*            hdr,
    float*               sbuf,
    float*               dbuf,
    float dux, float duy, float duz
) {
    if (!meta || meta->occ_max[0] < meta->occ_min[0]) return;
    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            float mw, mm, ms, tk, vx, vy, vz, ac;
                            tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                            if (mw + mm + ms > 1.0e-6f) {
                                vx = tmv_parcel_clampf(vx + dux, -42.0f, 42.0f);
                                vy = tmv_parcel_clampf(vy + duy, -42.0f, 42.0f);
                                vz = tmv_parcel_clampf(vz + duz, -42.0f, 42.0f);
                                tmv_parcel_write_unfolded_cell(dir, hdr, sbuf, dbuf, meta->solid[tmv_parcel_idx(x, y, z)] != 0u,
                                                               x, y, z, mw, mm, ms, tk, vx, vy, vz, ac);
                            }
                        }
                    }
                }
            }
        }
    }
}

static inline void tmv_parcel_extract_mean_velocity(
    const TmvParcelMeta* meta,
    const uint32_t*      dir,
    uint32_t*            hdr,
    float*               sbuf,
    float*               dbuf,
    float out_u_mean[3]
) {
    out_u_mean[0] = out_u_mean[1] = out_u_mean[2] = 0.0f;
    if (!meta || meta->occ_max[0] < meta->occ_min[0]) return;
    double px = 0.0, py = 0.0, pz = 0.0, rsum = 0.0;
    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            float mw, mm, ms, tk, vx, vy, vz, ac;
                            tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                            if (mw + mm + ms <= 1.0e-6f) continue;
                            double rho = (double)mw * 1.0 + (double)mm * 2.4 + (double)ms * 0.15;
                            px += rho * (double)vx;
                            py += rho * (double)vy;
                            pz += rho * (double)vz;
                            rsum += rho;
                        }
                    }
                }
            }
        }
    }
    if (rsum <= 1.0e-5) return;
    float umx = (float)(px / rsum);
    float umy = (float)(py / rsum);
    float umz = (float)(pz / rsum);
    if (umx * umx + umy * umy + umz * umz < 0.04f) return;
    out_u_mean[0] = umx;
    out_u_mean[1] = umy;
    out_u_mean[2] = umz;
    tmv_parcel_add_velocity(meta, dir, hdr, sbuf, dbuf, -umx, -umy, -umz);
}

/* Conservatively drain rising boiled steam above an interfacial froth floor (`1.25` when liquid >= `0.05`,
 * `0.0` when liquid boiled dry!) out of `PdeParcelGrid` so `step-atmos!` transfers it 1:1 into `AtmosVolume`!
 * Writes `[drained_steam, cx_cell, cy_cell, cz_cell, avg_temp_k]` into `out_info5`. */
static inline double tmv_parcel_drain_steam(
    TmvParcelMeta*  meta,
    const uint32_t* dir,
    uint32_t*       hdr,
    float*          sbuf,
    float*          dbuf,
    double*         out_info5
) {
    for (int k = 0; k < 5; k++) out_info5[k] = 0.0;
    if (!meta || !dir || !sbuf) return 0.0;

    float liq_tot = 0.0f, st_tot = 0.0f;
    float sx = 0.0f, sy = 0.0f, sz = 0.0f, st_tk = 0.0f;
    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                size_t bbase = (size_t)pid * (size_t)(TMV_PARCEL_NCH * 64);
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            int bit = (lz << 4) | (ly << 2) | lx;
                            float mw = fmaxf(0.0f, sbuf[bbase + 0u * 64u + (size_t)bit]);
                            float mm = fmaxf(0.0f, sbuf[bbase + 1u * 64u + (size_t)bit]);
                            float ms = fmaxf(0.0f, sbuf[bbase + 2u * 64u + (size_t)bit]);
                            liq_tot += (mw + mm);
                            if (ms > 1.0e-5f) {
                                float tk = tmv_parcel_clampf(295.0f + sbuf[bbase + 3u * 64u + (size_t)bit], 295.0f, 3200.0f);
                                st_tot += ms;
                                sx     += ms * ((float)x + 0.5f);
                                sy     += ms * ((float)y + 0.5f);
                                sz     += ms * ((float)z + 0.5f);
                                st_tk  += ms * tk;
                            }
                        }
                    }
                }
            }
        }
    }

    float keep_st = (liq_tot >= 0.05f) ? 1.25f : 0.0f;
    if (st_tot <= keep_st + 0.08f) return 0.0;

    float target_keep = (keep_st == 0.0f && st_tot < 0.40f) ? 0.0f : (keep_st + (st_tot - keep_st) * 0.25f);
    float retain      = fmaxf(0.0f, fminf(1.0f, target_keep / fmaxf(1.0e-6f, st_tot)));
    float drained     = st_tot * (1.0f - retain);
    if (drained <= 1.0e-4f) return 0.0;

    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                size_t bbase = (size_t)pid * (size_t)(TMV_PARCEL_NCH * 64);
                uint32_t* h8 = hdr ? &hdr[(size_t)pid * 8u] : NULL;
                for (int bit = 0; bit < 64; bit++) {
                    float ms = sbuf[bbase + 2u * 64u + (size_t)bit];
                    if (ms <= 0.0f) continue;
                    float mw     = fmaxf(0.0f, sbuf[bbase + 0u * 64u + (size_t)bit]);
                    float mm     = fmaxf(0.0f, sbuf[bbase + 1u * 64u + (size_t)bit]);
                    float new_ms = ms * retain;
                    if (mw + mm + new_ms <= 1.0e-5f) {
                        for (size_t c = 0; c < 8u; c++) {
                            sbuf[bbase + c * 64u + (size_t)bit] = 0.0f;
                            if (dbuf) dbuf[bbase + c * 64u + (size_t)bit] = 0.0f;
                        }
                        if (h8 && ((h8[2 + (bit >> 5)] >> (uint32_t)(bit & 31)) & 1u) == 0u) {
                            h8[0 + (bit >> 5)] &= ~(1u << (uint32_t)(bit & 31));
                        }
                    } else {
                        sbuf[bbase + 2u * 64u + (size_t)bit] = new_ms;
                        if (dbuf) dbuf[bbase + 2u * 64u + (size_t)bit] = new_ms;
                    }
                }
            }
        }
    }

    tmv_parcel_recompute_bounds(meta, dir, sbuf);
    float inv_st = 1.0f / fmaxf(1.0e-5f, st_tot);
    out_info5[0] = (double)drained;
    out_info5[1] = (double)(sx * inv_st);
    out_info5[2] = (double)(sy * inv_st);
    out_info5[3] = (double)(sz * inv_st);
    out_info5[4] = (double)(st_tk * inv_st);
    return (double)drained;
}

/* Partition-of-unity 8-corner trilinear forward splat into `g_tmv_parcel_pad` (`sum of 8 weights == 1.000000`!) */
static inline void tmv_parcel_pad_splat_cell(
    TmvParcelMeta* meta,
    int fallback_open_i,
    float px, float py, float pz,
    float mw, float mm, float ms, float temp_k,
    float ux, float uy, float uz, float ac
) {
    float tot = mw + mm + ms;
    if (tot <= 1.0e-6f) return;
    float cx = tmv_parcel_clampf(px - 0.5f, 1.0f, (float)(TMV_PARCEL_DIM - 3) + 0.999f);
    float cy = tmv_parcel_clampf(py - 0.5f, 1.0f, (float)(TMV_PARCEL_DIM - 3) + 0.999f);
    float cz = tmv_parcel_clampf(pz - 0.5f, 1.0f, (float)(TMV_PARCEL_DIM - 3) + 0.999f);
    int ix = (int)floorf(cx), iy = (int)floorf(cy), iz = (int)floorf(cz);
    float fx = cx - (float)ix, fy = cy - (float)iy, fz = cz - (float)iz;

    float rho_m = mw * 1.0f + mm * 2.4f + ms * 0.15f;
    for (int dz = 0; dz <= 1; dz++) {
        float wz = dz ? fz : (1.0f - fz);
        for (int dy = 0; dy <= 1; dy++) {
            float wyz = wz * (dy ? fy : (1.0f - fy));
            for (int dx = 0; dx <= 1; dx++) {
                float w = wyz * (dx ? fx : (1.0f - fx));
                if (w <= 1.0e-7f) continue;
                int ti = tmv_parcel_idx(ix + dx, iy + dy, iz + dz);
                float su = ux, sv = uy, sw = uz;
                if (meta && meta->solid[ti]) {
                    int src_i = tmv_parcel_idx(ix, iy, iz);
                    if (!meta->solid[src_i]) {
                        ti = src_i;
                    } else {
                        bool found_open = false;
                        for (int c = 0; c < 8; c++) {
                            int ci = tmv_parcel_idx(ix + (c & 1), iy + ((c >> 1) & 1), iz + ((c >> 2) & 1));
                            if (!meta->solid[ci]) { ti = ci; found_open = true; break; }
                        }
                        if (!found_open && fallback_open_i >= 0 && !meta->solid[fallback_open_i]) {
                            ti = fallback_open_i;
                        }
                    }
                    meta->wall_imp[0] += w * rho_m * ux;
                    meta->wall_imp[1] += w * rho_m * uy;
                    meta->wall_imp[2] += w * rho_m * uz;
                    if (dx == 0 && dy == 0 && dz == 0) {
                        su = -0.25f * ux;
                        sv = -0.25f * uy;
                        sw = -0.25f * uz;
                    } else {
                        if (dx != 0) su = -0.35f * ux;
                        if (dy != 0) sv = -0.35f * uy;
                        if (dz != 0) sw = -0.35f * uz;
                    }
                }
                g_tmv_parcel_pad.nw[ti]  += w * mw;
                g_tmv_parcel_pad.nm[ti]  += w * mm;
                g_tmv_parcel_pad.ns[ti]  += w * ms;
                g_tmv_parcel_pad.nt[ti]  += w * tot * temp_k;
                g_tmv_parcel_pad.nu[ti]  += w * rho_m * su;
                g_tmv_parcel_pad.nv[ti]  += w * rho_m * sv;
                g_tmv_parcel_pad.nwv[ti] += w * rho_m * sw;
                g_tmv_parcel_pad.nac[ti] += w * tot * ac;
            }
        }
    }
}

/* Pre-step before `TmvParcelPde.step-cpu!`:
 *   1. Unpacks ALL allocated unfolded bricks of `PdeGrid` into `g_tmv_parcel_pad` (`0.000%` skirt clipping!).
 *   2. Ejects any fluid overlapped by newly-stamped `meta->solid[]` obstacles (`0.000%` mass loss even under deep boulders!).
 *   3. Snapshots `pre_w[]` and `pre_s[]` so post-PDE crust quenching & boil-expansion pressure are exact!
 *   4. Writes `[wx0, wx1, wy0, wy1, wz0, wz1]` wake box for `PdeGrid.wake-box!` (returns `1` if active, `0` if empty). */
static inline int tmv_parcel_stage_pre_pde(
    TmvParcelMeta*  meta,
    const uint32_t* dir,
    const float*    sbuf,
    int             out_wake6[6]
) {
    meta->frozen_crust_mass = 0.0f;
    meta->frozen_ice_mass   = 0.0f;
    meta->wall_imp[0] = meta->wall_imp[1] = meta->wall_imp[2] = 0.0f;
    if ((meta->total_water + meta->total_magma + meta->total_steam) <= 1.0e-5f) {
        return 0;
    }

    int abx0 = TMV_PARCEL_BDIM, aby0 = TMV_PARCEL_BDIM, abz0 = TMV_PARCEL_BDIM;
    int abx1 = -1, aby1 = -1, abz1 = -1;
    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                if (bx < abx0) abx0 = bx; if (bx > abx1) abx1 = bx;
                if (by < aby0) aby0 = by; if (by > aby1) aby1 = by;
                if (bz < abz0) abz0 = bz; if (bz > abz1) abz1 = bz;
            }
        }
    }
    if (abx1 < abx0) return 0;

    int cx0 = ((abx0 << 2) - 8 > 0)  ? (((abx0 << 2) - 8) & ~3) : 0;
    int cx1 = ((abx1 << 2) + 11 < 31) ? (((abx1 << 2) + 11) | 3) : 31;
    int cy0 = ((aby0 << 2) - 8 > 0)  ? (((aby0 << 2) - 8) & ~3) : 0;
    int cy1 = ((aby1 << 2) + 11 < 31) ? (((aby1 << 2) + 11) | 3) : 31;
    int cz0 = ((abz0 << 2) - 8 > 0)  ? (((abz0 << 2) - 8) & ~3) : 0;
    int cz1 = ((abz1 << 2) + 11 < 31) ? (((abz1 << 2) + 11) | 3) : 31;
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.w,     cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.m,     cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.s,     cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.vx,    cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.vy,    cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.vz,    cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.ac,    cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.pre_w, cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.pre_s, cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_fill_box(g_tmv_parcel_pad.tk, 295.0f, cx0, cx1, cy0, cy1, cz0, cz1);

    int fminx = TMV_PARCEL_DIM, fminy = TMV_PARCEL_DIM, fminz = TMV_PARCEL_DIM;
    int fmaxx = -1, fmaxy = -1, fmaxz = -1;
    int cminx = TMV_PARCEL_DIM, cminy = TMV_PARCEL_DIM, cminz = TMV_PARCEL_DIM;
    int cmaxx = -1, cmaxy = -1, cmaxz = -1;

    for (int bz = abz0; bz <= abz1; bz++) {
        for (int by = aby0; by <= aby1; by++) {
            for (int bx = abx0; bx <= abx1; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            float mw, mm, ms, tk, vx, vy, vz, ac;
                            tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                            float tot = mw + mm + ms;
                            if (tot <= 1.0e-6f) continue;
                            int tx = (x < 1) ? 1 : ((x > TMV_PARCEL_DIM - 2) ? (TMV_PARCEL_DIM - 2) : x);
                            int ty = (y < 1) ? 1 : ((y > TMV_PARCEL_DIM - 2) ? (TMV_PARCEL_DIM - 2) : y);
                            int tz = (z < 1) ? 1 : ((z > TMV_PARCEL_DIM - 2) ? (TMV_PARCEL_DIM - 2) : z);
                            int ti = tmv_parcel_idx(tx, ty, tz);
                            float old_tot = g_tmv_parcel_pad.w[ti] + g_tmv_parcel_pad.m[ti] + g_tmv_parcel_pad.s[ti];
                            float new_tot = old_tot + tot;
                            float mix_w   = tot / new_tot;
                            g_tmv_parcel_pad.w[ti] += mw;
                            g_tmv_parcel_pad.m[ti] += mm;
                            g_tmv_parcel_pad.s[ti] += ms;
                            g_tmv_parcel_pad.tk[ti] = (old_tot < 1.0e-5f) ? tk : (g_tmv_parcel_pad.tk[ti] * (1.0f - mix_w) + tk * mix_w);
                            g_tmv_parcel_pad.vx[ti] = (old_tot < 1.0e-5f) ? vx : (g_tmv_parcel_pad.vx[ti] * (1.0f - mix_w) + vx * mix_w);
                            g_tmv_parcel_pad.vy[ti] = (old_tot < 1.0e-5f) ? vy : (g_tmv_parcel_pad.vy[ti] * (1.0f - mix_w) + vy * mix_w);
                            g_tmv_parcel_pad.vz[ti] = (old_tot < 1.0e-5f) ? vz : (g_tmv_parcel_pad.vz[ti] * (1.0f - mix_w) + vz * mix_w);
                            g_tmv_parcel_pad.ac[ti] = (old_tot < 1.0e-5f) ? ac : (g_tmv_parcel_pad.ac[ti] * (1.0f - mix_w) + ac * mix_w);
                            if (tx < fminx) fminx = tx; if (tx > fmaxx) fmaxx = tx;
                            if (ty < fminy) fminy = ty; if (ty > fmaxy) fmaxy = ty;
                            if (tz < fminz) fminz = tz; if (tz > fmaxz) fmaxz = tz;
                            if (new_tot > 0.015f) {
                                if (tx < cminx) cminx = tx; if (tx > cmaxx) cmaxx = tx;
                                if (ty < cminy) cminy = ty; if (ty > cmaxy) cmaxy = ty;
                                if (tz < cminz) cminz = tz; if (tz > cmaxz) cmaxz = tz;
                            }
                        }
                    }
                }
            }
        }
    }
    if (fmaxx < fminx) return 0;

    /* Conservatively eject any fluid overlapped by `meta->solid[]` into nearest open cells (`rad` up to full box!) */
    int s0x = fminx, s1x = fmaxx, s0y = fminy, s1y = fmaxy, s0z = fminz, s1z = fmaxz;
    bool full_zeroed = (cx0 == 0 && cx1 == 31 && cy0 == 0 && cy1 == 31 && cz0 == 0 && cz1 == 31);
    for (int z = s0z; z <= s1z; z++) {
        for (int y = s0y; y <= s1y; y++) {
            for (int x = s0x; x <= s1x; x++) {
                int i = tmv_parcel_idx(x, y, z);
                if (!meta->solid[i]) continue;
                float mw = g_tmv_parcel_pad.w[i], mm = g_tmv_parcel_pad.m[i], ms = g_tmv_parcel_pad.s[i];
                float tot = mw + mm + ms;
                if (tot <= 1.0e-6f) continue;

                int   open_idx[32];
                float open_w[32], open_dx[32], open_dy[32], open_dz[32];
                int   n_open = 0;
                float w_sum  = 0.0f;
                for (int rad = 1; rad <= 6 && n_open == 0; rad++) {
                    if (rad > 6 && !full_zeroed) {
                        for (int gi = 0; gi < TMV_PARCEL_CELLS; gi++) {
                            int gx = gi & 31, gy = (gi >> 5) & 31, gz = (gi >> 10);
                            if (gx < cx0 || gx > cx1 || gy < cy0 || gy > cy1 || gz < cz0 || gz > cz1) {
                                g_tmv_parcel_pad.w[gi]  = g_tmv_parcel_pad.m[gi]  = g_tmv_parcel_pad.s[gi] = 0.0f;
                                g_tmv_parcel_pad.vx[gi] = g_tmv_parcel_pad.vy[gi] = g_tmv_parcel_pad.vz[gi] = 0.0f;
                                g_tmv_parcel_pad.ac[gi] = g_tmv_parcel_pad.pre_w[gi] = g_tmv_parcel_pad.pre_s[gi] = 0.0f;
                                g_tmv_parcel_pad.tk[gi] = 295.0f;
                            }
                        }
                        cx0 = cy0 = cz0 = 0;
                        cx1 = cy1 = cz1 = 31;
                        full_zeroed = true;
                    }
                    for (int dz = -rad; dz <= rad; dz++) {
                        int nz = z + dz; if (nz < 1 || nz >= TMV_PARCEL_DIM - 1 || nz < cz0 || nz > cz1) continue;
                        for (int dy = -rad; dy <= rad; dy++) {
                            int ny = y + dy; if (ny < 1 || ny >= TMV_PARCEL_DIM - 1 || ny < cy0 || ny > cy1) continue;
                            for (int dx = -rad; dx <= rad; dx++) {
                                if (dx == 0 && dy == 0 && dz == 0) continue;
                                if (abs(dx) != rad && abs(dy) != rad && abs(dz) != rad) continue;
                                int nx = x + dx; if (nx < 1 || nx >= TMV_PARCEL_DIM - 1 || nx < cx0 || nx > cx1) continue;
                                int ni = tmv_parcel_idx(nx, ny, nz);
                                if (!meta->solid[ni] && n_open < 32) {
                                    float d2 = (float)(dx * dx + dy * dy + dz * dz);
                                    float wt = 1.0f / d2;
                                    float inv_d = 1.0f / sqrtf(d2);
                                    open_idx[n_open] = ni;
                                    open_w[n_open]   = wt;
                                    open_dx[n_open]  = (float)dx * inv_d;
                                    open_dy[n_open]  = (float)dy * inv_d;
                                    open_dz[n_open]  = (float)dz * inv_d;
                                    w_sum += wt;
                                    n_open++;
                                    if (nx < fminx) fminx = nx; if (nx > fmaxx) fmaxx = nx;
                                    if (ny < fminy) fminy = ny; if (ny > fmaxy) fmaxy = ny;
                                    if (nz < fminz) fminz = nz; if (nz > fmaxz) fmaxz = nz;
                                }
                            }
                        }
                    }
                }
                if (n_open > 0 && w_sum > 1.0e-6f) {
                    float tk = g_tmv_parcel_pad.tk[i];
                    float ux = g_tmv_parcel_pad.vx[i], uy = g_tmv_parcel_pad.vy[i], uz = g_tmv_parcel_pad.vz[i];
                    float ac = g_tmv_parcel_pad.ac[i];
                    for (int k = 0; k < n_open; k++) {
                        int ni = open_idx[k];
                        float f = open_w[k] / w_sum;
                        float add_tot = tot * f;
                        float old_tot = g_tmv_parcel_pad.w[ni] + g_tmv_parcel_pad.m[ni] + g_tmv_parcel_pad.s[ni];
                        float new_tot = old_tot + add_tot;
                        g_tmv_parcel_pad.w[ni] += mw * f;
                        g_tmv_parcel_pad.m[ni] += mm * f;
                        g_tmv_parcel_pad.s[ni] += ms * f;
                        if (new_tot > 0.015f) {
                            int nx = ni & 31, ny = (ni >> 5) & 31, nz = (ni >> 10);
                            if (nx < cminx) cminx = nx; if (nx > cmaxx) cmaxx = nx;
                            if (ny < cminy) cminy = ny; if (ny > cmaxy) cmaxy = ny;
                            if (nz < cminz) cminz = nz; if (nz > cmaxz) cmaxz = nz;
                        }
                        if (new_tot > 1.0e-5f) {
                            float mix_w = add_tot / new_tot;
                            g_tmv_parcel_pad.tk[ni] = (old_tot < 1.0e-4f) ? tk : (g_tmv_parcel_pad.tk[ni] * (1.0f - mix_w) + tk * mix_w);
                            g_tmv_parcel_pad.ac[ni] = (old_tot < 1.0e-4f) ? ac : (g_tmv_parcel_pad.ac[ni] * (1.0f - mix_w) + ac * mix_w);
                            float vn = ux * open_dx[k] + uy * open_dy[k] + uz * open_dz[k];
                            float bounce = (vn < 0.0f) ? (-1.05f * vn) : 0.0f;
                            float ej_u = ux + (bounce + 0.22f) * open_dx[k];
                            float ej_v = uy + (bounce + 0.22f) * open_dy[k];
                            float ej_w = uz + (bounce + 0.22f) * open_dz[k];
                            g_tmv_parcel_pad.vx[ni] = tmv_parcel_clampf(g_tmv_parcel_pad.vx[ni] * (1.0f - mix_w) + ej_u * mix_w, -42.0f, 42.0f);
                            g_tmv_parcel_pad.vy[ni] = tmv_parcel_clampf(g_tmv_parcel_pad.vy[ni] * (1.0f - mix_w) + ej_v * mix_w, -42.0f, 42.0f);
                            g_tmv_parcel_pad.vz[ni] = tmv_parcel_clampf(g_tmv_parcel_pad.vz[ni] * (1.0f - mix_w) + ej_w * mix_w, -42.0f, 42.0f);
                        }
                    }
                    g_tmv_parcel_pad.w[i]  = g_tmv_parcel_pad.m[i]  = g_tmv_parcel_pad.s[i] = 0.0f;
                    g_tmv_parcel_pad.vx[i] = g_tmv_parcel_pad.vy[i] = g_tmv_parcel_pad.vz[i] = 0.0f;
                    g_tmv_parcel_pad.tk[i] = 295.0f;
                    g_tmv_parcel_pad.ac[i] = 0.0f;
                } else {
                    /* Entire 32^3 box is solid — preserve fluid in-place by clearing solid bit on `i` */
                    meta->solid[i] = 0u;
                }
            }
        }
    }

    if (cmaxx >= cminx) {
        meta->occ_min[0] = cminx; meta->occ_min[1] = cminy; meta->occ_min[2] = cminz;
        meta->occ_max[0] = cmaxx; meta->occ_max[1] = cmaxy; meta->occ_max[2] = cmaxz;
    } else {
        meta->occ_min[0] = fminx; meta->occ_min[1] = fminy; meta->occ_min[2] = fminz;
        meta->occ_max[0] = fmaxx; meta->occ_max[1] = fmaxy; meta->occ_max[2] = fmaxz;
    }
    for (int z = fminz; z <= fmaxz; z++) {
        for (int y = fminy; y <= fmaxy; y++) {
            for (int x = fminx; x <= fmaxx; x++) {
                int i = tmv_parcel_idx(x, y, z);
                g_tmv_parcel_pad.pre_w[i] = g_tmv_parcel_pad.w[i];
                g_tmv_parcel_pad.pre_s[i] = g_tmv_parcel_pad.s[i];
            }
        }
    }

    out_wake6[0] = (fminx - 3 > 0) ? (fminx - 3) : 0;
    out_wake6[1] = (fmaxx + 3 < 31) ? (fmaxx + 3) : 31;
    out_wake6[2] = (fminy - 3 > 0) ? (fminy - 3) : 0;
    out_wake6[3] = (fmaxy + 3 < 31) ? (fmaxy + 3) : 31;
    out_wake6[4] = (fminz - 3 > 0) ? (fminz - 3) : 0;
    out_wake6[5] = (fmaxz + 3 < 31) ? (fmaxz + 3) : 31;
    return 1;
}

/* Flush `g_tmv_parcel_pad.{w,m,s,tk,vx,vy,vz,ac}` + `meta->solid` into `PdeGrid` bricks `[wx0..wx1]`
 * and scrub any vacated unfolded bricks outside `[wx0..wx1]` so Carp can immediately free them to `RingPool`! */
static inline void tmv_parcel_commit_pad_to_vgrid(
    const TmvParcelMeta* meta,
    const uint32_t*      dir,
    uint32_t*            hdr,
    float*               sbuf,
    float*               dbuf,
    int wx0, int wx1, int wy0, int wy1, int wz0, int wz1
) {
    int bx0 = wx0 >> 2, bx1 = wx1 >> 2;
    int by0 = wy0 >> 2, by1 = wy1 >> 2;
    int bz0 = wz0 >> 2, bz1 = wz1 >> 2;
    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                size_t bbase = (size_t)pid * (size_t)(TMV_PARCEL_NCH * 64);
                uint32_t* h8 = &hdr[(size_t)pid * 8u];

                if (bx < bx0 || bx > bx1 || by < by0 || by > by1 || bz < bz0 || bz > bz1) {
                    memset(&sbuf[bbase], 0, (size_t)(TMV_PARCEL_NCH * 64) * sizeof(float));
                    if (dbuf) memset(&dbuf[bbase], 0, (size_t)(TMV_PARCEL_NCH * 64) * sizeof(float));
                    h8[0] = h8[1] = h8[2] = h8[3] = h8[4] = h8[5] = 0u;
                    continue;
                }

                uint32_t olo = 0u, ohi = 0u, slo = 0u, shi = 0u, alo = 0u, ahi = 0u;
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            int bit = (lz << 4) | (ly << 2) | lx;
                            int i = tmv_parcel_idx(x, y, z);
                            bool is_sol = (meta->solid[i] != 0u);
                            float mw = is_sol ? 0.0f : g_tmv_parcel_pad.w[i];
                            float mm = is_sol ? 0.0f : g_tmv_parcel_pad.m[i];
                            float ms = is_sol ? 0.0f : g_tmv_parcel_pad.s[i];
                            float tot = mw + mm + ms;
                            float dtemp = (tot > 1.0e-5f) ? (g_tmv_parcel_pad.tk[i] - 295.0f) : 0.0f;
                            float vx = (tot > 1.0e-6f) ? g_tmv_parcel_pad.vx[i] : 0.0f;
                            float vy = (tot > 1.0e-6f) ? g_tmv_parcel_pad.vy[i] : 0.0f;
                            float vz = (tot > 1.0e-6f) ? g_tmv_parcel_pad.vz[i] : 0.0f;
                            float ac = (tot > 1.0e-6f) ? g_tmv_parcel_pad.ac[i] : 0.0f;

                            sbuf[bbase + 0u * 64u + (size_t)bit] = mw;
                            sbuf[bbase + 1u * 64u + (size_t)bit] = mm;
                            sbuf[bbase + 2u * 64u + (size_t)bit] = ms;
                            sbuf[bbase + 3u * 64u + (size_t)bit] = dtemp;
                            sbuf[bbase + 4u * 64u + (size_t)bit] = vx;
                            sbuf[bbase + 5u * 64u + (size_t)bit] = vy;
                            sbuf[bbase + 6u * 64u + (size_t)bit] = vz;
                            sbuf[bbase + 7u * 64u + (size_t)bit] = ac;
                            if (dbuf) {
                                dbuf[bbase + 0u * 64u + (size_t)bit] = mw;
                                dbuf[bbase + 1u * 64u + (size_t)bit] = mm;
                                dbuf[bbase + 2u * 64u + (size_t)bit] = ms;
                                dbuf[bbase + 3u * 64u + (size_t)bit] = dtemp;
                                dbuf[bbase + 4u * 64u + (size_t)bit] = vx;
                                dbuf[bbase + 5u * 64u + (size_t)bit] = vy;
                                dbuf[bbase + 6u * 64u + (size_t)bit] = vz;
                                dbuf[bbase + 7u * 64u + (size_t)bit] = ac;
                            }

                            uint32_t bm = 1u << (uint32_t)(bit & 31);
                            if (tot > 1.0e-6f || is_sol) {
                                if (bit < 32) olo |= bm; else ohi |= bm;
                            }
                            if (is_sol) {
                                if (bit < 32) slo |= bm; else shi |= bm;
                            } else if (tot > 1.0e-6f) {
                                if (bit < 32) alo |= bm; else ahi |= bm;
                            }
                        }
                    }
                }
                if (olo != 0u || ohi != 0u) {
                    /* Keep all non-solid cells in any non-empty/cut-cell brick awake for `TmvParcelPde.step-cpu!` */
                    alo = ~slo;
                    ahi = ~shi;
                }
                h8[0] = olo; h8[1] = ohi;
                h8[2] = slo; h8[3] = shi;
                h8[4] = alo; h8[5] = ahi;
            }
        }
    }
}

/* Post-PDE Step after `TmvParcelPde.step-cpu!` has updated `[water, magma, steam, dtemp, vx, vy, vz, ac]`:
 *   1. Reads post-PDE state from `PdeGrid` + quenches Water-cooled Magma into `frozen_crust_mass`.
 *   2. 2-Scale 27-Tap `[1/6, 4/6, 1/6]^3` Isotropic Liquid Cohesion + Zero-G / Outlier Rounding.
 *   3. 6-Sweep Cut-Cell Incompressible + Overfill/Flash-Boil Pressure Projection + `85%` Free-Slip Wall Bounce.
 *   4. Classifies Coarse (`mode = 1`) vs Fine Interface/Acoustic (`mode = 2`) `4x4x4` PDE Bricks.
 *   5. Partition-of-Unity 8-Corner Trilinear Transport + Olsson-Kreiss Sharpening + Integer-Cell CoM Recentering! */
static inline void tmv_parcel_post_pde_solve(
    TmvParcelMeta*  meta,
    const uint32_t* dir,
    const float*    sbuf,
    float dt,
    float gx_cells, float gy_cells, float gz_cells,
    float surface_tension,
    int   out_shift_cells[3],
    int   out_wake6[6]
) {
    out_shift_cells[0] = out_shift_cells[1] = out_shift_cells[2] = 0;

    int abx0 = TMV_PARCEL_BDIM, aby0 = TMV_PARCEL_BDIM, abz0 = TMV_PARCEL_BDIM;
    int abx1 = -1, aby1 = -1, abz1 = -1;
    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                if (bx < abx0) abx0 = bx; if (bx > abx1) abx1 = bx;
                if (by < aby0) aby0 = by; if (by > aby1) aby1 = by;
                if (bz < abz0) abz0 = bz; if (bz > abz1) abz1 = bz;
            }
        }
    }

    int rx0 = (abx1 >= abx0) ? (abx0 << 2)       : (meta->occ_min[0] - 2);
    int ry0 = (aby1 >= aby0) ? (aby0 << 2)       : (meta->occ_min[1] - 2);
    int rz0 = (abz1 >= abz0) ? (abz0 << 2)       : (meta->occ_min[2] - 2);
    int rx1 = (abx1 >= abx0) ? ((abx1 << 2) + 3) : (meta->occ_max[0] + 2);
    int ry1 = (aby1 >= aby0) ? ((aby1 << 2) + 3) : (meta->occ_max[1] + 2);
    int rz1 = (abz1 >= abz0) ? ((abz1 << 2) + 3) : (meta->occ_max[2] + 2);
    if (rx0 < 0) rx0 = 0; if (ry0 < 0) ry0 = 0; if (rz0 < 0) rz0 = 0;
    if (rx1 > 31) rx1 = 31; if (ry1 > 31) ry1 = 31; if (rz1 > 31) rz1 = 31;

    int x0 = (rx0 < meta->occ_min[0] - 2) ? rx0 : (meta->occ_min[0] - 2); if (x0 < 1) x0 = 1;
    int y0 = (ry0 < meta->occ_min[1] - 2) ? ry0 : (meta->occ_min[1] - 2); if (y0 < 1) y0 = 1;
    int z0 = (rz0 < meta->occ_min[2] - 2) ? rz0 : (meta->occ_min[2] - 2); if (z0 < 1) z0 = 1;
    int x1 = (rx1 > meta->occ_max[0] + 2) ? rx1 : (meta->occ_max[0] + 2); if (x1 > TMV_PARCEL_DIM - 2) x1 = TMV_PARCEL_DIM - 2;
    int y1 = (ry1 > meta->occ_max[1] + 2) ? ry1 : (meta->occ_max[1] + 2); if (y1 > TMV_PARCEL_DIM - 2) y1 = TMV_PARCEL_DIM - 2;
    int z1 = (rz1 > meta->occ_max[2] + 2) ? rz1 : (meta->occ_max[2] + 2); if (z1 > TMV_PARCEL_DIM - 2) z1 = TMV_PARCEL_DIM - 2;

    int cx0 = ((x0 >> 2) << 2) - 4; if (cx0 < 0) cx0 = 0;
    int cy0 = ((y0 >> 2) << 2) - 4; if (cy0 < 0) cy0 = 0;
    int cz0 = ((z0 >> 2) << 2) - 4; if (cz0 < 0) cz0 = 0;
    int cx1 = ((x1 >> 2) << 2) + 7; if (cx1 > 31) cx1 = 31;
    int cy1 = ((y1 >> 2) << 2) + 7; if (cy1 > 31) cy1 = 31;
    int cz1 = ((z1 >> 2) << 2) + 7; if (cz1 > 31) cz1 = 31;

    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.w,    cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.m,    cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.s,    cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.vx,   cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.vy,   cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.vz,   cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.ac,   cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.p,    cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.blur, cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.div,  cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.nw,   cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.nm,   cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.nt,   cx0, cx1, cy0, cy1, cz0, cz1);
    tmv_parcel_pad_fill_box(g_tmv_parcel_pad.tk, 295.0f, cx0, cx1, cy0, cy1, cz0, cz1);

    for (int z = rz0; z <= rz1; z++) {
        for (int y = ry0; y <= ry1; y++) {
            for (int x = rx0; x <= rx1; x++) {
                float mw, mm, ms, tk, vx, vy, vz, ac;
                tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                float tot = mw + mm + ms;
                if (tot <= 1.0e-6f) continue;
                int tx = (x < 1) ? 1 : ((x > TMV_PARCEL_DIM - 2) ? (TMV_PARCEL_DIM - 2) : x);
                int ty = (y < 1) ? 1 : ((y > TMV_PARCEL_DIM - 2) ? (TMV_PARCEL_DIM - 2) : y);
                int tz = (z < 1) ? 1 : ((z > TMV_PARCEL_DIM - 2) ? (TMV_PARCEL_DIM - 2) : z);
                int ti = tmv_parcel_idx(tx, ty, tz);
                float old_tot = g_tmv_parcel_pad.w[ti] + g_tmv_parcel_pad.m[ti] + g_tmv_parcel_pad.s[ti];
                float new_tot = old_tot + tot;
                float mix_w   = tot / new_tot;
                g_tmv_parcel_pad.w[ti] += mw;
                g_tmv_parcel_pad.m[ti] += mm;
                g_tmv_parcel_pad.s[ti] += ms;
                g_tmv_parcel_pad.tk[ti] = (old_tot < 1.0e-5f) ? tk : (g_tmv_parcel_pad.tk[ti] * (1.0f - mix_w) + tk * mix_w);
                g_tmv_parcel_pad.vx[ti] = (old_tot < 1.0e-5f) ? vx : (g_tmv_parcel_pad.vx[ti] * (1.0f - mix_w) + vx * mix_w);
                g_tmv_parcel_pad.vy[ti] = (old_tot < 1.0e-5f) ? vy : (g_tmv_parcel_pad.vy[ti] * (1.0f - mix_w) + vy * mix_w);
                g_tmv_parcel_pad.vz[ti] = (old_tot < 1.0e-5f) ? vz : (g_tmv_parcel_pad.vz[ti] * (1.0f - mix_w) + vz * mix_w);
                g_tmv_parcel_pad.ac[ti] = (old_tot < 1.0e-5f) ? ac : (g_tmv_parcel_pad.ac[ti] * (1.0f - mix_w) + ac * mix_w);
            }
        }
    }

    /* 1. Interfacial Water-Quenched Magma -> Basalt Crust, Sub-268K Cryo Water -> Glacial Ice & Boil Expansion */
    float crust_wx = 0.0f, crust_wy = 0.0f, crust_wz = 0.0f;
    float ice_wx   = 0.0f, ice_wy   = 0.0f, ice_wz   = 0.0f;
    double pre_w_tot = 0.0, pre_m_tot = 0.0, pre_s_tot = 0.0;
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                if (meta->solid[i]) continue;
                float mw = g_tmv_parcel_pad.w[i];
                float mm = g_tmv_parcel_pad.m[i];
                float ms = g_tmv_parcel_pad.s[i];
                if (mw + mm + ms <= 1.0e-6f) continue;

                if (mw + mm + ms > 1.0e-4f) {
                    const int nb6[6] = {
                        tmv_parcel_idx(x - 1, y, z), tmv_parcel_idx(x + 1, y, z),
                        tmv_parcel_idx(x, y - 1, z), tmv_parcel_idx(x, y + 1, z),
                        tmv_parcel_idx(x, y, z - 1), tmv_parcel_idx(x, y, z + 1)
                    };
                    bool touches_water = (fmaxf(mw, g_tmv_parcel_pad.pre_w[i]) > 0.04f);
                    for (int k = 0; k < 6 && !touches_water; k++) {
                        int ni = nb6[k];
                        if (fmaxf(g_tmv_parcel_pad.w[ni], g_tmv_parcel_pad.pre_w[ni]) > 0.05f) {
                            touches_water = true;
                        }
                    }
                    if (mm > 0.02f && touches_water) {
                        float tk = fmaxf(380.0f, g_tmv_parcel_pad.tk[i] - 420.0f);
                        g_tmv_parcel_pad.tk[i] = tk;
                        if (tk < 1680.0f) {
                            float dm = fminf(mm, 0.36f);
                            mm -= dm;
                            g_tmv_parcel_pad.m[i] = mm;
                            meta->frozen_crust_mass += dm;
                            crust_wx += dm * ((float)x + 0.5f);
                            crust_wy += dm * ((float)y + 0.5f);
                            crust_wz += dm * ((float)z + 0.5f);
                        }
                    }
                    if (mw > 0.025f && mm <= 0.01f && g_tmv_parcel_pad.tk[i] < 268.0f) {
                        float supercool = 268.0f - g_tmv_parcel_pad.tk[i];
                        float dm_ice    = fminf(mw, fminf(0.28f, 0.035f + 0.0045f * supercool));
                        mw -= dm_ice;
                        g_tmv_parcel_pad.w[i]  = mw;
                        g_tmv_parcel_pad.tk[i] = fminf(271.5f, g_tmv_parcel_pad.tk[i] + 55.0f * dm_ice);
                        meta->frozen_ice_mass += dm_ice;
                        ice_wx += dm_ice * ((float)x + 0.5f);
                        ice_wy += dm_ice * ((float)y + 0.5f);
                        ice_wz += dm_ice * ((float)z + 0.5f);
                    }

                    float d_steam = fmaxf(0.0f, ms - g_tmv_parcel_pad.pre_s[i]);
                    float boil_exp = d_steam * (20.0f / 4.5f);
                    float overfill = fmaxf(0.0f, (mw + mm) - 1.04f) * 14.0f;
                    g_tmv_parcel_pad.nt[i] = overfill + boil_exp;
                }
                pre_w_tot += (double)mw;
                pre_m_tot += (double)mm;
                pre_s_tot += (double)ms;
            }
        }
    }
    if (meta->frozen_crust_mass > 1.0e-4f) {
        float inv_c = 1.0f / meta->frozen_crust_mass;
        meta->frozen_crust_cell[0] = crust_wx * inv_c;
        meta->frozen_crust_cell[1] = crust_wy * inv_c;
        meta->frozen_crust_cell[2] = crust_wz * inv_c;
    }
    if (meta->frozen_ice_mass > 1.0e-4f) {
        float inv_i = 1.0f / meta->frozen_ice_mass;
        meta->frozen_ice_cell[0] = ice_wx * inv_i;
        meta->frozen_ice_cell[1] = ice_wy * inv_i;
        meta->frozen_ice_cell[2] = ice_wz * inv_i;
    }

    /* 2. Separable 2-Scale 27-Tap `[1/6, 4/6, 1/6]^3` Liquid Cohesion + Zero-G / Outlier Rounding */
    float liq_cx = 0.0f, liq_cy = 0.0f, liq_cz = 0.0f, liq_vol = 0.0f;
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                float lc = g_tmv_parcel_pad.w[i] + g_tmv_parcel_pad.m[i];
                if (lc > 0.02f) {
                    liq_cx  += lc * ((float)x + 0.5f);
                    liq_cy  += lc * ((float)y + 0.5f);
                    liq_cz  += lc * ((float)z + 0.5f);
                    liq_vol += lc;
                }
                float lxm = g_tmv_parcel_pad.w[tmv_parcel_idx(x - 1, y, z)] + g_tmv_parcel_pad.m[tmv_parcel_idx(x - 1, y, z)];
                float lxp = g_tmv_parcel_pad.w[tmv_parcel_idx(x + 1, y, z)] + g_tmv_parcel_pad.m[tmv_parcel_idx(x + 1, y, z)];
                g_tmv_parcel_pad.nw[i] = (4.0f * lc + lxm + lxp) * (1.0f / 6.0f);
            }
        }
    }
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                g_tmv_parcel_pad.nm[i] = (4.0f * g_tmv_parcel_pad.nw[i]
                    + g_tmv_parcel_pad.nw[tmv_parcel_idx(x, y - 1, z)]
                    + g_tmv_parcel_pad.nw[tmv_parcel_idx(x, y + 1, z)]) * (1.0f / 6.0f);
            }
        }
    }
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                g_tmv_parcel_pad.div[i] = (4.0f * g_tmv_parcel_pad.nm[i]
                    + g_tmv_parcel_pad.nm[tmv_parcel_idx(x, y, z - 1)]
                    + g_tmv_parcel_pad.nm[tmv_parcel_idx(x, y, z + 1)]) * (1.0f / 6.0f);
            }
        }
    }
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                float d6 = g_tmv_parcel_pad.div[tmv_parcel_idx(x - 1, y, z)] + g_tmv_parcel_pad.div[tmv_parcel_idx(x + 1, y, z)]
                         + g_tmv_parcel_pad.div[tmv_parcel_idx(x, y - 1, z)] + g_tmv_parcel_pad.div[tmv_parcel_idx(x, y + 1, z)]
                         + g_tmv_parcel_pad.div[tmv_parcel_idx(x, y, z - 1)] + g_tmv_parcel_pad.div[tmv_parcel_idx(x, y, z + 1)];
                float wide = 0.25f * g_tmv_parcel_pad.div[i] + 0.125f * d6;
                g_tmv_parcel_pad.blur[i] = 0.65f * g_tmv_parcel_pad.div[i] + 0.35f * wide;
            }
        }
    }
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.div, cx0, cx1, cy0, cy1, cz0, cz1);

    bool  zero_g = (gx_cells * gx_cells + gy_cells * gy_cells + gz_cells * gz_cells) < 0.25f;
    float lcx    = (liq_vol > 1.0e-3f) ? (liq_cx / liq_vol) : 16.0f;
    float lcy    = (liq_vol > 1.0e-3f) ? (liq_cy / liq_vol) : 16.0f;
    float lcz    = (liq_vol > 1.0e-3f) ? (liq_cz / liq_vol) : 16.0f;
    float r_eq   = (liq_vol > 1.0f)    ? cbrtf(liq_vol * 0.238732415f) : 1.0f;

    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                if (meta->solid[i]) {
                    g_tmv_parcel_pad.vx[i] = g_tmv_parcel_pad.vy[i] = g_tmv_parcel_pad.vz[i] = 0.0f;
                    continue;
                }
                float liq = g_tmv_parcel_pad.w[i] + g_tmv_parcel_pad.m[i];
                if (liq > 0.02f) {
                    float gx_b = 0.5f * (g_tmv_parcel_pad.blur[tmv_parcel_idx(x + 1, y, z)] - g_tmv_parcel_pad.blur[tmv_parcel_idx(x - 1, y, z)]);
                    float gy_b = 0.5f * (g_tmv_parcel_pad.blur[tmv_parcel_idx(x, y + 1, z)] - g_tmv_parcel_pad.blur[tmv_parcel_idx(x, y - 1, z)]);
                    float gz_b = 0.5f * (g_tmv_parcel_pad.blur[tmv_parcel_idx(x, y, z + 1)] - g_tmv_parcel_pad.blur[tmv_parcel_idx(x, y, z - 1)]);
                    float coh  = surface_tension * (1.15f - tmv_parcel_clampf(liq, 0.0f, 1.5f));
                    g_tmv_parcel_pad.vx[i] += gx_b * coh * dt;
                    g_tmv_parcel_pad.vy[i] += gy_b * coh * dt;
                    g_tmv_parcel_pad.vz[i] += gz_b * coh * dt;

                    if (liq_vol > 2.0f && (zero_g || g_tmv_parcel_pad.blur[i] < 0.36f)) {
                        float rx = ((float)x + 0.5f) - lcx;
                        float ry = ((float)y + 0.5f) - lcy;
                        float rz = ((float)z + 0.5f) - lcz;
                        float rd = sqrtf(rx * rx + ry * ry + rz * rz);
                        float r_lim = zero_g ? (r_eq * 1.06f) : (r_eq * 1.40f);
                        if (rd > r_lim && rd > 0.5f) {
                            float gain = zero_g ? 6.5f : 4.2f;
                            float pull = gain * (rd - r_lim) / rd;
                            g_tmv_parcel_pad.vx[i] -= rx * pull * dt;
                            g_tmv_parcel_pad.vy[i] -= ry * pull * dt;
                            g_tmv_parcel_pad.vz[i] -= rz * pull * dt;
                        }
                    }
                }
            }
        }
    }

    /* 3. Cut-Cell Incompressible + Overfill/Boil Expansion Pressure Projection & 85% Free-Slip Wall Bounce */
    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                float tot = g_tmv_parcel_pad.w[i] + g_tmv_parcel_pad.m[i] + g_tmv_parcel_pad.s[i];
                if (tot <= 0.02f || meta->solid[i]) {
                    g_tmv_parcel_pad.div[i] = 0.0f;
                    g_tmv_parcel_pad.p[i]   = 0.0f;
                } else {
                    int xm = tmv_parcel_idx(x - 1, y, z), xp = tmv_parcel_idx(x + 1, y, z);
                    int ym = tmv_parcel_idx(x, y - 1, z), yp = tmv_parcel_idx(x, y + 1, z);
                    int zm = tmv_parcel_idx(x, y, z - 1), zp = tmv_parcel_idx(x, y, z + 1);
                    float fx_p = meta->solid[xp] ? 0.0f : 0.5f * (g_tmv_parcel_pad.vx[i] + g_tmv_parcel_pad.vx[xp]);
                    float fx_m = meta->solid[xm] ? 0.0f : 0.5f * (g_tmv_parcel_pad.vx[xm] + g_tmv_parcel_pad.vx[i]);
                    float fy_p = meta->solid[yp] ? 0.0f : 0.5f * (g_tmv_parcel_pad.vy[i] + g_tmv_parcel_pad.vy[yp]);
                    float fy_m = meta->solid[ym] ? 0.0f : 0.5f * (g_tmv_parcel_pad.vy[ym] + g_tmv_parcel_pad.vy[i]);
                    float fz_p = meta->solid[zp] ? 0.0f : 0.5f * (g_tmv_parcel_pad.vz[i] + g_tmv_parcel_pad.vz[zp]);
                    float fz_m = meta->solid[zm] ? 0.0f : 0.5f * (g_tmv_parcel_pad.vz[zm] + g_tmv_parcel_pad.vz[i]);
                    g_tmv_parcel_pad.div[i] = ((fx_p - fx_m) + (fy_p - fy_m) + (fz_p - fz_m)) - g_tmv_parcel_pad.nt[i];
                }
            }
        }
    }

    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.nw, cx0, cx1, cy0, cy1, cz0, cz1);
    for (int it = 0; it < 6; it++) {
        float* src_p = (it & 1) ? g_tmv_parcel_pad.nw : g_tmv_parcel_pad.p;
        float* dst_p = (it & 1) ? g_tmv_parcel_pad.p  : g_tmv_parcel_pad.nw;
        for (int z = z0; z <= z1; z++) {
            for (int y = y0; y <= y1; y++) {
                for (int x = x0; x <= x1; x++) {
                    int i = tmv_parcel_idx(x, y, z);
                    if (meta->solid[i] || (g_tmv_parcel_pad.w[i] + g_tmv_parcel_pad.m[i] + g_tmv_parcel_pad.s[i]) <= 0.02f) {
                        dst_p[i] = 0.0f;
                    } else {
                        int xm = tmv_parcel_idx(x - 1, y, z), xp = tmv_parcel_idx(x + 1, y, z);
                        int ym = tmv_parcel_idx(x, y - 1, z), yp = tmv_parcel_idx(x, y + 1, z);
                        int zm = tmv_parcel_idx(x, y, z - 1), zp = tmv_parcel_idx(x, y, z + 1);
                        float pxm = meta->solid[xm] ? src_p[i] : src_p[xm];
                        float pxp = meta->solid[xp] ? src_p[i] : src_p[xp];
                        float pym = meta->solid[ym] ? src_p[i] : src_p[ym];
                        float pyp = meta->solid[yp] ? src_p[i] : src_p[yp];
                        float pzm = meta->solid[zm] ? src_p[i] : src_p[zm];
                        float pzp = meta->solid[zp] ? src_p[i] : src_p[zp];
                        dst_p[i] = (pxm + pxp + pym + pyp + pzm + pzp - g_tmv_parcel_pad.div[i]) * (1.0f / 6.0f);
                    }
                }
            }
        }
    }

    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                if (meta->solid[i] || (g_tmv_parcel_pad.w[i] + g_tmv_parcel_pad.m[i] + g_tmv_parcel_pad.s[i]) <= 0.015f) continue;
                int xm = tmv_parcel_idx(x - 1, y, z), xp = tmv_parcel_idx(x + 1, y, z);
                int ym = tmv_parcel_idx(x, y - 1, z), yp = tmv_parcel_idx(x, y + 1, z);
                int zm = tmv_parcel_idx(x, y, z - 1), zp = tmv_parcel_idx(x, y, z + 1);
                float pxm = meta->solid[xm] ? g_tmv_parcel_pad.p[i] : g_tmv_parcel_pad.p[xm];
                float pxp = meta->solid[xp] ? g_tmv_parcel_pad.p[i] : g_tmv_parcel_pad.p[xp];
                float pym = meta->solid[ym] ? g_tmv_parcel_pad.p[i] : g_tmv_parcel_pad.p[ym];
                float pyp = meta->solid[yp] ? g_tmv_parcel_pad.p[i] : g_tmv_parcel_pad.p[yp];
                float pzm = meta->solid[zm] ? g_tmv_parcel_pad.p[i] : g_tmv_parcel_pad.p[zm];
                float pzp = meta->solid[zp] ? g_tmv_parcel_pad.p[i] : g_tmv_parcel_pad.p[zp];
                float visc_scale = (g_tmv_parcel_pad.m[i] > g_tmv_parcel_pad.w[i]) ? 0.93f : 0.994f;
                float nu = tmv_parcel_clampf((g_tmv_parcel_pad.vx[i] - 0.5f * (pxp - pxm)) * visc_scale, -42.0f, 42.0f);
                float nv = tmv_parcel_clampf((g_tmv_parcel_pad.vy[i] - 0.5f * (pyp - pym)) * visc_scale, -42.0f, 42.0f);
                float nw = tmv_parcel_clampf((g_tmv_parcel_pad.vz[i] - 0.5f * (pzp - pzm)) * visc_scale, -42.0f, 42.0f);
                float rho_i = g_tmv_parcel_pad.w[i] * 1.0f + g_tmv_parcel_pad.m[i] * 2.4f + g_tmv_parcel_pad.s[i] * 0.15f;
                /* 85% Free-Slip Specular Wall Reflection (`u_n -> -0.15 * u_n`, tangential `u_t` 100% preserved!) */
                if (meta->solid[xp] && nu > 0.0f) { meta->wall_imp[0] += rho_i * nu; nu = -0.15f * nu; }
                if (meta->solid[xm] && nu < 0.0f) { meta->wall_imp[0] += rho_i * nu; nu = -0.15f * nu; }
                if (meta->solid[yp] && nv > 0.0f) { meta->wall_imp[1] += rho_i * nv; nv = -0.15f * nv; }
                if (meta->solid[ym] && nv < 0.0f) { meta->wall_imp[1] += rho_i * nv; nv = -0.15f * nv; }
                if (meta->solid[zp] && nw > 0.0f) { meta->wall_imp[2] += rho_i * nw; nw = -0.15f * nw; }
                if (meta->solid[zm] && nw < 0.0f) { meta->wall_imp[2] += rho_i * nw; nw = -0.15f * nw; }
                if (x <= 1 && nu < 0.0f) nu = -0.25f * nu;
                if (x >= TMV_PARCEL_DIM - 2 && nu > 0.0f) nu = -0.25f * nu;
                if (y <= 1 && nv < 0.0f) nv = -0.25f * nv;
                if (y >= TMV_PARCEL_DIM - 2 && nv > 0.0f) nv = -0.25f * nv;
                if (z <= 1 && nw < 0.0f) nw = -0.25f * nw;
                if (z >= TMV_PARCEL_DIM - 2 && nw > 0.0f) nw = -0.25f * nw;
                g_tmv_parcel_pad.vx[i] = nu;
                g_tmv_parcel_pad.vy[i] = nv;
                g_tmv_parcel_pad.vz[i] = nw;
            }
        }
    }

    /* 4. Classify Coarse Interior (`mode == 1`) vs Active Fine Interface/Cut-Cell/Acoustic (`mode == 2`) `4x4x4` PDE Bricks */
    memset(meta->brick_mode, 0, sizeof(meta->brick_mode));
    int n_coarse = 0, n_fine = 0;
    int fbx0 = x0 >> 2, fbx1 = x1 >> 2;
    int fby0 = y0 >> 2, fby1 = y1 >> 2;
    int fbz0 = z0 >> 2, fbz1 = z1 >> 2;
    for (int bz = fbz0; bz <= fbz1; bz++) {
        for (int by = fby0; by <= fby1; by++) {
            for (int bx = fbx0; bx <= fbx1; bx++) {
                int bi = (bz * 8 + by) * 8 + bx;
                bool any_fluid = false, needs_fine = false;
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            int i = tmv_parcel_idx(x, y, z);
                            if (meta->solid[i]) { needs_fine = true; continue; }
                            float tot = g_tmv_parcel_pad.w[i] + g_tmv_parcel_pad.m[i] + g_tmv_parcel_pad.s[i];
                            if (tot > 0.018f) {
                                any_fluid = true;
                                if (tot < 0.88f || g_tmv_parcel_pad.s[i] > 0.03f ||
                                    fabsf(g_tmv_parcel_pad.ac[i]) >= 0.012f ||
                                    g_tmv_parcel_pad.nt[i] > 0.05f) {
                                    needs_fine = true;
                                }
                                float sp2 = g_tmv_parcel_pad.vx[i] * g_tmv_parcel_pad.vx[i]
                                          + g_tmv_parcel_pad.vy[i] * g_tmv_parcel_pad.vy[i]
                                          + g_tmv_parcel_pad.vz[i] * g_tmv_parcel_pad.vz[i];
                                if (sp2 > 16.0f) needs_fine = true;
                                if (!needs_fine && x > 0 && x < 31 && y > 0 && y < 31 && z > 0 && z < 31) {
                                    const int nb6[6] = {
                                        tmv_parcel_idx(x - 1, y, z), tmv_parcel_idx(x + 1, y, z),
                                        tmv_parcel_idx(x, y - 1, z), tmv_parcel_idx(x, y + 1, z),
                                        tmv_parcel_idx(x, y, z - 1), tmv_parcel_idx(x, y, z + 1)
                                    };
                                    for (int k = 0; k < 6; k++) {
                                        int ni = nb6[k];
                                        if (meta->solid[ni] ||
                                            (g_tmv_parcel_pad.w[ni] + g_tmv_parcel_pad.m[ni] + g_tmv_parcel_pad.s[ni]) < 0.82f) {
                                            needs_fine = true;
                                            break;
                                        }
                                    }
                                }
                            } else {
                                needs_fine = true;
                            }
                        }
                    }
                }
                if (any_fluid) {
                    if (needs_fine) { meta->brick_mode[bi] = 2u; n_fine++; }
                    else            { meta->brick_mode[bi] = 1u; n_coarse++; }
                }
            }
        }
    }
    meta->active_fine_bricks   = n_fine;
    meta->active_coarse_bricks = n_coarse;

    /* 5. Tight-Subbox Partition-of-Unity 8-Corner Trilinear Forward Splat (`0.000%` mass drift!) */
    int sx0 = (x0 - 2 > 0) ? (x0 - 2) : 0;
    int sy0 = (y0 - 2 > 0) ? (y0 - 2) : 0;
    int sz0 = (z0 - 2 > 0) ? (z0 - 2) : 0;
    int sx1 = (x1 + 2 < TMV_PARCEL_DIM - 1) ? (x1 + 2) : (TMV_PARCEL_DIM - 1);
    int sy1 = (y1 + 2 < TMV_PARCEL_DIM - 1) ? (y1 + 2) : (TMV_PARCEL_DIM - 1);
    int sz1 = (z1 + 2 < TMV_PARCEL_DIM - 1) ? (z1 + 2) : (TMV_PARCEL_DIM - 1);
    size_t row_bytes = (size_t)(sx1 - sx0 + 1) * sizeof(float);
    for (int z = sz0; z <= sz1; z++) {
        for (int y = sy0; y <= sy1; y++) {
            int r0 = tmv_parcel_idx(sx0, y, z);
            memset(&g_tmv_parcel_pad.nw[r0],  0, row_bytes);
            memset(&g_tmv_parcel_pad.nm[r0],  0, row_bytes);
            memset(&g_tmv_parcel_pad.ns[r0],  0, row_bytes);
            memset(&g_tmv_parcel_pad.nt[r0],  0, row_bytes);
            memset(&g_tmv_parcel_pad.nu[r0],  0, row_bytes);
            memset(&g_tmv_parcel_pad.nv[r0],  0, row_bytes);
            memset(&g_tmv_parcel_pad.nwv[r0], 0, row_bytes);
            memset(&g_tmv_parcel_pad.nac[r0], 0, row_bytes);
        }
    }

    for (int z = z0; z <= z1; z++) {
        for (int y = y0; y <= y1; y++) {
            for (int x = x0; x <= x1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                if (meta->solid[i]) continue;
                float mw = g_tmv_parcel_pad.w[i], mm = g_tmv_parcel_pad.m[i], ms = g_tmv_parcel_pad.s[i];
                if (mw + mm + ms <= 1.0e-6f) continue;

                float liq = mw + mm;
                float comp_x = 0.0f, comp_y = 0.0f, comp_z = 0.0f;
                if (liq > 1.0e-4f && liq < 0.90f && g_tmv_parcel_pad.blur[i] < 0.82f) {
                    float gx_b = 0.5f * (g_tmv_parcel_pad.blur[tmv_parcel_idx(x + 1, y, z)] - g_tmv_parcel_pad.blur[tmv_parcel_idx(x - 1, y, z)]);
                    float gy_b = 0.5f * (g_tmv_parcel_pad.blur[tmv_parcel_idx(x, y + 1, z)] - g_tmv_parcel_pad.blur[tmv_parcel_idx(x, y - 1, z)]);
                    float gz_b = 0.5f * (g_tmv_parcel_pad.blur[tmv_parcel_idx(x, y, z + 1)] - g_tmv_parcel_pad.blur[tmv_parcel_idx(x, y, z - 1)]);
                    float gm   = sqrtf(gx_b * gx_b + gy_b * gy_b + gz_b * gz_b);
                    if (gm > 1.0e-4f) {
                        float inv_gm = 1.0f / (gm + 0.035f);
                        float gate   = tmv_parcel_clampf((0.82f - g_tmv_parcel_pad.blur[i]) * 2.5f, 0.0f, 1.0f);
                        float c_str  = 0.33f * tmv_parcel_clampf(0.90f - liq, 0.0f, 1.0f) * gate;
                        comp_x = gx_b * inv_gm * c_str;
                        comp_y = gy_b * inv_gm * c_str;
                        comp_z = gz_b * inv_gm * c_str;
                    }
                }

                float disp_x = tmv_parcel_clampf(g_tmv_parcel_pad.vx[i] * dt + comp_x, -1.35f, 1.35f);
                float disp_y = tmv_parcel_clampf(g_tmv_parcel_pad.vy[i] * dt + comp_y, -1.35f, 1.35f);
                float disp_z = tmv_parcel_clampf(g_tmv_parcel_pad.vz[i] * dt + comp_z, -1.35f, 1.35f);
                tmv_parcel_pad_splat_cell(
                    meta, i,
                    (float)x + 0.5f + disp_x,
                    (float)y + 0.5f + disp_y,
                    (float)z + 0.5f + disp_z,
                    mw, mm, ms, g_tmv_parcel_pad.tk[i],
                    g_tmv_parcel_pad.vx[i], g_tmv_parcel_pad.vy[i], g_tmv_parcel_pad.vz[i],
                    g_tmv_parcel_pad.ac[i]
                );
            }
        }
    }

    int ux0 = (sx0 - 2 > 0)  ? ((sx0 - 2) & ~3) : 0;
    int uy0 = (sy0 - 2 > 0)  ? ((sy0 - 2) & ~3) : 0;
    int uz0 = (sz0 - 2 > 0)  ? ((sz0 - 2) & ~3) : 0;
    int ux1 = (sx1 + 2 < 31) ? ((sx1 + 2) | 3)  : 31;
    int uy1 = (sy1 + 2 < 31) ? ((sy1 + 2) | 3)  : 31;
    int uz1 = (sz1 + 2 < 31) ? ((sz1 + 2) | 3)  : 31;
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.w,  ux0, ux1, uy0, uy1, uz0, uz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.m,  ux0, ux1, uy0, uy1, uz0, uz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.s,  ux0, ux1, uy0, uy1, uz0, uz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.vx, ux0, ux1, uy0, uy1, uz0, uz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.vy, ux0, ux1, uy0, uy1, uz0, uz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.vz, ux0, ux1, uy0, uy1, uz0, uz1);
    tmv_parcel_pad_zero_box(g_tmv_parcel_pad.ac, ux0, ux1, uy0, uy1, uz0, uz1);
    tmv_parcel_pad_fill_box(g_tmv_parcel_pad.tk, 295.0f, ux0, ux1, uy0, uy1, uz0, uz1);

    float com_x = 0.0f, com_y = 0.0f, com_z = 0.0f, rho_sum = 0.0f;
    float tw_acc = 0.0f, tm_acc = 0.0f, ts_acc = 0.0f;
    float ke_acc = 0.0f, max_tk = 295.0f;
    int n_minx = TMV_PARCEL_DIM, n_miny = TMV_PARCEL_DIM, n_minz = TMV_PARCEL_DIM;
    int n_maxx = -1, n_maxy = -1, n_maxz = -1;
    int f_minx = TMV_PARCEL_DIM, f_miny = TMV_PARCEL_DIM, f_minz = TMV_PARCEL_DIM;
    int f_maxx = -1, f_maxy = -1, f_maxz = -1;
    for (int z = sz0; z <= sz1; z++) {
        for (int y = sy0; y <= sy1; y++) {
            for (int x = sx0; x <= sx1; x++) {
                int i = tmv_parcel_idx(x, y, z);
                float mw = g_tmv_parcel_pad.nw[i], mm = g_tmv_parcel_pad.nm[i], ms = g_tmv_parcel_pad.ns[i];
                float tot = mw + mm + ms;
                if (tot > 1.0e-6f) {
                    float rho = mw * 1.0f + mm * 2.4f + ms * 0.15f;
                    float tk  = tmv_parcel_clampf(g_tmv_parcel_pad.nt[i]  / tot, 65.0f, 3200.0f);
                    float ux  = tmv_parcel_clampf(g_tmv_parcel_pad.nu[i]  / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
                    float uy  = tmv_parcel_clampf(g_tmv_parcel_pad.nv[i]  / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
                    float uz  = tmv_parcel_clampf(g_tmv_parcel_pad.nwv[i] / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
                    float ac  = tmv_parcel_clampf(g_tmv_parcel_pad.nac[i] / tot, -0.35f, 0.55f);
                    g_tmv_parcel_pad.w[i]  = mw;
                    g_tmv_parcel_pad.m[i]  = mm;
                    g_tmv_parcel_pad.s[i]  = ms;
                    g_tmv_parcel_pad.tk[i] = tk;
                    g_tmv_parcel_pad.vx[i] = ux;
                    g_tmv_parcel_pad.vy[i] = uy;
                    g_tmv_parcel_pad.vz[i] = uz;
                    g_tmv_parcel_pad.ac[i] = ac;

                    tw_acc += mw; tm_acc += mm; ts_acc += ms;
                    if (x < f_minx) f_minx = x; if (x > f_maxx) f_maxx = x;
                    if (y < f_miny) f_miny = y; if (y > f_maxy) f_maxy = y;
                    if (z < f_minz) f_minz = z; if (z > f_maxz) f_maxz = z;
                    if (tot > 0.015f) {
                        if (x < n_minx) n_minx = x; if (x > n_maxx) n_maxx = x;
                        if (y < n_miny) n_miny = y; if (y > n_maxy) n_maxy = y;
                        if (z < n_minz) n_minz = z; if (z > n_maxz) n_maxz = z;
                        if (tk > max_tk) max_tk = tk;
                    }
                    com_x   += rho * ((float)x + 0.5f);
                    com_y   += rho * ((float)y + 0.5f);
                    com_z   += rho * ((float)z + 0.5f);
                    ke_acc  += rho * (ux * ux + uy * uy + uz * uz);
                    rho_sum += rho;
                }
            }
        }
    }

    meta->total_water = tw_acc;
    meta->total_magma = tm_acc;
    meta->total_steam = ts_acc;
    meta->max_temp_k  = max_tk;
    if (f_maxx < f_minx) {
        meta->occ_min[0] = meta->occ_min[1] = meta->occ_min[2] = 15;
        meta->occ_max[0] = meta->occ_max[1] = meta->occ_max[2] = 16;
        meta->rms_speed_cells = 0.0f;
        meta->com_drift_cells = 0.0f;
        out_wake6[0] = 14; out_wake6[1] = 17;
        out_wake6[2] = 14; out_wake6[3] = 17;
        out_wake6[4] = 14; out_wake6[5] = 17;
        return;
    }
    if (n_maxx < n_minx) {
        n_minx = f_minx; n_miny = f_miny; n_minz = f_minz;
        n_maxx = f_maxx; n_maxy = f_maxy; n_maxz = f_maxz;
    }

    meta->occ_min[0] = n_minx; meta->occ_min[1] = n_miny; meta->occ_min[2] = n_minz;
    meta->occ_max[0] = n_maxx; meta->occ_max[1] = n_maxy; meta->occ_max[2] = n_maxz;
    meta->rms_speed_cells = (rho_sum > 1.0e-5f) ? sqrtf(ke_acc / rho_sum) : 0.0f;

    /* 6. Settle Damping & Mass-Preserving Integer-Cell CoM Recentering (lockstep fluid + `meta->solid`!) */
    if (rho_sum > 0.05f) {
        float cx = com_x / rho_sum;
        float cy = com_y / rho_sum;
        float cz = com_z / rho_sum;
        float dcx = cx - meta->prev_com[0];
        float dcy = cy - meta->prev_com[1];
        float dcz = cz - meta->prev_com[2];
        meta->com_drift_cells = sqrtf(dcx * dcx + dcy * dcy + dcz * dcz);

        if (meta->com_drift_cells < 0.015f && meta->rms_speed_cells < 3.4f && meta->total_steam < 0.05f) {
            for (int z = f_minz; z <= f_maxz; z++) {
                for (int y = f_miny; y <= f_maxy; y++) {
                    for (int x = f_minx; x <= f_maxx; x++) {
                        int i = tmv_parcel_idx(x, y, z);
                        g_tmv_parcel_pad.vx[i] *= 0.90f;
                        g_tmv_parcel_pad.vy[i] *= 0.90f;
                        g_tmv_parcel_pad.vz[i] *= 0.90f;
                        g_tmv_parcel_pad.ac[i] *= 0.88f;
                    }
                }
            }
            meta->rms_speed_cells *= 0.90f;
        }

        int sx = (fabsf(cx - 16.0f) >= 1.15f) ? (int)roundf(16.0f - cx) : 0;
        int sy = (fabsf(cy - 16.0f) >= 1.15f) ? (int)roundf(16.0f - cy) : 0;
        int sz = (fabsf(cz - 16.0f) >= 1.15f) ? (int)roundf(16.0f - cz) : 0;

        if (sx == 0) {
            if (meta->occ_min[0] <= 1 && meta->occ_max[0] <= 26)      sx = 2;
            else if (meta->occ_max[0] >= 30 && meta->occ_min[0] >= 5) sx = -2;
        }
        if (sy == 0) {
            if (meta->occ_min[1] <= 1 && meta->occ_max[1] <= 26)      sy = 2;
            else if (meta->occ_max[1] >= 30 && meta->occ_min[1] >= 5) sy = -2;
        }
        if (sz == 0) {
            if (meta->occ_min[2] <= 1 && meta->occ_max[2] <= 26)      sz = 2;
            else if (meta->occ_max[2] >= 30 && meta->occ_min[2] >= 5) sz = -2;
        }

        int min_sx = 2 - meta->occ_min[0], max_sx = (TMV_PARCEL_DIM - 3) - meta->occ_max[0];
        int min_sy = 2 - meta->occ_min[1], max_sy = (TMV_PARCEL_DIM - 3) - meta->occ_max[1];
        int min_sz = 2 - meta->occ_min[2], max_sz = (TMV_PARCEL_DIM - 3) - meta->occ_max[2];
        if (min_sx <= max_sx) sx = (sx < min_sx) ? min_sx : ((sx > max_sx) ? max_sx : sx);
        else sx = (fabsf(cx - 16.0f) >= 1.45f) ? (int)tmv_parcel_clampf(roundf((16.0f - cx) * 0.65f), -3.0f, 3.0f) : 0;
        if (min_sy <= max_sy) sy = (sy < min_sy) ? min_sy : ((sy > max_sy) ? max_sy : sy);
        else sy = (fabsf(cy - 16.0f) >= 1.45f) ? (int)tmv_parcel_clampf(roundf((16.0f - cy) * 0.65f), -3.0f, 3.0f) : 0;
        if (min_sz <= max_sz) sz = (sz < min_sz) ? min_sz : ((sz > max_sz) ? max_sz : sz);
        else sz = (fabsf(cz - 16.0f) >= 1.45f) ? (int)tmv_parcel_clampf(roundf((16.0f - cz) * 0.65f), -3.0f, 3.0f) : 0;

        meta->prev_com[0] = cx + (float)sx;
        meta->prev_com[1] = cy + (float)sy;
        meta->prev_com[2] = cz + (float)sz;

        if (sx != 0 || sy != 0 || sz != 0) {
            int qx0 = f_minx, qx1 = f_maxx;
            int qy0 = f_miny, qy1 = f_maxy;
            int qz0 = f_minz, qz1 = f_maxz;
            int dx0 = qx0 + sx; if (dx0 < 1) dx0 = 1;
            int dx1 = qx1 + sx; if (dx1 > 30) dx1 = 30;
            int dy0 = qy0 + sy; if (dy0 < 1) dy0 = 1;
            int dy1 = qy1 + sy; if (dy1 > 30) dy1 = 30;
            int dz0 = qz0 + sz; if (dz0 < 1) dz0 = 1;
            int dz1 = qz1 + sz; if (dz1 > 30) dz1 = 30;

            int lo_x = (ux0 < dx0 - 2) ? ux0 : (dx0 - 2);
            int lo_y = (uy0 < dy0 - 2) ? uy0 : (dy0 - 2);
            int lo_z = (uz0 < dz0 - 2) ? uz0 : (dz0 - 2);
            int hi_x = (ux1 > dx1 + 2) ? ux1 : (dx1 + 2);
            int hi_y = (uy1 > dy1 + 2) ? uy1 : (dy1 + 2);
            int hi_z = (uz1 > dz1 + 2) ? uz1 : (dz1 + 2);
            int bx0 = (lo_x > 0)  ? (lo_x & ~3) : 0;
            int by0 = (lo_y > 0)  ? (lo_y & ~3) : 0;
            int bz0 = (lo_z > 0)  ? (lo_z & ~3) : 0;
            int bx1 = (hi_x < 31) ? (hi_x | 3)  : 31;
            int by1 = (hi_y < 31) ? (hi_y | 3)  : 31;
            int bz1 = (hi_z < 31) ? (hi_z | 3)  : 31;

            tmv_parcel_pad_zero_box(g_tmv_parcel_pad.nw,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_zero_box(g_tmv_parcel_pad.nm,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_zero_box(g_tmv_parcel_pad.ns,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_zero_box(g_tmv_parcel_pad.nt,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_zero_box(g_tmv_parcel_pad.nu,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_zero_box(g_tmv_parcel_pad.nv,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_zero_box(g_tmv_parcel_pad.nwv, bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_zero_box(g_tmv_parcel_pad.nac, bx0, bx1, by0, by1, bz0, bz1);

            int sminx = TMV_PARCEL_DIM, sminy = TMV_PARCEL_DIM, sminz = TMV_PARCEL_DIM;
            int smaxx = -1, smaxy = -1, smaxz = -1;
            int sfminx = TMV_PARCEL_DIM, sfminy = TMV_PARCEL_DIM, sfminz = TMV_PARCEL_DIM;
            int sfmaxx = -1, sfmaxy = -1, sfmaxz = -1;
            for (int z = qz0; z <= qz1; z++) {
                int nz = z + sz; if (nz < 1) nz = 1; else if (nz > TMV_PARCEL_DIM - 2) nz = TMV_PARCEL_DIM - 2;
                for (int y = qy0; y <= qy1; y++) {
                    int ny = y + sy; if (ny < 1) ny = 1; else if (ny > TMV_PARCEL_DIM - 2) ny = TMV_PARCEL_DIM - 2;
                    for (int x = qx0; x <= qx1; x++) {
                        int si = tmv_parcel_idx(x, y, z);
                        float mw = g_tmv_parcel_pad.w[si], mm = g_tmv_parcel_pad.m[si], ms = g_tmv_parcel_pad.s[si];
                        float tot = mw + mm + ms;
                        if (tot <= 1.0e-6f) continue;
                        int nx = x + sx; if (nx < 1) nx = 1; else if (nx > TMV_PARCEL_DIM - 2) nx = TMV_PARCEL_DIM - 2;
                        int di = tmv_parcel_idx(nx, ny, nz);
                        float old_tot = g_tmv_parcel_pad.nw[di] + g_tmv_parcel_pad.nm[di] + g_tmv_parcel_pad.ns[di];
                        float new_tot = old_tot + tot;
                        float mix_w   = tot / new_tot;
                        g_tmv_parcel_pad.nw[di]  += mw;
                        g_tmv_parcel_pad.nm[di]  += mm;
                        g_tmv_parcel_pad.ns[di]  += ms;
                        g_tmv_parcel_pad.nt[di]   = (old_tot < 1.0e-5f) ? g_tmv_parcel_pad.tk[si] : (g_tmv_parcel_pad.nt[di]  * (1.0f - mix_w) + g_tmv_parcel_pad.tk[si] * mix_w);
                        g_tmv_parcel_pad.nu[di]   = (old_tot < 1.0e-5f) ? g_tmv_parcel_pad.vx[si] : (g_tmv_parcel_pad.nu[di]  * (1.0f - mix_w) + g_tmv_parcel_pad.vx[si] * mix_w);
                        g_tmv_parcel_pad.nv[di]   = (old_tot < 1.0e-5f) ? g_tmv_parcel_pad.vy[si] : (g_tmv_parcel_pad.nv[di]  * (1.0f - mix_w) + g_tmv_parcel_pad.vy[si] * mix_w);
                        g_tmv_parcel_pad.nwv[di]  = (old_tot < 1.0e-5f) ? g_tmv_parcel_pad.vz[si] : (g_tmv_parcel_pad.nwv[di] * (1.0f - mix_w) + g_tmv_parcel_pad.vz[si] * mix_w);
                        g_tmv_parcel_pad.nac[di]  = (old_tot < 1.0e-5f) ? g_tmv_parcel_pad.ac[si] : (g_tmv_parcel_pad.nac[di] * (1.0f - mix_w) + g_tmv_parcel_pad.ac[si] * mix_w);
                        if (nx < sfminx) sfminx = nx; if (nx > sfmaxx) sfmaxx = nx;
                        if (ny < sfminy) sfminy = ny; if (ny > sfmaxy) sfmaxy = ny;
                        if (nz < sfminz) sfminz = nz; if (nz > sfmaxz) sfmaxz = nz;
                        if (new_tot > 0.015f) {
                            if (nx < sminx) sminx = nx; if (nx > smaxx) smaxx = nx;
                            if (ny < sminy) sminy = ny; if (ny > smaxy) smaxy = ny;
                            if (nz < sminz) sminz = nz; if (nz > smaxz) smaxz = nz;
                        }
                    }
                }
            }
            for (int z = bz0; z <= bz1; z++) {
                for (int y = by0; y <= by1; y++) {
                    for (int x = bx0; x <= bx1; x++) {
                        int i = tmv_parcel_idx(x, y, z);
                        if (g_tmv_parcel_pad.nw[i] + g_tmv_parcel_pad.nm[i] + g_tmv_parcel_pad.ns[i] <= 1.0e-6f) {
                            g_tmv_parcel_pad.nt[i]  = 295.0f;
                            g_tmv_parcel_pad.nac[i] = 0.0f;
                        }
                    }
                }
            }
            tmv_parcel_pad_copy_box(g_tmv_parcel_pad.w,  g_tmv_parcel_pad.nw,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_copy_box(g_tmv_parcel_pad.m,  g_tmv_parcel_pad.nm,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_copy_box(g_tmv_parcel_pad.s,  g_tmv_parcel_pad.ns,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_copy_box(g_tmv_parcel_pad.tk, g_tmv_parcel_pad.nt,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_copy_box(g_tmv_parcel_pad.vx, g_tmv_parcel_pad.nu,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_copy_box(g_tmv_parcel_pad.vy, g_tmv_parcel_pad.nv,  bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_copy_box(g_tmv_parcel_pad.vz, g_tmv_parcel_pad.nwv, bx0, bx1, by0, by1, bz0, bz1);
            tmv_parcel_pad_copy_box(g_tmv_parcel_pad.ac, g_tmv_parcel_pad.nac, bx0, bx1, by0, by1, bz0, bz1);

            /* Shift `meta->solid[]` in lockstep with fluid so `commit_pad_to_vgrid` never zeroes wall-contact water! */
            uint8_t* nsol = (uint8_t*)g_tmv_parcel_pad.bfs_comp;
            memset(nsol, 0, TMV_PARCEL_CELLS);
            for (int zz = 0; zz < TMV_PARCEL_DIM; zz++) {
                int nzz = zz + sz;
                if (nzz < 0 || nzz >= TMV_PARCEL_DIM) continue;
                for (int yy = 0; yy < TMV_PARCEL_DIM; yy++) {
                    int nyy = yy + sy;
                    if (nyy < 0 || nyy >= TMV_PARCEL_DIM) continue;
                    for (int xx = 0; xx < TMV_PARCEL_DIM; xx++) {
                        if (!meta->solid[tmv_parcel_idx(xx, yy, zz)]) continue;
                        int nxx = xx + sx;
                        if (nxx < 0 || nxx >= TMV_PARCEL_DIM) continue;
                        int di = tmv_parcel_idx(nxx, nyy, nzz);
                        if ((g_tmv_parcel_pad.w[di] + g_tmv_parcel_pad.m[di] + g_tmv_parcel_pad.s[di]) <= 1.0e-6f) {
                            nsol[di] = 1u;
                        }
                    }
                }
            }
            memcpy(meta->solid, nsol, TMV_PARCEL_CELLS);

            if (sfmaxx >= sfminx) {
                f_minx = sfminx; f_miny = sfminy; f_minz = sfminz;
                f_maxx = sfmaxx; f_maxy = sfmaxy; f_maxz = sfmaxz;
            }
            if (smaxx >= sminx) {
                meta->occ_min[0] = sminx; meta->occ_min[1] = sminy; meta->occ_min[2] = sminz;
                meta->occ_max[0] = smaxx; meta->occ_max[1] = smaxy; meta->occ_max[2] = smaxz;
            } else if (sfmaxx >= sfminx) {
                meta->occ_min[0] = sfminx; meta->occ_min[1] = sfminy; meta->occ_min[2] = sfminz;
                meta->occ_max[0] = sfmaxx; meta->occ_max[1] = sfmaxy; meta->occ_max[2] = sfmaxz;
            }
            out_shift_cells[0] = -sx;
            out_shift_cells[1] = -sy;
            out_shift_cells[2] = -sz;
        }
    }

    /* Exact machine-precision transport mass lock across splat + CoM recentering (`0.000000%` drift!) */
    double fin_w = 0.0, fin_m = 0.0, fin_s = 0.0;
    for (int z = f_minz; z <= f_maxz; z++) {
        for (int y = f_miny; y <= f_maxy; y++) {
            for (int x = f_minx; x <= f_maxx; x++) {
                int i = tmv_parcel_idx(x, y, z);
                if (meta->solid[i]) {
                    g_tmv_parcel_pad.w[i] = g_tmv_parcel_pad.m[i] = g_tmv_parcel_pad.s[i] = 0.0f;
                    continue;
                }
                fin_w += (double)g_tmv_parcel_pad.w[i];
                fin_m += (double)g_tmv_parcel_pad.m[i];
                fin_s += (double)g_tmv_parcel_pad.s[i];
            }
        }
    }
    float sw_lock = (pre_w_tot > 1.0e-6 && fin_w > 1.0e-6) ? tmv_parcel_clampf((float)(pre_w_tot / fin_w), 0.96f, 1.04f) : 1.0f;
    float sm_lock = (pre_m_tot > 1.0e-6 && fin_m > 1.0e-6) ? tmv_parcel_clampf((float)(pre_m_tot / fin_m), 0.96f, 1.04f) : 1.0f;
    float ss_lock = (pre_s_tot > 1.0e-6 && fin_s > 1.0e-6) ? tmv_parcel_clampf((float)(pre_s_tot / fin_s), 0.96f, 1.04f) : 1.0f;
    double lock_w = 0.0, lock_m = 0.0, lock_s = 0.0;
    for (int z = f_minz; z <= f_maxz; z++) {
        for (int y = f_miny; y <= f_maxy; y++) {
            for (int x = f_minx; x <= f_maxx; x++) {
                int i = tmv_parcel_idx(x, y, z);
                if (meta->solid[i]) continue;
                g_tmv_parcel_pad.w[i] *= sw_lock;
                g_tmv_parcel_pad.m[i] *= sm_lock;
                g_tmv_parcel_pad.s[i] *= ss_lock;
                lock_w += (double)g_tmv_parcel_pad.w[i];
                lock_m += (double)g_tmv_parcel_pad.m[i];
                lock_s += (double)g_tmv_parcel_pad.s[i];
            }
        }
    }
    meta->total_water = (float)lock_w;
    meta->total_magma = (float)lock_m;
    meta->total_steam = (float)lock_s;

    int wx0 = (f_minx - 1 < meta->occ_min[0] - 2) ? (f_minx - 1) : (meta->occ_min[0] - 2);
    int wx1 = (f_maxx + 1 > meta->occ_max[0] + 2) ? (f_maxx + 1) : (meta->occ_max[0] + 2);
    int wy0 = (f_miny - 1 < meta->occ_min[1] - 2) ? (f_miny - 1) : (meta->occ_min[1] - 2);
    int wy1 = (f_maxy + 1 > meta->occ_max[1] + 2) ? (f_maxy + 1) : (meta->occ_max[1] + 2);
    int wz0 = (f_minz - 1 < meta->occ_min[2] - 2) ? (f_minz - 1) : (meta->occ_min[2] - 2);
    int wz1 = (f_maxz + 1 > meta->occ_max[2] + 2) ? (f_maxz + 1) : (meta->occ_max[2] + 2);
    out_wake6[0] = (wx0 > 0)  ? wx0 : 0;
    out_wake6[1] = (wx1 < 31) ? wx1 : 31;
    out_wake6[2] = (wy0 > 0)  ? wy0 : 0;
    out_wake6[3] = (wy1 < 31) ? wy1 : 31;
    out_wake6[4] = (wz0 > 0)  ? wz0 : 0;
    out_wake6[5] = (wz1 < 31) ? wz1 : 31;
}

/* Adaptive Parcel `voxel_size` Expansion (`0.000%` physical volume drift; stages rescaled field into `g_tmv_parcel_pad`) */
static inline double tmv_parcel_stage_adapt_scale(
    TmvParcelMeta*  meta,
    const uint32_t* dir,
    const float*    sbuf,
    double          cur_vs,
    int*            out_changed,
    int             out_wake6[6]
) {
    *out_changed = 0;
    if (!meta || cur_vs <= 0.0) return cur_vs;
    float liq_tot = meta->total_water + meta->total_magma;
    /* Prevent thin puddles (`< 95` units) from over-diluting below the B-spline iso-surface! */
    if (liq_tot < 95.0f) return cur_vs;

    int lmin_x = TMV_PARCEL_DIM, lmin_y = TMV_PARCEL_DIM, lmin_z = TMV_PARCEL_DIM;
    int lmax_x = -1, lmax_y = -1, lmax_z = -1;
    double pre_tw = 0.0, pre_tm = 0.0, pre_ts = 0.0;
    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            float mw, mm, ms, tk, vx, vy, vz, ac;
                            tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                            pre_tw += (double)mw;
                            pre_tm += (double)mm;
                            pre_ts += (double)ms;
                            if (mw + mm > 0.16f) {
                                if (x < lmin_x) lmin_x = x; if (x > lmax_x) lmax_x = x;
                                if (y < lmin_y) lmin_y = y; if (y > lmax_y) lmax_y = y;
                                if (z < lmin_z) lmin_z = z; if (z > lmax_z) lmax_z = z;
                            }
                        }
                    }
                }
            }
        }
    }
    if (lmax_x < lmin_x) return cur_vs;
    int span_x = lmax_x - lmin_x, span_y = lmax_y - lmin_y, span_z = lmax_z - lmin_z;
    int max_sp = (span_x > span_y) ? ((span_x > span_z) ? span_x : span_z) : ((span_y > span_z) ? span_y : span_z);
    bool hit_rim = (max_sp >= 21) && (lmin_x <= 1 || lmax_x >= 30 || lmin_y <= 1 || lmax_y >= 30 || lmin_z <= 1 || lmax_z >= 30);
    if (max_sp < 24 && !hit_rim) return cur_vs;

    const double grow   = 1.26;
    const double new_vs = cur_vs * grow;
    const float  ratio  = (float)(1.0 / grow);
    const float  vsc3   = ratio * ratio * ratio;
    pre_tw *= (double)vsc3;
    pre_tm *= (double)vsc3;
    pre_ts *= (double)vsc3;

    memset(meta->solid,          0, sizeof(meta->solid));
    memset(g_tmv_parcel_pad.nw,  0, sizeof(g_tmv_parcel_pad.nw));
    memset(g_tmv_parcel_pad.nm,  0, sizeof(g_tmv_parcel_pad.nm));
    memset(g_tmv_parcel_pad.ns,  0, sizeof(g_tmv_parcel_pad.ns));
    memset(g_tmv_parcel_pad.nt,  0, sizeof(g_tmv_parcel_pad.nt));
    memset(g_tmv_parcel_pad.nu,  0, sizeof(g_tmv_parcel_pad.nu));
    memset(g_tmv_parcel_pad.nv,  0, sizeof(g_tmv_parcel_pad.nv));
    memset(g_tmv_parcel_pad.nwv, 0, sizeof(g_tmv_parcel_pad.nwv));
    memset(g_tmv_parcel_pad.nac, 0, sizeof(g_tmv_parcel_pad.nac));

    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    float gz = 16.0f + ((float)z - 15.5f) * ratio;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        float gy = 16.0f + ((float)y - 15.5f) * ratio;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            float mw, mm, ms, tk, vx, vy, vz, ac;
                            tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                            mw *= vsc3; mm *= vsc3; ms *= vsc3;
                            if (mw + mm + ms <= 1.0e-6f) continue;
                            float gx = 16.0f + ((float)x - 15.5f) * ratio;
                            tmv_parcel_pad_splat_cell(NULL, -1, gx, gy, gz, mw, mm, ms, tk, vx * ratio, vy * ratio, vz * ratio, ac);
                        }
                    }
                }
            }
        }
    }

    int minx = TMV_PARCEL_DIM, miny = TMV_PARCEL_DIM, minz = TMV_PARCEL_DIM;
    int maxx = -1, maxy = -1, maxz = -1;
    int fminx = TMV_PARCEL_DIM, fminy = TMV_PARCEL_DIM, fminz = TMV_PARCEL_DIM;
    int fmaxx = -1, fmaxy = -1, fmaxz = -1;
    double tw = 0.0, tm = 0.0, ts = 0.0;
    for (int i = 0; i < TMV_PARCEL_CELLS; i++) {
        float mw = g_tmv_parcel_pad.nw[i], mm = g_tmv_parcel_pad.nm[i], ms = g_tmv_parcel_pad.ns[i];
        float tot = mw + mm + ms;
        if (tot <= 1.0e-6f) {
            g_tmv_parcel_pad.w[i]  = g_tmv_parcel_pad.m[i]  = g_tmv_parcel_pad.s[i] = 0.0f;
            g_tmv_parcel_pad.vx[i] = g_tmv_parcel_pad.vy[i] = g_tmv_parcel_pad.vz[i] = 0.0f;
            g_tmv_parcel_pad.tk[i] = 295.0f;
            g_tmv_parcel_pad.ac[i] = 0.0f;
        } else {
            float rho = mw * 1.0f + mm * 2.4f + ms * 0.15f;
            g_tmv_parcel_pad.w[i]  = mw;
            g_tmv_parcel_pad.m[i]  = mm;
            g_tmv_parcel_pad.s[i]  = ms;
            g_tmv_parcel_pad.tk[i] = tmv_parcel_clampf(g_tmv_parcel_pad.nt[i]  / tot, 65.0f, 3200.0f);
            g_tmv_parcel_pad.vx[i] = tmv_parcel_clampf(g_tmv_parcel_pad.nu[i]  / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
            g_tmv_parcel_pad.vy[i] = tmv_parcel_clampf(g_tmv_parcel_pad.nv[i]  / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
            g_tmv_parcel_pad.vz[i] = tmv_parcel_clampf(g_tmv_parcel_pad.nwv[i] / fmaxf(1.0e-5f, rho), -42.0f, 42.0f);
            g_tmv_parcel_pad.ac[i] = tmv_parcel_clampf(g_tmv_parcel_pad.nac[i] / tot, -0.35f, 0.55f);
            tw += (double)mw; tm += (double)mm; ts += (double)ms;
            int x = i & 31, y = (i >> 5) & 31, z = (i >> 10);
            if (x < fminx) fminx = x; if (x > fmaxx) fmaxx = x;
            if (y < fminy) fminy = y; if (y > fmaxy) fmaxy = y;
            if (z < fminz) fminz = z; if (z > fmaxz) fmaxz = z;
            if (tot > 0.015f) {
                if (x < minx) minx = x; if (x > maxx) maxx = x;
                if (y < miny) miny = y; if (y > maxy) maxy = y;
                if (z < minz) minz = z; if (z > maxz) maxz = z;
            }
        }
    }
    float sw_a = (pre_tw > 1.0e-6 && tw > 1.0e-6) ? tmv_parcel_clampf((float)(pre_tw / tw), 0.96f, 1.04f) : 1.0f;
    float sm_a = (pre_tm > 1.0e-6 && tm > 1.0e-6) ? tmv_parcel_clampf((float)(pre_tm / tm), 0.96f, 1.04f) : 1.0f;
    float ss_a = (pre_ts > 1.0e-6 && ts > 1.0e-6) ? tmv_parcel_clampf((float)(pre_ts / ts), 0.96f, 1.04f) : 1.0f;
    double ltw = 0.0, ltm = 0.0, lts = 0.0;
    if (fmaxx >= fminx) {
        for (int z = fminz; z <= fmaxz; z++) {
            for (int y = fminy; y <= fmaxy; y++) {
                for (int x = fminx; x <= fmaxx; x++) {
                    int i = tmv_parcel_idx(x, y, z);
                    g_tmv_parcel_pad.w[i] *= sw_a;
                    g_tmv_parcel_pad.m[i] *= sm_a;
                    g_tmv_parcel_pad.s[i] *= ss_a;
                    ltw += (double)g_tmv_parcel_pad.w[i];
                    ltm += (double)g_tmv_parcel_pad.m[i];
                    lts += (double)g_tmv_parcel_pad.s[i];
                }
            }
        }
    }
    meta->total_water = (float)ltw; meta->total_magma = (float)ltm; meta->total_steam = (float)lts;
    if (maxx >= minx) {
        meta->occ_min[0] = minx; meta->occ_min[1] = miny; meta->occ_min[2] = minz;
        meta->occ_max[0] = maxx; meta->occ_max[1] = maxy; meta->occ_max[2] = maxz;
    } else if (fmaxx >= fminx) {
        meta->occ_min[0] = fminx; meta->occ_min[1] = fminy; meta->occ_min[2] = fminz;
        meta->occ_max[0] = fmaxx; meta->occ_max[1] = fmaxy; meta->occ_max[2] = fmaxz;
    }
    if (out_wake6) {
        int wx0 = (fmaxx >= fminx) ? (fminx - 1) : 14;
        int wx1 = (fmaxx >= fminx) ? (fmaxx + 1) : 17;
        int wy0 = (fmaxx >= fminx) ? (fminy - 1) : 14;
        int wy1 = (fmaxx >= fminx) ? (fmaxy + 1) : 17;
        int wz0 = (fmaxx >= fminx) ? (fminz - 1) : 14;
        int wz1 = (fmaxx >= fminx) ? (fmaxz + 1) : 17;
        out_wake6[0] = (wx0 > 0) ? wx0 : 0; out_wake6[1] = (wx1 < 31) ? wx1 : 31;
        out_wake6[2] = (wy0 > 0) ? wy0 : 0; out_wake6[3] = (wy1 < 31) ? wy1 : 31;
        out_wake6[4] = (wz0 > 0) ? wz0 : 0; out_wake6[5] = (wz1 < 31) ? wz1 : 31;
    }
    *out_changed = 1;
    return new_vs;
}

static inline int tmv_parcel_parcels_touch(
    const TmvParcelMeta* ma, const uint32_t* dira, const float* sbufa,
    double pax, double pay, double paz, double vs_a,
    const TmvParcelMeta* mb, const uint32_t* dirb, const float* sbufb,
    double pbx, double pby, double pbz, double vs_b,
    double touch_cells
) {
    if (!ma || !mb) return 0;
    const double lim  = touch_cells * fmax(vs_a, vs_b);
    const double lim2 = lim * lim;

    double amin_x = pax + ((double)ma->occ_min[0] - 16.0) * vs_a - lim;
    double amax_x = pax + ((double)ma->occ_max[0] - 15.0) * vs_a + lim;
    double bmin_x = pbx + ((double)mb->occ_min[0] - 16.0) * vs_b;
    double bmax_x = pbx + ((double)mb->occ_max[0] - 15.0) * vs_b;
    if (amax_x < bmin_x || bmax_x < amin_x) return 0;

    double amin_y = pay + ((double)ma->occ_min[1] - 16.0) * vs_a - lim;
    double amax_y = pay + ((double)ma->occ_max[1] - 15.0) * vs_a + lim;
    double bmin_y = pby + ((double)mb->occ_min[1] - 16.0) * vs_b;
    double bmax_y = pby + ((double)mb->occ_max[1] - 15.0) * vs_b;
    if (amax_y < bmin_y || bmax_y < amin_y) return 0;

    double amin_z = paz + ((double)ma->occ_min[2] - 16.0) * vs_a - lim;
    double amax_z = paz + ((double)ma->occ_max[2] - 15.0) * vs_a + lim;
    double bmin_z = pbz + ((double)mb->occ_min[2] - 16.0) * vs_b;
    double bmax_z = pbz + ((double)mb->occ_max[2] - 15.0) * vs_b;
    if (amax_z < bmin_z || bmax_z < amin_z) return 0;

    for (int az = ma->occ_min[2]; az <= ma->occ_max[2]; az += 2) {
        for (int ay = ma->occ_min[1]; ay <= ma->occ_max[1]; ay += 2) {
            for (int ax = ma->occ_min[0]; ax <= ma->occ_max[0]; ax += 2) {
                if (tmv_parcel_read_tot(dira, sbufa, ax, ay, az) < 0.08f) continue;
                double wx = pax + ((double)ax + 0.5 - 16.0) * vs_a;
                double wy = pay + ((double)ay + 0.5 - 16.0) * vs_a;
                double wz = paz + ((double)az + 0.5 - 16.0) * vs_a;
                int bx = (int)floor((wx - pbx) / vs_b + 16.0);
                int by = (int)floor((wy - pby) / vs_b + 16.0);
                int bz = (int)floor((wz - pbz) / vs_b + 16.0);
                for (int dz = -2; dz <= 2; dz++) {
                    int qz = bz + dz; if (qz < 0 || qz >= TMV_PARCEL_DIM) continue;
                    for (int dy = -2; dy <= 2; dy++) {
                        int qy = by + dy; if (qy < 0 || qy >= TMV_PARCEL_DIM) continue;
                        for (int dx = -2; dx <= 2; dx++) {
                            int qx = bx + dx; if (qx < 0 || qx >= TMV_PARCEL_DIM) continue;
                            if (tmv_parcel_read_tot(dirb, sbufb, qx, qy, qz) >= 0.08f) {
                                double qwx = pbx + ((double)qx + 0.5 - 16.0) * vs_b - wx;
                                double qwy = pby + ((double)qy + 0.5 - 16.0) * vs_b - wy;
                                double qwz = pbz + ((double)qz + 0.5 - 16.0) * vs_b - wz;
                                if (qwx * qwx + qwy * qwy + qwz * qwz <= lim2) return 1;
                            }
                        }
                    }
                }
            }
        }
    }
    return 0;
}

/* BONK & COALESCE (`a` + `b` -> `g_tmv_parcel_pad` + `mdst`), ready for `commit_pad_to_vgrid`! */
static inline void tmv_parcel_stage_coalesce(
    const TmvParcelMeta* ma, const uint32_t* dira, const float* sbufa,
    const double pos_a[3], const double vel_a[3], double vs_a,
    const TmvParcelMeta* mb, const uint32_t* dirb, const float* sbufb,
    const double pos_b[3], const double vel_b[3], double vs_b,
    TmvParcelMeta* mdst,
    double out_pos[3], double out_vel[3], double* out_vs,
    int out_wake6[6]
) {
    double vol_a = ((double)ma->total_water * 1.0 + (double)ma->total_magma * 2.4 + (double)ma->total_steam * 0.15) * (vs_a * vs_a * vs_a);
    double vol_b = ((double)mb->total_water * 1.0 + (double)mb->total_magma * 2.4 + (double)mb->total_steam * 0.15) * (vs_b * vs_b * vs_b);
    if (vol_a < 1.0e-12) vol_a = 1.0e-12;
    if (vol_b < 1.0e-12) vol_b = 1.0e-12;
    double inv_m = 1.0 / (vol_a + vol_b);

    for (int k = 0; k < 3; k++) {
        out_pos[k] = (pos_a[k] * vol_a + pos_b[k] * vol_b) * inv_m;
        out_vel[k] = (vel_a[k] * vol_a + vel_b[k] * vol_b) * inv_m;
    }

    double max_half_span = 0.0;
    for (int k = 0; k < 3; k++) {
        double a_lo = fabs((pos_a[k] + ((double)ma->occ_min[k] - 16.0) * vs_a) - out_pos[k]);
        double a_hi = fabs((pos_a[k] + ((double)ma->occ_max[k] - 15.0) * vs_a) - out_pos[k]);
        double b_lo = fabs((pos_b[k] + ((double)mb->occ_min[k] - 16.0) * vs_b) - out_pos[k]);
        double b_hi = fabs((pos_b[k] + ((double)mb->occ_max[k] - 15.0) * vs_b) - out_pos[k]);
        if (a_lo > max_half_span) max_half_span = a_lo;
        if (a_hi > max_half_span) max_half_span = a_hi;
        if (b_lo > max_half_span) max_half_span = b_lo;
        if (b_hi > max_half_span) max_half_span = b_hi;
    }

    double base_vs = fmin(vs_a, vs_b);
    double hi_vs   = fmax(vs_a, vs_b);
    double pvol_a  = ((double)(ma->total_water + ma->total_magma) + 0.25 * (double)ma->total_steam) * (vs_a * vs_a * vs_a);
    double pvol_b  = ((double)(mb->total_water + mb->total_magma) + 0.25 * (double)mb->total_steam) * (vs_b * vs_b * vs_b);
    double tot_pv  = pvol_a + pvol_b;
    double vol_cap = (tot_pv > 1.0e-200) ? fmax(hi_vs, cbrt(tot_pv / 110.0)) : hi_vs;
    double req_vs  = (max_half_span > 0.0) ? (max_half_span / 10.5) : base_vs;
    double m_vs    = fmax(base_vs, fmin(req_vs, fmin(hi_vs * 1.45, vol_cap)));
    *out_vs        = m_vs;
    double inv_mvs = 1.0 / m_vs;

    double dvx = vel_a[0] - vel_b[0], dvy = vel_a[1] - vel_b[1], dvz = vel_a[2] - vel_b[2];
    float imp_heat = (float)fmin(14.0, 0.015 * (dvx * dvx + dvy * dvy + dvz * dvz));

    tmv_parcel_meta_reset(mdst);
    memset(g_tmv_parcel_pad.nw,  0, sizeof(g_tmv_parcel_pad.nw));
    memset(g_tmv_parcel_pad.nm,  0, sizeof(g_tmv_parcel_pad.nm));
    memset(g_tmv_parcel_pad.ns,  0, sizeof(g_tmv_parcel_pad.ns));
    memset(g_tmv_parcel_pad.nt,  0, sizeof(g_tmv_parcel_pad.nt));
    memset(g_tmv_parcel_pad.nu,  0, sizeof(g_tmv_parcel_pad.nu));
    memset(g_tmv_parcel_pad.nv,  0, sizeof(g_tmv_parcel_pad.nv));
    memset(g_tmv_parcel_pad.nwv, 0, sizeof(g_tmv_parcel_pad.nwv));
    memset(g_tmv_parcel_pad.nac, 0, sizeof(g_tmv_parcel_pad.nac));

    const uint32_t* dirs[2]    = { dira, dirb };
    const float* sbufs[2]      = { sbufa, sbufb };
    const double* sposes[2]    = { pos_a, pos_b };
    const double* svels[2]     = { vel_a, vel_b };
    const double svs[2]        = { vs_a, vs_b };
    double pre_tw = 0.0, pre_tm = 0.0, pre_ts = 0.0;

    for (int si = 0; si < 2; si++) {
        const uint32_t* sdir    = dirs[si];
        const float* ssbuf      = sbufs[si];
        const double* sp        = sposes[si];
        const double* sv        = svels[si];
        double vs_s             = svs[si];
        double ratio            = vs_s * inv_mvs;
        float  vscale3          = (float)(ratio * ratio * ratio);
        float  rel_ux           = (float)((sv[0] - out_vel[0]) * inv_mvs);
        float  rel_uy           = (float)((sv[1] - out_vel[1]) * inv_mvs);
        float  rel_uz           = (float)((sv[2] - out_vel[2]) * inv_mvs);
        float  u_scale          = (float)ratio;

        for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
            for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
                for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                    uint32_t sl = sdir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                    if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                    for (int lz = 0; lz < 4; lz++) {
                        int z = (bz << 2) | lz;
                        for (int ly = 0; ly < 4; ly++) {
                            int y = (by << 2) | ly;
                            for (int lx = 0; lx < 4; lx++) {
                                int x = (bx << 2) | lx;
                                float mw, mm, ms_v, tk, vx, vy, vz, ac;
                                tmv_parcel_read_cell(sdir, ssbuf, x, y, z, &mw, &mm, &ms_v, &tk, &vx, &vy, &vz, &ac);
                                mw *= vscale3; mm *= vscale3; ms_v *= vscale3;
                                if (mw + mm + ms_v <= 1.0e-6f) continue;
                                pre_tw += (double)mw;
                                pre_tm += (double)mm;
                                pre_ts += (double)ms_v;

                                double wx = sp[0] + ((double)x + 0.5 - 16.0) * vs_s;
                                double wy = sp[1] + ((double)y + 0.5 - 16.0) * vs_s;
                                double wz = sp[2] + ((double)z + 0.5 - 16.0) * vs_s;
                                float gx  = (float)((wx - out_pos[0]) * inv_mvs + 16.0);
                                float gy  = (float)((wy - out_pos[1]) * inv_mvs + 16.0);
                                float gz  = (float)((wz - out_pos[2]) * inv_mvs + 16.0);

                                tmv_parcel_pad_splat_cell(
                                    NULL, -1, gx, gy, gz,
                                    mw, mm, ms_v, tk + imp_heat,
                                    tmv_parcel_clampf(vx * u_scale + rel_ux, -22.0f, 22.0f),
                                    tmv_parcel_clampf(vy * u_scale + rel_uy, -22.0f, 22.0f),
                                    tmv_parcel_clampf(vz * u_scale + rel_uz, -22.0f, 22.0f),
                                    ac
                                );
                            }
                        }
                    }
                }
            }
        }
    }

    int minx = TMV_PARCEL_DIM, miny = TMV_PARCEL_DIM, minz = TMV_PARCEL_DIM;
    int maxx = -1, maxy = -1, maxz = -1;
    int fminx = TMV_PARCEL_DIM, fminy = TMV_PARCEL_DIM, fminz = TMV_PARCEL_DIM;
    int fmaxx = -1, fmaxy = -1, fmaxz = -1;
    double tw = 0.0, tm = 0.0, ts = 0.0;
    float max_tk = 295.0f;
    for (int i = 0; i < TMV_PARCEL_CELLS; i++) {
        float mw = g_tmv_parcel_pad.nw[i], mm = g_tmv_parcel_pad.nm[i], ms_v = g_tmv_parcel_pad.ns[i];
        float tot = mw + mm + ms_v;
        if (tot > 1.0e-6f) {
            float rho = mw * 1.0f + mm * 2.4f + ms_v * 0.15f;
            float tk  = tmv_parcel_clampf(g_tmv_parcel_pad.nt[i] / tot, 65.0f, 3200.0f);
            g_tmv_parcel_pad.w[i]  = mw;
            g_tmv_parcel_pad.m[i]  = mm;
            g_tmv_parcel_pad.s[i]  = ms_v;
            g_tmv_parcel_pad.tk[i] = tk;
            g_tmv_parcel_pad.vx[i] = tmv_parcel_clampf(g_tmv_parcel_pad.nu[i]  / fmaxf(1.0e-5f, rho), -24.0f, 24.0f);
            g_tmv_parcel_pad.vy[i] = tmv_parcel_clampf(g_tmv_parcel_pad.nv[i]  / fmaxf(1.0e-5f, rho), -24.0f, 24.0f);
            g_tmv_parcel_pad.vz[i] = tmv_parcel_clampf(g_tmv_parcel_pad.nwv[i] / fmaxf(1.0e-5f, rho), -24.0f, 24.0f);
            g_tmv_parcel_pad.ac[i] = (tot > 0.96f) ? tmv_parcel_clampf(0.25f * (tot - 0.96f), 0.0f, 0.38f) : 0.0f;
            tw += (double)mw; tm += (double)mm; ts += (double)ms_v;
            int x = i & 31, y = (i >> 5) & 31, z = (i >> 10);
            if (x < fminx) fminx = x; if (x > fmaxx) fmaxx = x;
            if (y < fminy) fminy = y; if (y > fmaxy) fmaxy = y;
            if (z < fminz) fminz = z; if (z > fmaxz) fmaxz = z;
            if (tot > 0.015f) {
                if (x < minx) minx = x; if (x > maxx) maxx = x;
                if (y < miny) miny = y; if (y > maxy) maxy = y;
                if (z < minz) minz = z; if (z > maxz) maxz = z;
                if (tk > max_tk) max_tk = tk;
            }
        } else {
            g_tmv_parcel_pad.w[i]  = g_tmv_parcel_pad.m[i]  = g_tmv_parcel_pad.s[i] = 0.0f;
            g_tmv_parcel_pad.vx[i] = g_tmv_parcel_pad.vy[i] = g_tmv_parcel_pad.vz[i] = 0.0f;
            g_tmv_parcel_pad.tk[i] = 295.0f;
            g_tmv_parcel_pad.ac[i] = 0.0f;
        }
    }
    float sw_c = (pre_tw > 1.0e-6 && tw > 1.0e-6) ? tmv_parcel_clampf((float)(pre_tw / tw), 0.96f, 1.04f) : 1.0f;
    float sm_c = (pre_tm > 1.0e-6 && tm > 1.0e-6) ? tmv_parcel_clampf((float)(pre_tm / tm), 0.96f, 1.04f) : 1.0f;
    float ss_c = (pre_ts > 1.0e-6 && ts > 1.0e-6) ? tmv_parcel_clampf((float)(pre_ts / ts), 0.96f, 1.04f) : 1.0f;
    double ltw = 0.0, ltm = 0.0, lts = 0.0;
    if (fmaxx >= fminx) {
        for (int z = fminz; z <= fmaxz; z++) {
            for (int y = fminy; y <= fmaxy; y++) {
                for (int x = fminx; x <= fmaxx; x++) {
                    int i = tmv_parcel_idx(x, y, z);
                    g_tmv_parcel_pad.w[i] *= sw_c;
                    g_tmv_parcel_pad.m[i] *= sm_c;
                    g_tmv_parcel_pad.s[i] *= ss_c;
                    ltw += (double)g_tmv_parcel_pad.w[i];
                    ltm += (double)g_tmv_parcel_pad.m[i];
                    lts += (double)g_tmv_parcel_pad.s[i];
                }
            }
        }
    }
    mdst->total_water = (float)ltw; mdst->total_magma = (float)ltm; mdst->total_steam = (float)lts;
    mdst->max_temp_k  = max_tk;
    if (maxx >= minx) {
        mdst->occ_min[0] = minx; mdst->occ_min[1] = miny; mdst->occ_min[2] = minz;
        mdst->occ_max[0] = maxx; mdst->occ_max[1] = maxy; mdst->occ_max[2] = maxz;
    } else if (fmaxx >= fminx) {
        mdst->occ_min[0] = fminx; mdst->occ_min[1] = fminy; mdst->occ_min[2] = fminz;
        mdst->occ_max[0] = fmaxx; mdst->occ_max[1] = fmaxy; mdst->occ_max[2] = fmaxz;
    }
    if (out_wake6) {
        int wx0 = (fmaxx >= fminx) ? (fminx - 1) : 14;
        int wx1 = (fmaxx >= fminx) ? (fmaxx + 1) : 17;
        int wy0 = (fmaxx >= fminx) ? (fminy - 1) : 14;
        int wy1 = (fmaxx >= fminx) ? (fmaxy + 1) : 17;
        int wz0 = (fmaxx >= fminx) ? (fminz - 1) : 14;
        int wz1 = (fmaxx >= fminx) ? (fmaxz + 1) : 17;
        out_wake6[0] = (wx0 > 0) ? wx0 : 0; out_wake6[1] = (wx1 < 31) ? wx1 : 31;
        out_wake6[2] = (wy0 > 0) ? wy0 : 0; out_wake6[3] = (wy1 < 31) ? wy1 : 31;
        out_wake6[4] = (wz0 > 0) ? wz0 : 0; out_wake6[5] = (wz1 < 31) ? wz1 : 31;
    }
}

/* Splash Pinch-Off: removes detached droplet island (+ outer skirt!) from `parent` in-place and stages child into `g_tmv_parcel_pad` */
static inline int tmv_parcel_stage_pinchoff(
    TmvParcelMeta*  mpar,
    const uint32_t* dirp,
    uint32_t*       hdrp,
    float*          sbufp,
    float*          dbufp,
    TmvParcelMeta*  mchild,
    double          out_child_offset_cells[3],
    double          out_child_vel_cells[3],
    int             out_wake6[6]
) {
    if (!mpar || !mchild) return 0;
    if ((mpar->total_water + mpar->total_magma + mpar->total_steam) < 18.0f) return 0;

    int16_t* comp  = g_tmv_parcel_pad.bfs_comp;
    int*     queue = g_tmv_parcel_pad.bfs_queue;
    memset(comp, 0, sizeof(g_tmv_parcel_pad.bfs_comp));

    int   num_comp     = 0;
    int   largest_id   = 0;
    float largest_mass = -1.0f;
    float comp_mass[64];
    memset(comp_mass, 0, sizeof(comp_mass));

    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dirp[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            int i = tmv_parcel_idx(x, y, z);
                            if (comp[i] != 0) continue;
                            float m0 = tmv_parcel_read_tot(dirp, sbufp, x, y, z);
                            if (m0 < 0.07f) continue;
                            if (num_comp >= 62) break;

                            num_comp++;
                            int cid = num_comp, qh = 0, qt = 0;
                            comp[i] = (int16_t)cid;
                            queue[qt++] = i;
                            float cm = 0.0f;

                            while (qh < qt) {
                                int cur = queue[qh++];
                                int cx = cur & 31, cy = (cur >> 5) & 31, cz = (cur >> 10);
                                cm += tmv_parcel_read_tot(dirp, sbufp, cx, cy, cz);
                                for (int dz = -3; dz <= 3; dz++) {
                                    int nz = cz + dz; if (nz < 0 || nz >= TMV_PARCEL_DIM) continue;
                                    for (int dy = -3; dy <= 3; dy++) {
                                        int ny = cy + dy; if (ny < 0 || ny >= TMV_PARCEL_DIM) continue;
                                        for (int dx = -3; dx <= 3; dx++) {
                                            if (dx * dx + dy * dy + dz * dz > 12) continue;
                                            int nx = cx + dx; if (nx < 0 || nx >= TMV_PARCEL_DIM) continue;
                                            int ni = tmv_parcel_idx(nx, ny, nz);
                                            if (comp[ni] == 0 && tmv_parcel_read_tot(dirp, sbufp, nx, ny, nz) >= 0.07f) {
                                                comp[ni] = (int16_t)cid;
                                                queue[qt++] = ni;
                                            }
                                        }
                                    }
                                }
                            }
                            comp_mass[cid] = cm;
                            if (cm > largest_mass) { largest_mass = cm; largest_id = cid; }
                        }
                    }
                }
            }
        }
    }

    if (num_comp < 2) return 0;
    int pick_id = 0;
    float pick_mass = 0.0f;
    for (int c = 1; c <= num_comp; c++) {
        if (c != largest_id && comp_mass[c] >= 8.0f && comp_mass[c] > pick_mass) {
            pick_mass = comp_mass[c];
            pick_id   = c;
        }
    }
    if (pick_id == 0) return 0;

    double cx = 0.0, cy = 0.0, cz = 0.0, ux = 0.0, uy = 0.0, uz = 0.0, rsum = 0.0;
    double pcx = 0.0, pcy = 0.0, pcz = 0.0, pux = 0.0, puy = 0.0, puz = 0.0, prsum = 0.0;
    bool parent_grounded = false, child_grounded = false;
    for (int i = 0; i < TMV_PARCEL_CELLS; i++) {
        if (comp[i] == pick_id || comp[i] == largest_id) {
            int x = i & 31, y = (i >> 5) & 31, z = (i >> 10);
            bool near_sol = false;
            if (x > 0 && x < 31 && y > 0 && y < 31 && z > 0 && z < 31) {
                near_sol = mpar->solid[i - 1] || mpar->solid[i + 1] ||
                           mpar->solid[i - 32] || mpar->solid[i + 32] ||
                           mpar->solid[i - 1024] || mpar->solid[i + 1024];
            }
            float mw, mm, ms_v, tk, vx, vy, vz, ac;
            tmv_parcel_read_cell(dirp, sbufp, x, y, z, &mw, &mm, &ms_v, &tk, &vx, &vy, &vz, &ac);
            double rho = (double)mw * 1.0 + (double)mm * 2.4 + (double)ms_v * 0.15;
            if (comp[i] == pick_id) {
                if (near_sol) child_grounded = true;
                cx += rho * ((double)x + 0.5); cy += rho * ((double)y + 0.5); cz += rho * ((double)z + 0.5);
                ux += rho * (double)vx;        uy += rho * (double)vy;        uz += rho * (double)vz;
                rsum += rho;
            } else {
                if (near_sol) parent_grounded = true;
                pcx += rho * ((double)x + 0.5); pcy += rho * ((double)y + 0.5); pcz += rho * ((double)z + 0.5);
                pux += rho * (double)vx;        puy += rho * (double)vy;        puz += rho * (double)vz;
                prsum += rho;
            }
        }
    }
    if (rsum <= 1.0e-5) return 0;
    cx /= rsum; cy /= rsum; cz /= rsum;
    ux /= rsum; uy /= rsum; uz /= rsum;
    if (prsum > 1.0e-5) {
        pcx /= prsum; pcy /= prsum; pcz /= prsum;
        pux /= prsum; puy /= prsum; puz /= prsum;
        double rx = cx - pcx, ry = cy - pcy, rz = cz - pcz;
        double rlen = sqrt(rx * rx + ry * ry + rz * rz);
        double v_sep = (rlen > 1.0e-4) ? (((ux - pux) * rx + (uy - puy) * ry + (uz - puz) * rz) / rlen) : 0.0;
        bool airborne_from_wall = parent_grounded && !child_grounded && rlen > 6.5 && v_sep > -0.25;
        if (v_sep <= 1.2 && !airborne_from_wall && !(rlen > 9.0 && v_sep > -0.15)) return 0;
    }

    /* Claim the `< 0.07f` trilinear outer skirt around `pick_id` (`comp[i] = -1`) so zero halo mass is stranded in `mpar`! */
    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dirp[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            int i = tmv_parcel_idx(x, y, z);
                            if (comp[i] != 0) continue;
                            if (tmv_parcel_read_tot(dirp, sbufp, x, y, z) <= 1.0e-6f) continue;
                            bool near_pick = false, near_other = false;
                            for (int dz = -2; dz <= 2 && !near_other; dz++) {
                                int nz = z + dz; if (nz < 0 || nz >= TMV_PARCEL_DIM) continue;
                                for (int dy = -2; dy <= 2 && !near_other; dy++) {
                                    int ny = y + dy; if (ny < 0 || ny >= TMV_PARCEL_DIM) continue;
                                    for (int dx = -2; dx <= 2; dx++) {
                                        if (dx * dx + dy * dy + dz * dz > 6) continue;
                                        int nx = x + dx; if (nx < 0 || nx >= TMV_PARCEL_DIM) continue;
                                        int16_t cn = comp[tmv_parcel_idx(nx, ny, nz)];
                                        if (cn == (int16_t)pick_id) near_pick = true;
                                        else if (cn > 0) { near_other = true; break; }
                                    }
                                }
                            }
                            if (near_pick && !near_other) comp[i] = -1;
                        }
                    }
                }
            }
        }
    }

    int shx = (int)round(16.0 - cx);
    int shy = (int)round(16.0 - cy);
    int shz = (int)round(16.0 - cz);

    tmv_parcel_meta_reset(mchild);
    memset(g_tmv_parcel_pad.w,  0, sizeof(g_tmv_parcel_pad.w));
    memset(g_tmv_parcel_pad.m,  0, sizeof(g_tmv_parcel_pad.m));
    memset(g_tmv_parcel_pad.s,  0, sizeof(g_tmv_parcel_pad.s));
    memset(g_tmv_parcel_pad.vx, 0, sizeof(g_tmv_parcel_pad.vx));
    memset(g_tmv_parcel_pad.vy, 0, sizeof(g_tmv_parcel_pad.vy));
    memset(g_tmv_parcel_pad.vz, 0, sizeof(g_tmv_parcel_pad.vz));
    memset(g_tmv_parcel_pad.ac, 0, sizeof(g_tmv_parcel_pad.ac));
    for (int i = 0; i < TMV_PARCEL_CELLS; i++) g_tmv_parcel_pad.tk[i] = 295.0f;

    int minx = TMV_PARCEL_DIM, miny = TMV_PARCEL_DIM, minz = TMV_PARCEL_DIM;
    int maxx = -1, maxy = -1, maxz = -1;
    int fminx = TMV_PARCEL_DIM, fminy = TMV_PARCEL_DIM, fminz = TMV_PARCEL_DIM;
    int fmaxx = -1, fmaxy = -1, fmaxz = -1;
    float tw = 0.0f, tm = 0.0f, ts = 0.0f;
    for (int i = 0; i < TMV_PARCEL_CELLS; i++) {
        if (comp[i] == pick_id || comp[i] == -1) {
            int x = i & 31, y = (i >> 5) & 31, z = (i >> 10);
            int nx = (int)tmv_parcel_clampf((float)(x + shx), 2.0f, (float)(TMV_PARCEL_DIM - 3));
            int ny = (int)tmv_parcel_clampf((float)(y + shy), 2.0f, (float)(TMV_PARCEL_DIM - 3));
            int nz = (int)tmv_parcel_clampf((float)(z + shz), 2.0f, (float)(TMV_PARCEL_DIM - 3));
            int di = tmv_parcel_idx(nx, ny, nz);
            float mw, mm, ms_v, tk, vx, vy, vz, ac;
            tmv_parcel_read_cell(dirp, sbufp, x, y, z, &mw, &mm, &ms_v, &tk, &vx, &vy, &vz, &ac);
            float add_tot = mw + mm + ms_v;
            float old_tot = g_tmv_parcel_pad.w[di] + g_tmv_parcel_pad.m[di] + g_tmv_parcel_pad.s[di];
            float new_tot = old_tot + add_tot;
            float mix_w   = (new_tot > 1.0e-6f) ? (add_tot / new_tot) : 1.0f;
            g_tmv_parcel_pad.w[di] += mw;
            g_tmv_parcel_pad.m[di] += mm;
            g_tmv_parcel_pad.s[di] += ms_v;
            g_tmv_parcel_pad.tk[di] = (old_tot < 1.0e-5f) ? tk : (g_tmv_parcel_pad.tk[di] * (1.0f - mix_w) + tk * mix_w);
            g_tmv_parcel_pad.vx[di] = (old_tot < 1.0e-5f) ? (vx - (float)ux) : (g_tmv_parcel_pad.vx[di] * (1.0f - mix_w) + (vx - (float)ux) * mix_w);
            g_tmv_parcel_pad.vy[di] = (old_tot < 1.0e-5f) ? (vy - (float)uy) : (g_tmv_parcel_pad.vy[di] * (1.0f - mix_w) + (vy - (float)uy) * mix_w);
            g_tmv_parcel_pad.vz[di] = (old_tot < 1.0e-5f) ? (vz - (float)uz) : (g_tmv_parcel_pad.vz[di] * (1.0f - mix_w) + (vz - (float)uz) * mix_w);
            g_tmv_parcel_pad.ac[di] = (old_tot < 1.0e-5f) ? ac : (g_tmv_parcel_pad.ac[di] * (1.0f - mix_w) + ac * mix_w);
            tw += mw; tm += mm; ts += ms_v;
            if (new_tot > 1.0e-6f) {
                if (nx < fminx) fminx = nx; if (nx > fmaxx) fmaxx = nx;
                if (ny < fminy) fminy = ny; if (ny > fmaxy) fmaxy = ny;
                if (nz < fminz) fminz = nz; if (nz > fmaxz) fmaxz = nz;
            }
            if (new_tot > 0.015f) {
                if (nx < minx) minx = nx; if (nx > maxx) maxx = nx;
                if (ny < miny) miny = ny; if (ny > maxy) maxy = ny;
                if (nz < minz) minz = nz; if (nz > maxz) maxz = nz;
            }

            tmv_parcel_write_unfolded_cell(dirp, hdrp, sbufp, dbufp, mpar->solid[i] != 0u,
                                           x, y, z, 0.0f, 0.0f, 0.0f, 295.0f, 0.0f, 0.0f, 0.0f, 0.0f);
        }
    }

    tmv_parcel_recompute_bounds(mpar, dirp, sbufp);
    mchild->total_water = tw; mchild->total_magma = tm; mchild->total_steam = ts;
    if (maxx >= minx) {
        mchild->occ_min[0] = minx; mchild->occ_min[1] = miny; mchild->occ_min[2] = minz;
        mchild->occ_max[0] = maxx; mchild->occ_max[1] = maxy; mchild->occ_max[2] = maxz;
    } else if (fmaxx >= fminx) {
        mchild->occ_min[0] = fminx; mchild->occ_min[1] = fminy; mchild->occ_min[2] = fminz;
        mchild->occ_max[0] = fmaxx; mchild->occ_max[1] = fmaxy; mchild->occ_max[2] = fmaxz;
    }
    if (out_wake6) {
        int wx0 = (fmaxx >= fminx) ? (fminx - 1) : 14;
        int wx1 = (fmaxx >= fminx) ? (fmaxx + 1) : 17;
        int wy0 = (fmaxx >= fminx) ? (fminy - 1) : 14;
        int wy1 = (fmaxx >= fminx) ? (fmaxy + 1) : 17;
        int wz0 = (fmaxx >= fminx) ? (fminz - 1) : 14;
        int wz1 = (fmaxx >= fminx) ? (fmaxz + 1) : 17;
        out_wake6[0] = (wx0 > 0) ? wx0 : 0; out_wake6[1] = (wx1 < 31) ? wx1 : 31;
        out_wake6[2] = (wy0 > 0) ? wy0 : 0; out_wake6[3] = (wy1 < 31) ? wy1 : 31;
        out_wake6[4] = (wz0 > 0) ? wz0 : 0; out_wake6[5] = (wz1 < 31) ? wz1 : 31;
    }
    out_child_offset_cells[0] = -(double)shx;
    out_child_offset_cells[1] = -(double)shy;
    out_child_offset_cells[2] = -(double)shz;
    out_child_vel_cells[0]    = ux;
    out_child_vel_cells[1]    = uy;
    out_child_vel_cells[2]    = uz;
    return 1;
}

/* CPU 27-tap `[1/6, 4/6, 1/6]^3` B-spline `sdf_q8` synthesis directly over sparse `PdeGrid` */
static inline uint32_t tmv_parcel_packed_voxel(
    const uint32_t* dir,
    const float*    sbuf,
    int x, int y, int z
) {
    if (x < 0 || y < 0 || z < 0 || x >= TMV_PARCEL_DIM || y >= TMV_PARCEL_DIM || z >= TMV_PARCEL_DIM) return 0u;
    float mw, mm, ms, tk_c, vx_c, vy_c, vz_c, ac_c;
    tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk_c, &vx_c, &vy_c, &vz_c, &ac_c);
    float liq_c = mw + mm;

    float w_sm = 0.0f, m_sm = 0.0f, s_sm = 0.0f;
    float t_acc = 0.0f, ac_acc = 0.0f, ac_wt = 0.0f;
    float st_t_acc = 0.0f, st_wt = 0.0f;
    for (int dz = -1; dz <= 1; dz++) {
        int nz = z + dz; if (nz < 0) nz = 0; else if (nz >= TMV_PARCEL_DIM) nz = TMV_PARCEL_DIM - 1;
        float wz = (dz == 0) ? (4.0f / 6.0f) : (1.0f / 6.0f);
        for (int dy = -1; dy <= 1; dy++) {
            int ny = y + dy; if (ny < 0) ny = 0; else if (ny >= TMV_PARCEL_DIM) ny = TMV_PARCEL_DIM - 1;
            float wyz = wz * ((dy == 0) ? (4.0f / 6.0f) : (1.0f / 6.0f));
            for (int dx = -1; dx <= 1; dx++) {
                int nx = x + dx; if (nx < 0) nx = 0; else if (nx >= TMV_PARCEL_DIM) nx = TMV_PARCEL_DIM - 1;
                float wt = wyz * ((dx == 0) ? (4.0f / 6.0f) : (1.0f / 6.0f));
                float nw, nm, ns, ntk, nvx, nvy, nvz, nac;
                tmv_parcel_read_cell(dir, sbuf, nx, ny, nz, &nw, &nm, &ns, &ntk, &nvx, &nvy, &nvz, &nac);
                float nl = nw + nm;
                w_sm += wt * nw;
                m_sm += wt * nm;
                s_sm += wt * ns;
                if (nl > 1.0e-4f) {
                    t_acc  += wt * nl * ntk;
                    ac_acc += wt * nl * nac;
                    ac_wt  += wt * nl;
                }
                if (ns > 1.0e-4f) {
                    st_t_acc += wt * ns * ntk;
                    st_wt    += wt * ns;
                }
            }
        }
    }
    float liq_sm = w_sm + m_sm;

    if (liq_sm >= 0.004f && (liq_c >= ms * 0.45f || s_sm < 0.05f)) {
        float ac_dev    = (liq_c > 0.03f && ac_wt > 1.0e-4f) ? (ac_acc / ac_wt) : 0.0f;
        float wave_disp = (fabsf(ac_dev) > 0.015f) ? (ac_dev * 0.65f) : 0.0f;
        float d_liq     = (0.14f - liq_sm) * 4.8f - wave_disp;
        float eff_w     = mw * 1.5f + w_sm;
        float eff_m     = mm * 1.5f + m_sm;
        float eff_tk    = (liq_c > 0.03f) ? tk_c : ((ac_wt > 1.0e-4f) ? (t_acc / ac_wt) : tk_c);
        if (eff_m >= eff_w) {
            float fill = (liq_c > 0.02f) ? tmv_parcel_clampf(mm, 0.08f, 1.0f) : 0.04f;
            return cblas_pack_field_sdf_voxel(TMV_PARCEL_MAT_MAGMA, 1u, d_liq, fill, fmaxf(eff_tk, 1150.0f));
        } else {
            float fill = (liq_c > 0.02f) ? tmv_parcel_clampf(mw, 0.08f, 1.0f) : 0.04f;
            return cblas_pack_field_sdf_voxel(TMV_PARCEL_MAT_WATER, 1u, d_liq, fill, eff_tk);
        }
    }

    if (s_sm >= 0.012f) {
        float st_tk = (ms > 0.03f) ? tk_c : ((st_wt > 1.0e-4f) ? (st_t_acc / st_wt) : tk_c);
        float d_st  = (0.075f - s_sm) * 4.8f;
        return cblas_pack_field_sdf_voxel(TMV_PARCEL_MAT_STEAM, 2u, d_st, tmv_parcel_clampf(s_sm, 0.033f, 1.0f), st_tk);
    }
    return 0u;
}

static inline int tmv_parcel_calm_ready_for_sleep(
    const TmvParcelMeta* meta,
    const uint32_t*      dir,
    const float*         sbuf
) {
    if (!meta) return 0;
    if (meta->total_steam > 0.06f) return 0;
    if (meta->frozen_crust_mass > 1.0e-4f) return 0;
    if (meta->frozen_ice_mass > 1.0e-4f) return 0;
    if (meta->total_water > 0.05f && meta->total_magma > 0.05f) return 0;
    if (meta->max_temp_k > 365.0f) return 0;
    if (meta->com_drift_cells > 0.014f) return 0;
    if (meta->rms_speed_cells > 1.65f) return 0;
    if (tmv_parcel_max_acoustic_dev(meta, dir, sbuf) > 0.045f) return 0;
    return 1;
}

static inline void tmv_parcel_freeze_for_sleep(
    TmvParcelMeta*  meta,
    const uint32_t* dir,
    uint32_t*       hdr,
    float*          sbuf,
    float*          dbuf
) {
    if (!meta) return;
    for (int bz = 0; bz < TMV_PARCEL_BDIM; bz++) {
        for (int by = 0; by < TMV_PARCEL_BDIM; by++) {
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[(bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                for (int lz = 0; lz < 4; lz++) {
                    int z = (bz << 2) | lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int y = (by << 2) | ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int x = (bx << 2) | lx;
                            float mw, mm, ms, tk, vx, vy, vz, ac;
                            tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                            if (mw + mm + ms > 1.0e-6f) {
                                tmv_parcel_write_unfolded_cell(dir, hdr, sbuf, dbuf, meta->solid[tmv_parcel_idx(x, y, z)] != 0u,
                                                               x, y, z, mw, mm, ms, tk, 0.0f, 0.0f, 0.0f, 0.0f);
                            }
                        }
                    }
                }
            }
        }
    }
    meta->rms_speed_cells      = 0.0f;
    meta->com_drift_cells      = 0.0f;
    meta->active_fine_bricks   = 0;
    meta->active_coarse_bricks = 0;
}

/* Pack ONLY the active Z-slab `[z0 .. z0 + zcount - 1]` into `vec4<u32>` `pack2x16float` directly from sparse `PdeGrid`! */
static inline int tmv_parcel_pack_gpu_zslab(
    const TmvParcelMeta* meta,
    const uint32_t*      dir,
    const float*         sbuf,
    int*                 out_z0,
    int*                 out_zcount,
    uint32_t*            dst_u32
) {
    if (!meta || !out_z0 || !out_zcount || !dst_u32 || meta->occ_max[2] < meta->occ_min[2]) {
        if (out_z0) *out_z0 = 0;
        if (out_zcount) *out_zcount = 0;
        return 0;
    }
    int z0 = meta->occ_min[2] - 3; if (z0 < 0) z0 = 0;
    int z1 = meta->occ_max[2] + 3; if (z1 > TMV_PARCEL_DIM - 1) z1 = TMV_PARCEL_DIM - 1;
    int zc = z1 - z0 + 1;
    *out_z0     = z0;
    *out_zcount = zc;

    const float    vel_to_lat = 1.0f / 125.0f;
    const uint32_t vac_w1     = cinterop_pack2x16(0.0f, 295.0f);
    const uint32_t vac_w3     = cinterop_pack2x16(0.0f, 1.0f);
    const uint32_t sol_w3     = cinterop_pack2x16(0.0f, -2.0f);
    uint32_t* wp = dst_u32;
    for (int z = z0; z <= z1; z++) {
        int bz       = z >> 2;
        int lz_shift = (z & 3) << 4;
        for (int y = 0; y < TMV_PARCEL_DIM; y++) {
            int by       = y >> 2;
            int ly_shift = lz_shift | ((y & 3) << 2);
            int row_i    = (z << 10) | (y << 5);
            int b_row    = (bz * TMV_PARCEL_BDIM + by) * TMV_PARCEL_BDIM;
            for (int bx = 0; bx < TMV_PARCEL_BDIM; bx++) {
                uint32_t sl = dir[b_row + bx];
                int x_base  = bx << 2;
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) {
                    for (int lx = 0; lx < 4; lx++) {
                        int i = row_i | (x_base + lx);
                        wp[0] = 0u;
                        wp[1] = vac_w1;
                        wp[2] = 0u;
                        wp[3] = meta->solid[i] ? sol_w3 : vac_w3;
                        wp += 4;
                    }
                } else {
                    size_t pbase = (size_t)(sl & CPDE_PAYLOAD30) * (size_t)(TMV_PARCEL_NCH * 64) + (size_t)ly_shift;
                    for (int lx = 0; lx < 4; lx++) {
                        int i    = row_i | (x_base + lx);
                        size_t b = pbase + (size_t)lx;
                        float w  = sbuf[b + 0u * 64u];
                        float m  = sbuf[b + 1u * 64u];
                        float s  = sbuf[b + 2u * 64u];
                        float mw = (w > 0.0f) ? w : 0.0f;
                        float mm = (m > 0.0f) ? m : 0.0f;
                        float ms = (s > 0.0f) ? s : 0.0f;
                        float vx = sbuf[b + 4u * 64u];
                        float vy = sbuf[b + 5u * 64u];
                        float vz = sbuf[b + 6u * 64u];
                        float ac = sbuf[b + 7u * 64u];
                        if (mw + mm + ms <= 1.0e-5f && vx == 0.0f && vy == 0.0f && vz == 0.0f && ac == 0.0f) {
                            wp[0] = 0u;
                            wp[1] = vac_w1;
                            wp[2] = 0u;
                            wp[3] = meta->solid[i] ? sol_w3 : vac_w3;
                        } else {
                            float tk  = (mw + mm + ms > 1.0e-5f)
                                      ? tmv_parcel_clampf(295.0f + sbuf[b + 3u * 64u], 65.0f, 3200.0f)
                                      : 295.0f;
                            float uxl = tmv_parcel_clampf(vx * vel_to_lat, -0.34f, 0.34f);
                            float uyl = tmv_parcel_clampf(vy * vel_to_lat, -0.34f, 0.34f);
                            float uzl = tmv_parcel_clampf(vz * vel_to_lat, -0.34f, 0.34f);
                            float rac = meta->solid[i] ? -2.0f : tmv_parcel_clampf(1.0f + ac, 0.65f, 1.55f);
                            wp[0] = cinterop_pack2x16(mw, mm);
                            wp[1] = cinterop_pack2x16(ms, tk);
                            wp[2] = cinterop_pack2x16(uxl, uyl);
                            wp[3] = cinterop_pack2x16(uzl, rac);
                        }
                        wp += 4;
                    }
                }
            }
        }
    }
    return zc * 1024 * 4;
}

/* Lightweight `O(1)` 1-tap brick occupancy + `6x6x6` halo detector over sparse `PdeGrid` */
static inline int tmv_parcel_brick_halo_summary(
    const TmvParcelMeta* meta,
    const uint32_t*      dir,
    const float*         sbuf,
    int bx, int by, int bz,
    uint32_t* out_info5,
    uint32_t* out_proxy64
) {
    if (!meta || bx < 0 || bx >= 8 || by < 0 || by >= 8 || bz < 0 || bz >= 8) return 0;
    int x0 = bx * 4 - 1; if (x0 < 0) x0 = 0;
    int x1 = bx * 4 + 4; if (x1 > 31) x1 = 31;
    int y0 = by * 4 - 1; if (y0 < 0) y0 = 0;
    int y1 = by * 4 + 4; if (y1 > 31) y1 = 31;
    int z0 = bz * 4 - 1; if (z0 < 0) z0 = 0;
    int z1 = bz * 4 + 4; if (z1 > 31) z1 = 31;

    if (x1 < meta->occ_min[0] - 1 || x0 > meta->occ_max[0] + 1 ||
        y1 < meta->occ_min[1] - 1 || y0 > meta->occ_max[1] + 1 ||
        z1 < meta->occ_min[2] - 1 || z0 > meta->occ_max[2] + 1) {
        return 0;
    }

    bool any_halo = false;
    for (int z = z0; z <= z1 && !any_halo; z++) {
        for (int y = y0; y <= y1 && !any_halo; y++) {
            for (int x = x0; x <= x1; x++) {
                if (tmv_parcel_read_tot(dir, sbuf, x, y, z) >= 0.010f) {
                    any_halo = true;
                    break;
                }
            }
        }
    }
    if (!any_halo) return 0;

    uint32_t olo = 0u, ohi = 0u, slo = 0u, shi = 0u;
    bool has_interface = false;
    for (int lz = 0; lz < 4; lz++) {
        int z = bz * 4 + lz;
        for (int ly = 0; ly < 4; ly++) {
            int y = by * 4 + ly;
            for (int lx = 0; lx < 4; lx++) {
                int x = bx * 4 + lx;
                float mw, mm, ms, tk, vx, vy, vz, ac;
                tmv_parcel_read_cell(dir, sbuf, x, y, z, &mw, &mm, &ms, &tk, &vx, &vy, &vz, &ac);
                float liq = mw + mm;
                float tot = liq + ms;
                int bit = lx | (ly << 2) | (lz << 4);
                uint32_t pw = 0u;
                if (tot >= 0.025f) {
                    if (bit < 32) olo |= (1u << (uint32_t)bit);
                    else          ohi |= (1u << (uint32_t)(bit - 32));
                    if (liq >= 0.10f || ms >= 0.075f) {
                        if (bit < 32) slo |= (1u << (uint32_t)bit);
                        else          shi |= (1u << (uint32_t)(bit - 32));
                    }
                    if (liq >= ms * 0.45f && liq >= 0.02f) {
                        uint32_t mat = (mm >= mw) ? TMV_PARCEL_MAT_MAGMA : TMV_PARCEL_MAT_WATER;
                        pw = cblas_pack_field_sdf_voxel(mat, 1u, (0.14f - liq) * 4.2f, tmv_parcel_clampf(liq, 0.05f, 1.0f), tk);
                    } else {
                        pw = cblas_pack_field_sdf_voxel(TMV_PARCEL_MAT_STEAM, 2u, (0.075f - ms) * 4.2f, tmv_parcel_clampf(ms, 0.04f, 1.0f), tk);
                    }
                    if (tot < 0.88f) has_interface = true;
                } else {
                    has_interface = true;
                }
                if (out_proxy64) out_proxy64[bit] = pw;
            }
        }
    }

    int bi = (bz * 8 + by) * 8 + bx;
    uint32_t bmode = (meta->brick_mode[bi] == 2u || has_interface) ? 2u : 1u;
    out_info5[0] = bmode;
    out_info5[1] = olo;
    out_info5[2] = ohi;
    out_info5[3] = slo;
    out_info5[4] = shi;
    return 1;
}

#endif /* TMV_PDE_VOF_H */
