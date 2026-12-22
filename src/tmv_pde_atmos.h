#ifndef TMV_PDE_ATMOS_H
#define TMV_PDE_ATMOS_H

/* ============================================================================
 * tmblas_voxels / src/tmv_pde_atmos.h
 * Sparse `4x4x4` `AwakeBrick64` + `FOLD_BIT` `carp-pde` Atmospheric Coupling,
 * 6-DOF Cut-Face Pressure Wrench, LUT Wall Rupture & `f16x2` GPU Volume Packer.
 *
 * Zero stored pressure buffer:
 *   Ideal-gas pressure `P = rho * R_GAS * temp` is derived 100% inline from
 *   `PdeGrid` channel `0` (`rho`, mol/m^3) and channel `4` (`temp`, K)!
 *
 * `TmvAtmosPde` 12-Channel Layout in `PdeGrid` (`32^3`, `bdim = 8`):
 *   ch  0: `rho`     — Total molar density `mol/m^3` (`N2 + O2 + Steam + Plasma + CO2 + Tritium + Frezon`)
 *   ch  1: `o2`      — `O2` molar density `mol/m^3` (`>= 0`)
 *   ch  2: `steam`   — Conserved `H2O` Water Vapor molar density `mol/m^3` (`>= 0`)
 *   ch  3: `plasma`  — `SS13 Purple Plasma` molar density `mol/m^3` (`>= 0`)
 *   ch  4: `temp`    — Temperature `K` (`0.0` in outer vacuum)
 *   ch  5: `vx`      — Velocity X (`m/s`)
 *   ch  6: `vy`      — Velocity Y (`m/s`)
 *   ch  7: `vz`      — Velocity Z (`m/s`)
 *   ch  8: `soot`    — Pyrogenic carbon soot aerosol concentration (`>= 0`)
 *   ch  9: `co2`     — `CO2` molar density `mol/m^3` (`>= 0`, combustion exhaust & fire suppressant)
 *   ch 10: `tritium` — `SS13 Tritium` hyper-fuel molar density `mol/m^3` (`>= 0`)
 *   ch 11: `frezon`  — `SS13 Frezon` endothermic cryo gas molar density `mol/m^3` (`>= 0`)
 * ============================================================================ */

#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <string.h>
#include "../../carp-blas/blas_bits.h"
#include "../../carp-pde/pde_runtime.h"

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define TMV_PATM_R_GAS   8.3144626f
#define TMV_PATM_GAMMA   1.40f
#define TMV_PATM_MAX_DYN 64
#define TMV_PATM_NCH     12u
#define TMV_PATM_STRIDE  (TMV_PATM_NCH * 64u)

/* Unified 3-Phase `BlasVoxel` Gas Material Palette (`phase == 2u` in bits `28..29`) */
#define TMV_MAT_GAS_STEAM       11u
#define TMV_MAT_GAS_AIR         12u
#define TMV_MAT_GAS_PLASMA      13u
#define TMV_MAT_GAS_SOOT        14u
#define TMV_MAT_GAS_ARC         15u
#define TMV_MAT_GAS_SMOKE_STEAM 16u
#define TMV_MAT_GAS_CO2         17u
#define TMV_MAT_GAS_TRITIUM     18u
#define TMV_MAT_GAS_FREZON      23u

static inline int tmv_patm_idx(int x, int y, int z) {
    return ((z << 5) | y) << 5 | x;
}

static inline float tmv_patm_spec_mass(int s) {
    switch (s) {
        case 0:  return 0.0280134f; /* N2 / exhaust */
        case 1:  return 0.0319988f; /* O2 */
        case 2:  return 0.0180153f; /* Steam H2O */
        case 3:  return (3.0f * 0.0280134f - 2.0f * 0.0319988f); /* Stoichiometric Plasma */
        case 4:  return 0.0440095f; /* CO2 */
        case 5:  return 0.0060321f; /* Tritium (^3H_2) */
        case 7:  return 0.0520240f; /* SS13 Frezon cryo gas */
        default: return 0.0280134f;
    }
}

/* Read channel `ch` of `(vx, vy, vz)` directly from `PdeGrid` (`0.0f` in vacuum/solid, `fold_pal` in `CPDE_STATE_FOLD_TAG`) */
static inline float tmv_patm_read_ch(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    int ch, int vx, int vy, int vz
) {
    if (vx < 0 || vx >= 32 || vy < 0 || vy >= 32 || vz < 0 || vz >= 32) return 0.0f;
    int bi = ((vz >> 2) * 8 + (vy >> 2)) * 8 + (vx >> 2);
    uint32_t sl = dir[bi];
    if (sl == 0u) return 0.0f;
    if ((sl & CPDE_FOLD_BIT) != 0u) {
        uint32_t pay = sl & CPDE_PAYLOAD30;
        if (fold_pal && (pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG) {
            return fold_pal[(size_t)(pay & 0x3Fu) * TMV_PATM_NCH + (size_t)ch];
        }
        return 0.0f;
    }
    uint32_t pid = sl & CPDE_PAYLOAD30;
    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
    if (cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit)) return 0.0f;
    return src_f[((size_t)pid * TMV_PATM_NCH + (size_t)ch) * 64u + (size_t)bit];
}

/* Derived inline ideal-gas pressure `P = rho * R_GAS * temp` (Pa) with ZERO pressure array! */
static inline float tmv_patm_eval_pres_pa(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    int vx, int vy, int vz
) {
    float rho = tmv_patm_read_ch(dir, headers, src_f, fold_pal, 0, vx, vy, vz);
    float tk  = tmv_patm_read_ch(dir, headers, src_f, fold_pal, 4, vx, vy, vz);
    return (rho > 1.0e-6f && tk > 0.0f) ? (rho * TMV_PATM_R_GAS * tk) : 0.0f;
}

static inline float tmv_patm_eval_mass_rho(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    int vx, int vy, int vz
) {
    float rho = tmv_patm_read_ch(dir, headers, src_f, fold_pal, 0, vx, vy, vz);
    if (rho <= 1.0e-6f) return 0.0f;
    float co2  = fmaxf(0.0f, tmv_patm_read_ch(dir, headers, src_f, fold_pal, 1,  vx, vy, vz));
    float cst  = fmaxf(0.0f, tmv_patm_read_ch(dir, headers, src_f, fold_pal, 2,  vx, vy, vz));
    float cpl  = fmaxf(0.0f, tmv_patm_read_ch(dir, headers, src_f, fold_pal, 3,  vx, vy, vz));
    float cco2 = fmaxf(0.0f, tmv_patm_read_ch(dir, headers, src_f, fold_pal, 9,  vx, vy, vz));
    float ctr  = fmaxf(0.0f, tmv_patm_read_ch(dir, headers, src_f, fold_pal, 10, vx, vy, vz));
    float cfrz = fmaxf(0.0f, tmv_patm_read_ch(dir, headers, src_f, fold_pal, 11, vx, vy, vz));
    float cn2  = fmaxf(0.0f, rho - (co2 + cst + cpl + cco2 + ctr + cfrz));
    return tmv_patm_spec_mass(0) * cn2
         + tmv_patm_spec_mass(1) * co2
         + tmv_patm_spec_mass(2) * cst
         + tmv_patm_spec_mass(3) * cpl
         + tmv_patm_spec_mass(4) * cco2
         + tmv_patm_spec_mass(5) * ctr
         + tmv_patm_spec_mass(7) * cfrz;
}

/* Extract `64`-bit `(lo32, hi32)` solid mask + uniform fold material + breach-adjacent-to-gas wake flag
 * + open-narrowband-SDF flag for `4x4x4` brick `(bx, by, bz)`
 * (`out_info5 = [(int)lo32, (int)hi32, uniform_mat_or_first_mat, breach_woke, has_open_sdf]`) */
static inline void tmv_patm_extract_brick_mask_c(
    const uint8_t* prev_solid, const uint8_t* next_solid, const uint8_t* next_mat, const uint8_t* next_sdf,
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    int bx, int by, int bz, int* out_info5
) {
    uint32_t lo = 0u, hi = 0u;
    int first_mat = -1;
    bool uniform_mat = true;
    int breach_woke = 0;
    int has_open_sdf = 0;

    static const int dx6[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy6[6] = {0, 0, -1, 1, 0, 0};
    static const int dz6[6] = {0, 0, 0, 0, -1, 1};

    for (int lz = 0; lz < 4; lz++) {
        int vz = bz * 4 + lz;
        for (int ly = 0; ly < 4; ly++) {
            int vy = by * 4 + ly;
            for (int lx = 0; lx < 4; lx++) {
                int vx = bx * 4 + lx;
                int id = tmv_patm_idx(vx, vy, vz);
                int bit = cpde_local_bit(lx, ly, lz);
                uint8_t ns = next_solid[id];
                uint8_t ps = prev_solid[id];
                if (ns != 0u) {
                    if (bit < 32) lo |= (1u << (uint32_t)bit);
                    else          hi |= (1u << (uint32_t)(bit - 32));
                    int m = (int)next_mat[id];
                    if (m <= 0) m = 1;
                    if (first_mat < 0) first_mat = m;
                    else if (first_mat != m) uniform_mat = false;
                } else if (next_sdf && next_sdf[id] != 0u) {
                    has_open_sdf = 1;
                }
                if (ns != ps) {
                    /* If a solid bulkhead voxel opened OR closed next to gas (`P > 5 Pa`), wake the PDE! */
                    if (tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, vx, vy, vz) > 5.0f) breach_woke = 1;
                    for (int d = 0; d < 6 && !breach_woke; d++) {
                        if (tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, vx + dx6[d], vy + dy6[d], vz + dz6[d]) > 5.0f)
                            breach_woke = 1;
                    }
                }
            }
        }
    }
    if (first_mat < 0) first_mat = 1;
    out_info5[0] = (int)lo;
    out_info5[1] = (int)hi;
    out_info5[2] = uniform_mat ? first_mat : (-first_mat);
    out_info5[3] = breach_woke;
    out_info5[4] = has_open_sdf;
}

/* Sync per-voxel material IDs & smooth sub-voxel `sdf_q8` into an unfolded `PdeGrid` brick slot `pid` */
static inline void tmv_patm_sync_brick_mats_c(
    uint32_t* headers, uint8_t* mat_pool, uint8_t* sdf_pool,
    const uint8_t* next_solid, const uint8_t* next_mat, const uint8_t* next_sdf,
    int pid, int bx, int by, int bz
) {
    if (pid <= 0) return;
    size_t mbase = (size_t)pid * 64u;
    uint32_t* h8 = headers ? &headers[(size_t)pid * 8u] : NULL;
    uint32_t occ_lo = h8 ? h8[0] : 0u;
    uint32_t occ_hi = h8 ? h8[1] : 0u;
    for (int lz = 0; lz < 4; lz++) {
        for (int ly = 0; ly < 4; ly++) {
            for (int lx = 0; lx < 4; lx++) {
                int id  = tmv_patm_idx(bx * 4 + lx, by * 4 + ly, bz * 4 + lz);
                int bit = cpde_local_bit(lx, ly, lz);
                uint8_t ns = next_solid[id];
                uint8_t sq = next_sdf ? next_sdf[id] : 0u;
                mat_pool[mbase + (size_t)bit] = (ns != 0u) ? next_mat[id] : 0u;
                if (sdf_pool) sdf_pool[mbase + (size_t)bit] = sq;
                if (ns != 0u || sq != 0u) {
                    if (bit < 32) occ_lo |= (1u << (uint32_t)bit);
                    else          occ_hi |= (1u << (uint32_t)(bit - 32));
                }
            }
        }
    }
    if (h8) {
        h8[0] = occ_lo;
        h8[1] = occ_hi;
    }
}

/* BFS flood-fill cavity finder inside `solid[id] == 0` up to `max_rad` (uses caller's `vis_u8[32768]` & `queue_i32[32768]` -> 0 stack/heap allocs!) */
static inline int tmv_patm_bfs_cavity_c(
    const uint8_t* solid, uint8_t* vis_u8, int* queue_i32,
    int sx, int sy, int sz, double max_rad
) {
    if (sx < 1 || sx > 30 || sy < 1 || sy > 30 || sz < 1 || sz > 30) return 0;
    int sx0 = sx, sy0 = sy, sz0 = sz;
    int seed = tmv_patm_idx(sx, sy, sz);
    if (solid[seed] != 0u) {
        int found = -1;
        int r_lim = (int)floor(max_rad - 1.5);
        if (r_lim < 3) r_lim = 3;
        if (r_lim > 9) r_lim = 9;
        for (int r = 1; r <= r_lim && found < 0; r++) {
            int r2_cap = r * r + 1;
            for (int dz = -r; dz <= r && found < 0; dz++) {
                for (int dy = -r; dy <= r && found < 0; dy++) {
                    for (int dx = -r; dx <= r && found < 0; dx++) {
                        if (dx * dx + dy * dy + dz * dz > r2_cap) continue;
                        int nx = sx0 + dx, ny = sy0 + dy, nz = sz0 + dz;
                        if (nx >= 1 && nx <= 30 && ny >= 1 && ny <= 30 && nz >= 1 && nz <= 30) {
                            int tid = tmv_patm_idx(nx, ny, nz);
                            if (solid[tid] == 0u) found = tid;
                        }
                    }
                }
            }
        }
        if (found < 0) return 0;
        seed = found;
    }

    memset(vis_u8, 0, 32768u);
    int qh = 0, qt = 0;
    queue_i32[qt++] = seed;
    vis_u8[seed] = 1u;

    double r2 = max_rad * max_rad;
    static const int dx6[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy6[6] = {0, 0, -1, 1, 0, 0};
    static const int dz6[6] = {0, 0, 0, 0, -1, 1};

    while (qh < qt && qt < 28000) {
        int cur = queue_i32[qh++];
        int cx = cur & 31, cy = (cur >> 5) & 31, cz = (cur >> 10) & 31;
        for (int k = 0; k < 6; k++) {
            int nx = cx + dx6[k], ny = cy + dy6[k], nz = cz + dz6[k];
            if (nx < 1 || nx > 30 || ny < 1 || ny > 30 || nz < 1 || nz > 30) continue;
            double ddx = (double)(nx - sx0), ddy = (double)(ny - sy0), ddz = (double)(nz - sz0);
            if (ddx * ddx + ddy * ddy + ddz * ddz > r2) continue;
            int nid = tmv_patm_idx(nx, ny, nz);
            if (solid[nid] == 0u && vis_u8[nid] == 0u) {
                vis_u8[nid] = 1u;
                queue_i32[qt++] = nid;
            }
        }
    }
    return qt;
}

/* Post-step sparse `AwakeBrick64` pass (`O(n_active * 64)`):
 *   1. Applies open-space `vacuum_rim` edge absorption (`x,y,z in {0, 31}`)
 *   2. Integrates exact cut-face `P = rho * R_GAS * temp` 6-DOF wrenches onto `dyn_owner` bodies
 *   3. Measures `[max_pres_kpa, max_temp_k, max_speed_mps, has_gas, active_fire]` into `out_stats5`! */
static inline void tmv_patm_post_step_c(
    const uint32_t* dir, uint32_t* headers, float* buf_f, const float* fold_pal, const uint8_t* sdf_pool,
    const int* active_bricks, int n_active,
    const uint8_t* dyn_owner, double cell_size, int vacuum_rim,
    float* dyn_force192, float* dyn_torque192, double* out_stats5
) {
    memset(dyn_force192,  0, TMV_PATM_MAX_DYN * 3u * sizeof(float));
    memset(dyn_torque192, 0, TMV_PATM_MAX_DYN * 3u * sizeof(float));

    const float cs   = (cell_size > 1.0e-30) ? (float)cell_size : 1.0f;
    const float area = cs * cs;
    float max_pkpa = 0.0f, max_tk = 0.0f, max_spd = 0.0f;
    int has_gas = 0, active_fire = 0;

    static const int dx6[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy6[6] = {0, 0, -1, 1, 0, 0};
    static const int dz6[6] = {0, 0, 0, 0, -1, 1};

    for (int a = 0; a < n_active; a++) {
        int bi = active_bricks[a];
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        uint32_t* hdr8 = &headers[(size_t)pid * 8u];
        int bz = bi >> 6, by = (bi >> 3) & 7, bx = bi & 7;
        size_t sbase = (size_t)pid * TMV_PATM_STRIDE;
        int brick_live = 0;

        for (int lz = 0; lz < 4; lz++) {
            int vz = bz * 4 + lz;
            for (int ly = 0; ly < 4; ly++) {
                int vy = by * 4 + ly;
                for (int lx = 0; lx < 4; lx++) {
                    int vx  = bx * 4 + lx;
                    int bit = cpde_local_bit(lx, ly, lz);
                    if (cpde_hdr_bit(hdr8, 2, bit)) continue;

                    size_t sb = sbase + (size_t)bit;
                    if (vacuum_rim) {
                        if (vx == 0 || vx == 31 || vy == 0 || vy == 31 || vz == 0 || vz == 31) {
                            float rim_k = (vacuum_rim == 2) ? 0.34f : 0.45f;
                            buf_f[sb + 0u  * 64u] *= rim_k;
                            buf_f[sb + 1u  * 64u] *= rim_k;
                            buf_f[sb + 2u  * 64u] *= rim_k;
                            buf_f[sb + 3u  * 64u] *= rim_k;
                            buf_f[sb + 8u  * 64u] *= rim_k;
                            buf_f[sb + 9u  * 64u] *= rim_k;
                            buf_f[sb + 10u * 64u] *= rim_k;
                            buf_f[sb + 11u * 64u] *= rim_k;
                        } else {
                            float rx = ((float)vx + 0.5f) - 16.0f;
                            float ry = ((float)vy + 0.5f) - 16.0f;
                            float rz = ((float)vz + 0.5f) - 16.0f;
                            float r2c = rx * rx + ry * ry + rz * rz;
                            float r_thr  = (vacuum_rim == 2) ? 11.8f : 13.0f;
                            float r2_thr = r_thr * r_thr;
                            if (r2c > r2_thr) {
                                float rdot = rx * buf_f[sb + 5u * 64u] + ry * buf_f[sb + 6u * 64u] + rz * buf_f[sb + 7u * 64u];
                                if (rdot > 0.0f) {
                                    float sp = fmaxf((vacuum_rim == 2) ? 0.42f : 0.56f, 1.0f - 0.16f * (sqrtf(r2c) - r_thr));
                                    buf_f[sb + 0u  * 64u] *= sp;
                                    buf_f[sb + 1u  * 64u] *= sp;
                                    buf_f[sb + 2u  * 64u] *= sp;
                                    buf_f[sb + 3u  * 64u] *= sp;
                                    buf_f[sb + 8u  * 64u] *= sp;
                                    buf_f[sb + 9u  * 64u] *= sp;
                                    buf_f[sb + 10u * 64u] *= sp;
                                    buf_f[sb + 11u * 64u] *= sp;
                                }
                            }
                        }
                        if (vacuum_rim == 2) {
                            /* Unsealed free-space clouds (`TMV_ATMOS_ANCHOR_FREE`) expand & dissipate smoothly into open vacuum */
                            float p_open = buf_f[sb + 0u * 64u] * TMV_PATM_R_GAS * fmaxf(2.7f, buf_f[sb + 4u * 64u]);
                            if (p_open < 24000.0f) {
                                float vd = (p_open < 4000.0f) ? 0.968f : 0.986f;
                                buf_f[sb + 0u  * 64u] *= vd;
                                buf_f[sb + 1u  * 64u] *= vd;
                                buf_f[sb + 2u  * 64u] *= vd;
                                buf_f[sb + 3u  * 64u] *= vd;
                                buf_f[sb + 8u  * 64u] *= vd;
                                buf_f[sb + 9u  * 64u] *= vd;
                                buf_f[sb + 10u * 64u] *= vd;
                                buf_f[sb + 11u * 64u] *= vd;
                                if (buf_f[sb + 4u * 64u] > 295.0f) {
                                    buf_f[sb + 4u * 64u] = 295.0f + (buf_f[sb + 4u * 64u] - 295.0f) * 0.992f;
                                }
                            }
                        }
                        if (buf_f[sb + 0u * 64u] < 1.0e-4f) {
                            for (size_t c = 0; c < TMV_PATM_NCH; c++) buf_f[sb + c * 64u] = 0.0f;
                        }
                    }

                    float rho = buf_f[sb + 0u * 64u];
                    float tk  = buf_f[sb + 4u * 64u];
                    float ux  = buf_f[sb + 5u * 64u];
                    float uy  = buf_f[sb + 6u * 64u];
                    float uz  = buf_f[sb + 7u * 64u];
                    if (!isfinite(rho) || !isfinite(tk) || !isfinite(ux) || !isfinite(uy) || !isfinite(uz)) {
                        for (size_t c = 0; c < TMV_PATM_NCH; c++) buf_f[sb + c * 64u] = 0.0f;
                        continue;
                    }
                    if (rho <= 8.0e-3f) {
                        for (size_t c = 0; c < TMV_PATM_NCH; c++) buf_f[sb + c * 64u] = 0.0f;
                        continue;
                    }
                    buf_f[sb + 1u  * 64u] = fminf(rho, fmaxf(0.0f, isfinite(buf_f[sb + 1u  * 64u]) ? buf_f[sb + 1u  * 64u] : 0.0f));
                    buf_f[sb + 2u  * 64u] = fminf(rho, fmaxf(0.0f, isfinite(buf_f[sb + 2u  * 64u]) ? buf_f[sb + 2u  * 64u] : 0.0f));
                    buf_f[sb + 3u  * 64u] = fminf(rho, fmaxf(0.0f, isfinite(buf_f[sb + 3u  * 64u]) ? buf_f[sb + 3u  * 64u] : 0.0f));
                    buf_f[sb + 8u  * 64u] = fminf(5000.0f, fmaxf(0.0f, isfinite(buf_f[sb + 8u  * 64u]) ? buf_f[sb + 8u  * 64u] : 0.0f));
                    buf_f[sb + 9u  * 64u] = fminf(rho, fmaxf(0.0f, isfinite(buf_f[sb + 9u  * 64u]) ? buf_f[sb + 9u  * 64u] : 0.0f));
                    buf_f[sb + 10u * 64u] = fminf(rho, fmaxf(0.0f, isfinite(buf_f[sb + 10u * 64u]) ? buf_f[sb + 10u * 64u] : 0.0f));
                    buf_f[sb + 11u * 64u] = fminf(rho, fmaxf(0.0f, isfinite(buf_f[sb + 11u * 64u]) ? buf_f[sb + 11u * 64u] : 0.0f));
                    float co2  = buf_f[sb + 1u  * 64u];
                    float cpl  = buf_f[sb + 3u  * 64u];
                    float ctr  = buf_f[sb + 10u * 64u];
                    float cfrz = buf_f[sb + 11u * 64u];

                    float p_pa  = rho * TMV_PATM_R_GAS * tk;
                    float p_kpa = 0.001f * p_pa;
                    float spd   = sqrtf(ux * ux + uy * uy + uz * uz);

                    if (p_pa > 5.0f) { has_gas = 1; brick_live = 1; }
                    if (p_kpa > max_pkpa) max_pkpa = p_kpa;
                    if (tk > max_tk)      max_tk   = tk;
                    if (spd > max_spd)    max_spd  = spd;
                    if ((tk > 535.0f && cpl > 0.02f && co2 > 0.02f) ||
                        (tk > 1080.0f && ctr > 0.01f && co2 > 0.01f) ||
                        (tk > 82.0f && cfrz > 0.02f && (rho - cpl - ctr - cfrz) > 0.02f)) active_fire = 1;

                    if (p_pa > 10.0f && vx >= 1 && vx <= 30 && vy >= 1 && vy <= 30 && vz >= 1 && vz <= 30) {
                        int id_me = tmv_patm_idx(vx, vy, vz);
                        uint8_t own_me = dyn_owner[id_me];
                        uint8_t sq_me  = sdf_pool ? sdf_pool[(size_t)pid * 64u + (size_t)bit] : 0u;
                        float   d_me   = cpde_decode_sdf_vox(sq_me, 0u);
                        for (int k = 0; k < 6; k++) {
                            int nvx = vx + dx6[k], nvy = vy + dy6[k], nvz = vz + dz6[k];
                            int nid = tmv_patm_idx(nvx, nvy, nvz);
                            uint8_t n_sol = 0u;
                            float   n_dv  = 1.0f;
                            cpde_voxel_sol_sdf_global(dir, headers, sdf_pool, 8, 2, nvx, nvy, nvz, &n_sol, &n_dv);
                            float blocked = 1.0f - cpde_cut_aperture(0u, d_me, n_sol, n_dv);
                            if (blocked <= 1.0e-6f) continue;
                            uint8_t own_n = dyn_owner[nid];
                            uint8_t own   = (n_sol != 0u)
                                          ? own_n
                                          : ((own_n > 0u) ? own_n : ((n_dv >= 0.49f) ? own_me : 0u));
                            if (own > 0u && own <= TMV_PATM_MAX_DYN) {
                                int di = (int)own - 1;
                                float fmag = p_pa * area * blocked;
                                float dfx  = fmag * (float)dx6[k];
                                float dfy  = fmag * (float)dy6[k];
                                float dfz  = fmag * (float)dz6[k];
                                float rx   = ((float)vx + 0.5f + 0.5f * (float)dx6[k] - 16.0f) * cs;
                                float ry   = ((float)vy + 0.5f + 0.5f * (float)dy6[k] - 16.0f) * cs;
                                float rz   = ((float)vz + 0.5f + 0.5f * (float)dz6[k] - 16.0f) * cs;
                                dyn_force192[di * 3 + 0] += dfx;
                                dyn_force192[di * 3 + 1] += dfy;
                                dyn_force192[di * 3 + 2] += dfz;
                                dyn_torque192[di * 3 + 0] += (ry * dfz - rz * dfy);
                                dyn_torque192[di * 3 + 1] += (rz * dfx - rx * dfz);
                                dyn_torque192[di * 3 + 2] += (rx * dfy - ry * dfx);
                            }
                        }
                    }
                }
            }
        }
        /* Immediately clear awake mask on evacuated vacuum bricks so dead 0-density bricks don't drag into the next frame! */
        if (!brick_live) {
            hdr8[4] = 0u;
            hdr8[5] = 0u;
        }
    }

    if (fold_pal) {
        for (int bi = 0; bi < 512; bi++) {
            uint32_t sl = dir[bi];
            if ((sl & CPDE_FOLD_BIT) == 0u) continue;
            uint32_t pay = sl & CPDE_PAYLOAD30;
            if ((pay & CPDE_FOLD_TAG_MASK) != CPDE_STATE_FOLD_TAG) continue;
            const float* fp = &fold_pal[(size_t)(pay & 0x3Fu) * TMV_PATM_NCH];
            float rho = fp[0], co2 = fp[1], cpl = fp[3], tk = fp[4];
            float ux  = fp[5], uy  = fp[6], uz  = fp[7], ctr = fp[10], cfrz = fp[11];
            if (!isfinite(rho) || rho <= 8.0e-3f || !isfinite(tk)) continue;
            float p_pa  = rho * TMV_PATM_R_GAS * tk;
            float p_kpa = 0.001f * p_pa;
            float spd   = sqrtf(ux * ux + uy * uy + uz * uz);
            if (p_pa > 5.0f) has_gas = 1;
            if (p_kpa > max_pkpa) max_pkpa = p_kpa;
            if (tk > max_tk)      max_tk   = tk;
            if (spd > max_spd)    max_spd  = spd;
            if ((tk > 535.0f && cpl > 0.02f && co2 > 0.02f) ||
                (tk > 1080.0f && ctr > 0.01f && co2 > 0.01f) ||
                (tk > 82.0f && cfrz > 0.02f && (rho - cpl - ctr - cfrz) > 0.02f)) active_fire = 1;
        }
    }

    for (int i = 0; i < TMV_PATM_MAX_DYN * 3; i++) {
        if (!isfinite(dyn_force192[i]))  dyn_force192[i]  = 0.0f;
        if (!isfinite(dyn_torque192[i])) dyn_torque192[i] = 0.0f;
    }

    out_stats5[0] = isfinite(max_pkpa) ? (double)max_pkpa : 0.0;
    out_stats5[1] = isfinite(max_tk)   ? (double)max_tk   : 2.7;
    out_stats5[2] = isfinite(max_spd)  ? (double)max_spd  : 0.0;
    out_stats5[3] = (double)has_gas;
    out_stats5[4] = (double)active_fire;
}

/* Scan telemetry (`max_pres_kpa`, `max_temp_k`, `max_speed_mps`, `has_gas`) including `CPDE_STATE_FOLD_TAG` folded rooms! */
static inline void tmv_patm_scan_stats_c(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    double* out_stats4
) {
    float max_pkpa = 0.0f, max_tk = 0.0f, max_spd = 0.0f;
    int has_gas = 0;
    for (int bi = 0; bi < 512; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u) continue;
        if ((sl & CPDE_FOLD_BIT) != 0u) {
            uint32_t pay = sl & CPDE_PAYLOAD30;
            if (fold_pal && (pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG) {
                const float* fp = &fold_pal[(size_t)(pay & 0x3Fu) * TMV_PATM_NCH];
                float rho = fp[0], tk = fp[4], ux = fp[5], uy = fp[6], uz = fp[7];
                if (isfinite(rho) && rho > 1.0e-5f && isfinite(tk)) {
                    float p_pa  = rho * TMV_PATM_R_GAS * tk;
                    float p_kpa = 0.001f * p_pa;
                    float spd   = sqrtf(ux * ux + uy * uy + uz * uz);
                    if (p_pa > 5.0f) has_gas = 1;
                    if (p_kpa > max_pkpa) max_pkpa = p_kpa;
                    if (tk > max_tk)      max_tk   = tk;
                    if (spd > max_spd)    max_spd  = spd;
                }
            }
            continue;
        }
        uint32_t pid = sl & CPDE_PAYLOAD30;
        const uint32_t* hdr8 = &headers[(size_t)pid * 8u];
        size_t sbase = (size_t)pid * TMV_PATM_STRIDE;
        for (int bit = 0; bit < 64; bit++) {
            if (cpde_hdr_bit(hdr8, 2, bit)) continue;
            float rho = src_f[sbase + 0u * 64u + (size_t)bit];
            if (!isfinite(rho) || rho <= 1.0e-5f) continue;
            float tk  = src_f[sbase + 4u * 64u + (size_t)bit];
            float ux  = src_f[sbase + 5u * 64u + (size_t)bit];
            float uy  = src_f[sbase + 6u * 64u + (size_t)bit];
            float uz  = src_f[sbase + 7u * 64u + (size_t)bit];
            if (!isfinite(tk) || !isfinite(ux) || !isfinite(uy) || !isfinite(uz)) continue;
            float p_pa  = rho * TMV_PATM_R_GAS * tk;
            float p_kpa = 0.001f * p_pa;
            float spd   = sqrtf(ux * ux + uy * uy + uz * uz);
            if (p_pa > 5.0f) has_gas = 1;
            if (p_kpa > max_pkpa) max_pkpa = p_kpa;
            if (tk > max_tk)      max_tk   = tk;
            if (spd > max_spd)    max_spd  = spd;
        }
    }
    out_stats4[0] = (double)max_pkpa;
    out_stats4[1] = (double)max_tk;
    out_stats4[2] = (double)max_spd;
    out_stats4[3] = (double)has_gas;
}

/* LUT-Weighted Composite Laminate Overpressure Wall Rupture (`(P_in - P_out) / sum(tensile_scale) >= rupture_kpa`)
 * evaluating `P = rho * R_GAS * temp` directly on `PdeGrid`! */
static inline int tmv_patm_find_rupture_lut_c(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    const uint8_t* mat_pool, const float* mat_lut,
    double max_pres_kpa, double rupture_kpa, double* out7
) {
    for (int i = 0; i < 7; i++) out7[i] = 0.0;
    float p_thresh   = (float)rupture_kpa * 1000.0f;
    float p_min_scan = 0.10f * p_thresh;
    if ((float)max_pres_kpa * 1000.0f < p_min_scan) return 0;

    float best_stress = 0.0f;
    int   found       = 0;
    static const int dx6[6] = {1, -1, 0, 0, 0, 0};
    static const int dy6[6] = {0, 0, 1, -1, 0, 0};
    static const int dz6[6] = {0, 0, 0, 0, 1, -1};

    for (int z = 3; z <= 28; z++) {
        for (int y = 3; y <= 28; y++) {
            for (int x = 3; x <= 28; x++) {
                if (cpde_is_voxel_solid_global(dir, headers, 8, 2, x, y, z)) continue;
                float p_in = tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, x, y, z);
                if (p_in < p_min_scan) continue;

                for (int k = 0; k < 6; k++) {
                    int wx1 = x + dx6[k], wy1 = y + dy6[k], wz1 = z + dz6[k];
                    if (!cpde_is_voxel_solid_global(dir, headers, 8, 2, wx1, wy1, wz1)) continue;

                    float eff_tensile = 0.0f;
                    for (int th = 2; th <= 4; th++) {
                        int swx = x + (th - 1) * dx6[k], swy = y + (th - 1) * dy6[k], swz = z + (th - 1) * dz6[k];
                        if (!cpde_is_voxel_solid_global(dir, headers, 8, 2, swx, swy, swz)) break;
                        int mid = cpde_get_voxel_mat_global(dir, mat_pool, 8, 2, swx, swy, swz) & 255;
                        eff_tensile += mat_lut ? fmaxf(0.10f, mat_lut[mid * 4 + 2]) : 1.0f;

                        int ox = x + th * dx6[k], oy = y + th * dy6[k], oz = z + th * dz6[k];
                        if (ox < 0 || ox > 31 || oy < 0 || oy > 31 || oz < 0 || oz > 31) continue;
                        if (!cpde_is_voxel_solid_global(dir, headers, 8, 2, ox, oy, oz)) {
                            float p_out = tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, ox, oy, oz);
                            if (p_out < 45000.0f) {
                                float stress = (p_in - p_out) / fmaxf(0.10f, eff_tensile);
                                if (stress >= p_thresh && stress > best_stress) {
                                    best_stress = stress;
                                    found   = 1;
                                    out7[0] = (double)wx1 + 0.5 * (double)(th - 2) * (double)dx6[k] + 0.5;
                                    out7[1] = (double)wy1 + 0.5 * (double)(th - 2) * (double)dy6[k] + 0.5;
                                    out7[2] = (double)wz1 + 0.5 * (double)(th - 2) * (double)dz6[k] + 0.5;
                                    out7[3] = (double)dx6[k];
                                    out7[4] = (double)dy6[k];
                                    out7[5] = (double)dz6[k];
                                    out7[6] = 0.001 * (double)stress;
                                }
                                break;
                            }
                        }
                    }
                }
            }
        }
    }
    return found;
}

/* Sample Aerodynamic Drag + Pressure-Gradient Buoyancy (`-\nabla(rho * R * T)`) directly from `PdeGrid`! */
static inline void tmv_patm_sample_aero_c(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    const uint8_t* solid_kind, double cell_size,
    double gx, double gy, double gz,
    double vx, double vy, double vz,
    double body_rad_world, double* out6
) {
    for (int i = 0; i < 6; i++) out6[i] = 0.0;
    if (gx < 1.5 || gx > 30.5 || gy < 1.5 || gy > 30.5 || gz < 1.5 || gz > 30.5) return;

    int ix = (int)floor(gx), iy = (int)floor(gy), iz = (int)floor(gz);
    if (ix < 1) ix = 1; if (ix > 29) ix = 29;
    if (iy < 1) iy = 1; if (iy > 29) iy = 29;
    if (iz < 1) iz = 1; if (iz > 29) iz = 29;
    int id = tmv_patm_idx(ix, iy, iz);
    if (solid_kind[id] == 1u) return;

    float cs   = (cell_size > 1.0e-30) ? (float)cell_size : 1.0f;
    float r_b  = (float)body_rad_world;
    float area = (float)M_PI * r_b * r_b;
    float vol  = 1.3333333f * area * r_b;

    if (solid_kind[id] == 2u) {
        /* Dynamic 6-DOF body occupies `id`: `dyn_force` already integrated cut-face `-\oint P n dA`,
         * so average wind velocity & density across adjacent open gas cells for Venturi aerodynamic drag! */
        static const int dx6[6] = {-1, 1, 0, 0, 0, 0};
        static const int dy6[6] = {0, 0, -1, 1, 0, 0};
        static const int dz6[6] = {0, 0, 0, 0, -1, 1};
        float sum_p = 0.0f, sum_t = 0.0f, sum_rho = 0.0f;
        float sum_ux = 0.0f, sum_uy = 0.0f, sum_uz = 0.0f;
        int n_op = 0;
        for (int k = 0; k < 6; k++) {
            int nx = ix + dx6[k], ny = iy + dy6[k], nz = iz + dz6[k];
            int nid = tmv_patm_idx(nx, ny, nz);
            float pn = tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, nx, ny, nz);
            if (solid_kind[nid] == 0u && pn > 5.0f) {
                n_op++;
                sum_p   += pn;
                sum_t   += tmv_patm_read_ch(dir, headers, src_f, fold_pal, 4, nx, ny, nz);
                sum_rho += tmv_patm_eval_mass_rho(dir, headers, src_f, fold_pal, nx, ny, nz);
                sum_ux  += tmv_patm_read_ch(dir, headers, src_f, fold_pal, 5, nx, ny, nz);
                sum_uy  += tmv_patm_read_ch(dir, headers, src_f, fold_pal, 6, nx, ny, nz);
                sum_uz  += tmv_patm_read_ch(dir, headers, src_f, fold_pal, 7, nx, ny, nz);
            }
        }
        if (n_op == 0) return;
        float inv_n = 1.0f / (float)n_op;
        float mrho = sum_rho * inv_n;
        float ux = sum_ux * inv_n, uy = sum_uy * inv_n, uz = sum_uz * inv_n;
        float rvx = ux - (float)vx, rvy = uy - (float)vy, rvz = uz - (float)vz;
        float rspd = sqrtf(rvx * rvx + rvy * rvy + rvz * rvz);
        float cd_q = 0.5f * mrho * 1.35f * area * rspd;
        out6[0] = (double)(cd_q * rvx);
        out6[1] = (double)(cd_q * rvy);
        out6[2] = (double)(cd_q * rvz);
        out6[3] = (double)(0.001f * sum_p * inv_n);
        out6[4] = (double)(sum_t * inv_n);
        out6[5] = (double)sqrtf(ux * ux + uy * uy + uz * uz);
        return;
    }

    float p_c  = tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, ix, iy, iz);
    float t_c  = tmv_patm_read_ch(dir, headers, src_f, fold_pal, 4, ix, iy, iz);
    float mrho = tmv_patm_eval_mass_rho(dir, headers, src_f, fold_pal, ix, iy, iz);
    float ux   = tmv_patm_read_ch(dir, headers, src_f, fold_pal, 5, ix, iy, iz);
    float uy   = tmv_patm_read_ch(dir, headers, src_f, fold_pal, 6, ix, iy, iz);
    float uz   = tmv_patm_read_ch(dir, headers, src_f, fold_pal, 7, ix, iy, iz);

    float px_l = (solid_kind[id - 1]    == 0u) ? tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, ix - 1, iy, iz) : p_c;
    float px_r = (solid_kind[id + 1]    == 0u) ? tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, ix + 1, iy, iz) : p_c;
    float py_l = (solid_kind[id - 32]   == 0u) ? tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, ix, iy - 1, iz) : p_c;
    float py_r = (solid_kind[id + 32]   == 0u) ? tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, ix, iy + 1, iz) : p_c;
    float pz_l = (solid_kind[id - 1024] == 0u) ? tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, ix, iy, iz - 1) : p_c;
    float pz_r = (solid_kind[id + 1024] == 0u) ? tmv_patm_eval_pres_pa(dir, headers, src_f, fold_pal, ix, iy, iz + 1) : p_c;

    float dpdx = (px_r - px_l) / (2.0f * cs);
    float dpdy = (py_r - py_l) / (2.0f * cs);
    float dpdz = (pz_r - pz_l) / (2.0f * cs);

    float rvx = ux - (float)vx, rvy = uy - (float)vy, rvz = uz - (float)vz;
    float rspd = sqrtf(rvx * rvx + rvy * rvy + rvz * rvz);
    float cd_q = 0.5f * mrho * 1.25f * area * rspd;

    out6[0] = (double)(-vol * dpdx + cd_q * rvx);
    out6[1] = (double)(-vol * dpdy + cd_q * rvy);
    out6[2] = (double)(-vol * dpdz + cd_q * rvz);
    out6[3] = (double)(0.001f * p_c);
    out6[4] = (double)t_c;
    out6[5] = (double)sqrtf(ux * ux + uy * uy + uz * uz);
}

/* Mole-conserving 3D swept bow-shock, evacuated wake tunnel, Karman vortex curl & 6-DOF spin swirl
 * for any moving `DynBody` (`fluid_mode == 0`) or `FluidParcel` (`1 = Water quench`, `2 = Magma ignite`)
 * plowing through an `AtmosVolume` fiery cloud or pressurized chamber! */
static inline int tmv_patm_impart_swept_wake_c(
    const uint32_t* dir, const uint32_t* headers, float* buf_f,
    const uint8_t* solid_kind, const uint8_t* dyn_owner,
    double cell_size, int moving_owner_id, int fluid_mode,
    int x0, int x1, int y0, int y1, int z0, int z1,
    double c0x, double c0y, double c0z,
    double c1x, double c1y, double c1z,
    double vx_lin, double vy_lin, double vz_lin,
    double ox_ang, double oy_ang, double oz_ang,
    double r_core_cells, double r_outer_cells, double block_frac,
    double* out_cloud3
) {
    if (out_cloud3) { out_cloud3[0] = 0.0; out_cloud3[1] = 0.0; out_cloud3[2] = 0.0; }
    const float cs       = (cell_size > 1.0e-30) ? (float)cell_size : 1.0f;
    const float inv_cs   = 1.0f / cs;
    /* `TmvAtmosPde` advects at `u_cells_per_s = 0.06 * V_pde`; match physical `v / cs` grid rate! */
    const float inv_vsc  = 1.0f / fmaxf(1.0e-30f, 0.06f * cs);
    const float r_core   = fmaxf(1.15f, (float)r_core_cells);
    const float r_outer  = fmaxf(r_core + 1.15f, (float)r_outer_cells);
    const float blk_f    = fminf(0.96f, fmaxf(0.20f, (float)block_frac));

    const float sx = (float)(c1x - c0x), sy = (float)(c1y - c0y), sz = (float)(c1z - c0z);
    const float seg2 = sx * sx + sy * sy + sz * sz;

    const float v_spd = sqrtf((float)(vx_lin * vx_lin + vy_lin * vy_lin + vz_lin * vz_lin));
    float vhx = 0.0f, vhy = 1.0f, vhz = 0.0f;
    if (v_spd > 1.0e-5f) {
        vhx = (float)vx_lin / v_spd;
        vhy = (float)vy_lin / v_spd;
        vhz = (float)vz_lin / v_spd;
    } else {
        float w_spd = sqrtf((float)(ox_ang * ox_ang + oy_ang * oy_ang + oz_ang * oz_ang));
        if (w_spd > 1.0e-5f) {
            vhx = (float)ox_ang / w_spd;
            vhy = (float)oy_ang / w_spd;
            vhz = (float)oz_ang / w_spd;
        }
    }
    /* Orthonormal fallback perpendicular to `v_hat` */
    float fbx = (fabsf(vhx) < 0.8f) ? 1.0f : 0.0f;
    float fby = (fabsf(vhx) < 0.8f) ? 0.0f : 1.0f;
    float p0x = vhy * 0.0f - vhz * fby;
    float p0y = vhz * fbx  - vhx * 0.0f;
    float p0z = vhx * fby  - vhy * fbx;
    float p0l = fmaxf(1.0e-5f, sqrtf(p0x * p0x + p0y * p0y + p0z * p0z));
    p0x /= p0l; p0y /= p0l; p0z /= p0l;

    /* Pass 1: Read-only scan measuring core gas/soot to evacuate & open bow/shear collar capacity (100% mole conservation!) */
    float rem_rho = 0.0f, rem_o2 = 0.0f, rem_st = 0.0f, rem_pl = 0.0f, rem_soot = 0.0f, rem_co2 = 0.0f, rem_tr = 0.0f, rem_frz = 0.0f, rem_enth = 0.0f;
    float sum_w_col = 0.0f;
    float max_core_pkpa = 0.0f, max_core_tk = 0.0f, max_core_soot = 0.0f, max_core_vapor = 0.0f;
    int   touched_gas = 0;

    for (int z = z0; z <= z1; z++) {
        float pz = ((float)z + 0.5f - 16.0f) * cs;
        for (int y = y0; y <= y1; y++) {
            float py = ((float)y + 0.5f - 16.0f) * cs;
            for (int x = x0; x <= x1; x++) {
                int id = tmv_patm_idx(x, y, z);
                bool is_own_solid = (moving_owner_id > 0 && solid_kind[id] != 0u && (int)dyn_owner[id] == moving_owner_id);
                if (solid_kind[id] != 0u && !is_own_solid) continue;

                int bi = ((z >> 2) * 8 + (y >> 2)) * 8 + (x >> 2);
                uint32_t sl = dir[bi];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                int bit = cpde_local_bit(x & 3, y & 3, z & 3);
                bool hdr_sol = cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit);
                if (hdr_sol && !is_own_solid) continue;

                float px = ((float)x + 0.5f - 16.0f) * cs;
                float tau = (seg2 > 1.0e-12f)
                          ? fminf(1.0f, fmaxf(0.0f, ((px - (float)c0x) * sx + (py - (float)c0y) * sy + (pz - (float)c0z) * sz) / seg2))
                          : 1.0f;
                float qx = (float)c0x + tau * sx;
                float qy = (float)c0y + tau * sy;
                float qz = (float)c0z + tau * sz;
                float dcx = (px - qx) * inv_cs;
                float dcy = (py - qy) * inv_cs;
                float dcz = (pz - qz) * inv_cs;
                float dc2 = dcx * dcx + dcy * dcy + dcz * dcz;
                if (dc2 >= r_outer * r_outer) continue;
                float d_c = sqrtf(dc2);

                size_t sb = (size_t)pid * TMV_PATM_STRIDE + (size_t)bit;
                float rho = buf_f[sb + 0u * 64u];
                float tk  = buf_f[sb + 4u * 64u];

                if (d_c < r_core * 1.18f && rho > 1.0e-4f) {
                    touched_gas++;
                    float pkpa  = 0.001f * rho * TMV_PATM_R_GAS * tk;
                    float cst   = fmaxf(0.0f, buf_f[sb + 2u * 64u]);
                    float csoot = fmaxf(0.0f, buf_f[sb + 8u * 64u]);
                    if (pkpa > max_core_pkpa) max_core_pkpa = pkpa;
                    if (rho > 0.015f && tk > max_core_tk) max_core_tk = tk;
                    if (csoot > max_core_soot) max_core_soot = csoot;
                    if (cst > max_core_vapor)  max_core_vapor = cst;
                }

                if (d_c < r_core) {
                    if (rho > 1.0e-5f && v_spd > 0.15f * cs) {
                        float u_c    = d_c / r_core;
                        float w_c    = is_own_solid ? 0.97f : (blk_f * 0.92f * (1.0f - u_c * u_c));
                        w_c          = fminf(0.97f, fmaxf(0.0f, w_c));
                        /* Evacuate visible pyrogenic soot & steam even deeper (`up to 99%`) so core tunnel is crystal clear! */
                        float w_soot = fminf(0.99f, w_c * 1.16f);
                        float dr     = rho * w_c;
                        rem_rho     += dr;
                        rem_o2      += buf_f[sb + 1u  * 64u] * w_c;
                        rem_st      += buf_f[sb + 2u  * 64u] * w_soot;
                        rem_pl      += buf_f[sb + 3u  * 64u] * w_soot;
                        rem_soot    += buf_f[sb + 8u  * 64u] * w_soot;
                        rem_co2     += buf_f[sb + 9u  * 64u] * w_c;
                        rem_tr      += buf_f[sb + 10u * 64u] * w_soot;
                        rem_frz     += buf_f[sb + 11u * 64u] * w_soot;
                        rem_enth    += dr * fmaxf(65.0f, tk);
                    }
                } else if (!is_own_solid && !hdr_sol) {
                    float s_par = ((px - (float)c1x) * vhx + (py - (float)c1y) * vhy + (pz - (float)c1z) * vhz) * inv_cs;
                    float u_sh  = (d_c - r_core) / (r_outer - r_core);
                    float w_rad = 4.0f * u_sh * (1.0f - u_sh);
                    float bias  = 1.0f + 0.85f * fmaxf(-0.45f, fminf(1.25f, s_par / r_core));
                    sum_w_col  += w_rad * bias;
                }
            }
        }
    }

    if (out_cloud3) {
        out_cloud3[0] = (double)max_core_pkpa;
        out_cloud3[1] = (double)max_core_tk;
        /* Positive `out_cloud3[2]` = pyrogenic carbon soot magnitude; Negative `out_cloud3[2]` = clean water steam/mist! */
        out_cloud3[2] = (max_core_soot >= max_core_vapor)
                      ? (double)max_core_soot
                      : -(double)max_core_vapor;
    }
    if (touched_gas == 0) return 0;

    const bool do_displace = (sum_w_col > 1.0e-6f && rem_rho > 1.0e-5f);
    const float base_t_src = do_displace ? (rem_enth / rem_rho) : 300.0f;
    const float v_grid_mag = v_spd * inv_cs;
    const float karm_seed  = ((float)(c1x * vhx + c1y * vhy + c1z * vhz) * inv_cs) * 1.35f;

    /* Pass 2: Evacuate & thermally quench core tunnel -> deposit bow/shear collar + blast radial outward vortex wake! */
    for (int z = z0; z <= z1; z++) {
        float pz = ((float)z + 0.5f - 16.0f) * cs;
        for (int y = y0; y <= y1; y++) {
            float py = ((float)y + 0.5f - 16.0f) * cs;
            for (int x = x0; x <= x1; x++) {
                int id = tmv_patm_idx(x, y, z);
                bool is_own_solid = (moving_owner_id > 0 && solid_kind[id] != 0u && (int)dyn_owner[id] == moving_owner_id);
                if (solid_kind[id] != 0u && !is_own_solid) continue;

                int bi = ((z >> 2) * 8 + (y >> 2)) * 8 + (x >> 2);
                uint32_t sl = dir[bi];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                int bit = cpde_local_bit(x & 3, y & 3, z & 3);
                bool hdr_sol = cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit);
                if (hdr_sol && !is_own_solid) continue;

                float px = ((float)x + 0.5f - 16.0f) * cs;
                float tau = (seg2 > 1.0e-12f)
                          ? fminf(1.0f, fmaxf(0.0f, ((px - (float)c0x) * sx + (py - (float)c0y) * sy + (pz - (float)c0z) * sz) / seg2))
                          : 1.0f;
                float qx = (float)c0x + tau * sx;
                float qy = (float)c0y + tau * sy;
                float qz = (float)c0z + tau * sz;
                float dcx = (px - qx) * inv_cs;
                float dcy = (py - qy) * inv_cs;
                float dcz = (pz - qz) * inv_cs;
                float r_p2 = r_outer + 0.65f;
                float dc2 = dcx * dcx + dcy * dcy + dcz * dcz;
                if (dc2 >= r_p2 * r_p2) continue;
                float d_c = sqrtf(dc2);

                size_t sb = (size_t)pid * TMV_PATM_STRIDE + (size_t)bit;
                float s_par = ((px - (float)c1x) * vhx + (py - (float)c1y) * vhy + (pz - (float)c1z) * vhz) * inv_cs;

                if (do_displace) {
                    if (d_c < r_core) {
                        float u_c    = d_c / r_core;
                        float w_c    = is_own_solid ? 0.97f : (blk_f * 0.92f * (1.0f - u_c * u_c));
                        w_c          = fminf(0.97f, fmaxf(0.0f, w_c));
                        float w_soot = fminf(0.99f, w_c * 1.16f);
                        float keep   = 1.0f - w_c;
                        float keep_s = 1.0f - w_soot;
                        buf_f[sb + 0u  * 64u] *= keep;
                        buf_f[sb + 1u  * 64u] *= keep;
                        buf_f[sb + 2u  * 64u] *= keep_s;
                        buf_f[sb + 3u  * 64u] *= keep_s;
                        buf_f[sb + 8u  * 64u] *= keep_s;
                        buf_f[sb + 9u  * 64u] *= keep;
                        buf_f[sb + 10u * 64u] *= keep_s;
                        buf_f[sb + 11u * 64u] *= keep_s;
                        /* Quench trace gas inside core wake toward 245 K so core is optically clear with 0.000% mole loss! */
                        float tk0 = buf_f[sb + 4u * 64u];
                        if (tk0 > 245.0f) {
                            buf_f[sb + 4u * 64u] = 245.0f + (tk0 - 245.0f) * (1.0f - 0.92f * w_c);
                        }
                    } else if (!is_own_solid && !hdr_sol && d_c < r_outer) {
                        float u_sh   = (d_c - r_core) / (r_outer - r_core);
                        float w_rad  = 4.0f * u_sh * (1.0f - u_sh);
                        float bias   = 1.0f + 0.85f * fmaxf(-0.45f, fminf(1.25f, s_par / r_core));
                        float frac   = (w_rad * bias) / sum_w_col;
                        float add_r  = rem_rho * frac;
                        float bow_dt = (s_par >= 0.15f * r_core)
                                     ? fminf(210.0f, 0.22f * v_grid_mag * v_grid_mag) * (1.0f - u_sh)
                                     : 0.0f;
                        float t_src  = fminf(4900.0f, base_t_src + bow_dt);
                        float r_old  = buf_f[sb + 0u * 64u];
                        float t_old  = (r_old > 1.0e-4f) ? buf_f[sb + 4u * 64u] : t_src;
                        float r_new  = fminf(4800.0f, r_old + add_r);
                        float t_mix  = (r_new > 1.0e-5f) ? ((r_old * t_old + add_r * t_src) / r_new) : t_src;
                        if (s_par < 0.08f * r_core && t_mix > 510.0f && v_grid_mag > 2.2f) {
                            /* Prandtl-Meyer / base-wake adiabatic expansion cools hot trailing shear sleeve smoothly */
                            float exp_k = 0.42f + 0.58f * u_sh;
                            t_mix = 460.0f + (t_mix - 460.0f) * exp_k;
                        }
                        buf_f[sb + 0u  * 64u] = r_new;
                        buf_f[sb + 1u  * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 1u  * 64u] + rem_o2   * frac));
                        buf_f[sb + 2u  * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 2u  * 64u] + rem_st   * frac));
                        buf_f[sb + 3u  * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 3u  * 64u] + rem_pl   * frac));
                        buf_f[sb + 8u  * 64u] = fminf(5000.0f, fmaxf(0.0f, buf_f[sb + 8u  * 64u] + rem_soot * frac));
                        buf_f[sb + 9u  * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 9u  * 64u] + rem_co2  * frac));
                        buf_f[sb + 10u * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 10u * 64u] + rem_tr   * frac));
                        buf_f[sb + 11u * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 11u * 64u] + rem_frz  * frac));
                        buf_f[sb + 4u  * 64u] = t_mix;
                    }
                }

                if (is_own_solid || hdr_sol) continue;
                float r_now = buf_f[sb + 0u * 64u];
                if (r_now <= 1.0e-4f) continue;

                /* Multiphase Water-Quench / Magma-Ignition Wake Interaction */
                if (fluid_mode == 1 && d_c < r_outer * 0.90f) {
                    float tk_cur = buf_f[sb + 4u * 64u];
                    if (tk_cur > 405.0f) {
                        buf_f[sb + 4u * 64u] = 385.0f + (tk_cur - 385.0f) * 0.34f;
                        buf_f[sb + 2u * 64u] = fminf(r_now, buf_f[sb + 2u * 64u] + 0.35f * r_now);
                    }
                } else if (fluid_mode == 2 && d_c < r_outer * 0.85f) {
                    if (buf_f[sb + 4u * 64u] < 1780.0f) {
                        buf_f[sb + 4u * 64u] = 1780.0f;
                    }
                }

                /* Impart Outward-Expanding & Helically Swirling Wake Velocity:
                 *   - Near body CoM (`d_c < 0.62 * r_core`): match physical `v_lin` so `sample_aero_c` sees `rv = 0`
                 *   - Outer shear sleeve, bow collar & wake cylinder: blast RADIALLY OUTWARD (`+0.96` nose, `+0.56` wake)
                 *     + strong helical von Karman swirl + `omega x r` spin so the wake tunnel rolls open for >1.2s! */
                if (d_c < 0.62f * r_core) {
                    buf_f[sb + 5u * 64u] = fmaxf(-340.0f, fminf(340.0f, (float)vx_lin));
                    buf_f[sb + 6u * 64u] = fmaxf(-340.0f, fminf(340.0f, (float)vy_lin));
                    buf_f[sb + 7u * 64u] = fmaxf(-340.0f, fminf(340.0f, (float)vz_lin));
                } else {
                    float d_dot = dcx * vhx + dcy * vhy + dcz * vhz;
                    float prx   = dcx - d_dot * vhx;
                    float pry   = dcy - d_dot * vhy;
                    float prz   = dcz - d_dot * vhz;
                    float prl   = sqrtf(prx * prx + pry * pry + prz * prz);
                    float epx   = (prl > 1.0e-4f) ? (prx / prl) : p0x;
                    float epy   = (prl > 1.0e-4f) ? (pry / prl) : p0y;
                    float epz   = (prl > 1.0e-4f) ? (prz / prl) : p0z;

                    float etx   = vhy * epz - vhz * epy;
                    float ety   = vhz * epx - vhx * epz;
                    float etz   = vhx * epy - vhy * epx;

                    float env_u = 1.0f - fminf(1.0f, fmaxf(0.0f, (d_c - 0.62f * r_core) / fmaxf(0.5f, r_outer + 0.65f - 0.62f * r_core)));
                    /* Bow & waist (`s_par >= -0.58 * r_core`) displace gas outward around body; leeward tail (`s_par < -0.58 * r_core`)
                     * pulls slipstream suction INWARD (`-0.46`) with strong `0.96 * v_lin` forward entrainment! */
                    float r_sgn = (s_par >= 0.0f) ? 0.96f : ((s_par >= -0.58f * r_core) ? 0.78f : -0.46f);
                    float fwd_k = (s_par < -0.58f * r_core) ? 0.96f : 0.84f;
                    float karm  = 0.62f * sinf(karm_seed + s_par * 0.95f);

                    float rx_m  = px - (float)c1x, ry_m = py - (float)c1y, rz_m = pz - (float)c1z;
                    float wx_r  = (float)oy_ang * rz_m - (float)oz_ang * ry_m;
                    float wy_r  = (float)oz_ang * rx_m - (float)ox_ang * rz_m;
                    float wz_r  = (float)ox_ang * ry_m - (float)oy_ang * rx_m;

                    float tx = (fwd_k * (float)vx_lin + v_spd * (r_sgn * epx + karm * etx) + wx_r) * inv_vsc;
                    float ty = (fwd_k * (float)vy_lin + v_spd * (r_sgn * epy + karm * ety) + wy_r) * inv_vsc;
                    float tz = (fwd_k * (float)vz_lin + v_spd * (r_sgn * epz + karm * etz) + wz_r) * inv_vsc;
                    float tmag = sqrtf(tx * tx + ty * ty + tz * tz);
                    if (tmag > 335.0f) {
                        float sc_u = 335.0f / tmag;
                        tx *= sc_u; ty *= sc_u; tz *= sc_u;
                    }
                    float bl = fminf(0.88f, 0.78f * env_u);
                    buf_f[sb + 5u * 64u] = (1.0f - bl) * buf_f[sb + 5u * 64u] + bl * tx;
                    buf_f[sb + 6u * 64u] = (1.0f - bl) * buf_f[sb + 6u * 64u] + bl * ty;
                    buf_f[sb + 7u * 64u] = (1.0f - bl) * buf_f[sb + 7u * 64u] + bl * tz;
                }
            }
        }
    }
    return touched_gas;
}

/* Fast `O(bricks)` sparse gas presence probe for `[rx +/- hd, ry +/- hd, rz +/- hd]` (`P > 0.005 kPa`),
 * rejecting out-of-bounds `[0..31]^3` boxes in `O(1)` before touching `dir` or `src_f`! */
static inline int tmv_patm_box_has_gas_c(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    double cs, double rx, double ry, double rz, double hd
) {
    if (!dir || !headers || !src_f) return 0;
    const double invc = 1.0 / (cs > 1.0e-295 ? cs : 1.0e-295);
    int x0 = (int)floor((rx - hd) * invc + 15.0);
    int x1 = (int)ceil ((rx + hd) * invc + 17.0);
    if (x1 < 0 || x0 > 31) return 0;
    int y0 = (int)floor((ry - hd) * invc + 15.0);
    int y1 = (int)ceil ((ry + hd) * invc + 17.0);
    if (y1 < 0 || y0 > 31) return 0;
    int z0 = (int)floor((rz - hd) * invc + 15.0);
    int z1 = (int)ceil ((rz + hd) * invc + 17.0);
    if (z1 < 0 || z0 > 31) return 0;
    if (x0 < 0) x0 = 0; if (x1 > 31) x1 = 31;
    if (y0 < 0) y0 = 0; if (y1 > 31) y1 = 31;
    if (z0 < 0) z0 = 0; if (z1 > 31) z1 = 31;

    const int bx0 = x0 >> 2, bx1 = x1 >> 2;
    const int by0 = y0 >> 2, by1 = y1 >> 2;
    const int bz0 = z0 >> 2, bz1 = z1 >> 2;
    for (int bz = bz0; bz <= bz1; bz++) {
        for (int by = by0; by <= by1; by++) {
            for (int bx = bx0; bx <= bx1; bx++) {
                int bi = (bz * 8 + by) * 8 + bx;
                uint32_t sl = dir[bi];
                if (sl == 0u) continue;
                if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    if (fold_pal && (pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG) {
                        const float* fp = &fold_pal[(size_t)(pay & 0x3Fu) * TMV_PATM_NCH];
                        if (fp[0] > 1.0e-5f && 0.001f * fp[0] * TMV_PATM_R_GAS * fmaxf(2.7f, fp[4]) > 0.005f) return 1;
                    }
                    continue;
                }
                uint32_t pid = sl & CPDE_PAYLOAD30;
                const uint32_t* h8 = &headers[(size_t)pid * 8u];
                if ((h8[0] | h8[1]) == 0u) continue;
                int lx0 = (bx == bx0) ? (x0 & 3) : 0, lx1 = (bx == bx1) ? (x1 & 3) : 3;
                int ly0 = (by == by0) ? (y0 & 3) : 0, ly1 = (by == by1) ? (y1 & 3) : 3;
                int lz0 = (bz == bz0) ? (z0 & 3) : 0, lz1 = (bz == bz1) ? (z1 & 3) : 3;
                size_t sb = (size_t)pid * TMV_PATM_STRIDE;
                for (int lz = lz0; lz <= lz1; lz++) {
                    for (int ly = ly0; ly <= ly1; ly++) {
                        for (int lx = lx0; lx <= lx1; lx++) {
                            int bit = cpde_local_bit(lx, ly, lz);
                            if (cpde_hdr_bit(h8, 2, bit)) continue;
                            float rho = src_f[sb + 0u * 64u + (size_t)bit];
                            if (rho <= 1.0e-5f) continue;
                            float tk = fmaxf(2.7f, src_f[sb + 4u * 64u + (size_t)bit]);
                            if (0.001f * rho * TMV_PATM_R_GAS * tk > 0.005f) return 1;
                        }
                    }
                }
            }
        }
    }
    return 0;
}

/* Continuous 3D capsule-swept flame-core + dark-charcoal-soot exit blowout streamer `[g0 -> g1]` in `-O3` C!
 * Caller wakes `[x0..x1] x [y0..y1] x [z0..z1]` beforehand; writes `[max_pkpa, max_temp_k]` into `out_pk2`. */
static inline int tmv_patm_shed_streamer_c(
    const uint32_t* dir, uint32_t* headers, float* buf_f, const uint8_t* prev_solid,
    double cs, int x0, int x1, int y0, int y1, int z0, int z1,
    double g0x, double g0y, double g0z, double g1x, double g1y, double g1z,
    double r_safe_d, double add_kpa_d, double t_safe_d,
    double vrx, double vry, double vrz, double spin_seed_d,
    double* out_pk2
) {
    if (out_pk2) { out_pk2[0] = 0.0; out_pk2[1] = 0.0; }
    if (!dir || !headers || !buf_f || !prev_solid) return 0;
    const float inv_vsc   = (float)(1.0 / (0.06 * (cs > 1.0e-295 ? cs : 1.0e-295)));
    const float r_safe    = (float)r_safe_d;
    const float add_pa    = (float)(fmin(155.0, add_kpa_d) * 1000.0);
    /* Negative `t_safe_d` signals a clean white water-steam / Venturi mist wake; positive `t_safe_d` signals carbon soot! */
    const bool  clean_vap = (t_safe_d < 0.0);
    const float t_safe    = clean_vap ? fmaxf(285.0f, (float)(-t_safe_d)) : fmaxf(320.0f, (float)t_safe_d);
    const float sx        = (float)(g1x - g0x), sy = (float)(g1y - g0y), sz = (float)(g1z - g0z);
    const float seg2      = sx * sx + sy * sy + sz * sz;
    const float v_spd     = sqrtf((float)(vrx * vrx + vry * vry + vrz * vrz));
    const float vhx       = (v_spd > 1.0e-5f) ? ((float)vrx / v_spd) : 0.0f;
    const float vhy       = (v_spd > 1.0e-5f) ? ((float)vry / v_spd) : 1.0f;
    const float vhz       = (v_spd > 1.0e-5f) ? ((float)vrz / v_spd) : 0.0f;
    const float spin_seed = (float)spin_seed_d;

    int   touched  = 0;
    float max_pkpa = 0.0f;
    float max_tk   = 0.0f;

    for (int vz = z0; vz <= z1; vz++) {
        const float fz = (float)vz + 0.5f;
        const float cos_fz = cosf(fz * 1.95f - spin_seed);
        for (int vy = y0; vy <= y1; vy++) {
            const float fy = (float)vy + 0.5f;
            const float cos_fy = cosf(fy * 1.55f);
            for (int vx = x0; vx <= x1; vx++) {
                const int id = tmv_patm_idx(vx, vy, vz);
                if (prev_solid[id] != 0u) continue;
                const float fx = (float)vx + 0.5f;
                float tau = 1.0f;
                if (seg2 > 1.0e-6f) {
                    tau = ((fx - (float)g0x) * sx + (fy - (float)g0y) * sy + (fz - (float)g0z) * sz) / seg2;
                    if (tau < 0.0f) tau = 0.0f; else if (tau > 1.0f) tau = 1.0f;
                }
                const float dx   = fx - ((float)g0x + tau * sx);
                const float dy   = fy - ((float)g0y + tau * sy);
                const float dz   = fz - ((float)g0z + tau * sz);
                const float dist = sqrtf(dx * dx + dy * dy + dz * dz);
                const float lobe = 1.0f + 0.24f * sinf(fx * 1.75f + spin_seed) * cos_fy + 0.18f * cos_fz;
                const float r_lb = r_safe * lobe;
                if (dist > r_lb) continue;

                const int bi = ((vz >> 2) * 8 + (vy >> 2)) * 8 + (vx >> 2);
                const uint32_t sl = dir[bi];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                const uint32_t pid = sl & CPDE_PAYLOAD30;
                uint32_t* h8 = &headers[(size_t)pid * 8u];
                const int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                if (cpde_hdr_bit(h8, 2, bit)) continue;

                float u = dist / fmaxf(0.30f, r_lb);
                if (u < 0.0f) u = 0.0f; else if (u > 1.0f) u = 1.0f;
                const float fall = 1.0f - 0.68f * u * u;
                float t_loc = t_safe;
                if (t_safe > 475.0f) {
                    float core_w = 1.0f - 1.55f * fmaxf(0.0f, u - 0.36f);
                    if (core_w < 0.0f) core_w = 0.0f; else if (core_w > 1.0f) core_w = 1.0f;
                    t_loc = 465.0f + (t_safe - 465.0f) * core_w;
                }
                const float denom = TMV_PATM_R_GAS * fmaxf(285.0f, t_loc);
                const float m_rho = 165000.0f / denom;

                const size_t sb = (size_t)pid * TMV_PATM_STRIDE + (size_t)bit;
                const float rold = buf_f[sb + 0u * 64u];
                if (rold >= m_rho) continue;
                const float dn     = (add_pa * fall) / denom;
                const float rnew   = fminf(m_rho, rold + dn);
                const float dn_eff = fmaxf(0.0f, rnew - rold);
                if (dn_eff <= 0.0001f) continue;

                const float told = buf_f[sb + 4u * 64u];
                const float tmix = fminf(2650.0f, (rold > 0.001f) ? ((rold * fmaxf(280.0f, told) + dn_eff * t_loc) / rnew) : t_loc);

                float swx = 0.0f, swy = 0.0f, swz = 0.0f;
                float rdx = 0.0f, rdy = 0.0f, rdz = 0.0f;
                if (dist > 0.15f) {
                    const float inv_d = 1.0f / dist;
                    const float ndx = dx * inv_d, ndy = dy * inv_d, ndz = dz * inv_d;
                    const float s_sc = 0.36f * v_spd;
                    swx = (vhy * ndz - vhz * ndy) * s_sc;
                    swy = (vhz * ndx - vhx * ndz) * s_sc;
                    swz = (vhx * ndy - vhy * ndx) * s_sc;
                    const float r_sc = 0.28f * v_spd;
                    rdx = ndx * r_sc; rdy = ndy * r_sc; rdz = ndz * r_sc;
                }
                const float utx = (0.68f * (float)vrx + swx + rdx) * inv_vsc;
                const float uty = (0.68f * (float)vry + swy + rdy) * inv_vsc;
                const float utz = (0.68f * (float)vrz + swz + rdz) * inv_vsc;

                float nvx = 0.38f * buf_f[sb + 5u * 64u] + 0.62f * utx;
                float nvy = 0.38f * buf_f[sb + 6u * 64u] + 0.62f * uty;
                float nvz = 0.38f * buf_f[sb + 7u * 64u] + 0.62f * utz;
                if (nvx < -335.0f) nvx = -335.0f; else if (nvx > 335.0f) nvx = 335.0f;
                if (nvy < -335.0f) nvy = -335.0f; else if (nvy > 335.0f) nvy = 335.0f;
                if (nvz < -335.0f) nvz = -335.0f; else if (nvz > 335.0f) nvz = 335.0f;

                buf_f[sb + 0u * 64u] = rnew;
                buf_f[sb + 1u * 64u] = fminf(rnew, buf_f[sb + 1u * 64u] + 0.16f * dn_eff);
                if (clean_vap) {
                    buf_f[sb + 2u * 64u] = fminf(rnew, buf_f[sb + 2u * 64u] + 1.15f * dn_eff);
                } else {
                    buf_f[sb + 8u * 64u] = fminf(5000.0f, buf_f[sb + 8u * 64u] + 1.35f * dn_eff);
                    buf_f[sb + 9u * 64u] = fminf(rnew, buf_f[sb + 9u * 64u] + 0.35f * dn_eff);
                }
                if (!clean_vap && t_loc > 880.0f) {
                    buf_f[sb + 3u * 64u] = fminf(rnew, buf_f[sb + 3u * 64u] + 0.14f * dn_eff);
                }
                buf_f[sb + 4u * 64u] = tmix;
                buf_f[sb + 5u * 64u] = nvx;
                buf_f[sb + 6u * 64u] = nvy;
                buf_f[sb + 7u * 64u] = nvz;

                const uint32_t msk = 1u << (uint32_t)(bit & 31);
                const int woff = bit >> 5;
                h8[0 + woff] |= msk;
                h8[4 + woff] |= msk;

                const float pkpa = 0.001f * rnew * TMV_PATM_R_GAS * tmix;
                if (pkpa > max_pkpa) max_pkpa = pkpa;
                if (tmix > max_tk)   max_tk   = tmix;
                touched++;
            }
        }
    }
    if (out_pk2) { out_pk2[0] = (double)max_pkpa; out_pk2[1] = (double)max_tk; }
    return touched;
}

/* 3D Biot-Savart + 100%-Mole-Conserving Kelvin Vortex Ring <-> `PdeAtmosGrid` Coupling!
 *   - Punches a clean circular central jet bore (`r_perp < 0.72 * R_eff`) along `[c0 -> c1]`
 *   - Wraps 100% of displaced gas/soot/steam/plasma moles onto the 3D toroidal vortex tube (`0.000%` mole loss!)
 *   - Injects exact regularized 3D Rosenhead-Moore Biot-Savart velocity `u_BS = (1/4pi) sum (alpha_k x r_k)/(|r_k|^2 + sig_k^2)^(3/2)`
 *   - Writes `[max_pkpa, max_temp_k, signed_soot_or_neg_vapor, max_plasma_frac]` into `out_cloud4` for exit torus entrainment! */
static inline int tmv_patm_impart_vortex_ring_c(
    const uint32_t* dir, uint32_t* headers, float* buf_f, const uint8_t* solid_kind,
    double cell_size, int x0, int x1, int y0, int y1, int z0, int z1,
    double c0x, double c0y, double c0z,
    double c1x, double c1y, double c1z,
    double nax_d, double nay_d, double naz_d,
    double r_ring_phys, double u_jet_phys,
    const double* fil7, int n_fil,
    double* out_cloud4
) {
    if (out_cloud4) {
        out_cloud4[0] = 0.0; out_cloud4[1] = 0.0; out_cloud4[2] = 0.0; out_cloud4[3] = 0.0;
    }
    if (!dir || !headers || !buf_f || !solid_kind || !fil7 || n_fil <= 0) return 0;

    const float cs      = (cell_size > 1.0e-30) ? (float)cell_size : 1.0f;
    const float inv_cs  = 1.0f / cs;
    const float inv_vsc = 1.0f / fmaxf(1.0e-30f, 0.06f * cs);
    const float inv_4pi = 0.07957747f;

    float nl = sqrtf((float)(nax_d * nax_d + nay_d * nay_d + naz_d * naz_d));
    const float nhx = (nl > 1.0e-6f) ? ((float)nax_d / nl) : 0.0f;
    const float nhy = (nl > 1.0e-6f) ? ((float)nay_d / nl) : 0.0f;
    const float nhz = (nl > 1.0e-6f) ? ((float)naz_d / nl) : 1.0f;

    const float r_raw_c  = (float)r_ring_phys * inv_cs;
    const float r_eff_c  = fminf(6.5f, fmaxf(1.70f, r_raw_c));
    const float rad_gain = (r_raw_c > 1.0e-4f && r_eff_c > r_raw_c) ? (r_eff_c / r_raw_c) : 1.0f;
    const float r_bore   = 0.72f * r_eff_c;
    const float r_tor_c  = 1.16f * r_eff_c;
    const float r_tube_c = 0.72f * r_eff_c;
    const float r_outer  = r_tor_c + r_tube_c;
    const float ax_half  = fmaxf(1.25f, 0.82f * r_eff_c);

    const float sx = (float)(c1x - c0x), sy = (float)(c1y - c0y), sz = (float)(c1z - c0z);
    const float seg2 = sx * sx + sy * sy + sz * sz;

    /* Pass 1: Measure central jet bore gas to evacuate & open 3D toroidal vortex-tube capacity */
    float rem_rho = 0.0f, rem_o2 = 0.0f, rem_st = 0.0f, rem_pl = 0.0f, rem_soot = 0.0f, rem_co2 = 0.0f, rem_tr = 0.0f, rem_frz = 0.0f, rem_enth = 0.0f;
    float sum_w_tor = 0.0f;
    float max_pkpa = 0.0f, max_tk = 0.0f, max_soot = 0.0f, max_vap = 0.0f, max_pl_frac = 0.0f;
    int   touched_gas = 0;

    for (int z = z0; z <= z1; z++) {
        const float pz = ((float)z + 0.5f - 16.0f) * cs;
        for (int y = y0; y <= y1; y++) {
            const float py = ((float)y + 0.5f - 16.0f) * cs;
            for (int x = x0; x <= x1; x++) {
                const int id = tmv_patm_idx(x, y, z);
                if (solid_kind[id] != 0u) continue;
                const int bi = ((z >> 2) * 8 + (y >> 2)) * 8 + (x >> 2);
                const uint32_t sl = dir[bi];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                const uint32_t pid = sl & CPDE_PAYLOAD30;
                const int bit = cpde_local_bit(x & 3, y & 3, z & 3);
                if (cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit)) continue;

                const float px = ((float)x + 0.5f - 16.0f) * cs;
                const float tau = (seg2 > 1.0e-12f)
                    ? fminf(1.0f, fmaxf(0.0f, ((px - (float)c0x) * sx + (py - (float)c0y) * sy + (pz - (float)c0z) * sz) / seg2))
                    : 1.0f;
                const float dx = (px - ((float)c0x + tau * sx)) * inv_cs;
                const float dy = (py - ((float)c0y + tau * sy)) * inv_cs;
                const float dz = (pz - ((float)c0z + tau * sz)) * inv_cs;

                const float s_par = dx * nhx + dy * nhy + dz * nhz;
                if (fabsf(s_par) > ax_half * 1.35f) continue;
                const float rx = dx - s_par * nhx;
                const float ry = dy - s_par * nhy;
                const float rz = dz - s_par * nhz;
                const float r_perp = sqrtf(rx * rx + ry * ry + rz * rz);
                if (r_perp > r_outer + 0.55f) continue;

                const size_t sb = (size_t)pid * TMV_PATM_STRIDE + (size_t)bit;
                const float rho = buf_f[sb + 0u * 64u];
                const float tk  = buf_f[sb + 4u * 64u];

                if (rho > 1.0e-4f) {
                    touched_gas++;
                    const float pkpa  = 0.001f * rho * TMV_PATM_R_GAS * tk;
                    const float cst   = fmaxf(0.0f, buf_f[sb + 2u * 64u]);
                    const float cpl   = buf_f[sb + 3u * 64u];
                    const float csoot = fmaxf(0.0f, buf_f[sb + 8u * 64u]);
                    if (pkpa > max_pkpa) max_pkpa = pkpa;
                    if (rho > 0.012f && tk > max_tk) max_tk = tk;
                    if (csoot > max_soot) max_soot = csoot;
                    if (cst > max_vap)    max_vap  = cst;
                    if (rho > 0.010f) {
                        float pf = fminf(1.0f, fmaxf(0.0f, cpl / rho));
                        if (pf > max_pl_frac) max_pl_frac = pf;
                    }
                }

                if (r_perp < r_bore && fabsf(s_par) < ax_half * 1.15f) {
                    if (rho > 1.0e-5f && (float)u_jet_phys > 0.15f * cs) {
                        const float ur = r_perp / fmaxf(0.25f, r_bore);
                        const float us = s_par / fmaxf(0.25f, ax_half * 1.15f);
                        float w_c = 0.90f * (1.0f - ur * ur) * (1.0f - 0.50f * us * us);
                        w_c = fminf(0.95f, fmaxf(0.0f, w_c));
                        const float w_soot = fminf(0.98f, w_c * 1.14f);
                        const float dr = rho * w_c;
                        rem_rho  += dr;
                        rem_o2   += buf_f[sb + 1u  * 64u] * w_c;
                        rem_st   += buf_f[sb + 2u  * 64u] * w_soot;
                        rem_pl   += buf_f[sb + 3u  * 64u] * w_soot;
                        rem_soot += buf_f[sb + 8u  * 64u] * w_soot;
                        rem_co2  += buf_f[sb + 9u  * 64u] * w_c;
                        rem_tr   += buf_f[sb + 10u * 64u] * w_soot;
                        rem_frz  += buf_f[sb + 11u * 64u] * w_soot;
                        rem_enth += dr * fmaxf(65.0f, tk);
                    }
                } else {
                    /* Weight around the 3D toroidal ring circle `(r_perp == r_tor_c, s_par_c1 == 0)` */
                    const float dx1 = (px - (float)c1x) * inv_cs;
                    const float dy1 = (py - (float)c1y) * inv_cs;
                    const float dz1 = (pz - (float)c1z) * inv_cs;
                    const float sp1 = dx1 * nhx + dy1 * nhy + dz1 * nhz;
                    const float rx1 = dx1 - sp1 * nhx, ry1 = dy1 - sp1 * nhy, rz1 = dz1 - sp1 * nhz;
                    const float rp1 = sqrtf(rx1 * rx1 + ry1 * ry1 + rz1 * rz1);
                    const float drt = rp1 - r_tor_c;
                    const float dtb = sqrtf(drt * drt + (sp1 * 1.10f) * (sp1 * 1.10f));
                    if (dtb < r_tube_c) {
                        const float ut = dtb / fmaxf(0.25f, r_tube_c);
                        sum_w_tor += (1.0f - ut * ut);
                    }
                }
            }
        }
    }

    if (out_cloud4) {
        out_cloud4[0] = (double)max_pkpa;
        out_cloud4[1] = (double)max_tk;
        out_cloud4[2] = (max_soot >= max_vap) ? (double)max_soot : -(double)max_vap;
        out_cloud4[3] = (double)max_pl_frac;
    }
    if (touched_gas == 0) return 0;

    const bool  do_rollup  = (sum_w_tor > 1.0e-5f && rem_rho > 1.0e-5f);
    const float base_t_src = do_rollup ? (rem_enth / rem_rho) : 300.0f;
    const float sig_floor  = 0.68f * cs;

    /* Pass 2: Evacuate central bore -> wrap moles into 3D torus rim + inject exact 3D Biot-Savart velocity! */
    for (int z = z0; z <= z1; z++) {
        const float pz = ((float)z + 0.5f - 16.0f) * cs;
        for (int y = y0; y <= y1; y++) {
            const float py = ((float)y + 0.5f - 16.0f) * cs;
            for (int x = x0; x <= x1; x++) {
                const int id = tmv_patm_idx(x, y, z);
                if (solid_kind[id] != 0u) continue;
                const int bi = ((z >> 2) * 8 + (y >> 2)) * 8 + (x >> 2);
                const uint32_t sl = dir[bi];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                const uint32_t pid = sl & CPDE_PAYLOAD30;
                uint32_t* h8 = &headers[(size_t)pid * 8u];
                const int bit = cpde_local_bit(x & 3, y & 3, z & 3);
                if (cpde_hdr_bit(h8, 2, bit)) continue;

                const float px = ((float)x + 0.5f - 16.0f) * cs;
                const float tau = (seg2 > 1.0e-12f)
                    ? fminf(1.0f, fmaxf(0.0f, ((px - (float)c0x) * sx + (py - (float)c0y) * sy + (pz - (float)c0z) * sz) / seg2))
                    : 1.0f;
                const float dx = (px - ((float)c0x + tau * sx)) * inv_cs;
                const float dy = (py - ((float)c0y + tau * sy)) * inv_cs;
                const float dz = (pz - ((float)c0z + tau * sz)) * inv_cs;

                const float s_par = dx * nhx + dy * nhy + dz * nhz;
                if (fabsf(s_par) > ax_half * 1.45f) continue;
                const float rx = dx - s_par * nhx;
                const float ry = dy - s_par * nhy;
                const float rz = dz - s_par * nhz;
                const float r_perp = sqrtf(rx * rx + ry * ry + rz * rz);
                if (r_perp > r_outer + 0.75f) continue;

                const size_t sb = (size_t)pid * TMV_PATM_STRIDE + (size_t)bit;

                if (do_rollup) {
                    if (r_perp < r_bore && fabsf(s_par) < ax_half * 1.15f) {
                        const float ur = r_perp / fmaxf(0.25f, r_bore);
                        const float us = s_par / fmaxf(0.25f, ax_half * 1.15f);
                        float w_c = 0.90f * (1.0f - ur * ur) * (1.0f - 0.50f * us * us);
                        w_c = fminf(0.95f, fmaxf(0.0f, w_c));
                        const float w_soot = fminf(0.98f, w_c * 1.14f);
                        const float keep   = 1.0f - w_c;
                        const float keep_s = 1.0f - w_soot;
                        buf_f[sb + 0u  * 64u] *= keep;
                        buf_f[sb + 1u  * 64u] *= keep;
                        buf_f[sb + 2u  * 64u] *= keep_s;
                        buf_f[sb + 3u  * 64u] *= keep_s;
                        buf_f[sb + 8u  * 64u] *= keep_s;
                        buf_f[sb + 9u  * 64u] *= keep;
                        buf_f[sb + 10u * 64u] *= keep_s;
                        buf_f[sb + 11u * 64u] *= keep_s;
                        const float tk0 = buf_f[sb + 4u * 64u];
                        if (tk0 > 250.0f) {
                            buf_f[sb + 4u * 64u] = 250.0f + (tk0 - 250.0f) * (1.0f - 0.90f * w_c);
                        }
                    } else {
                        const float dx1 = (px - (float)c1x) * inv_cs;
                        const float dy1 = (py - (float)c1y) * inv_cs;
                        const float dz1 = (pz - (float)c1z) * inv_cs;
                        const float sp1 = dx1 * nhx + dy1 * nhy + dz1 * nhz;
                        const float rx1 = dx1 - sp1 * nhx, ry1 = dy1 - sp1 * nhy, rz1 = dz1 - sp1 * nhz;
                        const float rp1 = sqrtf(rx1 * rx1 + ry1 * ry1 + rz1 * rz1);
                        const float drt = rp1 - r_tor_c;
                        const float dtb = sqrtf(drt * drt + (sp1 * 1.10f) * (sp1 * 1.10f));
                        if (dtb < r_tube_c) {
                            const float ut    = dtb / fmaxf(0.25f, r_tube_c);
                            const float frac  = (1.0f - ut * ut) / sum_w_tor;
                            const float add_r = rem_rho * frac;
                            const float r_old = buf_f[sb + 0u * 64u];
                            const float t_old = (r_old > 1.0e-4f) ? buf_f[sb + 4u * 64u] : base_t_src;
                            const float r_new = fminf(4800.0f, r_old + add_r);
                            const float t_mix = (r_new > 1.0e-5f)
                                ? fminf(4900.0f, (r_old * t_old + add_r * base_t_src) / r_new)
                                : base_t_src;
                            buf_f[sb + 0u  * 64u] = r_new;
                            buf_f[sb + 1u  * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 1u  * 64u] + rem_o2   * frac));
                            buf_f[sb + 2u  * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 2u  * 64u] + rem_st   * frac));
                            buf_f[sb + 3u  * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 3u  * 64u] + rem_pl   * frac));
                            buf_f[sb + 8u  * 64u] = fminf(5000.0f, fmaxf(0.0f, buf_f[sb + 8u  * 64u] + rem_soot * frac));
                            buf_f[sb + 9u  * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 9u  * 64u] + rem_co2  * frac));
                            buf_f[sb + 10u * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 10u * 64u] + rem_tr   * frac));
                            buf_f[sb + 11u * 64u] = fminf(r_new, fmaxf(0.0f, buf_f[sb + 11u * 64u] + rem_frz  * frac));
                            buf_f[sb + 4u  * 64u] = t_mix;
                            const uint32_t msk = 1u << (uint32_t)(bit & 31);
                            const int woff = bit >> 5;
                            h8[0 + woff] |= msk;
                            h8[4 + woff] |= msk;
                        }
                    }
                }

                if (buf_f[sb + 0u * 64u] <= 1.0e-4f) continue;

                /* True 3D Regularized Rosenhead-Moore Biot-Savart Summation over `n_fil` Ring Filaments */
                float ubx = 0.0f, uby = 0.0f, ubz = 0.0f;
                for (int k = 0; k < n_fil; k++) {
                    const double* fk = &fil7[k * 7];
                    /* Radially match filament ring radius to grid-resolved `r_eff_c` when `r_raw_c < 1.70` */
                    const float dfx = (float)(fk[0] - c1x), dfy = (float)(fk[1] - c1y), dfz = (float)(fk[2] - c1z);
                    const float fpx = (float)c1x + dfx * rad_gain;
                    const float fpy = (float)c1y + dfy * rad_gain;
                    const float fpz = (float)c1z + dfz * rad_gain;
                    const float rkx = px - fpx, rky = py - fpy, rkz = pz - fpz;
                    const float sig = fmaxf(sig_floor, (float)fk[6] * rad_gain);
                    const float d2  = rkx * rkx + rky * rky + rkz * rkz + sig * sig;
                    const float inv_d3 = inv_4pi / (d2 * sqrtf(d2));
                    const float akx = (float)fk[3] * rad_gain;
                    const float aky = (float)fk[4] * rad_gain;
                    const float akz = (float)fk[5] * rad_gain;
                    ubx += (aky * rkz - akz * rky) * inv_d3;
                    uby += (akz * rkx - akx * rkz) * inv_d3;
                    ubz += (akx * rky - aky * rkx) * inv_d3;
                }

                float tx = ubx * inv_vsc;
                float ty = uby * inv_vsc;
                float tz = ubz * inv_vsc;
                const float tmag = sqrtf(tx * tx + ty * ty + tz * tz);
                if (tmag > 330.0f) {
                    const float sc_u = 330.0f / tmag;
                    tx *= sc_u; ty *= sc_u; tz *= sc_u;
                }
                const float bl = fminf(0.88f, fmaxf(0.22f, tmag / 95.0f));
                buf_f[sb + 5u * 64u] = (1.0f - bl) * buf_f[sb + 5u * 64u] + bl * tx;
                buf_f[sb + 6u * 64u] = (1.0f - bl) * buf_f[sb + 6u * 64u] + bl * ty;
                buf_f[sb + 7u * 64u] = (1.0f - bl) * buf_f[sb + 7u * 64u] + bl * tz;
            }
        }
    }
    return touched_gas;
}

/* Swept Hollow 3D Toroidal Smoke / Flame / SS13-Purple-Plasma / Venturi-Steam Ring Shedder!
 * Deposits entrained gas ONLY inside the 3D donut tube `(r_perp - r_major)^2 + s_par^2 <= r_tube^2`
 * (keeping the central hole open!) with true poloidal Kelvin-ring circulation + forward translation! */
static inline int tmv_patm_shed_vortex_torus_c(
    const uint32_t* dir, uint32_t* headers, float* buf_f, const uint8_t* prev_solid,
    double cs, int x0, int x1, int y0, int y1, int z0, int z1,
    double g0x, double g0y, double g0z, double g1x, double g1y, double g1z,
    double nax_d, double nay_d, double naz_d,
    double r_major_d, double r_tube_d,
    double add_kpa_d, double t_safe_d, double soot_signed_d, double plasma_frac_d,
    double u_jet_phys_d,
    double* out_pk2
) {
    if (out_pk2) { out_pk2[0] = 0.0; out_pk2[1] = 0.0; }
    if (!dir || !headers || !buf_f || !prev_solid) return 0;

    const float inv_vsc   = (float)(1.0 / (0.06 * (cs > 1.0e-295 ? cs : 1.0e-295)));
    const float r_major   = fmaxf(1.55f, (float)r_major_d);
    const float r_tube    = fmaxf(0.88f, fminf(r_major * 0.78f, (float)r_tube_d));
    const float add_pa    = (float)(fmin(145.0, add_kpa_d) * 1000.0);
    const bool  clean_vap = (soot_signed_d < 0.0);
    const float t_safe    = fmaxf(290.0f, (float)fabs(t_safe_d));
    const float pl_frac   = fminf(1.0f, fmaxf(0.0f, (float)plasma_frac_d));
    const float u_spd     = fmaxf(0.0f, (float)u_jet_phys_d);

    float nl = sqrtf((float)(nax_d * nax_d + nay_d * nay_d + naz_d * naz_d));
    const float nhx = (nl > 1.0e-6f) ? ((float)nax_d / nl) : 0.0f;
    const float nhy = (nl > 1.0e-6f) ? ((float)nay_d / nl) : 0.0f;
    const float nhz = (nl > 1.0e-6f) ? ((float)naz_d / nl) : 1.0f;

    const float sx = (float)(g1x - g0x), sy = (float)(g1y - g0y), sz = (float)(g1z - g0z);
    const float seg2 = sx * sx + sy * sy + sz * sz;

    int   touched  = 0;
    float max_pkpa = 0.0f;
    float max_tk   = 0.0f;

    for (int vz = z0; vz <= z1; vz++) {
        const float fz = (float)vz + 0.5f;
        for (int vy = y0; vy <= y1; vy++) {
            const float fy = (float)vy + 0.5f;
            for (int vx = x0; vx <= x1; vx++) {
                const int id = tmv_patm_idx(vx, vy, vz);
                if (prev_solid[id] != 0u) continue;

                const float fx = (float)vx + 0.5f;
                float tau = 1.0f;
                if (seg2 > 1.0e-6f) {
                    tau = ((fx - (float)g0x) * sx + (fy - (float)g0y) * sy + (fz - (float)g0z) * sz) / seg2;
                    if (tau < 0.0f) tau = 0.0f; else if (tau > 1.0f) tau = 1.0f;
                }
                const float dx = fx - ((float)g0x + tau * sx);
                const float dy = fy - ((float)g0y + tau * sy);
                const float dz = fz - ((float)g0z + tau * sz);

                const float s_par = dx * nhx + dy * nhy + dz * nhz;
                if (fabsf(s_par) > r_tube) continue;
                const float rx = dx - s_par * nhx;
                const float ry = dy - s_par * nhy;
                const float rz = dz - s_par * nhz;
                const float r_perp = sqrtf(rx * rx + ry * ry + rz * rz);
                const float dr_tor = r_perp - r_major;
                const float d_tube = sqrtf(dr_tor * dr_tor + s_par * s_par);
                if (d_tube > r_tube) continue;

                const int bi = ((vz >> 2) * 8 + (vy >> 2)) * 8 + (vx >> 2);
                const uint32_t sl = dir[bi];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                const uint32_t pid = sl & CPDE_PAYLOAD30;
                uint32_t* h8 = &headers[(size_t)pid * 8u];
                const int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                if (cpde_hdr_bit(h8, 2, bit)) continue;

                const float u    = d_tube / fmaxf(0.25f, r_tube);
                const float fall = 1.0f - 0.72f * u * u;
                float t_loc = t_safe;
                if (t_safe > 475.0f) {
                    float core_w = 1.0f - 1.45f * fmaxf(0.0f, u - 0.34f);
                    if (core_w < 0.0f) core_w = 0.0f; else if (core_w > 1.0f) core_w = 1.0f;
                    t_loc = 455.0f + (t_safe - 455.0f) * core_w;
                }
                const float denom = TMV_PATM_R_GAS * fmaxf(285.0f, t_loc);
                const float m_rho = 155000.0f / denom;

                const size_t sb   = (size_t)pid * TMV_PATM_STRIDE + (size_t)bit;
                const float  rold = buf_f[sb + 0u * 64u];
                if (rold >= m_rho) continue;
                const float dn     = (add_pa * fall) / denom;
                const float rnew   = fminf(m_rho, rold + dn);
                const float dn_eff = fmaxf(0.0f, rnew - rold);
                if (dn_eff <= 0.0001f) continue;

                const float told = buf_f[sb + 4u * 64u];
                const float tmix = fminf(2650.0f, (rold > 0.001f) ? ((rold * fmaxf(280.0f, told) + dn_eff * t_loc) / rnew) : t_loc);

                /* Poloidal Biot-Savart curl around the torus cross-section + forward ring translation */
                const float inv_rp = (r_perp > 1.0e-4f) ? (1.0f / r_perp) : 0.0f;
                const float erx = rx * inv_rp, ery = ry * inv_rp, erz = rz * inv_rp;
                const float inv_dt = 1.0f / fmaxf(0.25f, d_tube);
                const float pol_n  = (-dr_tor * inv_dt) * (0.58f * u_spd);
                const float pol_r  = (s_par   * inv_dt) * (0.58f * u_spd);
                const float utx = ((0.74f * u_spd + pol_n) * nhx + pol_r * erx) * inv_vsc;
                const float uty = ((0.74f * u_spd + pol_n) * nhy + pol_r * ery) * inv_vsc;
                const float utz = ((0.74f * u_spd + pol_n) * nhz + pol_r * erz) * inv_vsc;

                float nvx = fmaxf(-335.0f, fminf(335.0f, 0.34f * buf_f[sb + 5u * 64u] + 0.66f * utx));
                float nvy = fmaxf(-335.0f, fminf(335.0f, 0.34f * buf_f[sb + 6u * 64u] + 0.66f * uty));
                float nvz = fmaxf(-335.0f, fminf(335.0f, 0.34f * buf_f[sb + 7u * 64u] + 0.66f * utz));

                buf_f[sb + 0u * 64u] = rnew;
                buf_f[sb + 1u * 64u] = fminf(rnew, buf_f[sb + 1u * 64u] + 0.18f * (1.0f - pl_frac) * dn_eff);
                if (pl_frac > 0.12f) {
                    buf_f[sb + 3u * 64u] = fminf(rnew, buf_f[sb + 3u * 64u] + fmaxf(0.35f, pl_frac) * dn_eff);
                    if (fabs(soot_signed_d) > 0.04) {
                        if (clean_vap) buf_f[sb + 2u * 64u] = fminf(rnew, buf_f[sb + 2u * 64u] + 0.55f * dn_eff);
                        else           buf_f[sb + 8u * 64u] = fminf(5000.0f, buf_f[sb + 8u * 64u] + 0.65f * dn_eff);
                    }
                } else if (clean_vap) {
                    buf_f[sb + 2u * 64u] = fminf(rnew, buf_f[sb + 2u * 64u] + 1.15f * dn_eff);
                } else {
                    buf_f[sb + 8u * 64u] = fminf(5000.0f, buf_f[sb + 8u * 64u] + 1.32f * dn_eff);
                    if (t_loc > 880.0f) {
                        buf_f[sb + 3u * 64u] = fminf(rnew, buf_f[sb + 3u * 64u] + 0.14f * dn_eff);
                    }
                }
                buf_f[sb + 4u * 64u] = tmix;
                buf_f[sb + 5u * 64u] = nvx;
                buf_f[sb + 6u * 64u] = nvy;
                buf_f[sb + 7u * 64u] = nvz;

                const uint32_t msk = 1u << (uint32_t)(bit & 31);
                const int woff = bit >> 5;
                h8[0 + woff] |= msk;
                h8[4 + woff] |= msk;

                const float pkpa = 0.001f * rnew * TMV_PATM_R_GAS * tmix;
                if (pkpa > max_pkpa) max_pkpa = pkpa;
                if (tmix > max_tk)   max_tk   = tmix;
                touched++;
            }
        }
    }
    if (out_pk2) { out_pk2[0] = (double)max_pkpa; out_pk2[1] = (double)max_tk; }
    return touched;
}

/* ============================================================================
 * UNIFIED 3-PHASE `BlasVoxel` (`phase == 2u`) GAS CODEC (`PyramidBlas64` + `RingPool`)
 * Matches WGSL `cs_atmos_pack` & `tmv_decode_gas_voxel` bit-for-bit!
 * ============================================================================ */

static inline float tmv_patm_san_f32(float v, float lo, float hi) {
    if (!isfinite(v)) return 0.0f;
    return (v < lo) ? lo : ((v > hi) ? hi : v);
}

static inline uint32_t tmv_patm_encode_pkpa_q8(float p_kpa) {
    float p = tmv_patm_san_f32(p_kpa, 0.0f, 1600.0f);
    float u = sqrtf(p * (1.0f / 1600.0f));
    int q   = (int)roundf(u * 255.0f);
    if (q < 0)   q = 0;
    if (q > 255) q = 255;
    return (uint32_t)q;
}

static inline uint32_t tmv_patm_encode_temp_q7(float t_kel) {
    float t = tmv_patm_san_f32(t_kel, 0.0f, 65000.0f);
    if (t <= 315.0f) return 0u;
    int tq = (int)roundf((t - 300.0f) * 0.05f);
    if (tq < 1)   tq = 1;
    if (tq > 127) tq = 127;
    return (uint32_t)tq;
}

static inline uint32_t tmv_patm_pack_gas_voxel_word(
    float p_kpa, float t_kel,
    float soot_v, float vap_v, float arc_v,
    float c_pl, float o2_f, float co2_f, float c_tr, float c_frz, bool has_rho
) {
    float pk   = tmv_patm_san_f32(p_kpa,  0.0f, 65000.0f);
    float tk   = tmv_patm_san_f32(t_kel,  0.0f, 65000.0f);
    float sv   = tmv_patm_san_f32(soot_v, 0.0f, 3.0f);
    float vv   = tmv_patm_san_f32(vap_v,  0.0f, 3.0f);
    float av   = tmv_patm_san_f32(arc_v,  0.0f, 4.0f);
    float pl   = tmv_patm_san_f32(c_pl,   0.0f, 5000.0f);
    float o2   = tmv_patm_san_f32(o2_f,   0.0f, 1.0f);
    float co2f = tmv_patm_san_f32(co2_f,  0.0f, 1.0f);
    float tr   = tmv_patm_san_f32(c_tr,   0.0f, 5000.0f);
    float frz  = tmv_patm_san_f32(c_frz,  0.0f, 5000.0f);

    if (!has_rho && av <= 0.012f) return 0u;
    uint32_t tq = tmv_patm_encode_temp_q7(tk);
    const uint32_t ph_bits = (2u << 28u);

    if (av > 0.012f) {
        int fq = (int)roundf(fminf(1.0f, av * (1.0f / 3.1f)) * 31.0f);
        if (fq < 1) fq = 1; if (fq > 31) fq = 31;
        int s4 = (int)roundf(fminf(1.0f, sv * (1.0f / 2.4f)) * 15.0f);
        if (s4 < 0) s4 = 0; if (s4 > 15) s4 = 15;
        int p4 = (int)roundf(sqrtf(fminf(1600.0f, pk) * (1.0f / 1600.0f)) * 15.0f);
        if (p4 < 0) p4 = 0; if (p4 > 15) p4 = 15;
        uint32_t q8 = (uint32_t)s4 | ((uint32_t)p4 << 4u);
        return TMV_MAT_GAS_ARC | (q8 << 8u) | (tq << 16u) | ((uint32_t)fq << 23u) | ph_bits;
    }
    if (tr > 0.03f && tr * 0.45f >= sv && tr * 0.45f >= vv && tr >= pl * 0.55f && tr >= frz * 0.55f) {
        int fq = (int)roundf(fminf(1.0f, tr * (1.0f / 4.5f)) * 31.0f);
        if (fq < 1) fq = 1; if (fq > 31) fq = 31;
        uint32_t q8 = tmv_patm_encode_pkpa_q8(pk);
        return TMV_MAT_GAS_TRITIUM | (q8 << 8u) | (tq << 16u) | ((uint32_t)fq << 23u) | ph_bits;
    }
    if (pl > 0.03f && pl * 0.35f >= sv && pl * 0.35f >= vv && pl >= frz * 0.55f) {
        int fq = (int)roundf(fminf(1.0f, pl * (1.0f / 4.5f)) * 31.0f);
        if (fq < 1) fq = 1; if (fq > 31) fq = 31;
        uint32_t q8 = tmv_patm_encode_pkpa_q8(pk);
        return TMV_MAT_GAS_PLASMA | (q8 << 8u) | (tq << 16u) | ((uint32_t)fq << 23u) | ph_bits;
    }
    if (frz > 0.025f && frz * 0.55f >= sv) {
        float f_str = fminf(1.0f, frz * (1.0f / 3.8f) + vv * 0.45f);
        int fq = (int)roundf(f_str * 31.0f);
        if (fq < 1) fq = 1; if (fq > 31) fq = 31;
        uint32_t q8 = tmv_patm_encode_pkpa_q8(pk);
        return TMV_MAT_GAS_FREZON | (q8 << 8u) | (tq << 16u) | ((uint32_t)fq << 23u) | ph_bits;
    }
    if (sv > 0.025f && vv > 0.025f) {
        int sq = (int)roundf(fminf(1.0f, sv * (1.0f / 2.55f)) * 5.0f);
        int vq = (int)roundf(fminf(1.0f, vv * (1.0f / 2.55f)) * 4.0f);
        if (sq < 0) sq = 0; if (sq > 5) sq = 5;
        if (vq < 0) vq = 0; if (vq > 4) vq = 4;
        uint32_t fq = (uint32_t)(1 + sq * 5 + vq);
        uint32_t q8 = tmv_patm_encode_pkpa_q8(pk);
        return TMV_MAT_GAS_SMOKE_STEAM | (q8 << 8u) | (tq << 16u) | (fq << 23u) | ph_bits;
    }
    if (sv > 0.006f && sv >= vv) {
        int fq = (int)roundf(fminf(1.0f, sv * (1.0f / 2.55f)) * 31.0f);
        if (fq < 1) fq = 1; if (fq > 31) fq = 31;
        uint32_t q8 = tmv_patm_encode_pkpa_q8(pk);
        return TMV_MAT_GAS_SOOT | (q8 << 8u) | (tq << 16u) | ((uint32_t)fq << 23u) | ph_bits;
    }
    if (vv > 0.006f) {
        int fq = (int)roundf(fminf(1.0f, vv * (1.0f / 2.55f)) * 31.0f);
        if (fq < 1) fq = 1; if (fq > 31) fq = 31;
        uint32_t q8 = tmv_patm_encode_pkpa_q8(pk);
        return TMV_MAT_GAS_STEAM | (q8 << 8u) | (tq << 16u) | ((uint32_t)fq << 23u) | ph_bits;
    }
    if (has_rho && pk >= 0.08f && co2f > 0.22f && co2f > o2) {
        int fq = (int)roundf(fminf(1.0f, co2f) * 31.0f);
        if (fq < 1) fq = 1; if (fq > 31) fq = 31;
        uint32_t q8 = tmv_patm_encode_pkpa_q8(pk);
        if (q8 < 1u) q8 = 1u;
        return TMV_MAT_GAS_CO2 | (q8 << 8u) | (tq << 16u) | ((uint32_t)fq << 23u) | ph_bits;
    }
    if (has_rho && pk >= 0.08f) {
        int fq = 1 + (int)roundf(fminf(1.0f, o2 * (1.0f / 0.30f)) * 30.0f);
        if (fq < 1) fq = 1; if (fq > 31) fq = 31;
        uint32_t q8 = tmv_patm_encode_pkpa_q8(pk);
        if (q8 < 1u) q8 = 1u;
        return TMV_MAT_GAS_AIR | (q8 << 8u) | (tq << 16u) | ((uint32_t)fq << 23u) | ph_bits;
    }
    return 0u;
}

static inline uint32_t tmv_patm_eval_state_fold_word_c(const float* fold_pal, int pal_id) {
    if (!fold_pal || pal_id < 0 || pal_id >= 64) return 0u;
    const float* fp = &fold_pal[(size_t)pal_id * TMV_PATM_NCH];
    float rho   = tmv_patm_san_f32(fp[0], 0.0f, 5000.0f);
    float t_kel = tmv_patm_san_f32(fp[4], 0.0f, 65000.0f);
    float p_pa  = rho * TMV_PATM_R_GAS * t_kel;
    if (rho <= 1.0e-5f || p_pa <= 5.0f) return 0u;
    float p_kpa  = tmv_patm_san_f32(0.001f * p_pa, 0.0f, 65000.0f);
    float c_o2   = tmv_patm_san_f32(fp[1],  0.0f, 5000.0f);
    float vap_c  = tmv_patm_san_f32(fp[2],  0.0f, 5000.0f);
    float c_pl   = tmv_patm_san_f32(fp[3],  0.0f, 5000.0f);
    float soot_c = tmv_patm_san_f32(fp[8],  0.0f, 5000.0f);
    float c_co2  = tmv_patm_san_f32(fp[9],  0.0f, 5000.0f);
    float c_tr   = tmv_patm_san_f32(fp[10], 0.0f, 5000.0f);
    float c_frz  = tmv_patm_san_f32(fp[11], 0.0f, 5000.0f);
    float o2_f   = fminf(1.0f, fmaxf(0.0f, c_o2  / (rho + 1.0e-9f)));
    float co2_f  = fminf(1.0f, fmaxf(0.0f, c_co2 / (rho + 1.0e-9f)));
    float soot_v = (soot_c > 0.004f) ? (0.042f * soot_c + 0.34f * sqrtf(soot_c)) : 0.0f;
    float vap_v  = (vap_c  > 0.004f) ? (0.032f * vap_c  + 0.28f * sqrtf(vap_c))  : 0.0f;
    if (soot_c <= 0.01f * rho && c_co2 <= 0.22f * rho && c_tr <= 0.03f && c_pl <= 0.03f && c_frz <= 0.025f && t_kel < 318.0f) {
        float ux  = tmv_patm_san_f32(fp[5], -355.0f, 355.0f);
        float uy  = tmv_patm_san_f32(fp[6], -355.0f, 355.0f);
        float uz  = tmv_patm_san_f32(fp[7], -355.0f, 355.0f);
        float spd = sqrtf(ux * ux + uy * uy + uz * uz);
        if (spd > 38.0f && p_kpa > 1.0f) {
            float p2     = p_kpa * p_kpa;
            float p_nucl = p2 / (900.0f + p2);
            float v_fac  = (spd - 38.0f) / (140.0f + 0.65f * (spd - 38.0f));
            vap_v += 1.35f * v_fac * p_nucl;
        }
    }
    return tmv_patm_pack_gas_voxel_word(p_kpa, t_kel, soot_v, vap_v, 0.0f, c_pl, o2_f, co2_f, c_tr, c_frz, true);
}

static inline uint32_t tmv_patm_eval_cell_gas_word(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    const float* arc_glow32768, bool has_arc,
    int vx, int vy, int vz,
    bool* out_is_sol, float* out_pkpa, float* out_tkel,
    float* out_soot, float* out_vap, float* out_arc, float* out_cpl, float* out_o2f,
    float* out_co2f, float* out_ctr, float* out_cfrz
) {
    *out_is_sol = false;
    *out_pkpa = 0.0f; *out_tkel = 0.0f;
    *out_soot = 0.0f; *out_vap  = 0.0f; *out_arc = 0.0f;
    *out_cpl  = 0.0f; *out_o2f  = 0.0f; *out_co2f = 0.0f; *out_ctr = 0.0f; *out_cfrz = 0.0f;
    if (vx < 0 || vx > 31 || vy < 0 || vy > 31 || vz < 0 || vz > 31) return 0u;

    int id = tmv_patm_idx(vx, vy, vz);
    float arc_v = has_arc ? tmv_patm_san_f32(arc_glow32768[id], 0.0f, 4.0f) : 0.0f;
    int bi = ((vz >> 2) * 8 + (vy >> 2)) * 8 + (vx >> 2);
    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
    uint32_t sl = dir[bi];

    if (sl == 0u) {
        if (arc_v > 0.012f) {
            *out_tkel = 3200.0f; *out_arc = arc_v;
            return tmv_patm_pack_gas_voxel_word(0.0f, 3200.0f, 0.0f, 0.0f, arc_v, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false);
        }
        return 0u;
    }
    if ((sl & CPDE_FOLD_BIT) != 0u) {
        uint32_t pay = sl & CPDE_PAYLOAD30;
        if ((pay & 0x3FFF0000u) == CPDE_SOLID_FOLD_TAG) {
            *out_is_sol = true;
            if (arc_v > 0.012f) {
                *out_tkel = 3200.0f; *out_arc = arc_v;
                return tmv_patm_pack_gas_voxel_word(0.0f, 3200.0f, 0.0f, 0.0f, arc_v, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false);
            }
            return 0u;
        }
        if (fold_pal && (pay & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG) {
            const float* fp = &fold_pal[(size_t)(pay & 0x3Fu) * TMV_PATM_NCH];
            float rho   = tmv_patm_san_f32(fp[0], 0.0f, 5000.0f);
            float t_kel = tmv_patm_san_f32(fp[4], 0.0f, 65000.0f);
            float p_pa  = rho * TMV_PATM_R_GAS * t_kel;
            bool  has_r = (rho > 1.0e-5f && p_pa > 5.0f);
            if (!has_r && arc_v <= 0.012f) return 0u;
            if (!has_r) {
                *out_tkel = 3200.0f; *out_arc = arc_v;
                return tmv_patm_pack_gas_voxel_word(0.0f, 3200.0f, 0.0f, 0.0f, arc_v, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false);
            }
            float p_kpa  = tmv_patm_san_f32(0.001f * p_pa, 0.0f, 65000.0f);
            float c_o2   = tmv_patm_san_f32(fp[1],  0.0f, 5000.0f);
            float vap_c  = tmv_patm_san_f32(fp[2],  0.0f, 5000.0f);
            float c_pl   = tmv_patm_san_f32(fp[3],  0.0f, 5000.0f);
            float soot_c = tmv_patm_san_f32(fp[8],  0.0f, 5000.0f);
            float c_co2  = tmv_patm_san_f32(fp[9],  0.0f, 5000.0f);
            float c_tr   = tmv_patm_san_f32(fp[10], 0.0f, 5000.0f);
            float c_frz  = tmv_patm_san_f32(fp[11], 0.0f, 5000.0f);
            float o2_f   = fminf(1.0f, fmaxf(0.0f, c_o2  / (rho + 1.0e-9f)));
            float co2_f  = fminf(1.0f, fmaxf(0.0f, c_co2 / (rho + 1.0e-9f)));
            float soot_v = (soot_c > 0.004f) ? (0.042f * soot_c + 0.34f * sqrtf(soot_c)) : 0.0f;
            float vap_v  = (vap_c  > 0.004f) ? (0.032f * vap_c  + 0.28f * sqrtf(vap_c))  : 0.0f;
            *out_pkpa = p_kpa; *out_tkel = t_kel;
            *out_soot = soot_v; *out_vap = vap_v; *out_arc = arc_v;
            *out_cpl  = c_pl;   *out_o2f = o2_f;  *out_co2f = co2_f; *out_ctr = c_tr; *out_cfrz = c_frz;
            return tmv_patm_pack_gas_voxel_word(p_kpa, t_kel, soot_v, vap_v, arc_v, c_pl, o2_f, co2_f, c_tr, c_frz, true);
        }
        if (arc_v > 0.012f) {
            *out_tkel = 3200.0f; *out_arc = arc_v;
            return tmv_patm_pack_gas_voxel_word(0.0f, 3200.0f, 0.0f, 0.0f, arc_v, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false);
        }
        return 0u;
    }

    uint32_t pid = sl & CPDE_PAYLOAD30;
    if (cpde_hdr_bit(&headers[(size_t)pid * 8u], 2, bit)) {
        *out_is_sol = true;
        if (arc_v > 0.012f) {
            *out_tkel = 3200.0f; *out_arc = arc_v;
            return tmv_patm_pack_gas_voxel_word(0.0f, 3200.0f, 0.0f, 0.0f, arc_v, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false);
        }
        return 0u;
    }

    size_t sb   = (size_t)pid * TMV_PATM_STRIDE + (size_t)bit;
    float rho   = tmv_patm_san_f32(src_f[sb + 0u * 64u], 0.0f, 5000.0f);
    float t_kel = tmv_patm_san_f32(src_f[sb + 4u * 64u], 0.0f, 65000.0f);
    float p_pa  = rho * TMV_PATM_R_GAS * t_kel;
    bool  has_r = (rho > 1.0e-5f && p_pa > 5.0f);
    if (!has_r && arc_v <= 0.012f) return 0u;
    if (!has_r) {
        *out_tkel = 3200.0f; *out_arc = arc_v;
        return tmv_patm_pack_gas_voxel_word(0.0f, 3200.0f, 0.0f, 0.0f, arc_v, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false);
    }

    float p_kpa  = tmv_patm_san_f32(0.001f * p_pa, 0.0f, 65000.0f);
    if (arc_v > 0.012f && t_kel < 295.0f) t_kel = 295.0f;
    float c_o2   = tmv_patm_san_f32(src_f[sb + 1u  * 64u], 0.0f, 5000.0f);
    float vap_c  = tmv_patm_san_f32(src_f[sb + 2u  * 64u], 0.0f, 5000.0f);
    float c_pl   = tmv_patm_san_f32(src_f[sb + 3u  * 64u], 0.0f, 5000.0f);
    float soot_c = tmv_patm_san_f32(src_f[sb + 8u  * 64u], 0.0f, 5000.0f);
    float c_co2  = tmv_patm_san_f32(src_f[sb + 9u  * 64u], 0.0f, 5000.0f);
    float c_tr   = tmv_patm_san_f32(src_f[sb + 10u * 64u], 0.0f, 5000.0f);
    float c_frz  = tmv_patm_san_f32(src_f[sb + 11u * 64u], 0.0f, 5000.0f);
    float o2_f   = fminf(1.0f, fmaxf(0.0f, c_o2  / (rho + 1.0e-9f)));
    float co2_f  = fminf(1.0f, fmaxf(0.0f, c_co2 / (rho + 1.0e-9f)));

    float soot_v = (soot_c > 0.004f) ? (0.042f * soot_c + 0.34f * sqrtf(soot_c)) : 0.0f;
    float vap_v  = (vap_c  > 0.004f) ? (0.032f * vap_c  + 0.28f * sqrtf(vap_c))  : 0.0f;

    if (soot_c <= 0.01f * rho && c_co2 <= 0.22f * rho && c_tr <= 0.03f && c_pl <= 0.03f && c_frz <= 0.025f && t_kel < 318.0f) {
        float ux  = tmv_patm_san_f32(src_f[sb + 5u * 64u], -355.0f, 355.0f);
        float uy  = tmv_patm_san_f32(src_f[sb + 6u * 64u], -355.0f, 355.0f);
        float uz  = tmv_patm_san_f32(src_f[sb + 7u * 64u], -355.0f, 355.0f);
        float spd = sqrtf(ux * ux + uy * uy + uz * uz);
        if (spd > 38.0f && p_kpa > 1.0f) {
            float p2     = p_kpa * p_kpa;
            float p_nucl = p2 / (900.0f + p2);
            float v_fac  = (spd - 38.0f) / (140.0f + 0.65f * (spd - 38.0f));
            vap_v += 1.35f * v_fac * p_nucl;
        }
    }

    *out_pkpa = p_kpa; *out_tkel = t_kel;
    *out_soot = soot_v; *out_vap = vap_v; *out_arc = arc_v;
    *out_cpl  = c_pl;   *out_o2f = o2_f;  *out_co2f = co2_f; *out_ctr = c_tr; *out_cfrz = c_frz;
    return tmv_patm_pack_gas_voxel_word(p_kpa, t_kel, soot_v, vap_v, arc_v, c_pl, o2_f, co2_f, c_tr, c_frz, true);
}

/* Synthesize `32^3` `phase == 2u` `BlasVoxel` cells (`0u` in vacuum / interior solid) with 1-cell solid-wall boundary dilation! */
static inline void tmv_patm_pack_blas_cells_c(
    const uint32_t* dir, const uint32_t* headers, const float* src_f, const float* fold_pal,
    const float* arc_glow32768, double peak_arc,
    uint32_t* out_vox32768
) {
    memset(out_vox32768, 0, 32768u * sizeof(uint32_t));
    const bool has_arc = (arc_glow32768 != NULL) && (peak_arc > 0.012);
    static const int dx6[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy6[6] = {0, 0, -1, 1, 0, 0};
    static const int dz6[6] = {0, 0, 0, 0, -1, 1};

    for (int bi = 0; bi < 512; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u) continue;
        if ((sl & CPDE_FOLD_BIT) != 0u) {
            uint32_t pay = sl & CPDE_PAYLOAD30;
            if (!fold_pal || (pay & CPDE_FOLD_TAG_MASK) != CPDE_STATE_FOLD_TAG) continue;
            uint32_t fw = tmv_patm_eval_state_fold_word_c(fold_pal, (int)(pay & 0x3Fu));
            if (fw != 0u && !has_arc) {
                int bz = bi >> 6, by = (bi >> 3) & 7, bx = bi & 7;
                for (int lz = 0; lz < 4; lz++)
                    for (int ly = 0; ly < 4; ly++)
                        for (int lx = 0; lx < 4; lx++)
                            out_vox32768[tmv_patm_idx(bx * 4 + lx, by * 4 + ly, bz * 4 + lz)] = fw;
                continue;
            }
        }
        int bz = bi >> 6, by = (bi >> 3) & 7, bx = bi & 7;
        for (int lz = 0; lz < 4; lz++) {
            int vz = bz * 4 + lz;
            for (int ly = 0; ly < 4; ly++) {
                int vy = by * 4 + ly;
                for (int lx = 0; lx < 4; lx++) {
                    int vx = bx * 4 + lx;
                    int id = tmv_patm_idx(vx, vy, vz);
                    bool is_sol; float pk, tk, sv, vv, av, pl, o2, co2f, ctr, cfrz;
                    uint32_t w = tmv_patm_eval_cell_gas_word(
                        dir, headers, src_f, fold_pal, arc_glow32768, has_arc,
                        vx, vy, vz, &is_sol, &pk, &tk, &sv, &vv, &av, &pl, &o2, &co2f, &ctr, &cfrz);
                    if (w != 0u) out_vox32768[id] = w;
                }
            }
        }
    }

    if (has_arc) {
        for (int id = 0; id < 32768; id++) {
            if (out_vox32768[id] == 0u && arc_glow32768[id] > 0.012f) {
                out_vox32768[id] = tmv_patm_pack_gas_voxel_word(0.0f, 3200.0f, 0.0f, 0.0f, arc_glow32768[id], 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, false);
            }
        }
    }

    /* 1-cell solid boundary extrapolation so trilinear sampling hugs curved `sdf_q8` walls seamlessly */
    for (int bi = 0; bi < 512; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u) continue;
        bool is_stf = ((sl & CPDE_FOLD_BIT) != 0u) && (((sl & CPDE_PAYLOAD30) & CPDE_FOLD_TAG_MASK) == CPDE_STATE_FOLD_TAG);
        if ((sl & CPDE_FOLD_BIT) != 0u && !is_stf) continue;
        const uint32_t* hdr8 = is_stf ? NULL : &headers[(size_t)(sl & CPDE_PAYLOAD30) * 8u];
        int bz = bi >> 6, by = (bi >> 3) & 7, bx = bi & 7;
        for (int lz = 0; lz < 4; lz++) {
            int vz = bz * 4 + lz;
            for (int ly = 0; ly < 4; ly++) {
                int vy = by * 4 + ly;
                for (int lx = 0; lx < 4; lx++) {
                    int bit = cpde_local_bit(lx, ly, lz);
                    if (hdr8 && cpde_hdr_bit(hdr8, 2, bit)) continue;
                    int vx = bx * 4 + lx;
                    int id = tmv_patm_idx(vx, vy, vz);
                    if (out_vox32768[id] == 0u) continue;
                    for (int k = 0; k < 6; k++) {
                        int nx = vx + dx6[k], ny = vy + dy6[k], nz = vz + dz6[k];
                        if (nx < 0 || nx > 31 || ny < 0 || ny > 31 || nz < 0 || nz > 31) continue;
                        int nid = tmv_patm_idx(nx, ny, nz);
                        if (out_vox32768[nid] != 0u) continue;
                        if (!cpde_is_voxel_solid_global(dir, headers, 8, 2, nx, ny, nz)) continue;

                        float sum_p = 0.0f, sum_t = 0.0f, sum_s = 0.0f, sum_v = 0.0f, sum_a = 0.0f, max_pl = 0.0f, sum_o2 = 0.0f, sum_co2 = 0.0f, max_tr = 0.0f, max_frz = 0.0f;
                        int cnt = 0;
                        for (int d2 = 0; d2 < 6; d2++) {
                            bool nsol; float pk, tk, sv, vv, av, pl, o2, co2f, ctr, cfrz;
                            uint32_t mw = tmv_patm_eval_cell_gas_word(
                                dir, headers, src_f, fold_pal, arc_glow32768, has_arc,
                                nx + dx6[d2], ny + dy6[d2], nz + dz6[d2],
                                &nsol, &pk, &tk, &sv, &vv, &av, &pl, &o2, &co2f, &ctr, &cfrz);
                            if (!nsol && mw != 0u) {
                                sum_p   += pk;
                                sum_t   += (tk > 10.0f) ? tk : 295.0f;
                                sum_s   += sv;
                                sum_v   += vv;
                                sum_a   += av;
                                if (pl > max_pl) max_pl = pl;
                                sum_o2  += o2;
                                sum_co2 += co2f;
                                if (ctr > max_tr)  max_tr  = ctr;
                                if (cfrz > max_frz) max_frz = cfrz;
                                cnt++;
                            }
                        }
                        if (cnt > 0) {
                            float inv_c = 1.0f / (float)cnt;
                            out_vox32768[nid] = tmv_patm_pack_gas_voxel_word(
                                sum_p * inv_c, sum_t * inv_c,
                                sum_s * inv_c * 0.94f, sum_v * inv_c * 0.94f, sum_a * inv_c * 0.94f,
                                max_pl, sum_o2 * inv_c, sum_co2 * inv_c, max_tr, max_frz, (sum_p * inv_c) > 0.005f);
                        }
                    }
                }
            }
        }
    }
}

/* Classify a `4x4x4` gas brick `(bx, by, bz)` from `vox32768`:
 *   returns `0` = all-zero vacuum (`dir = 0u`),
 *           `1` = uniform `FOLD_BIT` gas (`out_info3[0] = uniform_raw_word`),
 *           `2` = unfolded `RingPool` gas brick (`out_info3[1] = occ_lo, out_info3[2] = occ_hi`, `out_cells64` filled) */
static inline int tmv_patm_extract_gas_brick_c(
    const uint32_t* vox32768, int bx, int by, int bz,
    uint32_t* out_info3, uint32_t* out_cells64
) {
    uint32_t olo = 0u, ohi = 0u;
    uint32_t first_w = 0u;
    bool has_first = false;
    bool all_same  = true;

    for (int lz = 0; lz < 4; lz++) {
        int vz = bz * 4 + lz;
        for (int ly = 0; ly < 4; ly++) {
            int vy = by * 4 + ly;
            for (int lx = 0; lx < 4; lx++) {
                int vx  = bx * 4 + lx;
                int bit = lx | (ly << 2) | (lz << 4);
                uint32_t w = vox32768[tmv_patm_idx(vx, vy, vz)];
                out_cells64[bit] = w;
                if (!has_first) {
                    first_w   = w;
                    has_first = true;
                } else if (w != first_w) {
                    all_same = false;
                }
                if (w != 0u) {
                    if (bit < 32) olo |= (1u << (uint32_t)bit);
                    else          ohi |= (1u << (uint32_t)(bit - 32));
                }
            }
        }
    }
    out_info3[0] = first_w;
    out_info3[1] = olo;
    out_info3[2] = ohi;
    if ((olo | ohi) == 0u) return 0;
    if (all_same && first_w != 0u) return 1;
    return 2;
}

/* Mark candidate `RingPool` bricks `out_cand512[0..511]` for GPU zero-copy `cs_atmos_pack`
 * (every unfolded `PdeGrid` brick + 6-neighbor bricks for 1-cell wall dilation & GPU frontier + live Tesla arc bricks!) */
static inline int tmv_patm_cand_gpu_bricks_c(
    const uint32_t* pde_dir, const float* arc_glow32768, double peak_arc, uint8_t* out_cand512
) {
    memset(out_cand512, 0, 512u);
    static const int dx6[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy6[6] = {0, 0, -1, 1, 0, 0};
    static const int dz6[6] = {0, 0, 0, 0, -1, 1};

    for (int bi = 0; bi < 512; bi++) {
        uint32_t sl = pde_dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        out_cand512[bi] = 1u;
        int bz = bi >> 6, by = (bi >> 3) & 7, bx = bi & 7;
        for (int k = 0; k < 6; k++) {
            int nbx = bx + dx6[k], nby = by + dy6[k], nbz = bz + dz6[k];
            if (nbx >= 0 && nbx < 8 && nby >= 0 && nby < 8 && nbz >= 0 && nbz < 8) {
                out_cand512[(nbz * 8 + nby) * 8 + nbx] = 1u;
            }
        }
    }
    if (arc_glow32768 != NULL && peak_arc > 0.012) {
        for (int bz = 0; bz < 8; bz++) {
            for (int by = 0; by < 8; by++) {
                for (int bx = 0; bx < 8; bx++) {
                    int bi = (bz * 8 + by) * 8 + bx;
                    if (out_cand512[bi] != 0u) continue;
                    bool hit = false;
                    for (int lz = 0; lz < 4 && !hit; lz++) {
                        for (int ly = 0; ly < 4 && !hit; ly++) {
                            for (int lx = 0; lx < 4; lx++) {
                                if (arc_glow32768[tmv_patm_idx(bx * 4 + lx, by * 4 + ly, bz * 4 + lz)] > 0.012f) {
                                    hit = true;
                                    break;
                                }
                            }
                        }
                    }
                    if (hit) out_cand512[bi] = 1u;
                }
            }
        }
    }
    int n_cand = 0;
    for (int bi = 0; bi < 512; bi++) {
        if (out_cand512[bi] != 0u) n_cand++;
    }
    return n_cand;
}

/* ============================================================================
 * 3D ELECTRICITY, `I^2 * R` JOULE HEATING & DIELECTRIC PLASMA LIGHTNING ENGINE
 * Powered by `carp-pde` (`PdeGrid.solve-eikonal!` + `PdeGrid.solve-poisson!`)!
 * ============================================================================ */

static inline float tmv_patm_hash01(int x, int y, int z, int seed) {
    uint32_t h = (uint32_t)(x * 73856093) ^ (uint32_t)(y * 19349663) ^
                 (uint32_t)(z * 83492791) ^ (uint32_t)(seed * 2654435761u);
    h ^= (h >> 13);
    h *= 1274126177u;
    h ^= (h >> 16);
    return (float)(h & 0xFFFFu) * (1.0f / 65535.0f);
}

static inline double tmv_patm_decay_arc_c(float* arc32768, double dt) {
    if (!arc32768) return 0.0;
    float damp = expf(-4.2f * fmaxf(0.0f, (float)dt));
    float pk   = 0.0f;
    for (int i = 0; i < 32768; i++) {
        float v = arc32768[i] * damp;
        if (v < 0.008f) v = 0.0f;
        arc32768[i] = v;
        if (v > pk) pk = v;
    }
    return (double)pk;
}

static inline void tmv_patm_set_egrid_voxel(
    const uint32_t* edir, uint32_t* ehdr, float* ebuf, float* edst, uint8_t* emat,
    int vx, int vy, int vz, bool is_insulator, uint8_t mat_id, float volt_v, float spd_v
) {
    int bi = ((vz >> 2) * 8 + (vy >> 2)) * 8 + (vx >> 2);
    uint32_t sl = edir[bi];
    if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) return;
    uint32_t pid = sl & CPDE_PAYLOAD30;
    uint32_t* h8 = &ehdr[(size_t)pid * 8u];
    int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
    uint32_t msk = 1u << (uint32_t)(bit & 31);
    int woff = (bit >> 5);
    if (is_insulator) {
        h8[2 + woff] |= msk;
    } else {
        h8[2 + woff] &= ~msk;
    }
    h8[0 + woff] |= msk;
    h8[4 + woff] |= msk;
    emat[(size_t)pid * 64u + (size_t)bit] = mat_id;
    size_t sb = (size_t)pid * 3u * 64u + (size_t)bit;
    ebuf[sb + 0u * 64u] = volt_v;
    ebuf[sb + 1u * 64u] = spd_v;
    ebuf[sb + 2u * 64u] = 0.0f;
    if (edst) {
        edst[sb + 0u * 64u] = volt_v;
        edst[sb + 1u * 64u] = spd_v;
        edst[sb + 2u * 64u] = 0.0f;
    }
}

/* Prepare `32^3` `egrid` (`3` channels: `[volt_or_dist, speed_or_temp, scratch]`) from `PdeAtmosGrid`:
 *   - Insulating solids (`Basalt = 1`, `Amethyst = 8`, `sigma <= 0.01`) -> `is_insulator = true` (`0.0` leak!)
 *   - Conductive solids (`Gold = 7`, `Obsidian = 4`, `Crystal = 5/6`, `Rift = 2`, `Water = 9`, `Magma = 10`) -> open in `egrid` with `mat_id`!
 *   - Thermally ionized plasma/flame (`T > 900 K` or `plasma > 0.05 && T > 480 K`) -> `mat = 22` (`sigma = 0.65`)
 *   - Neutral gas / vacuum -> `mat = 0`, dielectric streamer speed `F = (1 + 0.6 * plasma_frac) * jitter`!
 *   - Auto-discovers connected conductor network around `(hx, hy, hz)` so 1-key `Key L` energizes full circuits
 *     (`out_pins7 = [ax, ay, az, gx, gy, gz, need_streamer]`), and seeds `T = 0` (`mat = 21`) at `(gx, gy, gz)` for `solve-eikonal!`! */
static inline void tmv_patm_prep_electro_c(
    const uint8_t* prev_solid, const uint8_t* next_mat,
    const uint32_t* pdir, const uint32_t* phdr, const float* pbuf, const float* pfold_pal,
    const uint32_t* edir, uint32_t* ehdr, float* ebuf, float* edst, uint8_t* emat,
    const float* mat_lut, uint8_t* vis_u8, int* bfs_q,
    int sx, int sy, int sz, int hx, int hy, int hz,
    int ugx, int ugy, int ugz, int zap_seed,
    int* out_pins7
) {
    sx = (sx < 1) ? 1 : ((sx > 30) ? 30 : sx);
    sy = (sy < 1) ? 1 : ((sy > 30) ? 30 : sy);
    sz = (sz < 1) ? 1 : ((sz > 30) ? 30 : sz);
    hx = (hx < 1) ? 1 : ((hx > 30) ? 30 : hx);
    hy = (hy < 1) ? 1 : ((hy > 30) ? 30 : hy);
    hz = (hz < 1) ? 1 : ((hz > 30) ? 30 : hz);

    /* Mark outer `0, 31` border shell as insulating box boundary in `egrid` */
    const float t_inf = 1000000.0f;
    for (int z = 0; z < 32; z++) {
        for (int y = 0; y < 32; y++) {
            for (int x = 0; x < 32; x++) {
                if (x == 0 || x == 31 || y == 0 || y == 31 || z == 0 || z == 31) {
                    tmv_patm_set_egrid_voxel(edir, ehdr, ebuf, edst, emat, x, y, z, true, 1u, 0.0f, 0.01f);
                    continue;
                }
                int id = tmv_patm_idx(x, y, z);
                uint8_t sk = prev_solid[id];
                uint8_t m  = next_mat[id];
                if (sk != 0u) {
                    float sig = cpde_lut_sigma(mat_lut, (int)m, 295.0f);
                    if (sig > 0.01f) {
                        tmv_patm_set_egrid_voxel(edir, ehdr, ebuf, edst, emat, x, y, z, false, m, t_inf, 4.0f + 16.0f * sig);
                    } else {
                        tmv_patm_set_egrid_voxel(edir, ehdr, ebuf, edst, emat, x, y, z, true, 1u, 0.0f, 0.01f);
                    }
                } else {
                    float rho = tmv_patm_read_ch(pdir, phdr, pbuf, pfold_pal, 0, x, y, z);
                    float cpl = tmv_patm_read_ch(pdir, phdr, pbuf, pfold_pal, 3, x, y, z);
                    float tk  = tmv_patm_read_ch(pdir, phdr, pbuf, pfold_pal, 4, x, y, z);
                    bool ion  = (rho > 1.0e-4f) && (tk > 900.0f || (cpl > 0.05f && tk > 480.0f));
                    float jit = 0.72f + 0.56f * tmv_patm_hash01(x, y, z, zap_seed);
                    float pf  = (rho > 1.0e-4f) ? fminf(1.0f, cpl / (rho + 1.0e-6f)) : 0.0f;
                    float spd = ion ? 7.5f : ((1.0f + 0.85f * pf) * jit);
                    tmv_patm_set_egrid_voxel(edir, ehdr, ebuf, edst, emat, x, y, z, false, ion ? 22u : 0u, t_inf, spd);
                }
            }
        }
    }

    /* Check if `(hx, hy, hz)` touches a conductive voxel (`sigma > 0.01`) within `r <= 2` */
    int c_hit = -1;
    int best_d2 = 999;
    for (int dz = -2; dz <= 2; dz++) {
        for (int dy = -2; dy <= 2; dy++) {
            for (int dx = -2; dx <= 2; dx++) {
                int d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > 4 || d2 >= best_d2) continue;
                int nx = hx + dx, ny = hy + dy, nz = hz + dz;
                if (nx < 1 || nx > 30 || ny < 1 || ny > 30 || nz < 1 || nz > 30) continue;
                int nid = tmv_patm_idx(nx, ny, nz);
                if (prev_solid[nid] != 0u && cpde_lut_sigma(mat_lut, (int)next_mat[nid], 295.0f) > 0.01f) {
                    best_d2 = d2;
                    c_hit   = nid;
                }
            }
        }
    }

    int ax = sx, ay = sy, az = sz;
    int gx = hx, gy = hy, gz = hz;
    int need_streamer = 1;

    if (c_hit >= 0) {
        ax = c_hit & 31; ay = (c_hit >> 5) & 31; az = (c_hit >> 10) & 31;
        /* BFS across connected `sigma > 0.01` conductor voxels to check connectivity & find farthest return terminal! */
        memset(vis_u8, 0, 32768u);
        int qh = 0, qt = 0;
        bfs_q[qt++] = c_hit;
        vis_u8[c_hit] = 1u;
        int far_id = c_hit;
        static const int dx6[6] = {-1, 1, 0, 0, 0, 0};
        static const int dy6[6] = {0, 0, -1, 1, 0, 0};
        static const int dz6[6] = {0, 0, 0, 0, -1, 1};
        while (qh < qt) {
            int cur = bfs_q[qh++];
            far_id = cur;
            int cx = cur & 31, cy = (cur >> 5) & 31, cz = (cur >> 10) & 31;
            for (int k = 0; k < 6; k++) {
                int nx = cx + dx6[k], ny = cy + dy6[k], nz = cz + dz6[k];
                if (nx < 1 || nx > 30 || ny < 1 || ny > 30 || nz < 1 || nz > 30) continue;
                int nid = tmv_patm_idx(nx, ny, nz);
                if (vis_u8[nid] == 0u && prev_solid[nid] != 0u &&
                    cpde_lut_sigma(mat_lut, (int)next_mat[nid], 295.0f) > 0.01f) {
                    vis_u8[nid] = 1u;
                    bfs_q[qt++] = nid;
                }
            }
        }

        if (ugx >= 1 && ugx <= 30 && ugy >= 1 && ugy <= 30 && ugz >= 1 && ugz <= 30) {
            gx = ugx; gy = ugy; gz = ugz;
            int gid = tmv_patm_idx(gx, gy, gz);
            need_streamer = (vis_u8[gid] != 0u) ? 0 : 1;
        } else if (far_id != c_hit) {
            gx = far_id & 31; gy = (far_id >> 5) & 31; gz = (far_id >> 10) & 31;
            need_streamer = 0; /* Pure connected solid-conductor circuit -> 0 parallel air short-circuit! */
        } else {
            /* Single isolated conductive voxel -> arc from `(sx, sy, sz)` to `(ax, ay, az)`! */
            ax = sx; ay = sy; az = sz;
            gx = c_hit & 31; gy = (c_hit >> 5) & 31; gz = (c_hit >> 10) & 31;
            need_streamer = 1;
        }
    } else if (ugx >= 1 && ugx <= 30 && ugy >= 1 && ugy <= 30 && ugz >= 1 && ugz <= 30) {
        ax = hx; ay = hy; az = hz;
        gx = ugx; gy = ugy; gz = ugz;
        need_streamer = 1;
    }

    if (ax == gx && ay == gy && az == gz) {
        if (ax > 2) ax -= 2; else ax += 2;
        need_streamer = 1;
    }

    /* Ensure `(ax, ay, az)` and `(gx, gy, gz)` are open in `egrid` and seed `T = 0` (`mat = 21`) at `(gx, gy, gz)`! */
    tmv_patm_set_egrid_voxel(edir, ehdr, ebuf, edst, emat, ax, ay, az, false,
        (prev_solid[tmv_patm_idx(ax, ay, az)] != 0u) ? next_mat[tmv_patm_idx(ax, ay, az)] : 0u, 1000000.0f, 10.0f);
    tmv_patm_set_egrid_voxel(edir, ehdr, ebuf, edst, emat, gx, gy, gz, false, 21u, 0.0f, 10.0f);

    out_pins7[0] = ax; out_pins7[1] = ay; out_pins7[2] = az;
    out_pins7[3] = gx; out_pins7[4] = gy; out_pins7[5] = gz;
    out_pins7[6] = need_streamer;
}

/* After `PdeGrid.solve-eikonal!` computes geodesic arrival time `T(x)` in `egrid` `ch 0`:
 *   1. If `need_streamer != 0`, traces 26-neighbor steepest descent `-grad(T)` from `(ax, ay, az)` to `(gx, gy, gz)`
 *      and tags open air/vacuum breakdown cells along the filament as `mat = 22` (`sigma = 0.65` ionized plasma streamer!).
 *   2. Also paints visual incoming streamer glow along `(sx, sy, sz) -> (ax, ay, az)` if distinct!
 *   3. Resets `egrid` `ch 0` (`volt`) for `PdeGrid.solve-poisson!` (`mat = 20` `+voltage_v` at Anode, `mat = 21` `0 V` at Ground)! */
static inline int tmv_patm_trace_streamer_and_pin_c(
    const uint8_t* prev_solid,
    const uint32_t* edir, uint32_t* ehdr, float* ebuf, float* edst, uint8_t* emat,
    float* arc_glow32768,
    int sx, int sy, int sz,
    const int* pins7, double voltage_v
) {
    int ax = pins7[0], ay = pins7[1], az = pins7[2];
    int gx = pins7[3], gy = pins7[4], gz = pins7[5];
    int need_streamer = pins7[6];
    int streamer_len = 0;

    if (need_streamer != 0) {
        static const int dx6s[6] = {-1, 1, 0, 0, 0, 0};
        static const int dy6s[6] = {0, 0, -1, 1, 0, 0};
        static const int dz6s[6] = {0, 0, 0, 0, -1, 1};
        int cx = ax, cy = ay, cz = az;
        for (int step = 0; step < 256; step++) {
            int id = tmv_patm_idx(cx, cy, cz);
            int cbi = ((cz >> 2) * 8 + (cy >> 2)) * 8 + (cx >> 2);
            uint32_t cpid = edir[cbi] & CPDE_PAYLOAD30;
            int cbit = cpde_local_bit(cx & 3, cy & 3, cz & 3);
            float cur_t = ebuf[((size_t)cpid * 3u + 0u) * 64u + (size_t)cbit];
            if (prev_solid[id] == 0u) {
                emat[(size_t)cpid * 64u + (size_t)cbit] = 22u;
                if (arc_glow32768 && arc_glow32768[id] < 1.85f) arc_glow32768[id] = 1.85f;
            }
            streamer_len++;
            if (cx == gx && cy == gy && cz == gz) break;

            /* 6-face orthogonal steepest descent along `-grad(T)`:
             * matches both Godunov 6-face Eikonal causality (zero diagonal corner-clipping through Basalt!)
             * and `PdeGrid.solve-poisson!` 7-point FVM face-flux connectivity! */
            float best_score = 1.0e12f;
            float best_raw_t = cur_t;
            int bxn = cx, byn = cy, bzn = cz;
            for (int d = 0; d < 6; d++) {
                int nx = cx + dx6s[d], ny = cy + dy6s[d], nz = cz + dz6s[d];
                if (nx < 1 || nx > 30 || ny < 1 || ny > 30 || nz < 1 || nz > 30) continue;
                int nbi = ((nz >> 2) * 8 + (ny >> 2)) * 8 + (nx >> 2);
                uint32_t nsl = edir[nbi];
                if (nsl == 0u || (nsl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t npid = nsl & CPDE_PAYLOAD30;
                int nbit = cpde_local_bit(nx & 3, ny & 3, nz & 3);
                if (cpde_hdr_bit(&ehdr[(size_t)npid * 8u], 2, nbit)) continue;
                float tv = ebuf[((size_t)npid * 3u + 0u) * 64u + (size_t)nbit];
                if (tv >= cur_t) continue;
                float score = tv + (float)(abs(nx - gx) + abs(ny - gy) + abs(nz - gz)) * 1.0e-4f;
                if (score < best_score) {
                    best_score = score;
                    best_raw_t = tv;
                    bxn = nx; byn = ny; bzn = nz;
                }
            }
            if ((bxn == cx && byn == cy && bzn == cz) || !(best_raw_t < cur_t)) {
                /* Sealed insulator wall between Anode & Ground: stop streamer at barrier (0 dielectric leak!) */
                break;
            }
            cx = bxn; cy = byn; cz = bzn;
        }
    }

    /* Visual incoming streamer from muzzle/entry `(sx, sy, sz)` to `(ax, ay, az)` when energizing a conductor remotely! */
    sx = (sx < 1) ? 1 : ((sx > 30) ? 30 : sx);
    sy = (sy < 1) ? 1 : ((sy > 30) ? 30 : sy);
    sz = (sz < 1) ? 1 : ((sz > 30) ? 30 : sz);
    if (arc_glow32768 && (abs(sx - ax) + abs(sy - ay) + abs(sz - az) >= 2)) {
        int nst = abs(sx - ax) + abs(sy - ay) + abs(sz - az);
        for (int k = 0; k <= nst; k++) {
            float u = (float)k / (float)nst;
            float wob = sinf(u * 12.566f) * 0.65f;
            int lx = (int)roundf((1.0f - u) * (float)sx + u * (float)ax + wob);
            int ly = (int)roundf((1.0f - u) * (float)sy + u * (float)ay - 0.5f * wob);
            int lz = (int)roundf((1.0f - u) * (float)sz + u * (float)az);
            lx = (lx < 1) ? 1 : ((lx > 30) ? 30 : lx);
            ly = (ly < 1) ? 1 : ((ly > 30) ? 30 : ly);
            lz = (lz < 1) ? 1 : ((lz > 30) ? 30 : lz);
            int lid = tmv_patm_idx(lx, ly, lz);
            if (prev_solid[lid] == 0u && arc_glow32768[lid] < 1.55f) {
                arc_glow32768[lid] = 1.55f;
            }
        }
    }

    /* Reset `egrid` `ch 0` (`volt`) to `0.5 * V` initial guess on active conductors/streamers,
     * and pin Anode `(ax, ay, az)` (`mat = 20, +V`) and Ground `(gx, gy, gz)` (`mat = 21, 0 V`)! */
    float v_hi  = (float)voltage_v;
    float v_mid = 0.5f * v_hi;
    for (int bi = 0; bi < 512; bi++) {
        uint32_t sl = edir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        const uint32_t* h8 = &ehdr[(size_t)pid * 8u];
        for (int bit = 0; bit < 64; bit++) {
            uint8_t m = emat[(size_t)pid * 64u + (size_t)bit];
            bool ins  = cpde_hdr_bit(h8, 2, bit) || (m == 0u);
            float v0  = ins ? 0.0f : v_mid;
            size_t sb = (size_t)pid * 3u * 64u + (size_t)bit;
            ebuf[sb + 0u * 64u] = v0;
            ebuf[sb + 1u * 64u] = 295.0f;
            if (edst) {
                edst[sb + 0u * 64u] = v0;
                edst[sb + 1u * 64u] = 295.0f;
            }
        }
    }
    tmv_patm_set_egrid_voxel(edir, ehdr, ebuf, edst, emat, ax, ay, az, false, 20u, v_hi, 295.0f);
    tmv_patm_set_egrid_voxel(edir, ehdr, ebuf, edst, emat, gx, gy, gz, false, 21u, 0.0f, 295.0f);
    return streamer_len;
}

/* Evaluate conservative face-flux `I^2 * R` Joule power (`J^2 / sigma`) from converged `egrid` potential `ch 0`:
 *   - Writes `joule_solid32768[id]` (`dT` in Kelvin) for solid conductor voxels (`Obsidian` heats `> 6x` hotter than `Gold`!)
 *   - Superheats open gas/SS13-Plasma cells in `pgrid` along the arc (`+2,950 K` -> instant `P = rho * R * T` thunderclap
 *     shockwave + SS13 Plasma ignition!) and writes volumetric `arc_glow32768[id]`!
 *   - Writes `[n_energized, max_solid_dT, max_arc_glow]` into `out_stats3`. */
static inline void tmv_patm_apply_joule_and_arc_c(
    const uint8_t* prev_solid,
    const uint32_t* edir, const uint32_t* ehdr, const float* ebuf, const uint8_t* emat,
    const float* mat_lut,
    const uint32_t* pdir, uint32_t* phdr, float* pbuf, float* pdst,
    float* joule_solid32768, float* arc_glow32768,
    double* out_stats3
) {
    memset(joule_solid32768, 0, 32768u * sizeof(float));
    int   n_energized = 0;
    float max_sdt     = 0.0f;
    float max_arc     = 0.0f;

    static const int dx6[6] = {1, -1, 0, 0, 0, 0};
    static const int dy6[6] = {0, 0, 1, -1, 0, 0};
    static const int dz6[6] = {0, 0, 0, 0, 1, -1};

    for (int z = 1; z <= 30; z++) {
        for (int y = 1; y <= 30; y++) {
            for (int x = 1; x <= 30; x++) {
                int bi = ((z >> 2) * 8 + (y >> 2)) * 8 + (x >> 2);
                uint32_t sl = edir[bi];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                const uint32_t* h8 = &ehdr[(size_t)pid * 8u];
                int bit = cpde_local_bit(x & 3, y & 3, z & 3);
                if (cpde_hdr_bit(h8, 2, bit)) continue;

                int m_c = (int)emat[(size_t)pid * 64u + (size_t)bit];
                bool is_pin = cpde_lut_is_dirichlet(mat_lut, m_c);
                float sig_c = is_pin ? 1.0f : cpde_lut_sigma(mat_lut, m_c, 295.0f);
                if (sig_c <= 1.0e-5f) continue;

                float phi_c = ebuf[((size_t)pid * 3u + 0u) * 64u + (size_t)bit];
                float power = 0.0f;
                bool  adj_open = false;

                for (int d = 0; d < 6; d++) {
                    int nx = x + dx6[d], ny = y + dy6[d], nz = z + dz6[d];
                    if (prev_solid[tmv_patm_idx(nx, ny, nz)] == 0u) adj_open = true;
                    int nbi = ((nz >> 2) * 8 + (ny >> 2)) * 8 + (nx >> 2);
                    uint32_t nsl = edir[nbi];
                    if (nsl == 0u || (nsl & CPDE_FOLD_BIT) != 0u) continue;
                    uint32_t npid = nsl & CPDE_PAYLOAD30;
                    int nbit = cpde_local_bit(nx & 3, ny & 3, nz & 3);
                    if (cpde_hdr_bit(&ehdr[(size_t)npid * 8u], 2, nbit)) continue;
                    int m_nb = (int)emat[(size_t)npid * 64u + (size_t)nbit];
                    float sig_n = cpde_lut_is_dirichlet(mat_lut, m_nb) ? 1.0f : cpde_lut_sigma(mat_lut, m_nb, 295.0f);
                    if (sig_n <= 1.0e-5f) continue;
                    float sig_f = (2.0f * sig_c * sig_n) / (sig_c + sig_n);
                    float phi_n = ebuf[((size_t)npid * 3u + 0u) * 64u + (size_t)nbit];
                    float jf    = sig_f * (phi_n - phi_c);
                    power += 0.5f * (jf * jf) / sig_c;
                }

                if (power <= 1.0e-3f) continue;
                n_energized++;
                int id = tmv_patm_idx(x, y, z);

                if (prev_solid[id] != 0u) {
                    /* Solid conductor `I^2 * R` Joule heating (`Gold sigma=1.0`, `Obsidian sigma=0.14` -> `7.14x` higher dT!) */
                    float dt_sol = fminf(1850.0f, 0.042f * power);
                    joule_solid32768[id] = dt_sol;
                    if (dt_sol > max_sdt) max_sdt = dt_sol;
                    if (adj_open && arc_glow32768) {
                        float cor = fminf(1.25f, 0.22f + 0.015f * sqrtf(power));
                        if (cor > arc_glow32768[id]) arc_glow32768[id] = cor;
                    }
                } else {
                    /* Open gas / SS13 Plasma / vacuum lightning streamer channel! */
                    float gl = fminf(2.50f, 0.95f + 0.028f * sqrtf(power));
                    if (arc_glow32768) {
                        if (gl > arc_glow32768[id]) arc_glow32768[id] = gl;
                        /* Soft 6-neighbor volumetric corona halo */
                        for (int d = 0; d < 6; d++) {
                            int nid = tmv_patm_idx(x + dx6[d], y + dy6[d], z + dz6[d]);
                            if (prev_solid[nid] == 0u && arc_glow32768[nid] < 0.38f * gl) {
                                arc_glow32768[nid] = 0.38f * gl;
                            }
                        }
                    }

                    /* Superheat open gas in `pgrid` -> instant `P = rho * R_GAS * temp` thunderclap shockwave & Plasma fire! */
                    uint32_t psl = pdir[bi];
                    if (psl != 0u && (psl & CPDE_FOLD_BIT) == 0u) {
                        uint32_t ppid = psl & CPDE_PAYLOAD30;
                        if (!cpde_hdr_bit(&phdr[(size_t)ppid * 8u], 2, bit)) {
                            size_t psb = (size_t)ppid * TMV_PATM_STRIDE + (size_t)bit;
                            float rho = pbuf[psb + 0u * 64u];
                            if (rho > 1.0e-4f) {
                                float t_old = pbuf[psb + 4u * 64u];
                                float t_arc = fminf(4600.0f, fmaxf(t_old, 3150.0f) + 0.12f * power);
                                pbuf[psb + 4u * 64u] = t_arc;
                                if (pdst) pdst[psb + 4u * 64u] = t_arc;
                                phdr[(size_t)ppid * 8u + 4u] = ~phdr[(size_t)ppid * 8u + 2u];
                                phdr[(size_t)ppid * 8u + 5u] = ~phdr[(size_t)ppid * 8u + 3u];

                                /* Outward radial thunderclap acoustic/pressure velocity kick on 6 open neighbors! */
                                for (int d = 0; d < 6; d++) {
                                    int nx = x + dx6[d], ny = y + dy6[d], nz = z + dz6[d];
                                    int nbi = ((nz >> 2) * 8 + (ny >> 2)) * 8 + (nx >> 2);
                                    uint32_t npsl = pdir[nbi];
                                    if (npsl == 0u || (npsl & CPDE_FOLD_BIT) != 0u) continue;
                                    uint32_t nppid = npsl & CPDE_PAYLOAD30;
                                    int nbit = cpde_local_bit(nx & 3, ny & 3, nz & 3);
                                    if (cpde_hdr_bit(&phdr[(size_t)nppid * 8u], 2, nbit)) continue;
                                    size_t nsb = (size_t)nppid * TMV_PATM_STRIDE + (size_t)nbit;
                                    if (pbuf[nsb + 0u * 64u] > 1.0e-4f) {
                                        phdr[(size_t)nppid * 8u + 4u] = ~phdr[(size_t)nppid * 8u + 2u];
                                        phdr[(size_t)nppid * 8u + 5u] = ~phdr[(size_t)nppid * 8u + 3u];
                                        pbuf[nsb + 5u * 64u] = fmaxf(-355.0f, fminf(355.0f, pbuf[nsb + 5u * 64u] + 28.0f * (float)dx6[d]));
                                        pbuf[nsb + 6u * 64u] = fmaxf(-355.0f, fminf(355.0f, pbuf[nsb + 6u * 64u] + 28.0f * (float)dy6[d]));
                                        pbuf[nsb + 7u * 64u] = fmaxf(-355.0f, fminf(355.0f, pbuf[nsb + 7u * 64u] + 28.0f * (float)dz6[d]));
                                        if (pdst) {
                                            pdst[nsb + 5u * 64u] = pbuf[nsb + 5u * 64u];
                                            pdst[nsb + 6u * 64u] = pbuf[nsb + 6u * 64u];
                                            pdst[nsb + 7u * 64u] = pbuf[nsb + 7u * 64u];
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (arc_glow32768) {
        for (int i = 0; i < 32768; i++) {
            if (arc_glow32768[i] > max_arc) max_arc = arc_glow32768[i];
        }
    }
    out_stats3[0] = (double)n_energized;
    out_stats3[1] = (double)max_sdt;
    out_stats3[2] = (double)max_arc;
}

/* ============================================================================
 * FAST `-O3` C KERNELS FOR `64^3` `PyramidBlas64` <-> `AtmosVolume` SOLID
 * RASTERIZATION, THERMAL BRIDGE COUPLING, & SPARSE SOLID THERMAL CONDUCTION
 * ============================================================================ */

/* Precomputed affine `sv(ax, ay, az) = sv0 + ax * d_ax + ay * d_ay + az * d_az` rasterizer into `PdeAtmosGrid`!
 * When `wall_mat_override > 0` (`64..71` for 6-DOF `carp-pde` `set-wall-motion!` slots), tags rasterized solid voxels
 * with `wall_mat_override` and returns the first sampled base material (`1..8`, or `0` if 0 solid voxels hit). */
static inline int tmv_patm_raster_blas_c(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* pool_cells,
    int dim, int bdim,
    uint8_t* next_solid, uint8_t* dyn_owner, uint8_t* next_mat, uint8_t* next_sdf,
    int gx0, int gx1, int gy0, int gy1, int gz0, int gz1,
    int solid_kind, int dyn_own_id, int wall_mat_override, double thr_v,
    const double* aff12 /* [sv0.xyz, dax.xyz, day.xyz, daz.xyz] */
) {
    if (!dir || !headers || !pool_cells || !next_solid || !dyn_owner || !next_mat || !aff12) return 0;
    if (gx0 < 0) gx0 = 0; if (gx1 > 31) gx1 = 31;
    if (gy0 < 0) gy0 = 0; if (gy1 > 31) gy1 = 31;
    if (gz0 < 0) gz0 = 0; if (gz1 > 31) gz1 = 31;
    if (gx0 > gx1 || gy0 > gy1 || gz0 > gz1) return 0;

    const float o_x  = (float)aff12[0], o_y  = (float)aff12[1], o_z  = (float)aff12[2];
    const float xx   = (float)aff12[3], xy   = (float)aff12[4], xz   = (float)aff12[5];
    const float yx   = (float)aff12[6], yy   = (float)aff12[7], yz   = (float)aff12[8];
    const float zx   = (float)aff12[9], zy   = (float)aff12[10], zz  = (float)aff12[11];
    const float thr  = (float)thr_v;
    const float stp  = fmaxf(1.0e-4f, sqrtf(xx * xx + xy * xy + xz * xz));
    const float ists = 1.0f / stp;
    const float span = fmaxf(0.15f, fminf(1.14f - thr, 0.85f * stp));
    const float ispn = 0.62f / span;
    const float dmf  = (float)dim;
    const uint8_t sk = (uint8_t)solid_kind;
    const uint8_t dw = (uint8_t)dyn_own_id;
    const uint8_t wm = (uint8_t)(wall_mat_override & 255);
    int first_base_m = 0;

    for (int az = gz0; az <= gz1; az++) {
        float bz_x = o_x + (float)az * zx;
        float bz_y = o_y + (float)az * zy;
        float bz_z = o_z + (float)az * zz;
        for (int ay = gy0; ay <= gy1; ay++) {
            float svx = bz_x + (float)ay * yx + (float)gx0 * xx;
            float svy = bz_y + (float)ay * yy + (float)gx0 * xy;
            float svz = bz_z + (float)ay * yz + (float)gx0 * xz;
            int base_id = (az * 32 + ay) * 32;
            for (int ax = gx0; ax <= gx1; ax++) {
                if (svx >= 0.0f && svx < dmf && svy >= 0.0f && svy < dmf && svz >= 0.0f && svz < dmf) {
                    float d_blas = cblas_pyramid_sample_sdf_trilinear(dir, headers, pool_cells, dim, bdim, svx, svy, svz);
                    if (d_blas < 1.14f) {
                        int id = base_id + ax;
                        float d_pde = (d_blas <= thr)
                                    ? (-0.355f + (d_blas - thr) * ists)
                                    : (-0.12f  + (d_blas - thr) * ispn);
                        if (next_sdf && d_pde < 0.52f) {
                            uint8_t old_sq  = next_sdf[id];
                            uint8_t old_sol = next_solid[id];
                            float   old_d   = (old_sq == 0u && old_sol == 0u)
                                            ? 100.0f
                                            : cpde_decode_sdf_vox(old_sq, (uint8_t)(old_sol != 0u));
                            if (d_pde < old_d) {
                                next_sdf[id] = cpde_encode_sdf_vox(d_pde);
                                if (old_sol == 0u && d_blas > thr && d_pde < 0.49f) {
                                    dyn_owner[id] = dw;
                                }
                            }
                        }
                        if (d_blas <= thr) {
                            uint8_t bm = (sk != 0u) ? cblas_pyramid_sample_mat_nearest(dir, headers, pool_cells, dim, bdim, svx, svy, svz) : 0u;
                            if (first_base_m == 0 && bm != 0u) first_base_m = (int)bm;
                            next_solid[id] = sk;
                            dyn_owner[id]  = dw;
                            next_mat[id]   = (sk != 0u) ? ((wm != 0u) ? wm : bm) : 0u;
                        }
                    }
                }
                svx += xx;
                svy += xy;
                svz += xz;
            }
        }
    }
    return first_base_m;
}

/* Fast sparse solid-to-gas thermal bridge (`tq > 3` => `T > 360 K`) from unfolded `PyramidBlas64` bricks into `PdeAtmosGrid`! */
static inline void tmv_patm_couple_hot_blas_c(
    const uint32_t* bdir, const uint32_t* bhdr, const uint32_t* bpool,
    int bdim,
    const float* mat_lut,
    const uint8_t* prev_solid,
    const uint32_t* pdir, uint32_t* phdr, float* pbuf,
    double dt_th,
    const double* aff12, /* [a0.xyz, dvx.xyz, dvy.xyz, dvz.xyz] */
    double* io_stats4,   /* in/out: [peak_temp, peak_pres, heated_cnt, woke_flag] */
    uint32_t* dirty_bmap16
) {
    if (!bdir || !bhdr || !bpool || !prev_solid || !pdir || !phdr || !pbuf || !aff12 || !io_stats4 || dt_th <= 1.0e-6) return;
    const float a0x = (float)aff12[0], a0y = (float)aff12[1], a0z = (float)aff12[2];
    const float dxx = (float)aff12[3], dxy = (float)aff12[4], dxz = (float)aff12[5];
    const float dyx = (float)aff12[6], dyy = (float)aff12[7], dyz = (float)aff12[8];
    const float dzx = (float)aff12[9], dzy = (float)aff12[10], dzz = (float)aff12[11];
    const int n_bricks = bdim * bdim * bdim;
    static const int dx6[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy6[6] = {0, 0, -1, 1, 0, 0};
    static const int dz6[6] = {0, 0, 0, 0, -1, 1};

    float pk_temp = (float)io_stats4[0];
    float pk_pres = (float)io_stats4[1];
    int   heated  = 0;
    int   woke    = 0;

    /* Half-span of a `4x4x4` brick (`lx,ly,lz in [0..3]` around `1.5`) mapped into `[1..30]^3` AtmosVolume space! */
    const float rad_ax = 1.5f * (fabsf(dxx) + fabsf(dyx) + fabsf(dzx)) + 0.05f;
    const float rad_ay = 1.5f * (fabsf(dxy) + fabsf(dyy) + fabsf(dzy)) + 0.05f;
    const float rad_az = 1.5f * (fabsf(dxz) + fabsf(dyz) + fabsf(dzz)) + 0.05f;

    for (int bi = 0; bi < n_bricks; bi++) {
        uint32_t sl = bdir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        int bz = bi / (bdim * bdim);
        int rem = bi - bz * (bdim * bdim);
        int by = rem / bdim;
        int bx = rem - by * bdim;

        /* Skip bricks outside `[1..30]^3` in 6 FMAs BEFORE touching `bhdr` or `9.44 MB` `bpool`! */
        const float vcx = (float)(bx * 4) + 1.5f;
        const float vcy = (float)(by * 4) + 1.5f;
        const float vcz = (float)(bz * 4) + 1.5f;
        const float acx = a0x + vcx * dxx + vcy * dyx + vcz * dzx;
        if (acx < 1.0f - rad_ax || acx > 31.0f + rad_ax) continue;
        const float acy = a0y + vcx * dxy + vcy * dyy + vcz * dzy;
        if (acy < 1.0f - rad_ay || acy > 31.0f + rad_ay) continue;
        const float acz = a0z + vcx * dxz + vcy * dyz + vcz * dzz;
        if (acz < 1.0f - rad_az || acz > 31.0f + rad_az) continue;

        uint32_t bpid = sl & CPDE_PAYLOAD30;
        const uint32_t* bh8 = &bhdr[(size_t)bpid * 8u];
        if ((bh8[0] | bh8[1]) == 0u) continue;
        const uint32_t* cells = &bpool[(size_t)bpid * 64u];

        for (int bit = 0; bit < 64; bit++) {
            uint32_t raw = cells[bit];
            /* Fast single-mask check: `temp_q7 > 3` (`T > 360 K`) AND `inside_sdf` (`q8 <= 128`) AND `occ`! */
            if (((raw >> 16u) & 0x7Fu) <= 3u) continue;
            if (!cblas_voxel_inside_sdf(raw)) continue;
            if (!cpde_hdr_bit(bh8, 0, bit)) continue;

            int lx = bit & 3, ly = (bit >> 2) & 3, lz = (bit >> 4) & 3;
            float vx = (float)(bx * 4 + lx);
            float vy = (float)(by * 4 + ly);
            float vz = (float)(bz * 4 + lz);
            int ax = (int)floorf(a0x + vx * dxx + vy * dyx + vz * dzx);
            int ay = (int)floorf(a0y + vx * dxy + vy * dyy + vz * dzy);
            int az = (int)floorf(a0z + vx * dxz + vy * dyz + vz * dzz);
            if (ax < 1 || ax > 30 || ay < 1 || ay > 30 || az < 1 || az > 30) continue;

            float wall_tk = cblas_get_voxel_temp_k(raw);
            uint32_t mid = raw & 255u;
            float th_k = mat_lut ? fmaxf(0.02f, mat_lut[mid * 4u + 1u]) : 0.5f;
            float alpha = fminf(0.68f, 1.45f * th_k * (float)dt_th);

            for (int k = 0; k < 6; k++) {
                int nx = ax + dx6[k], ny = ay + dy6[k], nz = az + dz6[k];
                int nid = tmv_patm_idx(nx, ny, nz);
                if (prev_solid[nid] != 0u) continue;
                int pbi = ((nz >> 2) * 8 + (ny >> 2)) * 8 + (nx >> 2);
                uint32_t psl = pdir[pbi];
                if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t ppid = psl & CPDE_PAYLOAD30;
                uint32_t* ph8 = &phdr[(size_t)ppid * 8u];
                int pbit = cpde_local_bit(nx & 3, ny & 3, nz & 3);
                if (cpde_hdr_bit(ph8, 2, pbit)) continue;

                size_t psb  = (size_t)ppid * TMV_PATM_STRIDE + (size_t)pbit;
                float rho   = pbuf[psb + 0u  * 64u];
                float cpl   = pbuf[psb + 3u  * 64u];
                float tgas  = pbuf[psb + 4u  * 64u];
                float csoot = pbuf[psb + 8u  * 64u];
                float ctr   = pbuf[psb + 10u * 64u];
                /* Low-kappa scorched rock (`Basalt = 0.22`) still ignites unburned SS13 Plasma/Tritium,
                 * but skips endlessly re-igniting spent pyrogenic explosion smoke (`csoot > 0.02, cpl/ctr <= 0.02`)! */
                if (th_k < 0.45f && csoot > 0.02f && cpl <= 0.02f && ctr <= 0.02f && tgas >= 360.0f) continue;
                if (rho * TMV_PATM_R_GAS * tgas > 5.0f && wall_tk > tgas + 2.0f) {
                    float dT   = alpha * (wall_tk - tgas);
                    float tnew = fminf(5200.0f, tgas + dT);
                    pbuf[psb + 4u * 64u] = tnew;
                    uint32_t msk = 1u << (uint32_t)(pbit & 31);
                    int woff = pbit >> 5;
                    ph8[0 + woff] |= msk;
                    ph8[4 + woff] |= msk;
                    if (dirty_bmap16 && ppid > 0u && ppid < 512u) {
                        dirty_bmap16[ppid >> 5u] |= (1u << (ppid & 31u));
                    }
                    if (tnew > pk_temp) pk_temp = tnew;
                    float pkpa = 0.001f * rho * TMV_PATM_R_GAS * tnew;
                    if (pkpa > pk_pres) pk_pres = pkpa;
                    if (dT > 1.0f) woke = 1;
                    heated++;
                }
            }
        }
    }

    io_stats4[0] = (double)pk_temp;
    io_stats4[1] = (double)pk_pres;
    io_stats4[2] = (double)heated;
    io_stats4[3] = (double)woke;
}

/* Fast sparse solid-to-gas conductive HEATSINK (`Q_out` cooling!) for cold Sculpted Gold (`mid == 7u && tq <= 2u`,
 * `kappa = 3.80` radiator fins!) and Glacial Ice (`mid == 19u && tq == 0u`, `273.15 K` cryogenic cooling jacket!).
 * Cools adjacent hot cylinder/chamber gas (`tgas > wall_tk + 20 K`) and outputs up to `16` warmed Ice jacket
 * voxel `[vx, vy, vz]` triples into `out_ice48` (`io_stats4 = [cooled_cnt, woke_flag, ice_warmed_cnt, min_tnew]`)! */
static inline void tmv_patm_couple_cold_sink_blas_c(
    const uint32_t* bdir, const uint32_t* bhdr, const uint32_t* bpool,
    int bdim, int allow_gold,
    const float* mat_lut,
    const uint8_t* prev_solid,
    const uint32_t* pdir, uint32_t* phdr, float* pbuf,
    double dt_th,
    const double* aff12,
    double* io_stats4,
    uint32_t* dirty_bmap16,
    int* out_ice48
) {
    if (!bdir || !bhdr || !bpool || !prev_solid || !pdir || !phdr || !pbuf || !aff12 || !io_stats4 || dt_th <= 1.0e-6) return;
    const float a0x = (float)aff12[0], a0y = (float)aff12[1], a0z = (float)aff12[2];
    const float dxx = (float)aff12[3], dxy = (float)aff12[4], dxz = (float)aff12[5];
    const float dyx = (float)aff12[6], dyy = (float)aff12[7], dyz = (float)aff12[8];
    const float dzx = (float)aff12[9], dzy = (float)aff12[10], dzz = (float)aff12[11];
    const int n_bricks = bdim * bdim * bdim;
    static const int dx6[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy6[6] = {0, 0, -1, 1, 0, 0};
    static const int dz6[6] = {0, 0, 0, 0, -1, 1};

    int   cooled   = 0;
    int   woke     = 0;
    int   n_ice    = 0;
    float min_tnew = 9999.0f;

    const float rad_ax = 1.5f * (fabsf(dxx) + fabsf(dyx) + fabsf(dzx)) + 0.05f;
    const float rad_ay = 1.5f * (fabsf(dxy) + fabsf(dyy) + fabsf(dzy)) + 0.05f;
    const float rad_az = 1.5f * (fabsf(dxz) + fabsf(dyz) + fabsf(dzz)) + 0.05f;

    for (int bi = 0; bi < n_bricks; bi++) {
        uint32_t sl = bdir[bi];
        if (sl == 0u) continue;
        int is_fold = ((sl & CPDE_FOLD_BIT) != 0u);
        uint32_t fold_mid = is_fold ? (sl & 255u) : 0u;
        if (is_fold && !((allow_gold && fold_mid == 7u) || fold_mid == 19u)) continue;

        int bz = bi / (bdim * bdim);
        int rem = bi - bz * (bdim * bdim);
        int by = rem / bdim;
        int bx = rem - by * bdim;

        const float vcx = (float)(bx * 4) + 1.5f;
        const float vcy = (float)(by * 4) + 1.5f;
        const float vcz = (float)(bz * 4) + 1.5f;
        const float acx = a0x + vcx * dxx + vcy * dyx + vcz * dzx;
        if (acx < 1.0f - rad_ax || acx > 31.0f + rad_ax) continue;
        const float acy = a0y + vcx * dxy + vcy * dyy + vcz * dzy;
        if (acy < 1.0f - rad_ay || acy > 31.0f + rad_ay) continue;
        const float acz = a0z + vcx * dxz + vcy * dyz + vcz * dzz;
        if (acz < 1.0f - rad_az || acz > 31.0f + rad_az) continue;

        const uint32_t* bh8   = NULL;
        const uint32_t* cells = NULL;
        if (!is_fold) {
            uint32_t bpid = sl & CPDE_PAYLOAD30;
            bh8 = &bhdr[(size_t)bpid * 8u];
            if ((bh8[0] | bh8[1]) == 0u) continue;
            cells = &bpool[(size_t)bpid * 64u];
        }

        for (int bit = 0; bit < 64; bit++) {
            uint32_t mid = fold_mid;
            uint32_t tq  = 0u;
            float wall_tk = (fold_mid == 19u) ? 273.15f : 300.0f;
            if (!is_fold) {
                uint32_t raw = cells[bit];
                mid = raw & 255u;
                if (!((allow_gold && mid == 7u) || mid == 19u)) continue;
                tq = (raw >> 16u) & 0x7Fu;
                if (mid == 7u  && tq > 1u)  continue;
                if (mid == 19u && tq != 0u) continue;
                if (!cblas_voxel_inside_sdf(raw)) continue;
                if (!cpde_hdr_bit(bh8, 0, bit)) continue;
                wall_tk = (mid == 19u) ? 273.15f : cblas_get_voxel_temp_k(raw);
            }

            int lx = bit & 3, ly = (bit >> 2) & 3, lz = (bit >> 4) & 3;
            int ivx = bx * 4 + lx, ivy = by * 4 + ly, ivz = bz * 4 + lz;
            float vx = (float)ivx, vy = (float)ivy, vz = (float)ivz;
            int ax = (int)floorf(a0x + vx * dxx + vy * dyx + vz * dzx);
            int ay = (int)floorf(a0y + vx * dxy + vy * dyy + vz * dzy);
            int az = (int)floorf(a0z + vx * dxz + vy * dyz + vz * dzz);
            if (ax < 1 || ax > 30 || ay < 1 || ay > 30 || az < 1 || az > 30) continue;

            float th_k  = mat_lut ? fmaxf(0.35f, mat_lut[mid * 4u + 1u]) : ((mid == 7u) ? 3.8f : 1.4f);
            float alpha = fminf(0.55f, 0.95f * th_k * (float)dt_th);
            int ice_hit = 0;

            for (int k = 0; k < 6; k++) {
                int nx = ax + dx6[k], ny = ay + dy6[k], nz = az + dz6[k];
                int nid = tmv_patm_idx(nx, ny, nz);
                if (prev_solid[nid] != 0u) continue;
                int pbi = ((nz >> 2) * 8 + (ny >> 2)) * 8 + (nx >> 2);
                uint32_t psl = pdir[pbi];
                if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t ppid = psl & CPDE_PAYLOAD30;
                uint32_t* ph8 = &phdr[(size_t)ppid * 8u];
                int pbit = cpde_local_bit(nx & 3, ny & 3, nz & 3);
                if (cpde_hdr_bit(ph8, 2, pbit)) continue;

                size_t psb = (size_t)ppid * TMV_PATM_STRIDE + (size_t)pbit;
                float rho  = pbuf[psb + 0u * 64u];
                float tgas = pbuf[psb + 4u * 64u];
                if (rho * TMV_PATM_R_GAS * tgas > 50.0f && tgas > wall_tk + 20.0f) {
                    float dT   = alpha * (tgas - wall_tk);
                    float tnew = fmaxf(wall_tk, tgas - dT);
                    pbuf[psb + 4u * 64u] = tnew;
                    uint32_t msk = 1u << (uint32_t)(pbit & 31);
                    int woff = pbit >> 5;
                    ph8[0 + woff] |= msk;
                    ph8[4 + woff] |= msk;
                    if (dirty_bmap16 && ppid > 0u && ppid < 512u) {
                        dirty_bmap16[ppid >> 5u] |= (1u << (ppid & 31u));
                    }
                    if (tnew < min_tnew) min_tnew = tnew;
                    if (dT > 1.5f) woke = 1;
                    if (mid == 19u && tgas > 440.0f && dT > 18.0f) ice_hit = 1;
                    cooled++;
                }
            }
            if (ice_hit && out_ice48 && n_ice < 16) {
                out_ice48[n_ice * 3 + 0] = ivx;
                out_ice48[n_ice * 3 + 1] = ivy;
                out_ice48[n_ice * 3 + 2] = ivz;
                n_ice++;
            }
        }
    }

    io_stats4[0] = (double)cooled;
    io_stats4[1] = (double)woke;
    io_stats4[2] = (double)n_ice;
    io_stats4[3] = (double)min_tnew;
}

/* Closed 3-Phase `H2O` Condensation & Sub-Zero Snow/Ice Desublimation Kernel
 * (`Gas Steam ch 2 -> Cold Wall Latent Heat + Liquid Rain OR Sub-270K Snow / Rime Ice`):
 *   - Chills hot humid boundary steam (`ch 2 > 0.12`) touching cold solid rock walls (`prev_solid[nid] != 0`) toward `wall_tk_def`
 *   - In sub-freezing cryo air (`tk < 268 K` or `frezon ch 11 > 0.04` with `tk < 285 K`), homogeneously desublimates `H2O` vapor
 *     into mid-air snow & rime frost (`out_cond12[11] = snow_moles`)!
 *   - Drains supersaturated `d_cond` out of BOTH `steam` (`ch 2`) and `rho` (`ch 0`), conserving all non-condensable species
 *   - Marks modified `PdeGrid` slots in `dirty_bmap16` for instant WebGPU sync and writes:
 *     `out_cond12 = [cond_moles, cx, cy, cz, wall_moles, wx, wy, wz, open_nx, open_ny, open_nz, snow_moles]`! */
static inline int tmv_patm_condense_steam_c(
    const uint32_t* dir, uint32_t* headers, float* buf_f, const uint8_t* prev_solid,
    double dt, double wall_tk_def, uint32_t* dirty_bmap16, double* out_cond12
) {
    if (out_cond12) {
        for (int i = 0; i < 12; i++) out_cond12[i] = 0.0;
    }
    if (!dir || !headers || !buf_f || !prev_solid || dt <= 1.0e-5) return 0;

    const float dt_f    = fminf(0.15f, (float)dt);
    const float w_tk    = fmaxf(250.0f, fminf(368.0f, (float)wall_tk_def));
    static const int dx6[6] = {-1, 1, 0, 0, 0, 0};
    static const int dy6[6] = {0, 0, -1, 1, 0, 0};
    static const int dz6[6] = {0, 0, 0, 0, -1, 1};

    double sum_cond = 0.0, sum_cx = 0.0, sum_cy = 0.0, sum_cz = 0.0;
    double sum_wmol = 0.0, sum_wx = 0.0, sum_wy = 0.0, sum_wz = 0.0;
    double sum_nx   = 0.0, sum_ny = 0.0, sum_nz = 0.0;
    double sum_snow = 0.0;
    int    n_cells  = 0;

    for (int bi = 0; bi < 512; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
        uint32_t pid = sl & CPDE_PAYLOAD30;
        uint32_t* h8 = &headers[(size_t)pid * 8u];
        int bz = bi >> 6, by = (bi >> 3) & 7, bx = bi & 7;
        size_t sbase = (size_t)pid * TMV_PATM_STRIDE;
        bool slot_mod = false;

        for (int lz = 0; lz < 4; lz++) {
            int vz = bz * 4 + lz;
            if (vz < 1 || vz > 30) continue;
            for (int ly = 0; ly < 4; ly++) {
                int vy = by * 4 + ly;
                if (vy < 1 || vy > 30) continue;
                for (int lx = 0; lx < 4; lx++) {
                    int vx = bx * 4 + lx;
                    if (vx < 1 || vx > 30) continue;
                    int bit = cpde_local_bit(lx, ly, lz);
                    if (cpde_hdr_bit(h8, 2, bit)) continue;

                    size_t sb = sbase + (size_t)bit;
                    float rho = buf_f[sb + 0u * 64u];
                    float stm = buf_f[sb + 2u * 64u];
                    if (!(stm > 0.055f) || !(rho > 0.015f)) continue;
                    float tk  = buf_f[sb + 4u * 64u];
                    if (!isfinite(tk) || tk <= 1.0f) continue;
                    float frz = fmaxf(0.0f, buf_f[sb + 11u * 64u]);

                    /* Check adjacent solid ceiling/wall contacts for heterogeneous film condensation / rime frost */
                    int   n_wall = 0;
                    float wcx = 0.0f, wcy = 0.0f, wcz = 0.0f;
                    float onx = 0.0f, ony = 0.0f, onz = 0.0f;
                    for (int k = 0; k < 6; k++) {
                        int nx = vx + dx6[k], ny = vy + dy6[k], nz = vz + dz6[k];
                        if (prev_solid[tmv_patm_idx(nx, ny, nz)] != 0u) {
                            n_wall++;
                            wcx += (float)nx + 0.5f;
                            wcy += (float)ny + 0.5f;
                            wcz += (float)nz + 0.5f;
                            onx -= (float)dx6[k];
                            ony -= (float)dy6[k];
                            onz -= (float)dz6[k];
                        }
                    }

                    bool is_cryo = (tk < 268.0f) || (frz > 0.04f && tk < 285.0f);

                    /* Liquid condensation requires a cold solid surface, whereas cryo snow nucleates in bulk air too! */
                    if (!is_cryo && n_wall <= 0) continue;

                    float d_cond = 0.0f;
                    if (is_cryo) {
                        float rho_sat = 0.004f * expf(0.055f * (fmaxf(120.0f, tk) - 273.15f));
                        if (stm <= rho_sat + 0.008f) continue;
                        float rate = fminf(0.88f, (3.20f + 0.45f * (float)n_wall) * dt_f);
                        d_cond = fminf(stm, (stm - rho_sat) * rate);
                    } else {
                        if (tk > w_tk + 2.0f) {
                            float chill = fminf(0.80f, (1.85f + 0.50f * (float)n_wall) * dt_f);
                            tk -= chill * (tk - w_tk);
                            buf_f[sb + 4u * 64u] = tk;
                            slot_mod = true;
                        }
                        float t_film = 0.68f * w_tk + 0.32f * tk;
                        if (t_film >= 373.15f) continue;
                        float rho_sat = 0.045f * expf(0.0405f * (fmaxf(250.0f, t_film) - 298.0f));
                        if (stm <= rho_sat + 0.012f) continue;
                        float rate = fminf(0.82f, (2.40f + 0.40f * (float)n_wall) * dt_f);
                        d_cond = fminf(stm, (stm - rho_sat) * rate);
                    }
                    if (d_cond <= 0.002f) continue;

                    float r_rem = fmaxf(0.0f, rho - d_cond);
                    float s_rem = fmaxf(0.0f, fminf(r_rem, stm - d_cond));
                    if (r_rem <= 8.0e-3f) {
                        float soot_rem = buf_f[sb + 8u * 64u];
                        for (size_t c = 0; c < TMV_PATM_NCH; c++) buf_f[sb + c * 64u] = 0.0f;
                        if (soot_rem > 1.0e-3f) {
                            buf_f[sb + 4u * 64u] = is_cryo ? 220.0f : w_tk;
                            buf_f[sb + 8u * 64u] = soot_rem;
                        }
                    } else {
                        buf_f[sb + 0u * 64u] = r_rem;
                        buf_f[sb + 2u * 64u] = s_rem;
                        if (!is_cryo && tk < 370.0f) {
                            buf_f[sb + 4u * 64u] = fminf(371.0f, tk + 16.0f * (d_cond / fmaxf(0.35f, r_rem)));
                        }
                    }
                    slot_mod = true;
                    n_cells++;

                    double w = (double)d_cond;
                    sum_cond += w;
                    if (is_cryo) sum_snow += w;
                    sum_cx   += w * ((double)vx + 0.5);
                    sum_cy   += w * ((double)vy + 0.5);
                    sum_cz   += w * ((double)vz + 0.5);
                    if (n_wall > 0) {
                        float inv_nw = 1.0f / (float)n_wall;
                        sum_wmol += w;
                        sum_wx   += w * (double)(wcx * inv_nw);
                        sum_wy   += w * (double)(wcy * inv_nw);
                        sum_wz   += w * (double)(wcz * inv_nw);
                        sum_nx   += w * (double)onx;
                        sum_ny   += w * (double)ony;
                        sum_nz   += w * (double)onz;
                    }
                }
            }
        }

        if (slot_mod && dirty_bmap16 && pid > 0u && pid < 512u) {
            dirty_bmap16[pid >> 5u] |= (1u << (pid & 31u));
        }
    }

    if (out_cond12 && sum_cond > 1.0e-7) {
        double inv_c = 1.0 / sum_cond;
        out_cond12[0]  = sum_cond;
        out_cond12[1]  = sum_cx * inv_c;
        out_cond12[2]  = sum_cy * inv_c;
        out_cond12[3]  = sum_cz * inv_c;
        out_cond12[4]  = sum_wmol;
        if (sum_wmol > 1.0e-7) {
            double inv_w = 1.0 / sum_wmol;
            out_cond12[5]  = sum_wx * inv_w;
            out_cond12[6]  = sum_wy * inv_w;
            out_cond12[7]  = sum_wz * inv_w;
            out_cond12[8]  = sum_nx * inv_w;
            out_cond12[9]  = sum_ny * inv_w;
            out_cond12[10] = sum_nz * inv_w;
        }
        out_cond12[11] = sum_snow;
    }
    return n_cells;
}

static inline void tmv_blas_mark_slot_dirty_fast(
    uint32_t pid, int pool_cap,
    const uint32_t* headers, uint32_t* gpu_headers,
    uint8_t* dirty_mask, int* out_dirty_pids, int* io_ndirty, int max_dirty
) {
    if (pid == 0u || (int)pid >= pool_cap) return;
    size_t hb = (size_t)pid * 8u;
    for (size_t w = 0; w < 8u; w++) gpu_headers[hb + w] = headers[hb + w];
    if (dirty_mask[pid] == 0u) {
        int idx = *io_ndirty;
        if (idx < max_dirty) {
            dirty_mask[pid] = 1u;
            out_dirty_pids[idx] = (int)pid;
            *io_ndirty = idx + 1;
        }
    }
}

static inline uint32_t tmv_blas_raw_set_temp_dither(uint32_t raw_w, float temp_k, float dith01) {
    uint32_t base = raw_w & 0x0F80FFFFu;
    int tq = 0;
    if (temp_k > 304.0f) {
        float fq = (temp_k - 300.0f) * 0.05f;
        tq = (int)floorf(fq + dith01);
        if (tq < 0)   tq = 0;
        if (tq > 127) tq = 127;
    }
    return base | ((uint32_t)tq << 16u);
}

static inline bool tmv_blas_exchange_thermal_face_fast(
    const uint32_t* dir, const uint32_t* headers, uint32_t* pool_cells,
    int dim, int bdim, int pool_cap, const float* mat_lut, float step_scale, int th_seed,
    uint32_t* gpu_headers, uint8_t* dirty_mask,
    int* out_dirty_pids, int* io_ndirty, int max_dirty,
    int* out_fold_edits4, int* io_nfold, int max_fold,
    int ax, int ay, int az, uint32_t pid_a, int bit_a,
    int bxv, int byv, int bzv, bool nb_folded
) {
    uint32_t wa = pool_cells[(size_t)pid_a * 64u + (size_t)bit_a];
    uint32_t wb = cblas_pyramid_get_u32(dir, headers, pool_cells, dim, bdim, bxv, byv, bzv);
    if (!cblas_voxel_inside_sdf(wa) || !cblas_voxel_inside_sdf(wb)) return false;

    float ta = cblas_get_voxel_temp_k(wa);
    float tb = cblas_get_voxel_temp_k(wb);
    if (ta <= 304.0f && tb <= 304.0f) return false;

    float ka = mat_lut ? fmaxf(0.02f, mat_lut[(wa & 255u) * 4u + 1u]) : 0.5f;
    float kb = mat_lut ? fmaxf(0.02f, mat_lut[(wb & 255u) * 4u + 1u]) : 0.5f;
    float kface = (2.0f * ka * kb) / fmaxf(1.0e-4f, ka + kb);
    float alpha = fminf(0.24f, 0.068f * step_scale * kface);
    float dq    = (ta - tb) * alpha;
    float adq   = fabsf(dq);

    if (adq <= 0.20f || (nb_folded && adq <= 6.0f)) {
        return fmaxf(ta, tb) > 304.0f;
    }

    float da = tmv_patm_hash01(ax, ay, az, th_seed ^ 0x51A3);
    float db = 1.0f - da; /* Complementary dither conserves total quantized enthalpy across the face! */
    uint32_t new_wa = tmv_blas_raw_set_temp_dither(wa, ta - dq, da);
    uint32_t new_wb = tmv_blas_raw_set_temp_dither(wb, tb + dq, db);

    if (nb_folded) {
        int fi = *io_nfold;
        if (fi >= max_fold) return true;
        out_fold_edits4[fi * 4 + 0] = bxv;
        out_fold_edits4[fi * 4 + 1] = byv;
        out_fold_edits4[fi * 4 + 2] = bzv;
        out_fold_edits4[fi * 4 + 3] = (int)new_wb;
        *io_nfold = fi + 1;
        if (new_wa != wa) {
            pool_cells[(size_t)pid_a * 64u + (size_t)bit_a] = new_wa;
            tmv_blas_mark_slot_dirty_fast(pid_a, pool_cap, headers, gpu_headers, dirty_mask, out_dirty_pids, io_ndirty, max_dirty);
        }
        return true;
    }

    int bbi = (((bzv >> 2) * bdim) + (byv >> 2)) * bdim + (bxv >> 2);
    uint32_t bsl = dir[bbi];
    if (bsl == 0u || (bsl & CPDE_FOLD_BIT) != 0u) return true;
    uint32_t pid_b = bsl & CPDE_PAYLOAD30;
    int bit_b = cpde_local_bit(bxv & 3, byv & 3, bzv & 3);

    if (new_wa != wa) {
        pool_cells[(size_t)pid_a * 64u + (size_t)bit_a] = new_wa;
        tmv_blas_mark_slot_dirty_fast(pid_a, pool_cap, headers, gpu_headers, dirty_mask, out_dirty_pids, io_ndirty, max_dirty);
    }
    if (new_wb != wb) {
        pool_cells[(size_t)pid_b * 64u + (size_t)bit_b] = new_wb;
        tmv_blas_mark_slot_dirty_fast(pid_b, pool_cap, headers, gpu_headers, dirty_mask, out_dirty_pids, io_ndirty, max_dirty);
    }
    return true;
}

/* Full sparse `PyramidBlas64` solid radiative cooling + 6-face harmonic-mean `thermal_k` conduction in `-O3` C!
 * Writes `[still_hot, num_new_dirty_pids, num_fold_edits]` into `out_counts3`. */
static inline void tmv_step_solid_thermal_blas_c(
    const uint32_t* dir, const uint32_t* headers, uint32_t* pool_cells,
    int dim, int bdim, int pool_cap,
    const float* mat_lut, double step_scale_d,
    uint32_t* gpu_headers, uint8_t* dirty_mask,
    int* out_dirty_pids, int max_dirty,
    int* out_fold_edits4, int max_fold,
    int* out_counts3
) {
    out_counts3[0] = 0;
    out_counts3[1] = 0;
    out_counts3[2] = 0;
    if (!dir || !headers || !pool_cells || !gpu_headers || !dirty_mask || !out_dirty_pids || !out_fold_edits4) return;

    static int s_thermal_tick = 1;
    int th_seed = s_thermal_tick++;

    float step_sc = (float)step_scale_d;
    if (step_sc < 1.0f) step_sc = 1.0f;
    if (step_sc > 3.0f) step_sc = 3.0f;

    int still_hot = 0;
    int n_dirty   = 0;
    int n_fold    = 0;

    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                int bi = ((bz * bdim) + by) * bdim + bx;
                uint32_t sl = dir[bi];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                const uint32_t* h8 = &headers[(size_t)pid * 8u];

                for (int lz = 0; lz < 4; lz++) {
                    int vz = bz * 4 + lz;
                    for (int ly = 0; ly < 4; ly++) {
                        int vy = by * 4 + ly;
                        for (int lx = 0; lx < 4; lx++) {
                            int bit = cpde_local_bit(lx, ly, lz);
                            if (!cpde_hdr_bit(h8, 0, bit)) continue;
                            uint32_t raw = pool_cells[(size_t)pid * 64u + (size_t)bit];
                            int vx = bx * 4 + lx;

                            /* Cool scorched `+sdf_q8` exterior narrowband halo voxels too so blast/laser crater rims cool to 295 K! */
                            if (!cblas_voxel_inside_sdf(raw)) {
                                if (((raw >> 16u) & 0x7Fu) > 0u) {
                                    float th0 = cblas_get_voxel_temp_k(raw);
                                    float thc = th0 - (th0 - 295.0f) * fminf(0.18f, 0.024f * step_sc);
                                    float dh  = tmv_patm_hash01(vx, vy, vz, th_seed);
                                    uint32_t nwh = tmv_blas_raw_set_temp_dither(raw, thc, dh);
                                    if (((nwh >> 16u) & 0x7Fu) > 0u) still_hot = 1;
                                    if (nwh != raw) {
                                        pool_cells[(size_t)pid * 64u + (size_t)bit] = nwh;
                                        tmv_blas_mark_slot_dirty_fast(pid, pool_cap, headers, gpu_headers, dirty_mask, out_dirty_pids, &n_dirty, max_dirty);
                                    }
                                }
                                continue;
                            }

                            float t0 = cblas_get_voxel_temp_k(raw);

                            /* 1. Hash-dithered radiative surface cooling (`0.004` buried interior, `0.016` exposed vacuum face) */
                            if (t0 > 304.0f) {
                                bool nx_in = (vx + 1 < dim) && cblas_voxel_inside_sdf(cblas_pyramid_get_u32(dir, headers, pool_cells, dim, bdim, vx + 1, vy, vz));
                                bool px_in = (vx > 0)       && cblas_voxel_inside_sdf(cblas_pyramid_get_u32(dir, headers, pool_cells, dim, bdim, vx - 1, vy, vz));
                                bool ny_in = (vy + 1 < dim) && cblas_voxel_inside_sdf(cblas_pyramid_get_u32(dir, headers, pool_cells, dim, bdim, vx, vy + 1, vz));
                                bool py_in = (vy > 0)       && cblas_voxel_inside_sdf(cblas_pyramid_get_u32(dir, headers, pool_cells, dim, bdim, vx, vy - 1, vz));
                                bool nz_in = (vz + 1 < dim) && cblas_voxel_inside_sdf(cblas_pyramid_get_u32(dir, headers, pool_cells, dim, bdim, vx, vy, vz + 1));
                                bool pz_in = (vz > 0)       && cblas_voxel_inside_sdf(cblas_pyramid_get_u32(dir, headers, pool_cells, dim, bdim, vx, vy, vz - 1));
                                bool bur   = nx_in && px_in && ny_in && py_in && nz_in && pz_in;
                                float crate = fminf(0.15f, (bur ? 0.004f : 0.016f) * step_sc);
                                float t_c   = t0 - (t0 - 295.0f) * crate;
                                float dith  = tmv_patm_hash01(vx, vy, vz, th_seed);
                                uint32_t nw = tmv_blas_raw_set_temp_dither(raw, t_c, dith);
                                if (((nw >> 16u) & 0x7Fu) > 0u) still_hot = 1;
                                if (nw != raw) {
                                    pool_cells[(size_t)pid * 64u + (size_t)bit] = nw;
                                    tmv_blas_mark_slot_dirty_fast(pid, pool_cap, headers, gpu_headers, dirty_mask, out_dirty_pids, &n_dirty, max_dirty);
                                }
                            }

                            /* 2. Undirected `+X, +Y, +Z` harmonic-mean `thermal_k` conduction (+ `-X, -Y, -Z` across `FOLD_BIT` borders!) */
                            if (vx + 1 < dim) {
                                bool nbf = (lx == 3) && ((dir[((bz * bdim) + by) * bdim + (bx + 1)] & CPDE_FOLD_BIT) != 0u);
                                if (tmv_blas_exchange_thermal_face_fast(
                                        dir, headers, pool_cells, dim, bdim, pool_cap, mat_lut, step_sc, th_seed,
                                        gpu_headers, dirty_mask, out_dirty_pids, &n_dirty, max_dirty,
                                        out_fold_edits4, &n_fold, max_fold,
                                        vx, vy, vz, pid, bit, vx + 1, vy, vz, nbf)) {
                                    still_hot = 1;
                                }
                            }
                            if (vy + 1 < dim) {
                                bool nbf = (ly == 3) && ((dir[((bz * bdim) + (by + 1)) * bdim + bx] & CPDE_FOLD_BIT) != 0u);
                                if (tmv_blas_exchange_thermal_face_fast(
                                        dir, headers, pool_cells, dim, bdim, pool_cap, mat_lut, step_sc, th_seed,
                                        gpu_headers, dirty_mask, out_dirty_pids, &n_dirty, max_dirty,
                                        out_fold_edits4, &n_fold, max_fold,
                                        vx, vy, vz, pid, bit, vx, vy + 1, vz, nbf)) {
                                    still_hot = 1;
                                }
                            }
                            if (vz + 1 < dim) {
                                bool nbf = (lz == 3) && ((dir[(((bz + 1) * bdim) + by) * bdim + bx] & CPDE_FOLD_BIT) != 0u);
                                if (tmv_blas_exchange_thermal_face_fast(
                                        dir, headers, pool_cells, dim, bdim, pool_cap, mat_lut, step_sc, th_seed,
                                        gpu_headers, dirty_mask, out_dirty_pids, &n_dirty, max_dirty,
                                        out_fold_edits4, &n_fold, max_fold,
                                        vx, vy, vz, pid, bit, vx, vy, vz + 1, nbf)) {
                                    still_hot = 1;
                                }
                            }
                            if (lx == 0 && bx > 0 && ((dir[((bz * bdim) + by) * bdim + (bx - 1)] & CPDE_FOLD_BIT) != 0u)) {
                                if (tmv_blas_exchange_thermal_face_fast(
                                        dir, headers, pool_cells, dim, bdim, pool_cap, mat_lut, step_sc, th_seed,
                                        gpu_headers, dirty_mask, out_dirty_pids, &n_dirty, max_dirty,
                                        out_fold_edits4, &n_fold, max_fold,
                                        vx, vy, vz, pid, bit, vx - 1, vy, vz, true)) {
                                    still_hot = 1;
                                }
                            }
                            if (ly == 0 && by > 0 && ((dir[((bz * bdim) + (by - 1)) * bdim + bx] & CPDE_FOLD_BIT) != 0u)) {
                                if (tmv_blas_exchange_thermal_face_fast(
                                        dir, headers, pool_cells, dim, bdim, pool_cap, mat_lut, step_sc, th_seed,
                                        gpu_headers, dirty_mask, out_dirty_pids, &n_dirty, max_dirty,
                                        out_fold_edits4, &n_fold, max_fold,
                                        vx, vy, vz, pid, bit, vx, vy - 1, vz, true)) {
                                    still_hot = 1;
                                }
                            }
                            if (lz == 0 && bz > 0 && ((dir[(((bz - 1) * bdim) + by) * bdim + bx] & CPDE_FOLD_BIT) != 0u)) {
                                if (tmv_blas_exchange_thermal_face_fast(
                                        dir, headers, pool_cells, dim, bdim, pool_cap, mat_lut, step_sc, th_seed,
                                        gpu_headers, dirty_mask, out_dirty_pids, &n_dirty, max_dirty,
                                        out_fold_edits4, &n_fold, max_fold,
                                        vx, vy, vz, pid, bit, vx, vy, vz - 1, true)) {
                                    still_hot = 1;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    out_counts3[0] = still_hot;
    out_counts3[1] = n_dirty;
    out_counts3[2] = n_fold;
}

#endif /* TMV_PDE_ATMOS_H */
