#ifndef TMV_PDE_SOLID_H
#define TMV_PDE_SOLID_H

/* ============================================================================
 * tmblas_voxels / src/tmv_pde_solid.h
 * Allocation-Free `-O3` C99 Bridge Kernels for `TmvSolidPde` (`:f16` `:rk3`
 * 3D Navier-Cauchy Elastodynamics, Francfort-Marigo Phase-Field Fracture,
 * Miner-Paris Cyclic Fatigue & Thermoelastic Quench Spalling) <-> `PyramidBlas64`!
 *
 * Persistent Voxel Storage (`0` extra RAM bytes & `0` extra WebGPU bindings!):
 *   - Uses `bits 23..27` (`5` bits = `0..31` `damage_q5`) on `phase == 0` solid
 *     voxels directly inside `PyramidBlas64` `pool_cells` (`@binding(5)`).
 *   - Undamaged interior bricks (`damage_q5 == 0`) remain 100% `FOLD_BIT` folded!
 *   - Sub-lethal stress waves write `1..30` hairline fatigue/cracks surgically into
 *     `dirty_pool_slots` (`288 B` per brick, `pool_dirty == false`).
 *   - Severed fracture-plane voxels (`dmg >= 0.95` => `damage_q5 == 31`) flip to
 *     traction-free crack faces (`ap_sol = 1`) and return to `GeodeScene` for
 *     deletion + `BlasFracture.split-pyramid-islands!` 6-DOF cleavage!
 * ============================================================================ */

#include "tmv_pde_atmos.h"

/* Inspect `4x4x4` brick `(bx, by, bz)` (`0..7`) of a `32^3` `1:1` window at offset `(ox, oy, oz)`
 * inside `PyramidBlas64` (`bdir, bhdr, bpool, bdim_src, dim_src`).
 * Returns number of solid rock voxels (`0..64`) in this brick, and populates `out_mat64` & `out_dmg64`. */
static inline int tmv_psol_probe_blas_brick_c(
    const uint32_t* bdir, const uint32_t* bhdr, const uint32_t* bpool,
    int dim_src, int bdim_src,
    int ox, int oy, int oz,
    int bx, int by, int bz,
    uint8_t* out_solid64, uint8_t* out_mat64, float* out_dmg64
) {
    int n_rock = 0;
    int gx0 = ox + bx * 4;
    int gy0 = oy + by * 4;
    int gz0 = oz + bz * 4;
    for (int lz = 0; lz < 4; lz++) {
        int vz = gz0 + lz;
        for (int ly = 0; ly < 4; ly++) {
            int vy = gy0 + ly;
            for (int lx = 0; lx < 4; lx++) {
                int vx  = gx0 + lx;
                int bit = cpde_local_bit(lx, ly, lz);
                uint32_t raw = cblas_pyramid_get_u32(bdir, bhdr, bpool, dim_src, bdim_src, vx, vy, vz);
                if (cblas_voxel_inside_sdf(raw) && ((raw >> 28u) & 0x3u) == 0u) {
                    uint8_t mid = (uint8_t)(raw & 0xFFu);
                    if (mid == 0u) mid = 1u;
                    int dq = cblas_get_voxel_damage_q5(raw);
                    out_solid64[bit] = 1u;
                    out_mat64[bit]   = mid;
                    out_dmg64[bit]   = (float)dq * (1.0f / 31.0f);
                    n_rock++;
                } else {
                    out_solid64[bit] = 0u;
                    out_mat64[bit]   = 1u;
                    out_dmg64[bit]   = 0.0f;
                }
            }
        }
    }
    return n_rock;
}

/* Populate unfolded `PdeGrid` slot `pid` (`8` channels: `[ux, uy, uz, vx, vy, vz, dmg, th]`)
 * from `solid64` (`1 = rock / open PDE cell`, `0 = vacuum / traction-free ap_sol=1 obstacle`),
 * `mat64`, and `dmg64`. Preserves live elastic wave state if `preserve_wave != 0`. */
static inline void tmv_psol_populate_slot_c(
    uint32_t* shdr, float* sbuf, float* dbuf, uint8_t* smat,
    int pid, const uint8_t* solid64, const uint8_t* mat64, const float* dmg64,
    int preserve_wave
) {
    if (pid <= 0) return;
    uint32_t* h8 = &shdr[(size_t)pid * 8u];
    uint32_t obs_lo = 0u, obs_hi = 0u;
    size_t fbase = (size_t)pid * 8u * 64u;
    size_t mbase = (size_t)pid * 64u;

    for (int bit = 0; bit < 64; bit++) {
        uint32_t msk = 1u << (uint32_t)(bit & 31);
        if (solid64[bit] != 0u) {
            smat[mbase + (size_t)bit] = mat64[bit];
            float d0 = dmg64[bit];
            if (preserve_wave) {
                float cur_d = sbuf[fbase + 6u * 64u + (size_t)bit];
                if (cur_d > d0) d0 = cur_d;
                sbuf[fbase + 6u * 64u + (size_t)bit] = d0;
                dbuf[fbase + 6u * 64u + (size_t)bit] = d0;
            } else {
                for (size_t c = 0; c < 8u; c++) {
                    float v = (c == 6u) ? d0 : 0.0f;
                    sbuf[fbase + c * 64u + (size_t)bit] = v;
                    dbuf[fbase + c * 64u + (size_t)bit] = v;
                }
            }
        } else {
            if (bit < 32) obs_lo |= msk; else obs_hi |= msk;
            smat[mbase + (size_t)bit] = 1u;
            for (size_t c = 0; c < 8u; c++) {
                sbuf[fbase + c * 64u + (size_t)bit] = 0.0f;
                dbuf[fbase + c * 64u + (size_t)bit] = 0.0f;
            }
        }
    }

    h8[0] = 0xFFFFFFFFu;
    h8[1] = 0xFFFFFFFFu;
    h8[2] = obs_lo;
    h8[3] = obs_hi;
    if (preserve_wave) {
        h8[4] &= ~obs_lo;
        h8[5] &= ~obs_hi;
    } else {
        h8[4] = 0u;
        h8[5] = 0u;
    }
}

static inline void tmv_psol_wake_brick_neighbors(const uint32_t* sdir, uint32_t* shdr, int bx, int by, int bz) {
    for (int dz = -1; dz <= 1; dz++) {
        int nz = bz + dz;
        if (nz < 0 || nz >= 8) continue;
        for (int dy = -1; dy <= 1; dy++) {
            int ny = by + dy;
            if (ny < 0 || ny >= 8) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = bx + dx;
                if (nx < 0 || nx >= 8) continue;
                if ((dx != 0) + (dy != 0) + (dz != 0) > 2) continue;
                uint32_t sl = sdir[(nz * 8 + ny) * 8 + nx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                uint32_t* h8 = &shdr[(size_t)pid * 8u];
                if (h8[2] != 0xFFFFFFFFu || h8[3] != 0xFFFFFFFFu) {
                    h8[4] = ~h8[2];
                    h8[5] = ~h8[3];
                }
            }
        }
    }
}

/* Inject localized elastodynamic velocity & strain shock `(dvx, dvy, dvz)` around grid point
 * `(gx, gy, gz)` (`[0..32)^3`) with radius `rad` (`voxels`). Returns count of energized rock voxels. */
static inline int tmv_psol_inject_impulse_c(
    const uint32_t* sdir, uint32_t* shdr, float* sbuf, float* dbuf,
    double gx, double gy, double gz, double rad,
    double dvx, double dvy, double dvz, int radial_outward
) {
    if (!sdir || !shdr || !sbuf || !dbuf) return 0;
    float r  = fmaxf(1.1f, (float)rad);
    float r2 = r * r;
    int x0 = (int)floorf((float)gx - r - 0.5f), x1 = (int)ceilf((float)gx + r + 0.5f);
    int y0 = (int)floorf((float)gy - r - 0.5f), y1 = (int)ceilf((float)gy + r + 0.5f);
    int z0 = (int)floorf((float)gz - r - 0.5f), z1 = (int)ceilf((float)gz + r + 0.5f);
    if (x0 < 0) x0 = 0; if (x1 > 31) x1 = 31;
    if (y0 < 0) y0 = 0; if (y1 > 31) y1 = 31;
    if (z0 < 0) z0 = 0; if (z1 > 31) z1 = 31;

    float vmag = sqrtf((float)(dvx * dvx + dvy * dvy + dvz * dvz));
    if (vmag < 1.0e-5f) return 0;

    int touched = 0;
    for (int vz = z0; vz <= z1; vz++) {
        for (int vy = y0; vy <= y1; vy++) {
            for (int vx = x0; vx <= x1; vx++) {
                float dx = ((float)vx + 0.5f) - (float)gx;
                float dy = ((float)vy + 0.5f) - (float)gy;
                float dz = ((float)vz + 0.5f) - (float)gz;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > r2) continue;

                int bx = vx >> 2, by = vy >> 2, bz = vz >> 2;
                uint32_t sl = sdir[(bz * 8 + by) * 8 + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                uint32_t* h8 = &shdr[(size_t)pid * 8u];
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                if (cpde_hdr_bit(h8, 2, bit)) continue; /* obstacle = empty air */

                float u   = sqrtf(d2) / r;
                float w   = (1.0f - u) * (1.0f - 0.35f * u);
                float ix  = (float)dvx * w;
                float iy  = (float)dvy * w;
                float iz  = (float)dvz * w;
                if (radial_outward != 0) {
                    float dl = sqrtf(d2);
                    if (dl > 1.0e-4f) {
                        ix += (dx / dl) * (0.65f * vmag * w);
                        iy += (dy / dl) * (0.65f * vmag * w);
                        iz += (dz / dl) * (0.65f * vmag * w);
                    }
                }

                size_t sb = (size_t)pid * 8u * 64u + (size_t)bit;
                float nvx = cpde_clamp(sbuf[sb + 3u * 64u] + ix, -240.0f, 240.0f);
                float nvy = cpde_clamp(sbuf[sb + 4u * 64u] + iy, -240.0f, 240.0f);
                float nvz = cpde_clamp(sbuf[sb + 5u * 64u] + iz, -240.0f, 240.0f);
                sbuf[sb + 3u * 64u] = nvx; dbuf[sb + 3u * 64u] = nvx;
                sbuf[sb + 4u * 64u] = nvy; dbuf[sb + 4u * 64u] = nvy;
                sbuf[sb + 5u * 64u] = nvz; dbuf[sb + 5u * 64u] = nvz;

                tmv_psol_wake_brick_neighbors(sdir, shdr, bx, by, bz);
                touched++;
            }
        }
    }
    return touched;
}

/* Inject thermoelastic shock `th = (T_cool - T_rock) * 0.01` when cold fluid (`t_quench_k`, e.g. `300 K` Water)
 * contacts incandescent solid rock (`T_rock > 550 K`), OR positive thermal shock when `t_quench_k > T_rock + 500 K`!
 * Also quenches the surface solid `temp_q7` in `PyramidBlas64` and marks dirty GPU slots. */
static inline int tmv_psol_inject_thermal_quench_c(
    const uint32_t* bdir, const uint32_t* bhdr, uint32_t* bpool,
    int dim_src, int bdim_src, int pool_cap,
    uint32_t* gpu_headers, uint8_t* dirty_mask, int* out_dirty_pids, int* io_ndirty, int max_dirty,
    int ox, int oy, int oz,
    const uint32_t* sdir, uint32_t* shdr, float* sbuf, float* dbuf,
    double gx, double gy, double gz, double rad, double t_quench_k
) {
    if (!bdir || !bhdr || !bpool || !sdir || !shdr || !sbuf || !dbuf) return 0;
    float r  = fmaxf(1.2f, (float)rad);
    float r2 = r * r;
    int x0 = (int)floorf((float)gx - r - 0.5f), x1 = (int)ceilf((float)gx + r + 0.5f);
    int y0 = (int)floorf((float)gy - r - 0.5f), y1 = (int)ceilf((float)gy + r + 0.5f);
    int z0 = (int)floorf((float)gz - r - 0.5f), z1 = (int)ceilf((float)gz + r + 0.5f);
    if (x0 < 0) x0 = 0; if (x1 > 31) x1 = 31;
    if (y0 < 0) y0 = 0; if (y1 > 31) y1 = 31;
    if (z0 < 0) z0 = 0; if (z1 > 31) z1 = 31;

    int shocked = 0;
    float tq = (float)t_quench_k;
    for (int vz = z0; vz <= z1; vz++) {
        for (int vy = y0; vy <= y1; vy++) {
            for (int vx = x0; vx <= x1; vx++) {
                float dx = ((float)vx + 0.5f) - (float)gx;
                float dy = ((float)vy + 0.5f) - (float)gy;
                float dz = ((float)vz + 0.5f) - (float)gz;
                float d2 = dx * dx + dy * dy + dz * dz;
                if (d2 > r2) continue;

                int svx = ox + vx, svy = oy + vy, svz = oz + vz;
                uint32_t raw = cblas_pyramid_get_u32(bdir, bhdr, bpool, dim_src, bdim_src, svx, svy, svz);
                if (raw == 0u || ((raw >> 28u) & 7u) != 0u) continue;

                float trock = cblas_get_voxel_temp_k(raw);
                float dT    = tq - trock; /* negative `< -350 K` when cold water hits incandescent rock! */
                if (fabsf(dT) < 340.0f) continue;

                float w = 1.0f - 0.55f * (d2 / fmaxf(0.01f, r2));

                /* Cool the quenched rock OR `+sdf_q8` exterior halo voxel in `PyramidBlas64` if unfolded */
                if (dT < -340.0f && gpu_headers && dirty_mask && out_dirty_pids && io_ndirty) {
                    int bbi = (((svz >> 2) * bdim_src) + (svy >> 2)) * bdim_src + (svx >> 2);
                    uint32_t bsl = bdir[bbi];
                    if (bsl != 0u && (bsl & CPDE_FOLD_BIT) == 0u) {
                        uint32_t bpid = bsl & CPDE_PAYLOAD30;
                        int bbit = cpde_local_bit(svx & 3, svy & 3, svz & 3);
                        float t_after = trock + 0.55f * dT * w;
                        uint32_t nw = cblas_set_solid_voxel_temp(raw, fmaxf(295.0f, t_after));
                        if (nw != raw) {
                            bpool[(size_t)bpid * 64u + (size_t)bbit] = nw;
                            tmv_blas_mark_slot_dirty_fast(bpid, pool_cap, bhdr, gpu_headers, dirty_mask, out_dirty_pids, io_ndirty, max_dirty);
                        }
                    }
                }

                if (!cblas_voxel_inside_sdf(raw)) continue;

                int bx = vx >> 2, by = vy >> 2, bz = vz >> 2;
                uint32_t sl = sdir[(bz * 8 + by) * 8 + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                uint32_t* h8 = &shdr[(size_t)pid * 8u];
                int bit = cpde_local_bit(vx & 3, vy & 3, vz & 3);
                if (cpde_hdr_bit(h8, 2, bit)) continue;

                float dth = cpde_clamp(0.012f * dT * w, -28.0f, 28.0f);
                size_t sb = (size_t)pid * 8u * 64u + (size_t)bit;
                float nth = cpde_clamp(sbuf[sb + 7u * 64u] + dth, -28.0f, 28.0f);
                sbuf[sb + 7u * 64u] = nth;
                dbuf[sb + 7u * 64u] = nth;

                tmv_psol_wake_brick_neighbors(sdir, shdr, bx, by, bz);
                shocked++;
            }
        }
    }
    return shocked;
}

/* Inject outward centrifugal body force `-omega x (omega x r) * scale_dt` around local CoM `(cx, cy, cz)`!
 * Puts narrow spinning stems (e.g. hyper-spun Dzhanibekov T-Handles) into pure tensile stress! */
static inline int tmv_psol_inject_centrifugal_c(
    const uint32_t* sdir, uint32_t* shdr, float* sbuf, float* dbuf,
    double cx, double cy, double cz,
    double wx, double wy, double wz, double scale_dt
) {
    if (!sdir || !shdr || !sbuf || !dbuf) return 0;
    float w2 = (float)(wx * wx + wy * wy + wz * wz);
    if (w2 < 1.0e-4f || scale_dt <= 0.0) return 0;
    float sc = (float)scale_dt;
    float owx = (float)wx, owy = (float)wy, owz = (float)wz;
    int cnt = 0;

    for (int bz = 0; bz < 8; bz++) {
        for (int by = 0; by < 8; by++) {
            for (int bx = 0; bx < 8; bx++) {
                uint32_t sl = sdir[(bz * 8 + by) * 8 + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                uint32_t* h8 = &shdr[(size_t)pid * 8u];
                if (h8[2] == 0xFFFFFFFFu && h8[3] == 0xFFFFFFFFu) continue;

                bool woke_b = false;
                for (int bit = 0; bit < 64; bit++) {
                    if (cpde_hdr_bit(h8, 2, bit)) continue;
                    int vx = bx * 4 + (bit & 3);
                    int vy = by * 4 + ((bit >> 2) & 3);
                    int vz = bz * 4 + ((bit >> 4) & 3);
                    float rx = ((float)vx + 0.5f) - (float)cx;
                    float ry = ((float)vy + 0.5f) - (float)cy;
                    float rz = ((float)vz + 0.5f) - (float)cz;
                    /* -omega x (omega x r) = w^2 * r - (omega . r) * omega */
                    float wdotr = owx * rx + owy * ry + owz * rz;
                    float ax = (w2 * rx - wdotr * owx) * sc;
                    float ay = (w2 * ry - wdotr * owy) * sc;
                    float az = (w2 * rz - wdotr * owz) * sc;
                    if (ax * ax + ay * ay + az * az > 0.04f) {
                        size_t sb = (size_t)pid * 8u * 64u + (size_t)bit;
                        float nvx = cpde_clamp(sbuf[sb + 3u * 64u] + ax, -240.0f, 240.0f);
                        float nvy = cpde_clamp(sbuf[sb + 4u * 64u] + ay, -240.0f, 240.0f);
                        float nvz = cpde_clamp(sbuf[sb + 5u * 64u] + az, -240.0f, 240.0f);
                        sbuf[sb + 3u * 64u] = nvx; dbuf[sb + 3u * 64u] = nvx;
                        sbuf[sb + 4u * 64u] = nvy; dbuf[sb + 4u * 64u] = nvy;
                        sbuf[sb + 5u * 64u] = nvz; dbuf[sb + 5u * 64u] = nvz;
                        woke_b = true;
                        cnt++;
                    }
                }
                if (woke_b) {
                    h8[4] = ~h8[2];
                    h8[5] = ~h8[3];
                }
            }
        }
    }
    return cnt;
}

/* Read-only Copy-on-Crack check: returns `1` iff at least one active rock cell in `sbuf`
 * has crossed `dmg >= 0.95` (sever) OR `new_dq > old_dq` (new hairline `damage_q5` write),
 * so purely elastic bounces on shared BLAS prototypes never clone `PyramidBlas64`! */
static inline int tmv_psol_has_pending_write_c(
    const uint32_t* sdir, const uint32_t* shdr, const float* sbuf,
    const uint32_t* bdir, const uint32_t* bhdr, const uint32_t* bpool,
    int dim_src, int bdim_src, int ox, int oy, int oz
) {
    if (!sdir || !shdr || !sbuf || !bdir || !bhdr || !bpool) return 0;
    for (int bz = 0; bz < 8; bz++) {
        for (int by = 0; by < 8; by++) {
            for (int bx = 0; bx < 8; bx++) {
                uint32_t sl = sdir[(bz * 8 + by) * 8 + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                const uint32_t* h8 = &shdr[(size_t)pid * 8u];
                if (h8[2] == 0xFFFFFFFFu && h8[3] == 0xFFFFFFFFu) continue;
                size_t fbase = (size_t)pid * 8u * 64u;
                for (int bit = 0; bit < 64; bit++) {
                    if (cpde_hdr_bit(h8, 2, bit)) continue;
                    float d_f = sbuf[fbase + 6u * 64u + (size_t)bit];
                    if (d_f < 0.032f) continue;
                    int svx = ox + bx * 4 + (bit & 3);
                    int svy = oy + by * 4 + ((bit >> 2) & 3);
                    int svz = oz + bz * 4 + ((bit >> 4) & 3);
                    if (svx < 0 || svx >= dim_src || svy < 0 || svy >= dim_src || svz < 0 || svz >= dim_src) continue;
                    uint32_t raw = cblas_pyramid_get_u32(bdir, bhdr, bpool, dim_src, bdim_src, svx, svy, svz);
                    if (!cblas_voxel_inside_sdf(raw) || ((raw >> 28u) & 0x3u) != 0u) continue;
                    if (d_f >= 0.95f) return 1;
                    int old_dq = cblas_get_voxel_damage_q5(raw);
                    int new_dq = (int)roundf(d_f * 31.0f);
                    if (new_dq > 30) new_dq = 30;
                    if (new_dq > old_dq) return 1;
                }
            }
        }
    }
    return 0;
}

/* Post-step harvest across live unfolded `PdeSolidGrid` bricks:
 *   - Writes newly-increased `1 <= dq5 <= 30` fatigue/crack damage back into `PyramidBlas64`
 *     (queueing surgical `288 B` `out_dirty_pids` or `out_fold_edits4` for folded bricks!).
 *   - Collects severed `dmg >= 0.95` (`dq5 == 31`) crack-plane voxels into `out_sever3` (`[svx, svy, svz]`),
 *     and marks them as traction-free `ap_sol = 1` crack faces inside `PdeSolidGrid` so crack tips unload!
 *   - Writes `out_stats4 = [peak_vel, peak_dmg, n_cracked_updates, n_severed]` and `out_counts2 = [n_dirty, n_fold]`. */
static inline void tmv_psol_harvest_damage_c(
    const uint32_t* sdir, uint32_t* shdr, float* sbuf, float* dbuf,
    const uint32_t* bdir, const uint32_t* bhdr, uint32_t* bpool,
    int dim_src, int bdim_src, int pool_cap,
    int ox, int oy, int oz,
    uint32_t* gpu_headers, uint8_t* dirty_mask,
    int* out_dirty_pids, int max_dirty,
    int* out_fold_edits4, int max_fold,
    int* out_sever3, int max_sever,
    double* out_stats4, int* out_counts2
) {
    out_stats4[0] = 0.0;
    out_stats4[1] = 0.0;
    out_stats4[2] = 0.0;
    out_stats4[3] = 0.0;
    out_counts2[0] = 0;
    out_counts2[1] = 0;
    if (!sdir || !shdr || !sbuf || !dbuf || !bdir || !bhdr || !bpool) return;

    float pk_vel = 0.0f;
    float pk_dmg = 0.0f;
    int n_cracked = 0;
    int n_sever   = 0;
    int n_dirty   = 0;
    int n_fold    = 0;

    for (int bz = 0; bz < 8; bz++) {
        for (int by = 0; by < 8; by++) {
            for (int bx = 0; bx < 8; bx++) {
                uint32_t sl = sdir[(bz * 8 + by) * 8 + bx];
                if (sl == 0u || (sl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t pid = sl & CPDE_PAYLOAD30;
                uint32_t* h8 = &shdr[(size_t)pid * 8u];
                if (h8[2] == 0xFFFFFFFFu && h8[3] == 0xFFFFFFFFu) continue;

                size_t fbase = (size_t)pid * 8u * 64u;
                bool border_wave = false;
                for (int bit = 0; bit < 64; bit++) {
                    if (cpde_hdr_bit(h8, 2, bit)) continue;

                    bool is_awake = cpde_hdr_bit(h8, 4, bit);
                    float vx_f = sbuf[fbase + 3u * 64u + (size_t)bit];
                    float vy_f = sbuf[fbase + 4u * 64u + (size_t)bit];
                    float vz_f = sbuf[fbase + 5u * 64u + (size_t)bit];
                    float d_f  = sbuf[fbase + 6u * 64u + (size_t)bit];
                    float th_f = sbuf[fbase + 7u * 64u + (size_t)bit];
                    if (is_awake) {
                        float v_only = sqrtf(vx_f * vx_f + vy_f * vy_f + vz_f * vz_f);
                        float spd    = v_only + 0.15f * fabsf(th_f);
                        if (spd > pk_vel) pk_vel = spd;
                        if (v_only > 0.18f) {
                            int lx = bit & 3, ly = (bit >> 2) & 3, lz = (bit >> 4) & 3;
                            if (lx == 0 || lx == 3 || ly == 0 || ly == 3 || lz == 0 || lz == 3) border_wave = true;
                        }
                    }
                    if (d_f > pk_dmg) pk_dmg = d_f;

                    if (d_f < 0.032f) continue;

                    int svx = ox + bx * 4 + (bit & 3);
                    int svy = oy + by * 4 + ((bit >> 2) & 3);
                    int svz = oz + bz * 4 + ((bit >> 4) & 3);
                    if (svx < 0 || svx >= dim_src || svy < 0 || svy >= dim_src || svz < 0 || svz >= dim_src) continue;

                    uint32_t raw = cblas_pyramid_get_u32(bdir, bhdr, bpool, dim_src, bdim_src, svx, svy, svz);
                    if (!cblas_voxel_inside_sdf(raw) || ((raw >> 28u) & 0x3u) != 0u) continue;

                    if (d_f >= 0.95f) {
                        /* Full Griffith / Phase-Field fracture -> convert to traction-free crack face! */
                        if (n_sever < max_sever) {
                            uint32_t msk = 1u << (uint32_t)(bit & 31);
                            int woff = bit >> 5;
                            h8[2 + woff] |= msk;
                            h8[4 + woff] &= ~msk;
                            for (size_t c = 0; c < 8u; c++) {
                                sbuf[fbase + c * 64u + (size_t)bit] = 0.0f;
                                dbuf[fbase + c * 64u + (size_t)bit] = 0.0f;
                            }
                            tmv_psol_wake_brick_neighbors(sdir, shdr, bx, by, bz);
                            out_sever3[n_sever * 3 + 0] = svx;
                            out_sever3[n_sever * 3 + 1] = svy;
                            out_sever3[n_sever * 3 + 2] = svz;
                            n_sever++;
                        }
                    } else {
                        int old_dq = cblas_get_voxel_damage_q5(raw);
                        int new_dq = (int)roundf(d_f * 31.0f);
                        if (new_dq > 30) new_dq = 30;
                        if (new_dq > old_dq) {
                            uint32_t nw = cblas_set_voxel_damage_q5(raw, new_dq);
                            int bbi = (((svz >> 2) * bdim_src) + (svy >> 2)) * bdim_src + (svx >> 2);
                            uint32_t bsl = bdir[bbi];
                            if ((bsl & CPDE_FOLD_BIT) != 0u) {
                                if (n_fold < max_fold) {
                                    out_fold_edits4[n_fold * 4 + 0] = svx;
                                    out_fold_edits4[n_fold * 4 + 1] = svy;
                                    out_fold_edits4[n_fold * 4 + 2] = svz;
                                    out_fold_edits4[n_fold * 4 + 3] = (int)nw;
                                    n_fold++;
                                    n_cracked++;
                                }
                            } else if (bsl != 0u) {
                                uint32_t bpid = bsl & CPDE_PAYLOAD30;
                                int bbit = cpde_local_bit(svx & 3, svy & 3, svz & 3);
                                bpool[(size_t)bpid * 64u + (size_t)bbit] = nw;
                                if (gpu_headers && dirty_mask && out_dirty_pids) {
                                    tmv_blas_mark_slot_dirty_fast(bpid, pool_cap, bhdr, gpu_headers, dirty_mask, out_dirty_pids, &n_dirty, max_dirty);
                                }
                                n_cracked++;
                            }
                        }
                    }
                }
                if (border_wave) {
                    tmv_psol_wake_brick_neighbors(sdir, shdr, bx, by, bz);
                }
            }
        }
    }

    out_stats4[0]  = (double)pk_vel;
    out_stats4[1]  = (double)pk_dmg;
    out_stats4[2]  = (double)n_cracked;
    out_stats4[3]  = (double)n_sever;
    out_counts2[0] = n_dirty;
    out_counts2[1] = n_fold;
}

/* Scan unfolded bricks of a heated `PyramidBlas64` (`blas-therm[b] == true`) for passive `T > tmelt_lut[mat_id]`
 * phase transition (e.g. `I^2 R` overloaded Obsidian/Gold fuses or plasma-heated containment walls melting open!).
 * Writes `[svx, svy, svz]` triples into `out_melt3` and returns `n_melted` (`0` if all voxels `<= T_melt`). */
static inline int tmv_passive_melt_hot_blas_c(
    const uint32_t* bdir, const uint32_t* bhdr, const uint32_t* bpool,
    int bdim_src, const float* tmelt_lut256,
    int* out_melt3, int max_melt
) {
    if (!bdir || !bhdr || !bpool || !tmelt_lut256 || !out_melt3 || max_melt <= 0) return 0;
    int nm = 0;
    int nb = bdim_src * bdim_src * bdim_src;
    for (int bi = 0; bi < nb && nm < max_melt; bi++) {
        uint32_t sl = bdir[bi];
        if (sl == 0u) continue;
        int bx = bi % bdim_src;
        int by = (bi / bdim_src) % bdim_src;
        int bz = bi / (bdim_src * bdim_src);
        if ((sl & CPDE_FOLD_BIT) != 0u) {
            uint32_t fraw = sl & CPDE_PAYLOAD30;
            if (fraw == 0u || ((fraw >> 28u) & 3u) != 0u || !cblas_voxel_inside_sdf(fraw)) continue;
            uint32_t fmid = fraw & 0xFFu;
            uint32_t ftq  = (fraw >> 16u) & 0x7Fu;
            if (fmid == 19u) {
                if (ftq >= 1u) {
                    for (int bit = 0; bit < 64 && nm < max_melt; bit++) {
                        out_melt3[nm * 3 + 0] = bx * 4 + (bit & 3);
                        out_melt3[nm * 3 + 1] = by * 4 + ((bit >> 2) & 3);
                        out_melt3[nm * 3 + 2] = bz * 4 + ((bit >> 4) & 3);
                        nm++;
                    }
                }
                continue;
            }
            if (ftq < 45u) continue;
            float ftk = 300.0f + 20.0f * (float)ftq;
            float ftm = (tmelt_lut256[fmid] > 350.0f) ? tmelt_lut256[fmid] : 1520.0f;
            if (ftk > ftm) {
                for (int bit = 0; bit < 64 && nm < max_melt; bit++) {
                    out_melt3[nm * 3 + 0] = bx * 4 + (bit & 3);
                    out_melt3[nm * 3 + 1] = by * 4 + ((bit >> 2) & 3);
                    out_melt3[nm * 3 + 2] = bz * 4 + ((bit >> 4) & 3);
                    nm++;
                }
            }
            continue;
        }
        uint32_t pid = sl & CPDE_PAYLOAD30;
        const uint32_t* h8 = &bhdr[(size_t)pid * 8u];
        uint64_t smask = ((uint64_t)h8[3] << 32) | (uint64_t)h8[2];
        if (smask == 0ULL) continue;
        const uint32_t* p64 = &bpool[(size_t)pid * 64u];
        while (smask != 0ULL && nm < max_melt) {
            int bit = __builtin_ctzll(smask);
            smask &= (smask - 1ULL);
            uint32_t raw = p64[bit];
            if (raw == 0u || ((raw >> 28u) & 3u) != 0u) continue;
            if (!cblas_voxel_inside_sdf(raw)) continue;
            uint32_t mid = raw & 0xFFu;
            uint32_t tq  = (raw >> 16u) & 0x7Fu;
            if (mid == 19u) {
                if (tq >= 1u) {
                    out_melt3[nm * 3 + 0] = bx * 4 + (bit & 3);
                    out_melt3[nm * 3 + 1] = by * 4 + ((bit >> 2) & 3);
                    out_melt3[nm * 3 + 2] = bz * 4 + ((bit >> 4) & 3);
                    nm++;
                }
                continue;
            }
            if (tq < 45u) continue; /* `< 1,200 K` fast skip for rock/metals */
            float tk  = 300.0f + 20.0f * (float)tq;
            float tm  = (tmelt_lut256[mid] > 350.0f) ? tmelt_lut256[mid] : 1520.0f;
            if (tk > tm) {
                out_melt3[nm * 3 + 0] = bx * 4 + (bit & 3);
                out_melt3[nm * 3 + 1] = by * 4 + ((bit >> 2) & 3);
                out_melt3[nm * 3 + 2] = bz * 4 + ((bit >> 4) & 3);
                nm++;
            }
        }
    }
    return nm;
}

#endif /* TMV_PDE_SOLID_H */
