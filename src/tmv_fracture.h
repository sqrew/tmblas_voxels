#ifndef TMV_FRACTURE_H
#define TMV_FRACTURE_H

/* ============================================================================
 * tmblas_voxels / src/tmv_fracture.h
 * Allocation-Free `-O3` C99 Tight-Fit `sdf_q8` Island Upsampler (`2x..8x` finer
 * `voxel_size` per cleave or `< 46%` whittle!) & `2x` Rim Box Expander for
 * `64^3` `PyramidBlas64`, ported from `blastlas_voxels` (`physics64.h`) and
 * upgraded for `tmblas_voxels`:
 *   - Preserves full 32-bit solid voxel attributes:
 *       bits  0..7 : `mat_u8`    (`1..255` material ID)
 *       bits  8..15: `sdf_q8`    (`<= 128` solid interior, `129..225` `+1`-vox halo)
 *       bits 16..22: `temp_q7`   (`295 K .. 2,840 K` Planck thermal state)
 *       bits 23..27: `damage_q5` (`0..31` persistent Navier-Cauchy crack fatigue)
 *   - Automatically folds uniform interior `4x4x4` bricks into `FOLD_BIT` (`0`
 *     `RingPool` slots!) and synthesizes both `d <= 0` solid interior and
 *     `0 < d <= 1.18` narrow-band exterior `sdf_q8` halo in a single C99 pass!
 * ============================================================================ */

#include "tmv_pde_solid.h"

static inline uint32_t tmv_frac_pack_solid_word(uint8_t mat, float d_vox, float temp_k, int dq5) {
    if (mat == 0u) mat = 1u;
    float dc = fminf(1.25f, fmaxf(-1.25f, d_vox));
    int q8 = (int)roundf(128.0f + dc * 80.0f);
    if (d_vox <= 0.0f) {
        if (q8 > 128) q8 = 128;
        if (q8 < 1)   q8 = 1;
    } else {
        if (q8 < 129) q8 = 129;
        if (q8 > 255) q8 = 255;
    }
    int tq = 0;
    if (temp_k > 315.0f) {
        tq = (int)roundf((temp_k - 300.0f) * 0.05f);
        if (tq < 1)   tq = 1;
        if (tq > 127) tq = 127;
    }
    if (dq5 < 0)  dq5 = 0;
    if (dq5 > 31) dq5 = 31;
    return (uint32_t)mat | ((uint32_t)q8 << 8u) | ((uint32_t)tq << 16u) | ((uint32_t)dq5 << 23u);
}

/* Plan tight-fit `64^3` refinement from `BlasFracture.slab-bounds` `[min_vx..max_vx, ...]`.
 * Returns `1` when refinement triggers (writing `[new_vs, bcx, bcy, bcz, half_diag]` to `out_plan5`),
 * or `0` when the island already fills enough of the parent `64^3` box. */
static inline int tmv_frac_plan_refinement_c(
    int min_vx, int max_vx,
    int min_vy, int max_vy,
    int min_vz, int max_vz,
    int par_dim, double par_vs, int is_single_carve,
    double* out_plan5
) {
    if (!out_plan5) return 0;
    out_plan5[0] = par_vs;
    out_plan5[1] = 0.0;
    out_plan5[2] = 0.0;
    out_plan5[3] = 0.0;
    out_plan5[4] = 0.5 * (double)par_dim * par_vs;

    if (par_dim <= 0 || par_vs <= 1.0e-75 || min_vx > max_vx || min_vy > max_vy || min_vz > max_vz) {
        return 0;
    }

    double par_span = (double)par_dim * par_vs;
    double hext_par = 0.5 * par_span;

    double mnx = -hext_par + (double)min_vx * par_vs;
    double mxx = -hext_par + (double)(max_vx + 1) * par_vs;
    double mny = -hext_par + (double)min_vy * par_vs;
    double mxy = -hext_par + (double)(max_vy + 1) * par_vs;
    double mnz = -hext_par + (double)min_vz * par_vs;
    double mxz = -hext_par + (double)(max_vz + 1) * par_vs;

    double sx = mxx - mnx;
    double sy = mxy - mny;
    double sz = mxz - mnz;
    double raw_span = fmax(sx, fmax(sy, sz));
    if (raw_span <= 0.0) return 0;

    double pad_span = raw_span * 1.32 + 3.0 * par_vs;
    double thresh   = (is_single_carve != 0) ? (0.46 * par_span) : (0.78 * par_span);
    if (pad_span >= thresh) return 0;

    /* Up to `8x` finer `voxel_size` (`512x` 3D volumetric detail!) per cleave/whittle */
    double min_vs = fmax(1.0e-78, par_vs * 0.125);
    double new_vs = fmin(par_vs * 0.92, fmax(min_vs, pad_span / 64.0));
    if (new_vs >= par_vs * 0.96) return 0;

    double hdiag = fmax(3.5 * new_vs, 0.55 * sqrt(sx * sx + sy * sy + sz * sz) + 1.5 * new_vs);
    out_plan5[0] = new_vs;
    out_plan5[1] = 0.5 * (mnx + mxx);
    out_plan5[2] = 0.5 * (mny + mxy);
    out_plan5[3] = 0.5 * (mnz + mxz);
    out_plan5[4] = hdiag;
    return 1;
}

/* Sample trilinear parent SDF (in parent voxel units) + nearest solid `mat_u8`,
 * solid-weighted `temp_k`, and max local `damage_q5` at continuous parent voxel-center
 * coord `(ux, uy, uz)` (`integer i == center of parent voxel i`). */
static inline float tmv_frac_sample_parent_trilinear(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* pool_cells,
    int dim, int bdim,
    float ux, float uy, float uz,
    bool downsample_mode,
    uint8_t* out_mat, float* out_temp_k, int* out_dq5
) {
    int ix0 = (int)floorf(ux);
    int iy0 = (int)floorf(uy);
    int iz0 = (int)floorf(uz);
    float fx = ux - (float)ix0;
    float fy = uy - (float)iy0;
    float fz = uz - (float)iz0;

    float   d[8];
    float   best_d   = 1.0e9f;
    uint8_t best_mat = 1u;
    float   w_sum    = 0.0f;
    float   tk_sum   = 0.0f;
    int     max_dq   = 0;
    float   min_d8   = 1.45f;

    for (int dz = 0; dz < 2; dz++) {
        int vz = iz0 + dz;
        float wz = (dz == 0) ? (1.0f - fz) : fz;
        for (int dy = 0; dy < 2; dy++) {
            int vy = iy0 + dy;
            float wyz = wz * ((dy == 0) ? (1.0f - fy) : fy);
            for (int dx = 0; dx < 2; dx++) {
                int vx = ix0 + dx;
                int c  = (dz << 2) | (dy << 1) | dx;
                float w = wyz * ((dx == 0) ? (1.0f - fx) : fx);
                uint32_t raw = tmv_blas_get_u32_fast(dir, headers, pool_cells, dim, bdim, vx, vy, vz);
                float dv = 1.45f;
                if (raw != 0u) {
                    dv = tmv_blas_raw_sdf(raw);
                    uint8_t m = (uint8_t)(raw & 0xFFu);
                    if (m == 0u) m = 1u;
                    /* Bias slightly by trilinear weight so ties pick the closer corner's material */
                    float score = dv - 0.12f * w;
                    if (score < best_d) {
                        best_d   = score;
                        best_mat = m;
                    }
                    if (dv <= 0.35f) {
                        float sw = fmaxf(0.05f, w);
                        w_sum  += sw;
                        tk_sum += sw * tmv_blas_raw_temp_k(raw);
                        int dq = tmv_blas_raw_damage_q5(raw);
                        if (dq > max_dq) max_dq = dq;
                    }
                }
                if (dv < min_d8) min_d8 = dv;
                d[c] = dv;
            }
        }
    }

    *out_mat    = best_mat;
    *out_temp_k = (w_sum > 1.0e-5f) ? (tk_sum / w_sum) : 295.0f;
    *out_dq5    = max_dq;

    float c00 = d[0] + fx * (d[1] - d[0]);
    float c10 = d[2] + fx * (d[3] - d[2]);
    float c01 = d[4] + fx * (d[5] - d[4]);
    float c11 = d[6] + fx * (d[7] - d[6]);
    float c0  = c00 + fy * (c10 - c00);
    float c1  = c01 + fy * (c11 - c01);
    float d_tri = c0 + fz * (c1 - c0);

    if (downsample_mode && d_tri > 0.0f && min_d8 <= -0.15f) {
        /* Preserve 1-voxel-thin filaments/fins during `2x` box expansion without bloating bulk surfaces! */
        return fminf(d_tri, min_d8 + 0.72f);
    }
    return d_tri;
}

/* Evaluate one `4x4x4` destination brick `(dst_bx, dst_by, dst_bz)` (`0..15`) of a resampled
 * `64^3` `PyramidBlas64` centered at `(bcx, bcy, bcz)` in parent local meters with voxel size `new_vs`.
 * Return codes:
 *   `0` = completely empty brick (`0` `RingPool` slots!)
 *   `1` = unfolded fine brick (`out_info5 = [occ_lo, occ_hi, sol_lo, sol_hi, 0]`, `out_words64[0..63]` populated)
 *   `2` = uniform solid `FOLD_BIT` brick (`out_info5[4] = payload30`, `0` `RingPool` slots!) */
static inline int tmv_frac_eval_resampled_brick_c(
    const uint32_t* src_dir, const uint32_t* src_hdr, const uint32_t* pool_cells,
    int src_dim, int src_bdim,
    double par_vs, double bcx, double bcy, double bcz, double new_vs,
    int add_cleave_facets,
    int dst_bx, int dst_by, int dst_bz,
    uint32_t* out_info5, uint32_t* out_words64
) {
    if (!src_dir || !src_hdr || !pool_cells || !out_info5 || !out_words64) return 0;
    if (par_vs <= 1.0e-78 || new_vs <= 1.0e-78) return 0;

    const double hext_par = 0.5 * (double)src_dim * par_vs;
    const double hext_new = 32.0 * new_vs;
    const double inv_pv   = 1.0 / par_vs;
    const double inv_nv   = 1.0 / new_vs;

    /* 1. Fast `O(1)` brick-level empty-air prune in parent `src_dir[]`! */
    double b_mnx = bcx - hext_new + (double)(dst_bx * 4) * new_vs;
    double b_mny = bcy - hext_new + (double)(dst_by * 4) * new_vs;
    double b_mnz = bcz - hext_new + (double)(dst_bz * 4) * new_vs;
    double b_spn = 4.0 * new_vs;
    double halo_m = 1.35 * fmax(par_vs, new_vs);

    int pvx0 = (int)floor((b_mnx - halo_m + hext_par) * inv_pv) - 1;
    int pvy0 = (int)floor((b_mny - halo_m + hext_par) * inv_pv) - 1;
    int pvz0 = (int)floor((b_mnz - halo_m + hext_par) * inv_pv) - 1;
    int pvx1 = (int)floor((b_mnx + b_spn + halo_m + hext_par) * inv_pv) + 1;
    int pvy1 = (int)floor((b_mny + b_spn + halo_m + hext_par) * inv_pv) + 1;
    int pvz1 = (int)floor((b_mnz + b_spn + halo_m + hext_par) * inv_pv) + 1;

    if (pvx1 < 0 || pvx0 >= src_dim ||
        pvy1 < 0 || pvy0 >= src_dim ||
        pvz1 < 0 || pvz0 >= src_dim) {
        return 0;
    }

    int sbx0 = (pvx0 < 0) ? 0 : (pvx0 >> 2);
    int sby0 = (pvy0 < 0) ? 0 : (pvy0 >> 2);
    int sbz0 = (pvz0 < 0) ? 0 : (pvz0 >> 2);
    int sbx1 = (pvx1 >= src_dim) ? (src_bdim - 1) : (pvx1 >> 2);
    int sby1 = (pvy1 >= src_dim) ? (src_bdim - 1) : (pvy1 >> 2);
    int sbz1 = (pvz1 >= src_dim) ? (src_bdim - 1) : (pvz1 >> 2);

    bool any_parent_brick = false;
    for (int bz = sbz0; bz <= sbz1 && !any_parent_brick; bz++) {
        for (int by = sby0; by <= sby1 && !any_parent_brick; by++) {
            int row = (bz * src_bdim + by) * src_bdim;
            for (int bx = sbx0; bx <= sbx1; bx++) {
                if (src_dir[row + bx] != 0u) {
                    any_parent_brick = true;
                    break;
                }
            }
        }
    }
    if (!any_parent_brick) return 0;

    /* 2. Synthesize 64 resampled voxels (`d <= 0` solid + `0 < d <= 1.18` narrow-band exterior halo)! */
    const bool   upsamp = (new_vs < 0.85 * par_vs);
    const bool   downsp = (new_vs > 1.05 * par_vs);
    const double freq   = 2.15 * inv_nv;

    uint32_t occ_lo = 0u, occ_hi = 0u;
    uint32_t sol_lo = 0u, sol_hi = 0u;
    uint32_t first_w = 0u;
    bool     can_fold = true;

    for (int lz = 0; lz < 4; lz++) {
        double pz = b_mnz + ((double)lz + 0.5) * new_vs;
        float  uz = (float)((pz + hext_par) * inv_pv - 0.5);
        for (int ly = 0; ly < 4; ly++) {
            double py = b_mny + ((double)ly + 0.5) * new_vs;
            float  uy = (float)((py + hext_par) * inv_pv - 0.5);
            for (int lx = 0; lx < 4; lx++) {
                double px = b_mnx + ((double)lx + 0.5) * new_vs;
                float  ux = (float)((px + hext_par) * inv_pv - 0.5);
                int    bit = cpde_local_bit(lx, ly, lz);

                uint8_t mat = 1u;
                float   tk  = 295.0f;
                int     dq5 = 0;
                float   d_pv = tmv_frac_sample_parent_trilinear(
                    src_dir, src_hdr, pool_cells, src_dim, src_bdim,
                    ux, uy, uz, downsp, &mat, &tk, &dq5);
                double  d_met = (double)d_pv * par_vs;

                /* Synthesize newly-unlocked rock cleavage micro-facets on upsampled basalt/obsidian/stone! */
                if (upsamp && add_cleave_facets != 0 &&
                    (mat == 1u || mat == 4u || mat == 8u) && fabsf(d_pv) < 1.35f) {
                    double qx = px * freq, qy = py * freq, qz = pz * freq;
                    double crag = sin(qx + 1.65 * cos(qy)) * cos(qy + 1.65 * sin(qz)) * sin(qz + 1.65 * cos(qx));
                    double gate = 1.0 - ((double)fabsf(d_pv) / 1.35);
                    d_met += 0.18 * (par_vs - new_vs) * gate * crag;
                }

                float d_nv = (float)(d_met * inv_nv);
                if (d_nv <= 1.18f) {
                    uint32_t w = tmv_frac_pack_solid_word(mat, d_nv, tk, dq5);
                    out_words64[bit] = w;
                    uint32_t msk = 1u << (uint32_t)(bit & 31);
                    if (bit < 32) occ_lo |= msk; else occ_hi |= msk;
                    if (d_nv <= 0.0f) {
                        if (bit < 32) sol_lo |= msk; else sol_hi |= msk;
                        if (first_w == 0u) first_w = w;
                        else if (w != first_w) can_fold = false;
                    } else {
                        can_fold = false;
                    }
                } else {
                    out_words64[bit] = 0u;
                    can_fold = false;
                }
            }
        }
    }

    if (occ_lo == 0u && occ_hi == 0u) return 0;

    out_info5[0] = occ_lo;
    out_info5[1] = occ_hi;
    out_info5[2] = sol_lo;
    out_info5[3] = sol_hi;
    out_info5[4] = first_w;

    if (can_fold && first_w != 0u &&
        occ_lo == 0xFFFFFFFFu && occ_hi == 0xFFFFFFFFu &&
        sol_lo == 0xFFFFFFFFu && sol_hi == 0xFFFFFFFFu) {
        return 2;
    }
    return 1;
}

#endif /* TMV_FRACTURE_H */
