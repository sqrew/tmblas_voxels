#ifndef TMV_PLUGS_LASER_H
#define TMV_PLUGS_LASER_H

#include "tmv_pde_atmos.h"

/* ============================================================================
 * 1. Telescoping `64^3` (`16x` Finer per Hop) Pocket Plug Smooth `sdf_q8` Baker
 *    - Maps `[0..64]^3` child plug voxels onto `[px0 - 1 .. px0 + 3]^3` parent voxels
 *    - Preserves `C^0/C^1` dual-cell trilinear `sdf_q8`, `mat_id`, & `temp_k`
 *    - Smooth outer `0.35`-parent-voxel collar skirt tuck (`0` moat, `0` seam!)
 *    - Automatically folds deep interior solid bricks into `FOLD_BIT` (`0` RingPool slots!)
 * ============================================================================ */

static inline uint32_t tmv_plug_pack_solid_word(int mat_id, float sdf_vox, float temp_k) {
    uint32_t m8 = (uint32_t)((mat_id > 0 ? mat_id : 1) & 255);
    float dc = fmaxf(-1.25f, fminf(1.25f, sdf_vox));
    int sq = (int)roundf(128.0f + 80.0f * dc);
    if (sq < 1) sq = 1;
    if (sq > 255) sq = 255;
    int tq = 0;
    if (temp_k > 315.0f) {
        tq = (int)roundf((temp_k - 300.0f) * 0.05f);
        if (tq < 1) tq = 1;
        if (tq > 127) tq = 127;
    }
    return ((uint32_t)tq << 16u) | ((uint32_t)sq << 8u) | m8;
}

static inline void tmv_plug_sample_parent_mat_temp(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* pool_cells,
    int dim, int bdim, float pvx, float pvy, float pvz,
    int* out_mat, float* out_tk
) {
    int ix = (int)floorf(pvx), iy = (int)floorf(pvy), iz = (int)floorf(pvz);
    if (ix < 0) ix = 0; else if (ix >= dim) ix = dim - 1;
    if (iy < 0) iy = 0; else if (iy >= dim) iy = dim - 1;
    if (iz < 0) iz = 0; else if (iz >= dim) iz = dim - 1;

    uint32_t w0 = tmv_blas_get_u32_fast(dir, headers, pool_cells, dim, bdim, ix, iy, iz);
    if (w0 != 0u && tmv_blas_raw_inside_sdf(w0)) {
        int m = (int)(w0 & 255u);
        *out_mat = (m > 0) ? m : 1;
        *out_tk  = tmv_blas_raw_temp_k(w0);
        return;
    }
    uint32_t best_w = w0;
    for (int dz = -1; dz <= 1 && (best_w == 0u || !tmv_blas_raw_inside_sdf(best_w)); dz++) {
        int nz = iz + dz;
        if (nz < 0 || nz >= dim) continue;
        for (int dy = -1; dy <= 1 && (best_w == 0u || !tmv_blas_raw_inside_sdf(best_w)); dy++) {
            int ny = iy + dy;
            if (ny < 0 || ny >= dim) continue;
            for (int dx = -1; dx <= 1; dx++) {
                int nx = ix + dx;
                if (nx < 0 || nx >= dim) continue;
                uint32_t wn = tmv_blas_get_u32_fast(dir, headers, pool_cells, dim, bdim, nx, ny, nz);
                if (wn != 0u) {
                    if (tmv_blas_raw_inside_sdf(wn)) { best_w = wn; break; }
                    if (best_w == 0u) best_w = wn;
                }
            }
        }
    }
    if (best_w != 0u) {
        int m = (int)(best_w & 255u);
        *out_mat = (m > 0) ? m : 1;
        *out_tk  = tmv_blas_raw_temp_k(best_w);
    } else {
        *out_mat = 1;
        *out_tk  = 295.0f;
    }
}

static inline float tmv_plug_sample_sdf_vox(
    const uint32_t* par_dir, const uint32_t* par_hdr, const uint32_t* pool_cells,
    int par_dim, int par_bdim, int px0, int py0, int pz0,
    float cx_f, float cy_f, float cz_f
) {
    float pvx = (float)(px0 - 1) + cx_f * 0.0625f;
    float pvy = (float)(py0 - 1) + cy_f * 0.0625f;
    float pvz = (float)(pz0 - 1) + cz_f * 0.0625f;

    float dp_par = tmv_blas_sample_sdf_trilinear_fast(
        par_dir, par_hdr, pool_cells, par_dim, par_bdim, pvx, pvy, pvz);

    /* Smooth outer `0.35`-parent-voxel collar skirt tuck underneath intact parent skin (`0` moat + `0` step!) */
    float ux     = fminf(cx_f, 64.0f - cx_f) * 0.0625f;
    float uy     = fminf(cy_f, 64.0f - cy_f) * 0.0625f;
    float uz     = fminf(cz_f, 64.0f - cz_f) * 0.0625f;
    float u_edge = fminf(ux, fminf(uy, uz));
    float tuck_p = 0.0f;
    if (u_edge < 0.35f) {
        float st = (0.35f - u_edge) * (1.0f / 0.35f);
        tuck_p = 0.28f * st * st;
    }
    return (dp_par + tuck_p) * 16.0f;
}

static inline int tmv_bake_plug_brick_c(
    const uint32_t* par_dir, const uint32_t* par_hdr, const uint32_t* pool_cells,
    int par_dim, int par_bdim, int px0, int py0, int pz0,
    int dbx, int dby, int dbz,
    uint32_t* out_info5, uint32_t* out_words64
) {
    out_info5[0] = 0u; out_info5[1] = 0u;
    out_info5[2] = 0u; out_info5[3] = 0u; out_info5[4] = 0u;

    float bcx = (float)(dbx * 4) + 2.0f;
    float bcy = (float)(dby * 4) + 2.0f;
    float bcz = (float)(dbz * 4) + 2.0f;
    float d_ctr = tmv_plug_sample_sdf_vox(
        par_dir, par_hdr, pool_cells, par_dim, par_bdim, px0, py0, pz0, bcx, bcy, bcz);

    /* Fast empty-air rejection: brick half-diagonal = `3.464` plug voxels + `1.20` halo + margin */
    if (d_ctr > 7.2f) return 0;

    uint32_t olo = 0u, ohi = 0u, slo = 0u, shi = 0u;
    int      first_mat = -1;
    bool     can_fold  = true;

    for (int lz = 0; lz < 4; lz++) {
        float cz = (float)(dbz * 4 + lz) + 0.5f;
        for (int ly = 0; ly < 4; ly++) {
            float cy = (float)(dby * 4 + ly) + 0.5f;
            for (int lx = 0; lx < 4; lx++) {
                float cx = (float)(dbx * 4 + lx) + 0.5f;
                int bit = cpde_local_bit(lx, ly, lz);
                float dv = tmv_plug_sample_sdf_vox(
                    par_dir, par_hdr, pool_cells, par_dim, par_bdim, px0, py0, pz0, cx, cy, cz);
                if (dv <= 1.20f) {
                    int   mat = 1;
                    float tk  = 295.0f;
                    tmv_plug_sample_parent_mat_temp(
                        par_dir, par_hdr, pool_cells, par_dim, par_bdim,
                        (float)(px0 - 1) + cx * 0.0625f,
                        (float)(py0 - 1) + cy * 0.0625f,
                        (float)(pz0 - 1) + cz * 0.0625f,
                        &mat, &tk);
                    uint32_t w = tmv_plug_pack_solid_word(mat, dv, tk);
                    out_words64[bit] = w;
                    uint32_t msk = 1u << (uint32_t)(bit & 31);
                    if (bit < 32) olo |= msk; else ohi |= msk;
                    if (dv <= 0.0f) {
                        if (bit < 32) slo |= msk; else shi |= msk;
                    } else {
                        can_fold = false;
                    }
                    if (dv > -1.20f || tk > 315.0f) can_fold = false;
                    if (first_mat < 0) first_mat = mat;
                    else if (mat != first_mat) can_fold = false;
                } else {
                    out_words64[bit] = 0u;
                    can_fold = false;
                }
            }
        }
    }

    if ((olo | ohi) == 0u) return 0;
    if (can_fold && slo == 0xFFFFFFFFu && shi == 0xFFFFFFFFu && first_mat > 0) {
        out_info5[4] = tmv_plug_pack_solid_word(first_mat, -1.25f, 295.0f);
        return 2;
    }
    out_info5[0] = olo; out_info5[1] = ohi;
    out_info5[2] = slo; out_info5[3] = shi;
    return 1;
}

/* ============================================================================
 * 2. Swept 3D Planar Laser Quad-Blade (`(a0 -> a1)` swept to `(b0 -> b1)`)
 *    - Precomputes 2 triangles `(a0, a1, b1)` & `(a0, b1, b0)` in `[0..64]^3` voxel coords
 *    - Exact 3D point-to-triangle distance `d_blade = sqrt(min(d2_t0, d2_t1)) - rv`
 *    - Smooth `smax(d_old, -d_blade, 0.24)` kerf + incandescent `temp_q7` slag rim!
 * ============================================================================ */

static inline double tmv_laser_seg_pt_d2(
    double px, double py, double pz,
    double ax, double ay, double az,
    double ex, double ey, double ez, double inv_l2
) {
    double vx = px - ax, vy = py - ay, vz = pz - az;
    double h  = (inv_l2 > 0.0) ? ((vx * ex + vy * ey + vz * ez) * inv_l2) : 0.0;
    if (h < 0.0) h = 0.0; else if (h > 1.0) h = 1.0;
    double dx = vx - ex * h, dy = vy - ey * h, dz = vz - ez * h;
    return dx * dx + dy * dy + dz * dz;
}

static inline void tmv_laser_precomp_one_tri(
    double* buf, int off,
    double x1, double y1, double z1,
    double x2, double y2, double z2,
    double x3, double y3, double z3
) {
    double e21x = x2 - x1, e21y = y2 - y1, e21z = z2 - z1;
    double e32x = x3 - x2, e32y = y3 - y2, e32z = z3 - z2;
    double e13x = x1 - x3, e13y = y1 - y3, e13z = z1 - z3;
    double nx   = e21y * e13z - e21z * e13y;
    double ny   = e21z * e13x - e21x * e13z;
    double nz   = e21x * e13y - e21y * e13x;
    double n2   = nx * nx + ny * ny + nz * nz;
    double in2  = (n2 > 1.0e-10) ? (1.0 / n2) : 0.0;
    double inl  = (in2 > 0.0) ? (1.0 / sqrt(n2)) : 0.0;
    double unx  = nx * inl, uny = ny * inl, unz = nz * inl;

    double c1x = e21y * nz - e21z * ny, c1y = e21z * nx - e21x * nz, c1z = e21x * ny - e21y * nx;
    double c2x = e32y * nz - e32z * ny, c2y = e32z * nx - e32x * nz, c2z = e32x * ny - e32y * nx;
    double c3x = e13y * nz - e13z * ny, c3y = e13z * nx - e13x * nz, c3z = e13x * ny - e13y * nx;

    double l21 = e21x * e21x + e21y * e21y + e21z * e21z;
    double l32 = e32x * e32x + e32y * e32y + e32z * e32z;
    double l13 = e13x * e13x + e13y * e13y + e13z * e13z;

    buf[off + 0]  = x1;   buf[off + 1]  = y1;   buf[off + 2]  = z1;
    buf[off + 3]  = x2;   buf[off + 4]  = y2;   buf[off + 5]  = z2;
    buf[off + 6]  = x3;   buf[off + 7]  = y3;   buf[off + 8]  = z3;
    buf[off + 9]  = e21x; buf[off + 10] = e21y; buf[off + 11] = e21z;
    buf[off + 12] = e32x; buf[off + 13] = e32y; buf[off + 14] = e32z;
    buf[off + 15] = e13x; buf[off + 16] = e13y; buf[off + 17] = e13z;
    buf[off + 18] = unx;  buf[off + 19] = uny;  buf[off + 20] = unz;
    buf[off + 21] = fabs(unx) + fabs(uny) + fabs(unz);
    buf[off + 22] = c1x;  buf[off + 23] = c1y;  buf[off + 24] = c1z;
    buf[off + 25] = c2x;  buf[off + 26] = c2y;  buf[off + 27] = c2z;
    buf[off + 28] = c3x;  buf[off + 29] = c3y;  buf[off + 30] = c3z;
    buf[off + 31] = (l21 > 1.0e-12) ? (1.0 / l21) : 0.0;
    buf[off + 32] = (l32 > 1.0e-12) ? (1.0 / l32) : 0.0;
    buf[off + 33] = (l13 > 1.0e-12) ? (1.0 / l13) : 0.0;
    buf[off + 34] = fmin(x1, fmin(x2, x3));
    buf[off + 35] = fmin(y1, fmin(y2, y3));
    buf[off + 36] = fmin(z1, fmin(z2, z3));
    buf[off + 37] = fmax(x1, fmax(x2, x3));
    buf[off + 38] = fmax(y1, fmax(y2, y3));
    buf[off + 39] = fmax(z1, fmax(z2, z3));
    buf[off + 40] = in2;
}

static inline bool tmv_laser_tri_hits_box(
    const double* buf, int off,
    double mnx, double mny, double mnz,
    double mxx, double mxy, double mxz, double r_out
) {
    if (mxx < buf[off + 34] - r_out || mnx > buf[off + 37] + r_out ||
        mxy < buf[off + 35] - r_out || mny > buf[off + 38] + r_out ||
        mxz < buf[off + 36] - r_out || mnz > buf[off + 39] + r_out) {
        return false;
    }
    double l1n = buf[off + 21];
    if (l1n <= 1.0e-4) return true;
    double cx = 0.5 * (mnx + mxx), cy = 0.5 * (mny + mxy), cz = 0.5 * (mnz + mxz);
    double hw = 0.5 * (mxx - mnx);
    double pd = fabs(buf[off + 18] * (cx - buf[off + 0]) +
                     buf[off + 19] * (cy - buf[off + 1]) +
                     buf[off + 20] * (cz - buf[off + 2]));
    return pd <= (r_out + hw * l1n);
}

static inline double tmv_laser_tri_pt_d2(const double* buf, int off, double px, double py, double pz) {
    double p1x = px - buf[off + 0], p1y = py - buf[off + 1], p1z = pz - buf[off + 2];
    double p2x = px - buf[off + 3], p2y = py - buf[off + 4], p2z = pz - buf[off + 5];
    double p3x = px - buf[off + 6], p3y = py - buf[off + 7], p3z = pz - buf[off + 8];
    if (buf[off + 40] > 0.0 &&
        (buf[off + 22] * p1x + buf[off + 23] * p1y + buf[off + 24] * p1z) >= 0.0 &&
        (buf[off + 25] * p2x + buf[off + 26] * p2y + buf[off + 27] * p2z) >= 0.0 &&
        (buf[off + 28] * p3x + buf[off + 29] * p3y + buf[off + 30] * p3z) >= 0.0) {
        double nd = buf[off + 18] * p1x + buf[off + 19] * p1y + buf[off + 20] * p1z;
        return nd * nd;
    }
    double d1 = tmv_laser_seg_pt_d2(px, py, pz, buf[off + 0], buf[off + 1], buf[off + 2],
                                    buf[off + 9], buf[off + 10], buf[off + 11], buf[off + 31]);
    double d2 = tmv_laser_seg_pt_d2(px, py, pz, buf[off + 3], buf[off + 4], buf[off + 5],
                                    buf[off + 12], buf[off + 13], buf[off + 14], buf[off + 32]);
    double d3 = tmv_laser_seg_pt_d2(px, py, pz, buf[off + 6], buf[off + 7], buf[off + 8],
                                    buf[off + 15], buf[off + 16], buf[off + 17], buf[off + 33]);
    return fmin(d1, fmin(d2, d3));
}

static inline void tmv_laser_precomp_quad_c(
    double va0x, double va0y, double va0z,
    double va1x, double va1y, double va1z,
    double vb0x, double vb0y, double vb0z,
    double vb1x, double vb1y, double vb1z,
    double rv, int bdim,
    double* out_tbuf84, int* out_bbox6
) {
    double r_out = rv + 2.05;
    tmv_laser_precomp_one_tri(out_tbuf84, 0,  va0x, va0y, va0z, va1x, va1y, va1z, vb1x, vb1y, vb1z);
    tmv_laser_precomp_one_tri(out_tbuf84, 41, va0x, va0y, va0z, vb1x, vb1y, vb1z, vb0x, vb0y, vb0z);
    out_tbuf84[82] = rv;
    out_tbuf84[83] = r_out;

    double mnx = fmin(out_tbuf84[34], out_tbuf84[41 + 34]) - r_out;
    double mny = fmin(out_tbuf84[35], out_tbuf84[41 + 35]) - r_out;
    double mnz = fmin(out_tbuf84[36], out_tbuf84[41 + 36]) - r_out;
    double mxx = fmax(out_tbuf84[37], out_tbuf84[41 + 37]) + r_out;
    double mxy = fmax(out_tbuf84[38], out_tbuf84[41 + 38]) + r_out;
    double mxz = fmax(out_tbuf84[39], out_tbuf84[41 + 39]) + r_out;

    int bx0 = (int)floor(mnx * 0.25), bx1 = (int)floor(mxx * 0.25);
    int by0 = (int)floor(mny * 0.25), by1 = (int)floor(mxy * 0.25);
    int bz0 = (int)floor(mnz * 0.25), bz1 = (int)floor(mxz * 0.25);
    if (bx0 < 0) bx0 = 0; if (bx1 >= bdim) bx1 = bdim - 1;
    if (by0 < 0) by0 = 0; if (by1 >= bdim) by1 = bdim - 1;
    if (bz0 < 0) bz0 = 0; if (bz1 >= bdim) bz1 = bdim - 1;
    out_bbox6[0] = bx0; out_bbox6[1] = bx1;
    out_bbox6[2] = by0; out_bbox6[3] = by1;
    out_bbox6[4] = bz0; out_bbox6[5] = bz1;
}

static inline int tmv_laser_brick_hits_c(const double* tbuf84, int bx, int by, int bz) {
    double mnx = (double)(bx * 4), mny = (double)(by * 4), mnz = (double)(bz * 4);
    double mxx = mnx + 4.0,        mxy = mny + 4.0,        mxz = mnz + 4.0;
    double r_out = tbuf84[83];
    return (tmv_laser_tri_hits_box(tbuf84, 0,  mnx, mny, mnz, mxx, mxy, mxz, r_out) ||
            tmv_laser_tri_hits_box(tbuf84, 41, mnx, mny, mnz, mxx, mxy, mxz, r_out)) ? 1 : 0;
}

static inline int tmv_laser_carve_unfolded_brick_c(
    const double* tbuf84, uint32_t* headers, uint32_t* pool_cells, const float* tmelt_lut,
    int pid, int bx, int by, int bz, double scorch_temp_k
) {
    if (pid <= 0) return 0;
    uint32_t* h8 = &headers[(size_t)pid * 8u];
    uint32_t  olo = h8[0], ohi = h8[1];
    if ((olo | ohi) == 0u) return 0;
    uint32_t  slo = h8[2], shi = h8[3];
    uint32_t* cells = &pool_cells[(size_t)pid * 64u];

    const double rv    = tbuf84[82];
    const double r_out = tbuf84[83];
    int mod_cnt = 0;

    for (int lz = 0; lz < 4; lz++) {
        double pz = (double)(bz * 4 + lz) + 0.5;
        for (int ly = 0; ly < 4; ly++) {
            double py = (double)(by * 4 + ly) + 0.5;
            for (int lx = 0; lx < 4; lx++) {
                int bit = cpde_local_bit(lx, ly, lz);
                uint32_t msk = 1u << (uint32_t)(bit & 31);
                bool occ = (bit < 32) ? ((olo & msk) != 0u) : ((ohi & msk) != 0u);
                if (!occ) continue;

                uint32_t curw = cells[bit];
                if (curw == 0u) continue;

                double px = (double)(bx * 4 + lx) + 0.5;
                double d2 = fmin(tmv_laser_tri_pt_d2(tbuf84, 0,  px, py, pz),
                                 tmv_laser_tri_pt_d2(tbuf84, 41, px, py, pz));
                double d_bld = sqrt(d2) - rv;
                if (d_bld > r_out - rv) continue;

                float d_old = tmv_blas_raw_sdf(curw);
                float neg_s = (float)(-d_bld);
                float h_c   = fminf(1.0f, fmaxf(0.0f, 0.5f + 0.5f * ((neg_s - d_old) / 0.24f)));
                float d_car = d_old * (1.0f - h_c) + neg_s * h_c + 0.24f * h_c * (1.0f - h_c);
                float d_new = (d_bld <= 1.25) ? fmaxf(d_old, d_car) : d_old;

                if (d_new > 1.20f) {
                    cells[bit] = 0u;
                    if (bit < 32) { olo &= ~msk; slo &= ~msk; }
                    else          { ohi &= ~msk; shi &= ~msk; }
                    mod_cnt++;
                } else {
                    int   c_mat  = (int)(curw & 255u);
                    float old_tk = tmv_blas_raw_temp_k(curw);
                    uint32_t dq5 = (curw >> 23u) & 0x1Fu;
                    float rim_u  = fminf(1.0f, fmaxf(0.0f, (float)fmax(0.0, d_bld) / 1.85f));
                    float t_rim  = 300.0f + ((float)scorch_temp_k - 300.0f) * (1.0f - rim_u * rim_u);
                    float tmelt  = (tmelt_lut && c_mat >= 0 && c_mat < 256) ? tmelt_lut[c_mat] : 1520.0f;
                    float t_cap  = (d_new <= 0.0f) ? fmaxf(950.0f, tmelt - 28.0f) : 3200.0f;
                    float new_tk = fminf(t_cap, fmaxf(old_tk, t_rim));
                    if (d_new > d_old + 0.002f || new_tk > old_tk + 14.0f) {
                        uint32_t nw = tmv_plug_pack_solid_word(c_mat, d_new, new_tk) | (dq5 << 23u);
                        cells[bit] = nw;
                        if (d_new <= 0.0f) {
                            if (bit < 32) slo |= msk; else shi |= msk;
                        } else {
                            if (bit < 32) slo &= ~msk; else shi &= ~msk;
                        }
                        mod_cnt++;
                    }
                }
            }
        }
    }

    if (mod_cnt > 0) {
        h8[0] = olo; h8[1] = ohi;
        h8[2] = slo; h8[3] = shi;
    }
    return mod_cnt;
}

#endif /* TMV_PLUGS_LASER_H */
