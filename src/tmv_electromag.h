#ifndef TMV_ELECTROMAG_H
#define TMV_ELECTROMAG_H

/* ============================================================================
 * tmblas_voxels / src/tmv_electromag.h
 * First-Principles 3D Electromagnetism C99 / Emscripten WASM Physics Kernels:
 *   1. Curie-Weighted Ferromagnetic Voxel Scanner (`TMV_MAT_MAGNET = 24`,
 *      `TMV_MAT_IRON = 25`, `T_Curie = 1043 K`, O(1) on `FOLD_BIT` bricks!)
 *   2. Sparse Compact-Graph Maxwell-Faraday Induction + Applied-Terminal
 *      Jacobi-PCG Ohm Solver (`div(sigma * (E_ind - grad(phi))) = 0`) +
 *      Biot-Savart Current-Loop Dipole + Lorentz `J x B` + Exact Reciprocal
 *      Lenz Braking (`P_mech + P_Joule = 0`) + `I^2 R` Voxel Joule Writeback!
 *   3. 3D Magnetohydrodynamic (`MHD`) Lorentz Plasma Channeling & Arc Blowout
 *      on Ionized `SS13 Plasma` & `3,000 K` Lightning Gas (`PdeAtmosGrid`)!
 * ============================================================================ */

#include <stdint.h>
#include <stddef.h>
#include <stdbool.h>
#include <string.h>
#include <math.h>
#include "tmv_pde_atmos.h"

#define TMV_EM_MAT_MAGNET   24u
#define TMV_EM_MAT_IRON     25u
#define TMV_EM_CURIE_K      1043.0f
#define TMV_EM_CURIE_SPAN_K 220.0f
#define TMV_EMC_INV_4PI     0.07957747154594766788
#define TMV_EM_MAX_COND     16384

static inline float tmv_em_curie_weight(float temp_k) {
    if (!(temp_k < TMV_EM_CURIE_K)) return 0.0f;
    float w = (TMV_EM_CURIE_K - temp_k) * (1.0f / TMV_EM_CURIE_SPAN_K);
    return (w >= 1.0f) ? 1.0f : ((w <= 0.0f) ? 0.0f : w);
}

static inline float tmv_em_ckt_sigma(uint32_t mat_id) {
    switch (mat_id) {
        case 7u:  return 40.0f;  /* Sculpted Gold Busbar / Stator Coil */
        case 20u: return 40.0f;  /* +V Fixed-Potential Anode Terminal */
        case 21u: return 40.0f;  /* 0V Ground Terminal */
        case 2u:  return 36.0f;  /* Rift Aether Core */
        case 25u: return 14.0f;  /* Soft Ferromagnetic Iron Core / Conductor */
        case 24u: return 4.5f;   /* Polarized Metallic Magnet Alloy */
        case 6u:  return 1.2f;   /* Trans-Planck Violet Relic */
        case 10u: return 0.85f;  /* Molten Magma */
        case 5u:  return 0.45f;  /* Emerald Vault Filament */
        case 4u:  return 0.14f;  /* Obsidian Resistive Heater / Blowable Fuse! */
        default:  return 0.0f;   /* Basalt (1), Cyan Crystal (3), Amethyst (8), Ice (19) = Insulators */
    }
}

static inline void tmv_em_quat_rot(
    double qx, double qy, double qz, double qw,
    double vx, double vy, double vz,
    double* ox, double* oy, double* oz
) {
    double tx = 2.0 * (qy * vz - qz * vy);
    double ty = 2.0 * (qz * vx - qx * vz);
    double tz = 2.0 * (qx * vy - qy * vx);
    *ox = vx + qw * tx + (qy * tz - qz * ty);
    *oy = vy + qw * ty + (qz * tx - qx * tz);
    *oz = vz + qw * tz + (qx * ty - qy * tx);
}

/* ----------------------------------------------------------------------------
 * 1. Sparse Curie-Weighted Ferromagnetic & Conductor Scanner (`PyramidBlas64`)
 * Writes 10 doubles into `out_ferro10`:
 *   [0]    = Curie-weighted `TMV_MAT_MAGNET (24)` volume (`vs^3`)
 *   [1..3] = Magnet BLAS-local centroid `(cx, cy, cz)` relative to `(32,32,32)`
 *   [4]    = Curie-weighted `TMV_MAT_IRON (25)` volume (`vs^3`)
 *   [5..7] = Soft Iron BLAS-local centroid `(cx, cy, cz)` relative to `(32,32,32)`
 *   [8]    = Conductive voxel count (`sigma > 0.05`)
 *   [9]    = Conductive bounding radius from `(0,0,0)` in BLAS-local units
 * ---------------------------------------------------------------------------- */
static inline void tmv_em_scan_blas_ferro_c(
    const uint32_t* dir, const uint32_t* headers, const uint32_t* pool_cells,
    int dim, int bdim, double vs, double* out_ferro10
) {
    for (int i = 0; i < 10; i++) out_ferro10[i] = 0.0;
    if (!dir || !headers || !pool_cells || bdim <= 0 || vs <= 0.0) return;

    const double half_d = 0.5 * (double)dim;
    const double v3     = vs * vs * vs;

    double mag_wsum = 0.0, mag_sx = 0.0, mag_sy = 0.0, mag_sz = 0.0;
    double irn_wsum = 0.0, irn_sx = 0.0, irn_sy = 0.0, irn_sz = 0.0;
    double cond_cnt = 0.0, max_cr2 = 0.0;

    for (int bz = 0; bz < bdim; bz++) {
        for (int by = 0; by < bdim; by++) {
            for (int bx = 0; bx < bdim; bx++) {
                int bi = ((bz * bdim) + by) * bdim + bx;
                uint32_t sl = dir[bi];
                if (sl == 0u) continue;

                if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    if (!cblas_voxel_inside_sdf(pay)) continue;
                    uint32_t mid = pay & 255u;
                    double lx = ((double)(bx * 4) + 2.0 - half_d) * vs;
                    double ly = ((double)(by * 4) + 2.0 - half_d) * vs;
                    double lz = ((double)(bz * 4) + 2.0 - half_d) * vs;

                    if (tmv_em_ckt_sigma(mid) > 0.05f) {
                        cond_cnt += 64.0;
                        double r2 = lx * lx + ly * ly + lz * lz + 3.0 * (2.0 * vs) * (2.0 * vs);
                        if (r2 > max_cr2) max_cr2 = r2;
                    }
                    if (mid == TMV_EM_MAT_MAGNET || mid == TMV_EM_MAT_IRON) {
                        float tk = cblas_get_voxel_temp_k(pay);
                        double cw = 64.0 * (double)tmv_em_curie_weight(tk);
                        if (cw > 0.0) {
                            if (mid == TMV_EM_MAT_MAGNET) {
                                mag_wsum += cw;
                                mag_sx += cw * lx; mag_sy += cw * ly; mag_sz += cw * lz;
                            } else {
                                irn_wsum += cw;
                                irn_sx += cw * lx; irn_sy += cw * ly; irn_sz += cw * lz;
                            }
                        }
                    }
                    continue;
                }

                uint32_t pid = sl & CPDE_PAYLOAD30;
                const uint32_t* h8 = &headers[(size_t)pid * 8u];
                if ((h8[0] | h8[1]) == 0u) continue;
                const uint32_t* cells = &pool_cells[(size_t)pid * 64u];

                for (int bit = 0; bit < 64; bit++) {
                    if (!cpde_hdr_bit(h8, 0, bit)) continue;
                    uint32_t raw = cells[bit];
                    if (!cblas_voxel_inside_sdf(raw)) continue;
                    uint32_t mid = raw & 255u;
                    float sig = tmv_em_ckt_sigma(mid);
                    if (sig <= 0.05f && mid != TMV_EM_MAT_MAGNET && mid != TMV_EM_MAT_IRON) continue;

                    int lx_i = bit & 3;
                    int ly_i = (bit >> 2) & 3;
                    int lz_i = (bit >> 4) & 3;
                    double lx = ((double)(bx * 4 + lx_i) + 0.5 - half_d) * vs;
                    double ly = ((double)(by * 4 + ly_i) + 0.5 - half_d) * vs;
                    double lz = ((double)(bz * 4 + lz_i) + 0.5 - half_d) * vs;

                    if (sig > 0.05f) {
                        cond_cnt += 1.0;
                        double r2 = lx * lx + ly * ly + lz * lz;
                        if (r2 > max_cr2) max_cr2 = r2;
                    }
                    if (mid == TMV_EM_MAT_MAGNET || mid == TMV_EM_MAT_IRON) {
                        float tk = cblas_get_voxel_temp_k(raw);
                        double cw = (double)tmv_em_curie_weight(tk);
                        if (cw > 0.0) {
                            if (mid == TMV_EM_MAT_MAGNET) {
                                mag_wsum += cw;
                                mag_sx += cw * lx; mag_sy += cw * ly; mag_sz += cw * lz;
                            } else {
                                irn_wsum += cw;
                                irn_sx += cw * lx; irn_sy += cw * ly; irn_sz += cw * lz;
                            }
                        }
                    }
                }
            }
        }
    }

    if (mag_wsum > 1.0e-9) {
        double inv = 1.0 / mag_wsum;
        out_ferro10[0] = mag_wsum * v3;
        out_ferro10[1] = mag_sx * inv;
        out_ferro10[2] = mag_sy * inv;
        out_ferro10[3] = mag_sz * inv;
    }
    if (irn_wsum > 1.0e-9) {
        double inv = 1.0 / irn_wsum;
        out_ferro10[4] = irn_wsum * v3;
        out_ferro10[5] = irn_sx * inv;
        out_ferro10[6] = irn_sy * inv;
        out_ferro10[7] = irn_sz * inv;
    }
    out_ferro10[8] = cond_cnt;
    out_ferro10[9] = (max_cr2 > 0.0) ? (sqrt(max_cr2) + vs) : 0.0;
}

/* ----------------------------------------------------------------------------
 * 2. Sparse Compact-Graph 3D Maxwell-Faraday Induction + Applied-Pin Ohm PCG
 *    Solver + Biot-Savart Coil Dipole + Lorentz `J x B` + Lenz Reaction +
 *    `I^2 R` Voxel Joule Writeback!
 *
 * `dip_data14`: `n_dip * 14` doubles per magnetic dipole source `m`:
 *   [0]     = `owner_iid` (double; skipped when `(int)round(d[0]) == self_iid`)
 *   [1..3]  = `(px, py, pz)` dipole center in pocket space
 *   [4..6]  = `(mux, muy, muz)` magnetic dipole moment `mu_m`
 *   [7..9]  = `(vx, vy, vz)` translational velocity of dipole center
 *   [10..12]= `(wx, wy, wz)` angular velocity `omega_m` of dipole body
 *   [13]    = `eps_m` core regularization radius
 *
 * `out_dip_react6`: `n_dip * 6` doubles (ACCUMULATED `+=` into!):
 *   [m*6 + 0..2] += Lenz reaction force `F_react` on dipole `m`
 *   [m*6 + 3..5] += Lenz reaction torque `tau_react` about `p_m` on dipole `m`
 *
 * `out_res13`:
 *   [0..2]  = Net Lorentz force `F_c` on conductor BLAS `self_iid`
 *   [3..5]  = Net Lorentz torque `tau_c` about `com_pos` on conductor BLAS
 *   [6..8]  = Biot-Savart current-loop magnetic dipole `mu_coil`
 *   [9..11] = Current-weighted coil center `(cx, cy, cz)` in pocket space
 *   [12]    = Peak current density `max(|J|)`
 * ---------------------------------------------------------------------------- */
static int   s_em_cell_map[262144];
static bool  s_em_map_inited = false;
static int   s_em_vox_cell[TMV_EM_MAX_COND];
static int   s_em_vox_pid[TMV_EM_MAX_COND];
static int   s_em_vox_bit[TMV_EM_MAX_COND];
static int   s_em_nbr6[TMV_EM_MAX_COND * 6];
static float s_em_fsig6[TMV_EM_MAX_COND * 6];
static float s_em_sig[TMV_EM_MAX_COND];
static float s_em_eloc[TMV_EM_MAX_COND * 3];
static float s_em_bext[TMV_EM_MAX_COND * 3];
static float s_em_wpos[TMV_EM_MAX_COND * 3];
static float s_em_diag[TMV_EM_MAX_COND];
static float s_em_invd[TMV_EM_MAX_COND];
static float s_em_rhs[TMV_EM_MAX_COND];
static float s_em_phi[TMV_EM_MAX_COND];
static float s_em_r[TMV_EM_MAX_COND];
static float s_em_z[TMV_EM_MAX_COND];
static float s_em_p[TMV_EM_MAX_COND];
static float s_em_ap[TMV_EM_MAX_COND];
static int   s_em_bfs_q[TMV_EM_MAX_COND];
static uint8_t s_em_pin_flag[TMV_EM_MAX_COND];

static inline int tmv_em_find_nearest_cond_node(int dim, int tx, int ty, int tz) {
    if (tx < 0 || ty < 0 || tz < 0) return -1;
    int best_k = -1;
    int best_d2 = 999;
    for (int dz = -2; dz <= 2; dz++) {
        int vz = tz + dz;
        if (vz < 0 || vz >= dim) continue;
        for (int dy = -2; dy <= 2; dy++) {
            int vy = ty + dy;
            if (vy < 0 || vy >= dim) continue;
            for (int dx = -2; dx <= 2; dx++) {
                int vx = tx + dx;
                if (vx < 0 || vx >= dim) continue;
                int d2 = dx * dx + dy * dy + dz * dz;
                if (d2 < best_d2) {
                    int k = s_em_cell_map[(vz * dim + vy) * dim + vx];
                    if (k >= 0) {
                        best_d2 = d2;
                        best_k  = k;
                    }
                }
            }
        }
    }
    return best_k;
}

static inline void tmv_em_solve_conductor_c(
    const uint32_t* dir, const uint32_t* headers, uint32_t* pool_cells,
    int dim, int bdim, int pool_cap,
    int self_iid,
    const double* pose_kin16,
    /* pose_kin16:
     *   [0..2]  = geom_pos (gx, gy, gz)
     *   [3..6]  = rot quaternion (qx, qy, qz, qw)
     *   [7]     = voxel_size `vs`
     *   [8..10] = com_pos (cx, cy, cz)
     *   [11..13]= body linear vel (vx, vy, vz)
     *   [14..15 + 16?] -> let's use pose_kin17[17]: [14..16] = omega (wx, wy, wz)! */
    int has_pin, int ax, int ay, int az, int gx, int gy, int gz, double voltage_v,
    const double* dip_data14, int n_dip,
    double dt_step, double joule_gain,
    uint32_t* gpu_headers, uint8_t* dirty_mask,
    int* out_dirty_pids, int max_dirty,
    int* out_fold_edits4, int max_fold,
    int* out_counts3,
    double* out_dip_react6,
    double* out_res13
) {
    out_counts3[0] = 0; /* hot_written */
    out_counts3[1] = 0; /* n_dirty */
    out_counts3[2] = 0; /* n_fold_edits */
    for (int i = 0; i < 13; i++) out_res13[i] = 0.0;
    if (!dir || !headers || !pool_cells || dim != 64 || bdim != 16) return;

    if (!s_em_map_inited) {
        for (int i = 0; i < 262144; i++) s_em_cell_map[i] = -1;
        s_em_map_inited = true;
    }

    const double gpx = pose_kin16[0], gpy = pose_kin16[1], gpz = pose_kin16[2];
    const double qx  = pose_kin16[3], qy  = pose_kin16[4], qz  = pose_kin16[5], qw = pose_kin16[6];
    const double vs  = pose_kin16[7];
    const double cmx = pose_kin16[8], cmy = pose_kin16[9], cmz = pose_kin16[10];
    const double vcx = pose_kin16[11], vcy = pose_kin16[12], vcz = pose_kin16[13];
    const double wcx = pose_kin16[14], wcy = pose_kin16[15], wcz = pose_kin16[16];
    if (vs <= 1.0e-290) return;

    /* 1. Compact all conductive solid voxels (`sigma > 0.05`) in `O(active_bricks)` */
    int n_cond = 0;
    for (int bz = 0; bz < 16 && n_cond < TMV_EM_MAX_COND; bz++) {
        for (int by = 0; by < 16 && n_cond < TMV_EM_MAX_COND; by++) {
            for (int bx = 0; bx < 16 && n_cond < TMV_EM_MAX_COND; bx++) {
                int bi = ((bz * 16) + by) * 16 + bx;
                uint32_t sl = dir[bi];
                if (sl == 0u) continue;

                if ((sl & CPDE_FOLD_BIT) != 0u) {
                    uint32_t pay = sl & CPDE_PAYLOAD30;
                    if (!cblas_voxel_inside_sdf(pay)) continue;
                    float sig = tmv_em_ckt_sigma(pay & 255u);
                    if (sig <= 0.05f) continue;
                    for (int lz = 0; lz < 4 && n_cond < TMV_EM_MAX_COND; lz++) {
                        int vz = bz * 4 + lz;
                        for (int ly = 0; ly < 4 && n_cond < TMV_EM_MAX_COND; ly++) {
                            int vy = by * 4 + ly;
                            for (int lx = 0; lx < 4 && n_cond < TMV_EM_MAX_COND; lx++) {
                                int vx = bx * 4 + lx;
                                int cidx = (vz * 64 + vy) * 64 + vx;
                                int k = n_cond++;
                                s_em_cell_map[cidx] = k;
                                s_em_vox_cell[k]    = cidx;
                                s_em_vox_pid[k]     = -1; /* folded brick */
                                s_em_vox_bit[k]     = (int)pay;
                                s_em_sig[k]         = sig;
                                s_em_pin_flag[k]    = 0u;
                            }
                        }
                    }
                } else {
                    uint32_t pid = sl & CPDE_PAYLOAD30;
                    const uint32_t* h8 = &headers[(size_t)pid * 8u];
                    if ((h8[0] | h8[1]) == 0u) continue;
                    const uint32_t* cells = &pool_cells[(size_t)pid * 64u];
                    for (int bit = 0; bit < 64 && n_cond < TMV_EM_MAX_COND; bit++) {
                        if (!cpde_hdr_bit(h8, 0, bit)) continue;
                        uint32_t raw = cells[bit];
                        if (!cblas_voxel_inside_sdf(raw)) continue;
                        float sig = tmv_em_ckt_sigma(raw & 255u);
                        if (sig <= 0.05f) continue;
                        int vx = bx * 4 + (bit & 3);
                        int vy = by * 4 + ((bit >> 2) & 3);
                        int vz = bz * 4 + ((bit >> 4) & 3);
                        int cidx = (vz * 64 + vy) * 64 + vx;
                        int k = n_cond++;
                        s_em_cell_map[cidx] = k;
                        s_em_vox_cell[k]    = cidx;
                        s_em_vox_pid[k]     = (int)pid;
                        s_em_vox_bit[k]     = bit;
                        s_em_sig[k]         = sig;
                        s_em_pin_flag[k]    = 0u;
                    }
                }
            }
        }
    }

    if (n_cond < 2) {
        for (int k = 0; k < n_cond; k++) s_em_cell_map[s_em_vox_cell[k]] = -1;
        return;
    }

    /* 2. Resolve optional applied `+V` / `0V` terminal pins via 6-neighbor BFS */
    int pin_a = -1, pin_g = -1;
    if (has_pin && fabs(voltage_v) > 1.0e-6) {
        pin_a = tmv_em_find_nearest_cond_node(64, ax, ay, az);
        if (pin_a >= 0) {
            int req_g = (gx >= 0) ? tmv_em_find_nearest_cond_node(64, gx, gy, gz) : -1;
            /* BFS over connected component of `pin_a` to verify reachability or find farthest return lead */
            s_em_pin_flag[pin_a] = 2u;
            int qh = 0, qt = 0, far_k = pin_a;
            s_em_bfs_q[qt++] = pin_a;
            const int d6x[6] = {-1, 1, 0, 0, 0, 0};
            const int d6y[6] = {0, 0, -1, 1, 0, 0};
            const int d6z[6] = {0, 0, 0, 0, -1, 1};
            while (qh < qt) {
                int cur = s_em_bfs_q[qh++];
                far_k = cur;
                int cidx = s_em_vox_cell[cur];
                int cvz = cidx >> 12;
                int cvy = (cidx >> 6) & 63;
                int cvx = cidx & 63;
                for (int d = 0; d < 6; d++) {
                    int nx = cvx + d6x[d], ny = cvy + d6y[d], nz = cvz + d6z[d];
                    if ((unsigned)nx >= 64u || (unsigned)ny >= 64u || (unsigned)nz >= 64u) continue;
                    int nk = s_em_cell_map[(nz * 64 + ny) * 64 + nx];
                    if (nk >= 0 && s_em_pin_flag[nk] == 0u) {
                        s_em_pin_flag[nk] = 2u;
                        s_em_bfs_q[qt++] = nk;
                    }
                }
            }
            if (req_g >= 0 && req_g != pin_a && s_em_pin_flag[req_g] == 2u) {
                pin_g = req_g;
            } else if (far_k != pin_a) {
                pin_g = far_k;
            } else {
                pin_a = -1;
            }
            for (int qi = 0; qi < qt; qi++) s_em_pin_flag[s_em_bfs_q[qi]] = 0u;
            if (pin_a >= 0 && pin_g >= 0) {
                s_em_pin_flag[pin_a] = 1u;
                s_em_pin_flag[pin_g] = 1u;
            }
        }
    }

    /* 3. Evaluate external `B_ext` and induced Maxwell-Faraday `E_ind` at all `n_cond` voxels */
    double max_e2 = 0.0;
    for (int k = 0; k < n_cond; k++) {
        int cidx = s_em_vox_cell[k];
        int vz = cidx >> 12;
        int vy = (cidx >> 6) & 63;
        int vx = cidx & 63;
        double lx = ((double)vx + 0.5 - 32.0) * vs;
        double ly = ((double)vy + 0.5 - 32.0) * vs;
        double lz = ((double)vz + 0.5 - 32.0) * vs;
        double rx_b, ry_b, rz_b;
        tmv_em_quat_rot(qx, qy, qz, qw, lx, ly, lz, &rx_b, &ry_b, &rz_b);
        double wx = gpx + rx_b;
        double wy = gpy + ry_b;
        double wz = gpz + rz_b;
        s_em_wpos[k * 3 + 0] = (float)wx;
        s_em_wpos[k * 3 + 1] = (float)wy;
        s_em_wpos[k * 3 + 2] = (float)wz;

        /* Local material velocity `v_c(x_k) = v_com + omega_c x (x_k - com_c)` */
        double dcx = wx - cmx, dcy = wy - cmy, dcz = wz - cmz;
        double pvx = vcx + (wcy * dcz - wcz * dcy);
        double pvy = vcy + (wcz * dcx - wcx * dcz);
        double pvz = vcz + (wcx * dcy - wcy * dcx);

        double bx_tot = 0.0, by_tot = 0.0, bz_tot = 0.0;
        double ex_tot = 0.0, ey_tot = 0.0, ez_tot = 0.0;

        for (int m = 0; m < n_dip; m++) {
            const double* dm = &dip_data14[m * 14];
            int m_iid = (int)llround(dm[0]);
            if (m_iid >= 0 && m_iid == self_iid) continue;

            double rx = wx - dm[1];
            double ry = wy - dm[2];
            double rz = wz - dm[3];
            double eps = dm[13];
            double r2 = rx * rx + ry * ry + rz * rz + eps * eps;
            if (r2 <= 1.0e-300) continue;
            double inv_r  = 1.0 / sqrt(r2);
            double inv_r2 = inv_r * inv_r;
            double inv_r3 = inv_r2 * inv_r;
            double inv_r5 = inv_r3 * inv_r2;

            double mux = dm[4], muy = dm[5], muz = dm[6];
            double mr  = mux * rx + muy * ry + muz * rz;
            double c35 = 3.0 * mr * inv_r5;
            double bmx = TMV_EMC_INV_4PI * (c35 * rx - mux * inv_r3);
            double bmy = TMV_EMC_INV_4PI * (c35 * ry - muy * inv_r3);
            double bmz = TMV_EMC_INV_4PI * (c35 * rz - muz * inv_r3);
            bx_tot += bmx; by_tot += bmy; bz_tot += bmz;

            /* Motional EMF `(v_c(x) - v_m) x B_m(x)` */
            double rvx = pvx - dm[7];
            double rvy = pvy - dm[8];
            double rvz = pvz - dm[9];
            ex_tot += (rvy * bmz - rvz * bmy);
            ey_tot += (rvz * bmx - rvx * bmz);
            ez_tot += (rvx * bmy - rvy * bmx);

            /* Rotational Faraday transformer EMF `-dA/dt = -((omega_m x mu_m) x r) / (4*pi*r_s^3)` */
            double wmx = dm[10], wmy = dm[11], wmz = dm[12];
            double dmx = wmy * muz - wmz * muy;
            double dmy = wmz * mux - wmx * muz;
            double dmz = wmx * muy - wmy * mux;
            double k_rot = -TMV_EMC_INV_4PI * inv_r3;
            ex_tot += k_rot * (dmy * rz - dmz * ry);
            ey_tot += k_rot * (dmz * rx - dmx * rz);
            ez_tot += k_rot * (dmx * ry - dmy * rx);
        }

        s_em_bext[k * 3 + 0] = (float)bx_tot;
        s_em_bext[k * 3 + 1] = (float)by_tot;
        s_em_bext[k * 3 + 2] = (float)bz_tot;

        /* Rotate `E_ind` into BLAS-local axes via `q_conj = (-qx, -qy, -qz, qw)` */
        double elx, ely, elz;
        tmv_em_quat_rot(-qx, -qy, -qz, qw, ex_tot, ey_tot, ez_tot, &elx, &ely, &elz);
        s_em_eloc[k * 3 + 0] = (float)elx;
        s_em_eloc[k * 3 + 1] = (float)ely;
        s_em_eloc[k * 3 + 2] = (float)elz;
        double e2 = elx * elx + ely * ely + elz * elz;
        if (e2 > max_e2) max_e2 = e2;
    }

    if (pin_a < 0 && max_e2 < 1.0e-18) {
        for (int k = 0; k < n_cond; k++) s_em_cell_map[s_em_vox_cell[k]] = -1;
        return;
    }

    /* 4. Assemble 6-neighbor harmonic-conductivity finite-volume operator `A * phi = rhs`
     *    (multiply through by `h^2 = vs^2` so `A` is O(sigma) scale-free!) */
    const int d6x[6] = {-1, 1, 0, 0, 0, 0};
    const int d6y[6] = {0, 0, -1, 1, 0, 0};
    const int d6z[6] = {0, 0, 0, 0, -1, 1};
    const float h_f  = (float)vs;
    const bool  pure_neumann = (pin_a < 0);

    for (int k = 0; k < n_cond; k++) {
        s_em_phi[k] = 0.0f;
        if (k == pin_a) s_em_phi[k] = (float)voltage_v;
        if (k == pin_g) s_em_phi[k] = 0.0f;

        int cidx = s_em_vox_cell[k];
        int vz = cidx >> 12;
        int vy = (cidx >> 6) & 63;
        int vx = cidx & 63;
        float sk = s_em_sig[k];
        float diag = 0.0f;
        float rhs  = 0.0f;

        for (int d = 0; d < 6; d++) {
            int nx = vx + d6x[d], ny = vy + d6y[d], nz = vz + d6z[d];
            int nk = -1;
            float fsig = 0.0f;
            if ((unsigned)nx < 64u && (unsigned)ny < 64u && (unsigned)nz < 64u) {
                nk = s_em_cell_map[(nz * 64 + ny) * 64 + nx];
                if (nk >= 0) {
                    float sn = s_em_sig[nk];
                    fsig = (2.0f * sk * sn) / fmaxf(1.0e-8f, sk + sn);
                }
            }
            s_em_nbr6[k * 6 + d]  = nk;
            s_em_fsig6[k * 6 + d] = fsig;

            if (nk >= 0 && fsig > 0.0f) {
                diag += fsig;
                int ax_d = d >> 1; /* 0=X, 1=Y, 2=Z */
                float e_face = 0.5f * (s_em_eloc[k * 3 + ax_d] + s_em_eloc[nk * 3 + ax_d]);
                /* Outward `+d` (`d = 1, 3, 5`): `-fsig * h * E_face`; `-d` (`d = 0, 2, 4`): `+fsig * h * E_face` */
                if ((d & 1) != 0) rhs -= fsig * h_f * e_face;
                else              rhs += fsig * h_f * e_face;
            }
        }

        if (s_em_pin_flag[k]) {
            s_em_diag[k] = 1.0f;
            s_em_invd[k] = 1.0f;
            s_em_rhs[k]  = s_em_phi[k];
        } else {
            if (pure_neumann) diag *= 1.000001f; /* remove pure-Neumann constant-offset nullspace cleanly */
            float d_safe = fmaxf(1.0e-8f, diag);
            s_em_diag[k] = d_safe;
            s_em_invd[k] = (diag > 1.0e-8f) ? (1.0f / d_safe) : 0.0f;
            s_em_rhs[k]  = rhs;
        }
    }

    /* Move known Dirichlet pin potentials (`pin_a`, `pin_g`) into free neighbors' RHS */
    if (!pure_neumann) {
        for (int k = 0; k < n_cond; k++) {
            if (s_em_pin_flag[k]) continue;
            float add_b = 0.0f;
            for (int d = 0; d < 6; d++) {
                int nk = s_em_nbr6[k * 6 + d];
                if (nk >= 0 && s_em_pin_flag[nk]) {
                    add_b += s_em_fsig6[k * 6 + d] * s_em_phi[nk];
                }
            }
            s_em_rhs[k] += add_b;
        }
    }

    /* 5. Jacobi-Preconditioned Conjugate Gradient (`PCG`) over compact `n_cond` nodes */
    double rz_old = 0.0, rhs_n2 = 0.0;
    for (int k = 0; k < n_cond; k++) {
        if (s_em_pin_flag[k] || s_em_invd[k] == 0.0f) {
            s_em_r[k] = 0.0f; s_em_z[k] = 0.0f; s_em_p[k] = 0.0f;
            continue;
        }
        float rk = s_em_rhs[k]; /* initial free `phi[k] = 0` */
        float zk = s_em_invd[k] * rk;
        s_em_r[k] = rk;
        s_em_z[k] = zk;
        s_em_p[k] = zk;
        rz_old   += (double)rk * (double)zk;
        rhs_n2   += (double)rk * (double)rk;
    }

    if (rhs_n2 > 1.0e-22) {
        const double tol2 = rhs_n2 * 1.0e-10;
        const int max_cg  = (n_cond > 2048) ? 96 : 136;
        for (int it = 0; it < max_cg; it++) {
            double pap = 0.0;
            for (int k = 0; k < n_cond; k++) {
                if (s_em_pin_flag[k] || s_em_invd[k] == 0.0f) {
                    s_em_ap[k] = 0.0f;
                    continue;
                }
                float pk = s_em_p[k];
                float acc = s_em_diag[k] * pk;
                const int*   nb = &s_em_nbr6[k * 6];
                const float* fs = &s_em_fsig6[k * 6];
                for (int d = 0; d < 6; d++) {
                    int nk = nb[d];
                    if (nk >= 0 && !s_em_pin_flag[nk]) {
                        acc -= fs[d] * s_em_p[nk];
                    }
                }
                s_em_ap[k] = acc;
                pap += (double)pk * (double)acc;
            }
            if (pap <= 1.0e-28) break;
            float alpha = (float)(rz_old / pap);
            double rz_new = 0.0, r_n2 = 0.0;
            for (int k = 0; k < n_cond; k++) {
                if (s_em_pin_flag[k] || s_em_invd[k] == 0.0f) continue;
                s_em_phi[k] += alpha * s_em_p[k];
                float rk = s_em_r[k] - alpha * s_em_ap[k];
                float zk = s_em_invd[k] * rk;
                s_em_r[k] = rk;
                s_em_z[k] = zk;
                rz_new   += (double)rk * (double)zk;
                r_n2     += (double)rk * (double)rk;
            }
            if (r_n2 <= tol2 || rz_new <= 1.0e-28) break;
            float beta = (float)(rz_new / rz_old);
            rz_old = rz_new;
            for (int k = 0; k < n_cond; k++) {
                if (s_em_pin_flag[k] || s_em_invd[k] == 0.0f) continue;
                s_em_p[k] = s_em_z[k] + beta * s_em_p[k];
            }
        }
    }

    /* 6. Reconstruct exact conserved face currents `J = sigma * (E_ind - grad(phi))`,
     *    accumulate Coil Dipole, Lorentz `J x B`, Reciprocal Biot-Savart Lenz Braking,
     *    and write back `I^2 R` Joule heating into voxel temperatures! */
    const double inv_h  = 1.0 / vs;
    const double dv     = vs * vs * vs;
    const double l_ref2 = fmax(1.0e-290, (16.0 * vs) * (16.0 * vs));
    const double j_heat_dt = (dt_step > 0.0 && joule_gain > 0.0) ? (dt_step * joule_gain / l_ref2) : 0.0;

    double fx_c = 0.0, fy_c = 0.0, fz_c = 0.0;
    double tx_c = 0.0, ty_c = 0.0, tz_c = 0.0;
    double mcx_s = 0.0, mcy_s = 0.0, mcz_s = 0.0, jw_sum = 0.0;
    double mux_g = 0.0, muy_g = 0.0, muz_g = 0.0;
    double jx_sum = 0.0, jy_sum = 0.0, jz_sum = 0.0;
    double peak_j = 0.0;

    int n_dirty = 0, n_fold = 0, hot_written = 0;
    static int s_em_dith_seq = 17;
    int dith_seed = s_em_dith_seq++;

    for (int k = 0; k < n_cond; k++) {
        const int*   nb = &s_em_nbr6[k * 6];
        const float* fs = &s_em_fsig6[k * 6];
        float ph_k = s_em_phi[k];
        double jlx[3] = {0.0, 0.0, 0.0};

        for (int ax_d = 0; ax_d < 3; ax_d++) {
            int nm = nb[ax_d * 2 + 0];
            int np = nb[ax_d * 2 + 1];
            float fsm = fs[ax_d * 2 + 0];
            float fsp = fs[ax_d * 2 + 1];
            double jm = 0.0, jp = 0.0;
            int n_act = 0;
            if (nm >= 0 && fsm > 0.0f) {
                double ef = 0.5 * ((double)s_em_eloc[nm * 3 + ax_d] + (double)s_em_eloc[k * 3 + ax_d]);
                jm = (double)fsm * (ef - ((double)ph_k - (double)s_em_phi[nm]) * inv_h);
                n_act++;
            }
            if (np >= 0 && fsp > 0.0f) {
                double ef = 0.5 * ((double)s_em_eloc[k * 3 + ax_d] + (double)s_em_eloc[np * 3 + ax_d]);
                jp = (double)fsp * (ef - ((double)s_em_phi[np] - (double)ph_k) * inv_h);
                n_act++;
            }
            /* On a Dirichlet terminal pin, one active neighbor carries the full terminal current;
             * inside the conductor volume, RT0 average `0.5 * (jm + jp)` smoothly interpolates bends! */
            if (s_em_pin_flag[k] && n_act == 1) jlx[ax_d] = jm + jp;
            else                                jlx[ax_d] = 0.5 * (jm + jp);
        }

        double j2 = jlx[0] * jlx[0] + jlx[1] * jlx[1] + jlx[2] * jlx[2];
        if (j2 <= 1.0e-20) continue;
        double jmag = sqrt(j2);
        if (jmag > peak_j) peak_j = jmag;

        /* Rotate `J_loc` back to pocket-world `J` */
        double jwx, jwy, jwz;
        tmv_em_quat_rot(qx, qy, qz, qw, jlx[0], jlx[1], jlx[2], &jwx, &jwy, &jwz);

        double wx = (double)s_em_wpos[k * 3 + 0];
        double wy = (double)s_em_wpos[k * 3 + 1];
        double wz = (double)s_em_wpos[k * 3 + 2];

        /* Biot-Savart loop dipole `0.5 * integral((x - gpos) x J dV)` (recentered to `coil_c` below!) */
        double rgx = wx - gpx, rgy = wy - gpy, rgz = wz - gpz;
        mux_g  += 0.5 * (rgy * jwz - rgz * jwy) * dv;
        muy_g  += 0.5 * (rgz * jwx - rgx * jwz) * dv;
        muz_g  += 0.5 * (rgx * jwy - rgy * jwx) * dv;
        jx_sum += jwx * dv;
        jy_sum += jwy * dv;
        jz_sum += jwz * dv;
        mcx_s  += jmag * wx;
        mcy_s  += jmag * wy;
        mcz_s  += jmag * wz;
        jw_sum += jmag;

        double rcx = wx - cmx, rcy = wy - cmy, rcz = wz - cmz;

        /* Exact double-precision Lorentz `(J x B_m) dV` on conductor + reciprocal Biot-Savart Lenz reaction on each dipole `m`!
         * Accumulating both from the same `f64` `(bmx, bmy, bmz)` guarantees Newton's 3rd Law to `< 1e-12` machine precision! */
        if (n_dip > 0) {
            for (int m = 0; m < n_dip; m++) {
                const double* dm = &dip_data14[m * 14];
                int m_iid = (int)llround(dm[0]);
                if (m_iid >= 0 && m_iid == self_iid) continue;

                double rx = wx - dm[1];
                double ry = wy - dm[2];
                double rz = wz - dm[3];
                double eps = dm[13];
                double r2 = rx * rx + ry * ry + rz * rz + eps * eps;
                if (r2 <= 1.0e-300) continue;
                double inv_r  = 1.0 / sqrt(r2);
                double inv_r2 = inv_r * inv_r;
                double inv_r3 = inv_r2 * inv_r;
                double inv_r5 = inv_r3 * inv_r2;

                double mux = dm[4], muy = dm[5], muz = dm[6];
                double mr  = mux * rx + muy * ry + muz * rz;
                double c35 = 3.0 * mr * inv_r5;
                double bmx = TMV_EMC_INV_4PI * (c35 * rx - mux * inv_r3);
                double bmy = TMV_EMC_INV_4PI * (c35 * ry - muy * inv_r3);
                double bmz = TMV_EMC_INV_4PI * (c35 * rz - muz * inv_r3);

                /* Force on conductor `c` from dipole `m`: `+(J_k x B_m(x_k)) dV` */
                double dfx = (jwy * bmz - jwz * bmy) * dv;
                double dfy = (jwz * bmx - jwx * bmz) * dv;
                double dfz = (jwx * bmy - jwy * bmx) * dv;
                fx_c += dfx; fy_c += dfy; fz_c += dfz;
                tx_c += rcy * dfz - rcz * dfy;
                ty_c += rcz * dfx - rcx * dfz;
                tz_c += rcx * dfy - rcy * dfx;

                if (out_dip_react6) {
                    out_dip_react6[m * 6 + 0] -= dfx;
                    out_dip_react6[m * 6 + 1] -= dfy;
                    out_dip_react6[m * 6 + 2] -= dfz;

                    /* Biot-Savart wire field at `x_m`: `dB = -(dv / (4*pi*r_s^3)) * (J_k x r)` */
                    double k_bs = -TMV_EMC_INV_4PI * dv * inv_r3;
                    double dbx  = k_bs * (jwy * rz - jwz * ry);
                    double dby  = k_bs * (jwz * rx - jwx * rz);
                    double dbz  = k_bs * (jwx * ry - jwy * rx);
                    out_dip_react6[m * 6 + 3] += (muy * dbz - muz * dby);
                    out_dip_react6[m * 6 + 4] += (muz * dbx - mux * dbz);
                    out_dip_react6[m * 6 + 5] += (mux * dby - muy * dbx);
                }
            }
        }

        /* `I^2 R = |J|^2 / sigma` Joule heating writeback into solid voxel `temp_q7` */
        if (j_heat_dt > 0.0) {
            double dtemp = j_heat_dt * (j2 / fmax(0.05, (double)s_em_sig[k]));
            if (dtemp > 0.05) {
                if (dtemp > 650.0) dtemp = 650.0;
                int pid = s_em_vox_pid[k];
                int cidx = s_em_vox_cell[k];
                int vz_i = cidx >> 12, vy_i = (cidx >> 6) & 63, vx_i = cidx & 63;
                float dith = tmv_patm_hash01(vx_i, vy_i, vz_i, dith_seed);

                if (pid >= 0) {
                    int bit = s_em_vox_bit[k];
                    uint32_t raw = pool_cells[(size_t)pid * 64u + (size_t)bit];
                    float t0 = cblas_get_voxel_temp_k(raw);
                    float t1 = fminf(3400.0f, t0 + (float)dtemp);
                    uint32_t nw = tmv_blas_raw_set_temp_dither(raw, t1, dith);
                    if (((nw >> 16u) & 0x7Fu) > 0u) hot_written = 1;
                    if (nw != raw) {
                        pool_cells[(size_t)pid * 64u + (size_t)bit] = nw;
                        if (gpu_headers && dirty_mask && out_dirty_pids) {
                            tmv_blas_mark_slot_dirty_fast((uint32_t)pid, pool_cap, headers, gpu_headers, dirty_mask, out_dirty_pids, &n_dirty, max_dirty);
                        }
                    }
                } else if (out_fold_edits4 && n_fold < max_fold) {
                    uint32_t pay = (uint32_t)s_em_vox_bit[k];
                    float t0 = cblas_get_voxel_temp_k(pay);
                    float t1 = fminf(3400.0f, t0 + (float)dtemp);
                    uint32_t nw = tmv_blas_raw_set_temp_dither(pay, t1, dith);
                    if (nw != pay) {
                        out_fold_edits4[n_fold * 4 + 0] = vx_i;
                        out_fold_edits4[n_fold * 4 + 1] = vy_i;
                        out_fold_edits4[n_fold * 4 + 2] = vz_i;
                        out_fold_edits4[n_fold * 4 + 3] = (int)nw;
                        n_fold++;
                        hot_written = 1;
                    }
                }
            }
        }
    }

    /* Clean up `s_em_cell_map` in strictly `O(n_cond)` (`0` memset!) */
    for (int k = 0; k < n_cond; k++) s_em_cell_map[s_em_vox_cell[k]] = -1;

    double ccx = gpx, ccy = gpy, ccz = gpz;
    if (jw_sum > 1.0e-12) {
        double inv_jw = 1.0 / jw_sum;
        ccx = mcx_s * inv_jw;
        ccy = mcy_s * inv_jw;
        ccz = mcz_s * inv_jw;
        /* Shift loop dipole origin from `gpos` to `coil_c` (`0.5 * (gpos - coil_c) x int(J dV)`) */
        double sx = gpx - ccx, sy = gpy - ccy, sz = gpz - ccz;
        mux_g += 0.5 * (sy * jz_sum - sz * jy_sum);
        muy_g += 0.5 * (sz * jx_sum - sx * jz_sum);
        muz_g += 0.5 * (sx * jy_sum - sy * jx_sum);
    }

    out_counts3[0] = hot_written;
    out_counts3[1] = n_dirty;
    out_counts3[2] = n_fold;

    out_res13[0]  = fx_c;  out_res13[1]  = fy_c;  out_res13[2]  = fz_c;
    out_res13[3]  = tx_c;  out_res13[4]  = ty_c;  out_res13[5]  = tz_c;
    out_res13[6]  = mux_g; out_res13[7]  = muy_g; out_res13[8]  = muz_g;
    out_res13[9]  = ccx;   out_res13[10] = ccy;   out_res13[11] = ccz;
    out_res13[12] = peak_j;
}

/* ----------------------------------------------------------------------------
 * 3. 3D Magnetohydrodynamic (`MHD`) Lorentz Force on Ionized `SS13 Plasma` &
 *    `3,000 K` Dielectric Arc Gas (`PdeAtmosGrid`)!
 *    - Motional Hall/Lorentz confinement: `f_mot = -sigma_ion * |B|^2 * v_perp_B`
 *      (channels hot ionized plasma freely ALONG magnetic field lines while
 *       pinching/damping cross-field motion & converting `v_perp^2` to ion heat!)
 *    - Active lightning/streamer `J_arc x B` magnetic arc blowout!
 *    Returns count of ionized gas cells coupled (`marks modified bricks in bmap16`).
 * ---------------------------------------------------------------------------- */
static inline int tmv_em_step_mhd_atmos_c(
    const uint32_t* pdir, const uint32_t* phdr, float* pbuf,
    const uint8_t* prev_sol,
    const uint32_t* edir, const uint32_t* ehdr, const float* ebuf,
    const float* arc_glow, double peak_arc,
    const double* vol_pose8, /* [apx, apy, apz, qx, qy, qz, qw, cs] */
    const double* dip_data14, int n_dip,
    double dt_step,
    uint32_t* out_bmap16
) {
    for (int w = 0; w < 16; w++) out_bmap16[w] = 0u;
    if (!pdir || !phdr || !pbuf || !prev_sol || n_dip <= 0 || dt_step <= 0.0) return 0;

    const double apx = vol_pose8[0], apy = vol_pose8[1], apz = vol_pose8[2];
    const double qx  = vol_pose8[3], qy  = vol_pose8[4], qz  = vol_pose8[5], qw = vol_pose8[6];
    const double cs  = vol_pose8[7];
    if (cs <= 1.0e-290) return 0;

    int touched = 0;
    const bool has_arc = (peak_arc > 0.02 && edir && ehdr && ebuf && arc_glow);

    for (int bz = 0; bz < 8; bz++) {
        for (int by = 0; by < 8; by++) {
            for (int bx = 0; bx < 8; bx++) {
                int abi = ((bz * 8) + by) * 8 + bx;
                uint32_t psl = pdir[abi];
                if (psl == 0u || (psl & CPDE_FOLD_BIT) != 0u) continue;
                uint32_t ppid = psl & CPDE_PAYLOAD30;
                if (ppid == 0u) continue;

                bool brick_mod = false;
                for (int bit = 0; bit < 64; bit++) {
                    int vx_i = bx * 4 + (bit & 3);
                    int vy_i = by * 4 + ((bit >> 2) & 3);
                    int vz_i = bz * 4 + ((bit >> 4) & 3);
                    int flat = (vz_i * 32 + vy_i) * 32 + vx_i;
                    if (prev_sol[flat] != 0u) continue;

                    size_t sb = (size_t)ppid * TMV_PATM_STRIDE + (size_t)bit;
                    float rho = pbuf[sb + 0u * 64u];
                    float pls = pbuf[sb + 3u * 64u];
                    float tk  = pbuf[sb + 4u * 64u];
                    float av  = has_arc ? arc_glow[flat] : 0.0f;

                    /* Thermal + SS13 Purple Plasma + Dielectric Arc ionization degree `sigma_ion` */
                    float ion_th = (tk > 750.0f) ? fminf(1.0f, (tk - 750.0f) * (1.0f / 1400.0f)) : 0.0f;
                    float ion_pl = (pls > 0.02f && tk > 520.0f)
                                 ? fminf(1.0f, (pls / fmaxf(0.1f, rho)) * ((tk - 520.0f) * (1.0f / 700.0f)))
                                 : 0.0f;
                    float ion_ar = (av > 0.03f) ? fminf(1.5f, av * 0.85f) : 0.0f;
                    float sig_ion = fmaxf(ion_th, fmaxf(1.35f * ion_pl, ion_ar));
                    if (sig_ion <= 0.01f || (rho <= 1.0e-4f && av <= 0.03f)) continue;

                    /* Cell world position in pocket frame */
                    double lx = ((double)vx_i + 0.5 - 16.0) * cs;
                    double ly = ((double)vy_i + 0.5 - 16.0) * cs;
                    double lz = ((double)vz_i + 0.5 - 16.0) * cs;
                    double rwx, rwy, rwz;
                    tmv_em_quat_rot(qx, qy, qz, qw, lx, ly, lz, &rwx, &rwy, &rwz);
                    double wx = apx + rwx, wy = apy + rwy, wz = apz + rwz;

                    double bwx = 0.0, bwy = 0.0, bwz = 0.0;
                    for (int m = 0; m < n_dip; m++) {
                        const double* dm = &dip_data14[m * 14];
                        double rx = wx - dm[1], ry = wy - dm[2], rz = wz - dm[3];
                        double eps = dm[13];
                        double r2 = rx * rx + ry * ry + rz * rz + eps * eps;
                        if (r2 <= 1.0e-300) continue;
                        double inv_r  = 1.0 / sqrt(r2);
                        double inv_r2 = inv_r * inv_r;
                        double inv_r3 = inv_r2 * inv_r;
                        double inv_r5 = inv_r3 * inv_r2;
                        double mux = dm[4], muy = dm[5], muz = dm[6];
                        double mr  = mux * rx + muy * ry + muz * rz;
                        double c35 = 3.0 * mr * inv_r5;
                        bwx += TMV_EMC_INV_4PI * (c35 * rx - mux * inv_r3);
                        bwy += TMV_EMC_INV_4PI * (c35 * ry - muy * inv_r3);
                        bwz += TMV_EMC_INV_4PI * (c35 * rz - muz * inv_r3);
                    }

                    double b2 = bwx * bwx + bwy * bwy + bwz * bwz;
                    if (b2 <= 1.0e-12) continue;

                    /* Rotate `B` into `AtmosVolume` local velocity frame */
                    double blx, bly, blz;
                    tmv_em_quat_rot(-qx, -qy, -qz, qw, bwx, bwy, bwz, &blx, &bly, &blz);
                    double bmag = sqrt(b2);
                    double bnx = blx / bmag, bny = bly / bmag, bnz = blz / bmag;

                    float vx = pbuf[sb + 5u * 64u];
                    float vy = pbuf[sb + 6u * 64u];
                    float vz = pbuf[sb + 7u * 64u];

                    /* 1. Exact exponential integrating factor on `v_perp_B` (`v_par_B` conserved 100%!) */
                    double v_par = (double)vx * bnx + (double)vy * bny + (double)vz * bnz;
                    double vpx = (double)vx - v_par * bnx;
                    double vpy = (double)vy - v_par * bny;
                    double vpz = (double)vz - v_par * bnz;
                    double rate = fmin(32.0, 0.28 * (double)sig_ion * b2 / fmax(0.15, (double)rho));
                    double damp = exp(-rate * dt_step);
                    double nvx = v_par * bnx + vpx * damp;
                    double nvy = v_par * bny + vpy * damp;
                    double nvz = v_par * bnz + vpz * damp;

                    /* Convert damped perpendicular kinetic energy into MHD Ohmic ion heating! */
                    double vp2_lost = (vpx * vpx + vpy * vpy + vpz * vpz) * (1.0 - damp * damp);
                    double dtk = fmin(220.0, 0.018 * vp2_lost);

                    /* 2. Active arc/streamer `J_arc x B` deflection (`Jacob's Ladder` / magnetic arc blowout!) */
                    if (av > 0.03f && vx_i > 0 && vx_i < 31 && vy_i > 0 && vy_i < 31 && vz_i > 0 && vz_i < 31) {
                        /* Sample `egrid` potential gradient `-grad(phi)` across 6 neighbors */
                        const int c6[18] = {
                            vx_i - 1, vy_i, vz_i,  vx_i + 1, vy_i, vz_i,
                            vx_i, vy_i - 1, vz_i,  vx_i, vy_i + 1, vz_i,
                            vx_i, vy_i, vz_i - 1,  vx_i, vy_i, vz_i + 1
                        };
                        double ph6[6] = {0, 0, 0, 0, 0, 0};
                        for (int d = 0; d < 6; d++) {
                            int ex = c6[d * 3 + 0], ey = c6[d * 3 + 1], ez = c6[d * 3 + 2];
                            uint32_t esl = edir[(((ez >> 2) * 8) + (ey >> 2)) * 8 + (ex >> 2)];
                            if (esl != 0u && (esl & CPDE_FOLD_BIT) == 0u) {
                                uint32_t epid = esl & CPDE_PAYLOAD30;
                                int ebit = (ex & 3) | ((ey & 3) << 2) | ((ez & 3) << 4);
                                ph6[d] = (double)ebuf[(size_t)epid * 192u + (size_t)ebit];
                            }
                        }
                        double jx_a = -0.5 * (double)av * (ph6[1] - ph6[0]);
                        double jy_a = -0.5 * (double)av * (ph6[3] - ph6[2]);
                        double jz_a = -0.5 * (double)av * (ph6[5] - ph6[4]);
                        double k_arc = dt_step * 0.45 / fmax(0.20, (double)rho);
                        nvx += k_arc * (jy_a * blz - jz_a * bly);
                        nvy += k_arc * (jz_a * blx - jx_a * blz);
                        nvz += k_arc * (jx_a * bly - jy_a * blx);
                    }

                    pbuf[sb + 5u * 64u] = tmv_patm_san_f32((float)nvx, -355.0f, 355.0f);
                    pbuf[sb + 6u * 64u] = tmv_patm_san_f32((float)nvy, -355.0f, 355.0f);
                    pbuf[sb + 7u * 64u] = tmv_patm_san_f32((float)nvz, -355.0f, 355.0f);
                    if (dtk > 0.01) {
                        pbuf[sb + 4u * 64u] = tmv_patm_san_f32(tk + (float)dtk, 2.7f, 6500.0f);
                    }
                    brick_mod = true;
                    touched++;
                }

                if (brick_mod) {
                    out_bmap16[ppid >> 5u] |= (1u << (ppid & 31u));
                }
            }
        }
    }
    return touched;
}

#endif /* TMV_ELECTROMAG_H */
