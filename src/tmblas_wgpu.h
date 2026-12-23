#ifndef TMBLAS_VOXELS_WGPU_H
#define TMBLAS_VOXELS_WGPU_H

/* ============================================================================
 * tmblas_voxels / src/tmblas_wgpu.h
 * Thin Flagship App Bridge layered directly on:
 *   - `Carp-fork/core/wgpu_helpers.h`      (`wgpu_context_create` w/ fallback + JS fatal hook)
 *   - `carp-wgpu-kit/wgpu_web_app.h`       (`WkitFullscreenPass`, `wkit_headless_draw_verify`, `wkit_*` input)
 *   - `carp-tmblas/tmblas_wgpu.h`          (`TmblasGpuScene` 7-buffer suite + `cblas_wgpu_upload_pool_*`)
 *   - `carp-pde/pde_wgpu_async.h`          (`CpdeParcelRingPoolGpu` + `cpde_async_reduce_channel_sync`)
 * ============================================================================ */

#include "../../carp-wgpu-kit/wgpu_web_app.h"
#include "../../carp-tmblas/tmblas_wgpu.h"
#include "tmv_pde_gpu.h"

#define TMV_BLAS_BDIM             16u
#define TMV_MAX_BLAS_GPU          160u
#define TMV_POOL_CAP_GPU          32768u
#define TMV_MAX_INSTS_GPU         160u
#define TMV_MAX_MLAS_GPU          2048u
#define TMV_TAYLOR_GRID_CELLS     512u
#define TMV_MAX_CWBVH_NODES       160u
#define TMV_MAX_CWBVH_PRIMS       160u
#define TMV_MAX_DAG_NODES         65536u
#define TMV_MAX_DAG_CHILDS        2097152u
#define TMV_MAX_FLUID_PARCELS_GPU 16u
#define TMV_MAX_ACTIVE_BRICKS_GPU 4096u
#define TMV_UNI_BYTES             224ull

/* UI <-> Carp State Bridge (backed by `carp-wgpu-kit` `wkit_*` input & param slots!) */
static float  g_tmv_shade_mode      = 0.0f;
static float  g_tmv_stamp_mat       = 3.0f;
static float  g_tmv_brush_rad       = 3.0f;
static float  g_tmv_shadows         = 1.0f;
static float  g_tmv_ao              = 0.90f;
static float  g_tmv_tool_mode       = 0.0f;
static float  g_tmv_fluid_kind      = 0.0f;
static float  g_tmv_gas_kind        = 0.0f;
static float  g_tmv_sdf_smooth      = 1.0f;
static float  g_tmv_atmos_max_kpa   = 0.0f;
static int    g_tmv_atmos_bricks    = 0;
static double g_tmv_last_hud_t      = 0.0;
static int    g_tmv_hud_jkind       = 0;
static int    g_tmv_req_jkind       = -1;
static int    g_tmv_jdrive_mode     = 2;
static float  g_tmv_jspring_sc      = 1.0f;
static int    g_tmv_hud_jpend       = 0;
static int    g_tmv_hud_jcnt        = 0;
static int    g_tmv_hud_bp_idx      = 0;
static int    g_tmv_hud_bp_cnt      = 1;
static char   g_tmv_hud_bp_name[64] = "Aether Turbine";
static double g_tmv_hud_loc_ts      = 1.0;
static int    g_tmv_hud_jpend_vis   = 0;
static double g_tmv_hud_jpend_nx    = 0.0;
static double g_tmv_hud_jpend_ny    = 0.0;

typedef struct TmvGPU {
    WGPUContext*          ctx;
    TmblasGpuScene        scene;
    WkitFullscreenPass*   pass_ren;
    WGPUBindGroup         bg_ren;
    CpdeParcelRingPoolGpu parcel;
    TmvPdeGpuBank         pde;
} TmvGPU;

static WGPUContext* tmv_create_context(void) {
    return wgpu_context_create();
}

static TmvGPU* tmv_gpu_create(WGPUContext* ctx, const char* render_wgsl, const char* surf_fmt_str) {
    if (!ctx || !ctx->device) return NULL;
    TmvGPU* g = (TmvGPU*)calloc(1, sizeof(TmvGPU));
    if (!g) return NULL;
    g->ctx = ctx;

    TmblasGpuConfig cfg = {
        .bdim            = TMV_BLAS_BDIM,
        .max_blas        = TMV_MAX_BLAS_GPU,
        .pool_cap        = TMV_POOL_CAP_GPU,
        .max_insts       = TMV_MAX_INSTS_GPU,
        .max_mlas_nodes  = TMV_MAX_MLAS_GPU,
        .taylor_cells    = TMV_TAYLOR_GRID_CELLS,
        .max_cwbvh_nodes = TMV_MAX_CWBVH_NODES,
        .max_cwbvh_prims = TMV_MAX_CWBVH_PRIMS,
        .max_dag_nodes   = TMV_MAX_DAG_NODES,
        .max_dag_childs  = TMV_MAX_DAG_CHILDS,
        .uni_alloc_bytes = 512ull,
        .uni_bind_bytes  = TMV_UNI_BYTES,
    };
    if (!tmblas_gpu_scene_init(&g->scene, ctx, &cfg)) {
        tmblas_gpu_scene_release(&g->scene);
        free(g);
        return NULL;
    }

    const int rkinds[8] = {
        WKIT_BIND_UNIFORM,          WKIT_BIND_READONLY_STORAGE,
        WKIT_BIND_READONLY_STORAGE, WKIT_BIND_READONLY_STORAGE,
        WKIT_BIND_READONLY_STORAGE, WKIT_BIND_READONLY_STORAGE,
        WKIT_BIND_READONLY_STORAGE, WKIT_BIND_READONLY_STORAGE
    };
    const int rmins[8] = { (int)TMV_UNI_BYTES, 0, 0, 0, 0, 0, 0, 0 };
    g->pass_ren = wkit_create_fullscreen_pass(ctx, render_wgsl, "vs_main", "fs_main", surf_fmt_str, 8, rkinds, rmins);
    if (!g->pass_ren) {
        tmblas_gpu_scene_release(&g->scene);
        free(g);
        return NULL;
    }

    WGPUBindGroupEntry bge[8];
    tmblas_gpu_fill_render_bind_entries(&g->scene, bge);
    WGPUBindGroupDescriptor bgd = { .layout = g->pass_ren->bgl, .entryCount = 8, .entries = bge };
    g->bg_ren = wgpuDeviceCreateBindGroup(ctx->device, &bgd);
    if (!g->bg_ren) {
        wkit_free_fullscreen_pass(g->pass_ren);
        tmblas_gpu_scene_release(&g->scene);
        free(g);
        return NULL;
    }
    return g;
}

static int tmv_gpu_init_fluid_compute(TmvGPU* g, const char* compute_wgsl) {
    if (!g || !g->ctx) return 0;
    return cpde_parcel_ringpool_init(&g->parcel, g->ctx, g->scene.pool_hdr_buf, g->scene.pool_cell_buf,
                                     TMV_POOL_CAP_GPU, TMV_MAX_FLUID_PARCELS_GPU, TMV_MAX_ACTIVE_BRICKS_GPU,
                                     compute_wgsl, "cs_fluid_bricks");
}

static void tmv_upload_fluid_parcel_slab(TmvGPU* g, int parcel_slot, int z0, int zcount, const uint32_t* slab_words) {
    if (!g) return;
    cpde_parcel_ringpool_upload_slab(&g->parcel, parcel_slot, z0, zcount, slab_words);
}

static void tmv_set_active_fluid_bricks(TmvGPU* g, const uint32_t* brick_words, int num_bricks) {
    if (!g) return;
    cpde_parcel_ringpool_set_active_bricks(&g->parcel, brick_words, num_bricks, 0.54f, 0.92f, 0.10f, 0.018f);
}

static void tmv_upload_blas_topo(TmvGPU* g, int blas_id, const uint32_t* s1_ptr, const uint32_t* dir_ptr) {
    if (!g || !g->ctx) return;
    cblas_wgpu_upload_blas_topo(g->ctx->queue, g->scene.blas_topo_buf, blas_id,
                                (int)TMV_MAX_BLAS_GPU, (int)TMV_BLAS_BDIM, s1_ptr, dir_ptr);
}

static void tmv_upload_pool(TmvGPU* g, const uint32_t* hdr_ptr, const uint32_t* cell_ptr, int cap_slots) {
    if (!g || !g->ctx) return;
    cblas_wgpu_upload_pool(g->ctx->queue, g->scene.pool_hdr_buf, g->scene.pool_cell_buf,
                           (int)TMV_POOL_CAP_GPU, hdr_ptr, cell_ptr, cap_slots);
}

static void tmv_upload_pool_slot(TmvGPU* g, int slot, const uint32_t* hdr_base, const uint32_t* cell_base) {
    if (!g || !g->ctx) return;
    cblas_wgpu_upload_pool_slot(g->ctx->queue, g->scene.pool_hdr_buf, g->scene.pool_cell_buf,
                                (int)TMV_POOL_CAP_GPU, slot, hdr_base, cell_base);
}

static void tmv_upload_pool_slots_batched(
    TmvGPU* g, const int* slots, int num_slots, const uint32_t* hdr_base, const uint32_t* cell_base
) {
    if (!g || !g->ctx) return;
    cblas_wgpu_upload_pool_slots_batched(g->ctx->queue, g->scene.pool_hdr_buf, g->scene.pool_cell_buf,
                                         (int)TMV_POOL_CAP_GPU, slots, num_slots, hdr_base, cell_base);
}

static void tmv_upload_hashdag(TmvGPU* g, const uint32_t* nodes_ptr, int node_words, const uint32_t* child_ptr, int child_words) {
    if (!g || !g->ctx) return;
    cblas_wgpu_upload_hashdag(g->ctx->queue, g->scene.dag_buf,
                              g->scene.dag_nodes_bytes, TMV_MAX_DAG_CHILDS,
                              nodes_ptr, node_words, child_ptr, child_words);
}

static void tmv_set_atmos_xform(const float* xf64, double max_kpa, int atmos_bricks) {
    (void)xf64;
    g_tmv_atmos_max_kpa = (float)max_kpa;
    g_tmv_atmos_bricks  = atmos_bricks;
}

static void tmv_upload_atmos_vol(TmvGPU* g, int slot, const uint32_t* words65536) {
    (void)g; (void)slot; (void)words65536;
}

static inline double tmv_fin(double v) {
    return isfinite(v) ? v : 0.0;
}

static void tmv_set_hud_extra(int jkind, int jpend, int jcnt, int bp_idx, int bp_cnt, const char* bp_name, double loc_ts, int jpend_vis, double jpend_nx, double jpend_ny) {
    g_tmv_hud_jkind     = jkind;
    g_tmv_hud_jpend     = jpend;
    g_tmv_hud_jcnt      = jcnt;
    g_tmv_hud_bp_idx    = bp_idx;
    g_tmv_hud_bp_cnt    = bp_cnt;
    g_tmv_hud_loc_ts    = isfinite(loc_ts) ? loc_ts : 1.0;
    g_tmv_hud_jpend_vis = jpend_vis;
    g_tmv_hud_jpend_nx  = isfinite(jpend_nx) ? jpend_nx : 0.0;
    g_tmv_hud_jpend_ny  = isfinite(jpend_ny) ? jpend_ny : 0.0;
    if (bp_name) {
        size_t o = 0;
        for (size_t i = 0; bp_name[i] && o + 1 < sizeof(g_tmv_hud_bp_name); i++) {
            char c = bp_name[i];
            if (c == '\'' || c == '\\' || c == '\n' || c == '\r') c = ' ';
            g_tmv_hud_bp_name[o++] = c;
        }
        g_tmv_hud_bp_name[o] = '\0';
    }
}

static void tmv_pack_uniform_56(
    float uni[56],
    const float* tlas_floats, int ni, int nm, int nb,
    double fx, double fy, double fz,
    double rx, double ry, double rz,
    double ux, double uy, double uz,
    double tan_fov, double aspect, double time_sec,
    double cone_tan, int dag_nodes, double tgrid_half_span,
    double log10_scale, double g_const_cam, int locked_flag
) {
    memset(uni, 0, 56u * sizeof(float));
    uni[0]  = (float)fx;  uni[1]  = (float)fy;  uni[2]  = (float)fz;  uni[3]  = (float)tan_fov;
    uni[4]  = (float)rx;  uni[5]  = (float)ry;  uni[6]  = (float)rz;  uni[7]  = (float)aspect;
    uni[8]  = (float)ux;  uni[9]  = (float)uy;  uni[10] = (float)uz;  uni[11] = (float)time_sec;
    uni[12] = (float)ni;  uni[13] = (float)nm;  uni[14] = g_tmv_shade_mode; uni[15] = g_tmv_shadows;
    uni[16] = g_tmv_ao;   uni[17] = (float)log10_scale; uni[18] = (float)g_const_cam; uni[19] = (locked_flag > 0) ? 1.0f : 0.0f;
    uni[20] = 0.48f;      uni[21] = 0.72f;      uni[22] = -0.50f;     uni[23] = g_tmv_sdf_smooth;
    uni[24] = (float)nb;  uni[25] = (float)cone_tan;    uni[26] = (float)dag_nodes;   uni[27] = (float)tgrid_half_span;
    tmblas_pack_vol_layer_inst_ids((uint32_t*)&uni[28], tlas_floats, ni, 32u, 64u);
}

static void tmv_render_frame(
    TmvGPU* g,
    WGPURenderSurface* surf,
    const float* tlas_floats, int num_insts,
    const float* mlas_floats, int num_mlas,
    const float* taylor_floats, double tgrid_half_span,
    const uint32_t* bvh_words, int num_bvh_nodes,
    const uint32_t* bvh_prims, int num_bvh_prims,
    double fx, double fy, double fz,
    double rx, double ry, double rz,
    double ux, double uy, double uz,
    double tan_fov, double aspect, double time_sec,
    double cone_tan, int dag_nodes, int bounce_count, int fracture_count, int fluid_count, int fluid_bricks,
    double log10_scale, double g_const_cam, int locked_flag,
    double fps, const char* scale_str,
    int vis_pockets, int pool_used, int folded_bricks,
    double amb_gx, double amb_gy, double amb_gz
) {
    if (!g || !surf) return;

    int ni = (num_insts     < 0) ? 0 : ((num_insts     > (int)TMV_MAX_INSTS_GPU)   ? (int)TMV_MAX_INSTS_GPU   : num_insts);
    int nm = (num_mlas      < 0) ? 0 : ((num_mlas      > (int)TMV_MAX_MLAS_GPU)    ? (int)TMV_MAX_MLAS_GPU    : num_mlas);
    int nb = (num_bvh_nodes < 0) ? 0 : ((num_bvh_nodes > (int)TMV_MAX_CWBVH_NODES) ? (int)TMV_MAX_CWBVH_NODES : num_bvh_nodes);

    tmblas_gpu_upload_frame_tables(&g->scene, tlas_floats, ni, mlas_floats, nm,
                                   taylor_floats, tgrid_half_span, bvh_words, nb, bvh_prims, num_bvh_prims);

    float uni[56];
    tmv_pack_uniform_56(uni, tlas_floats, ni, nm, nb,
                        fx, fy, fz, rx, ry, rz, ux, uy, uz,
                        tan_fov, aspect, time_sec, cone_tan, dag_nodes, tgrid_half_span,
                        log10_scale, g_const_cam, locked_flag);
    wgpuQueueWriteBuffer(g->ctx->queue, g->scene.uni_buf, 0ull, uni, TMV_UNI_BYTES);

    WGPUFrameState* frame = wgpu_begin_frame(surf, g->ctx);
    if (!frame) return;

    tmv_pde_encode_passes_impl(&g->pde, frame->encoder);
    cpde_parcel_ringpool_encode_pass(&g->parcel, frame->encoder);
    g->parcel.num_active_bricks = 0u;

    wkit_encode_fullscreen_draw(frame->encoder, frame->swapchain_view, g->pass_ren, g->bg_ren,
                                0.012, 0.018, 0.032, 1.0, 1);

    wgpu_end_frame(frame, surf, g->ctx);
    wgpu_frame_free(frame);
    tmv_pde_kick_async_maps_impl(&g->pde);

#ifdef __EMSCRIPTEN__
    double now = glfwGetTime();
    if (now - g_tmv_last_hud_t >= 0.07) {
        g_tmv_last_hud_t = now;
        char js[1152];
        snprintf(js, sizeof(js),
                 "if(window.tmv_on_stats)window.tmv_on_stats(%.1f,'%s',%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%d,%.3f,%.3f,%.3f,%.1f,%d,%d,%.5f,%d,%d,%d,%d,%d,%d,'%s',%.5f,%d,%d,%d,%.4f,%.4f);",
                 tmv_fin(fps), scale_str ? scale_str : "1.0e+0 m",
                 vis_pockets, ni, nb, nm, pool_used, folded_bricks, dag_nodes,
                 bounce_count, fracture_count, fluid_count, fluid_bricks, (int)roundf(tmv_fin(g_tmv_tool_mode)), locked_flag,
                 (int)roundf(tmv_fin(g_tmv_sdf_smooth)),
                 tmv_fin(amb_gx), tmv_fin(amb_gy), tmv_fin(amb_gz),
                 tmv_fin((double)g_tmv_atmos_max_kpa), g_tmv_atmos_bricks, (int)roundf(tmv_fin(g_tmv_shade_mode)),
                 tmv_fin(log10_scale),
                 wkit_is_paused(), g_tmv_hud_jkind, g_tmv_hud_jpend, g_tmv_hud_jcnt,
                 g_tmv_hud_bp_idx, g_tmv_hud_bp_cnt, g_tmv_hud_bp_name, tmv_fin(g_tmv_hud_loc_ts),
                 g->pde.ready, g->pde.last_frame_dispatches,
                 g_tmv_hud_jpend_vis, tmv_fin(g_tmv_hud_jpend_nx), tmv_fin(g_tmv_hud_jpend_ny));
        wkit_emit_js(js);
    }
#else
    (void)fracture_count; (void)fluid_count; (void)fluid_bricks;
    (void)fps; (void)scale_str; (void)vis_pockets; (void)pool_used;
    (void)folded_bricks; (void)amb_gx; (void)amb_gy; (void)amb_gz;
#endif
}

/* ============================================================================
 * Input Helpers & Emscripten JS Bridge (delegating to `carp-wgpu-kit`)
 * ============================================================================ */
static void   tmv_install_callbacks(GLFWwindow* win) { wkit_install_callbacks(win); }
static float  tmv_consume_scroll(void)               { return (float)wkit_consume_scroll(); }
static float  tmv_consume_look_dx(void)              { return (float)wkit_consume_look_dx(); }
static float  tmv_consume_look_dy(void)              { return (float)wkit_consume_look_dy(); }
static int    tmv_consume_cmd(void)                  { return wkit_consume_cmd(); }
static int    tmv_pointer_locked(void)               { return wkit_pointer_locked(); }
static int    tmv_js_mouse_btns(void)                { return wkit_mouse_btns(); }
static int    tmv_ui_mouse_over(void)                { return wkit_ui_mouse_over(); }
static int    tmv_stamp_mat(void)                    { return (int)roundf(g_tmv_stamp_mat); }
static double tmv_brush_rad(void)                    { return (double)g_tmv_brush_rad; }
static int    tmv_tool_mode(void)                    { return (int)roundf(g_tmv_tool_mode); }
static int    tmv_fluid_kind(void)                   { return (int)roundf(g_tmv_fluid_kind); }
static int    tmv_gas_kind(void)                     { return (int)roundf(g_tmv_gas_kind); }
static int    tmv_consume_req_jkind(void)            { int k = g_tmv_req_jkind; g_tmv_req_jkind = -1; return k; }
static int    tmv_joint_drive_mode(void)             { return g_tmv_jdrive_mode; }
static double tmv_joint_spring_scale(void)           { return (double)g_tmv_jspring_sc; }
static int    tmv_is_paused(void)                    { return wkit_is_paused(); }
static double tmv_mouse_ndc_x(void)                  { return wkit_mouse_ndc_x(); }
static double tmv_mouse_ndc_y(void)                  { return wkit_mouse_ndc_y(); }
static void   tmv_cycle_shade(void)                  { g_tmv_shade_mode = fmodf(g_tmv_shade_mode + 1.0f, 5.0f); }
static void   tmv_cycle_tool(void)                   { g_tmv_tool_mode  = fmodf(g_tmv_tool_mode  + 1.0f, 12.0f); }
static void   tmv_toggle_sdf(void)                   { g_tmv_sdf_smooth = (g_tmv_sdf_smooth > 0.5f) ? 0.0f : 1.0f; }
static void   tmv_toggle_pause(void)                 { wkit_toggle_pause(); }
static int    tmv_key_down(GLFWwindow* w, int key)   { return wkit_key_down(w, key); }
static void   tmv_poll_canvas_size(GLFWwindow* win, int* out_w, int* out_h) { wkit_poll_canvas_size(win, out_w, out_h); }

#ifdef __EMSCRIPTEN__
EMSCRIPTEN_KEEPALIVE
void tmv_set_param(int id, float val) {
    switch (id) {
        case 0:  g_tmv_shade_mode  = val; break;
        case 1:  g_tmv_stamp_mat   = val; break;
        case 2:  g_tmv_brush_rad   = val; break;
        case 3:  g_tmv_shadows     = val; break;
        case 4:  g_tmv_ao          = val; break;
        case 5:  g_tmv_tool_mode   = val; break;
        case 6:  g_tmv_fluid_kind  = val; break;
        case 7:  wkit_apply_input_state_internal(WKIT_INPUT_PAUSED,      val); break;
        case 8:  wkit_apply_input_state_internal(WKIT_INPUT_MOUSE_OVER,  val); break;
        case 9:  wkit_apply_input_state_internal(WKIT_INPUT_SCROLL_ADD,  val); break;
        case 10: g_tmv_sdf_smooth  = (val > 0.5f) ? 1.0f : 0.0f; break;
        case 11: g_tmv_gas_kind    = val; break;
        case 13: wkit_apply_input_state_internal(WKIT_INPUT_LOOK_DX_ADD, val); break;
        case 14: wkit_apply_input_state_internal(WKIT_INPUT_LOOK_DY_ADD, val); break;
        case 15: wkit_apply_input_state_internal(WKIT_INPUT_PTR_LOCKED,  val); break;
        case 16: wkit_apply_input_state_internal(WKIT_INPUT_MOUSE_BTNS,  val); break;
        case 17: wkit_apply_input_state_internal(WKIT_INPUT_MOUSE_NDC_X, val); break;
        case 18: wkit_apply_input_state_internal(WKIT_INPUT_MOUSE_NDC_Y, val); break;
        case 19: g_tmv_req_jkind   = (int)roundf(val); break;
        case 20: g_tmv_jdrive_mode = (int)roundf(val); break;
        case 21: g_tmv_jspring_sc  = val; break;
        default: break;
    }
}

EMSCRIPTEN_KEEPALIVE void tmv_trigger_cmd(int cmd)        { wkit_push_cmd_internal(cmd); }
EMSCRIPTEN_KEEPALIVE void tmv_resize_canvas(int w, int h) { wkit_resize_canvas(w, h); }
EMSCRIPTEN_KEEPALIVE void tmv_shutdown_wgpu(void)         { wkit_shutdown_wgpu(); }
#endif

/* ============================================================================
 * Carp <-> Single-Encoder GPU-Resident `carp-pde` Bank Bridge
 * ============================================================================ */
static int tmv_gpu_init_pde_bank(
    TmvGPU* g, const char* acou_wgsl, const char* atmos_wgsl,
    const char* solid_wgsl, const char* solid_copy_wgsl,
    const char* nested_prolong_wgsl, const char* nested_restrict_wgsl,
    const char* nested_probe_wgsl, const char* nested_reflux_wgsl,
    const char* red_brick_f32_wgsl, const char* red_brick_f16_wgsl, const char* red_final_wgsl
) {
    if (!g || !g->ctx || !g->scene.pool_hdr_buf || !g->scene.pool_cell_buf) return 0;
    return tmv_pde_init_bank_impl(g->ctx, g->scene.pool_hdr_buf, g->scene.pool_cell_buf, &g->pde,
                                  acou_wgsl, atmos_wgsl, solid_wgsl, solid_copy_wgsl,
                                  nested_prolong_wgsl, nested_restrict_wgsl,
                                  nested_probe_wgsl, nested_reflux_wgsl,
                                  red_brick_f32_wgsl, red_brick_f16_wgsl, red_final_wgsl);
}

static int  tmv_pde_gpu_active(TmvGPU* g)          { return (g && g->pde.ready) ? 1 : 0; }
static int  tmv_pde_gpu_last_dispatches(TmvGPU* g) { return (g && g->pde.ready) ? g->pde.last_frame_dispatches : 0; }
static void tmv_pde_poll_readbacks(TmvGPU* g)      { if (g && g->pde.ready) cpde_async_poll(g->ctx); }

static int tmv_pde_any_readback_ready(TmvGPU* g) {
    if (!g || !g->pde.ready) return 0;
    if (cpde_async_ready(&g->pde.acou.stg))     return 1;
    if (cpde_async_ready(&g->pde.acou_mon.stg)) return 1;
    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) if (cpde_async_ready(&g->pde.atmos[i].stg)) return 1;
    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) if (cpde_async_ready(&g->pde.solid[i].stg)) return 1;
    return 0;
}

static int tmv_pde_atmos_in_flight(TmvGPU* g, int slot) {
    if (!g || !g->pde.ready || slot < 0 || slot >= TMV_PDE_MAX_ATMOS_SLOTS) return 0;
    return g->pde.atmos[slot].stg.in_flight ? 1 : 0;
}

static int tmv_pde_acou_harvest(
    TmvGPU* g, int expected_epoch, int* out_act, int* out_dil, double* out_peaks, int max_n
) {
    if (!g || !g->pde.ready) return 0;
    cpde_async_monitor_harvest(&g->pde.acou_mon, expected_epoch);
    return cpde_async_session_harvest(&g->pde.acou, expected_epoch, NULL, NULL, NULL, NULL,
                                      out_act, out_dil, out_peaks, max_n);
}

static int tmv_pde_acou_last_obs(TmvGPU* g, double* out5) {
    if (!g || !g->pde.ready || !out5) return 0;
    for (int k = 0; k < 5; k++) out5[k] = g->pde.acou_mon.last_obs[k];
    return (g->pde.acou_mon.last_obs[5] > 0.5) ? 1 : 0;
}

static void tmv_pde_acou_queue_step(
    TmvGPU* g,
    const uint32_t* dir, const uint32_t* hdr, const uint8_t* mat_pool, const uint8_t* sdf_pool, const uint32_t* src_f16,
    const float* mat_lut, const float* fold_pal, const float* solid_amb, const float* wall_kin, int n_wkin,
    int wall_mode, double cell_h, double wake_eps, double fold_eps,
    const double* params3, double total_dt, int max_sub,
    const int* unf_slots, int n_unf, int epoch
) {
    if (!g || !g->pde.ready || total_dt <= 1.0e-7) return;
    double c2      = (params3 && params3[0] > 1.0e-4) ? params3[0] : 1.48;
    double s_max   = 1.7320508 * sqrt(c2);
    double dt_safe = (0.44 * fmax(1.0e-4, cell_h)) / fmax(1.0e-4, s_max);
    int m_sub      = (max_sub < 1) ? 1 : ((max_sub > 8) ? 8 : max_sub);
    int n_need     = (int)ceil(total_dt / fmax(1.0e-9, dt_safe));
    if (n_need < 1) n_need = 1;
    int n_sub      = (n_need <= m_sub) ? n_need : m_sub;
    double dt_sub  = (n_need <= m_sub) ? (total_dt / (double)n_sub) : fmin(total_dt, dt_safe);

    int na = cpde_async_session_queue_substeps(
        &g->pde.acou, g->ctx->queue, dir, hdr, mat_pool, sdf_pool, src_f16,
        mat_lut, fold_pal, solid_amb, wall_kin, n_wkin, wall_mode, cell_h, wake_eps, fold_eps, 0,
        params3, 3, dt_sub, n_sub, unf_slots, n_unf, 0, epoch);
    if (na > 0) {
        cpde_async_monitor_queue(&g->pde.acou_mon, g->ctx->queue, &g->pde.acou, na, 0, 0);
    }
}

static void tmv_pde_atmos_reset_slot(TmvGPU* g, int slot, int new_epoch) {
    if (!g || !g->pde.ready || slot < 0 || slot >= TMV_PDE_MAX_ATMOS_SLOTS) return;
    TmvAtmosGpuSess* as = &g->pde.atmos[slot];
    cpde_async_session_reset(&as->core, new_epoch);
    as->queued_arc_decay = 0;
    as->queued_pack      = 0;
    as->queued_clear     = 0;
    memset(as->last_rpids, 0, sizeof(as->last_rpids));
    wgpuQueueWriteBuffer(g->ctx->queue, as->b_rpids, 0ull, as->last_rpids, sizeof(as->last_rpids));
}

static void tmv_pde_atmos_sync_solids(TmvGPU* g, int slot, const uint8_t* dyn_owner32768) {
    if (!g || !g->pde.ready || !dyn_owner32768 || slot < 0 || slot >= TMV_PDE_MAX_ATMOS_SLOTS) return;
    wgpuQueueWriteBuffer(g->ctx->queue, g->pde.atmos[slot].b_dyn_own, 0ull, dyn_owner32768, 32768ull);
}

static void tmv_pde_atmos_sync_arc(TmvGPU* g, int slot, const float* arc32768) {
    if (!g || !g->pde.ready || !arc32768 || slot < 0 || slot >= TMV_PDE_MAX_ATMOS_SLOTS) return;
    wgpuQueueWriteBuffer(g->ctx->queue, g->pde.atmos[slot].b_arc, 0ull, arc32768, 32768ull * 4ull);
}

static int tmv_pde_atmos_harvest(
    TmvGPU* g, int slot, int expected_epoch,
    const uint32_t* dir, float* src_f32, const float* fold_pal,
    float* dyn_force192, float* dyn_torque192, double* out_stats5,
    int* out_act, int* out_dil, double* out_peaks, int max_n
) {
    if (!g || !g->pde.ready || slot < 0 || slot >= TMV_PDE_MAX_ATMOS_SLOTS) return 0;
    TmvAtmosGpuSess* as = &g->pde.atmos[slot];
    CpdeAsyncStage* stg = &as->stg;
    const uint8_t* raw  = cpde_async_begin_harvest(stg, expected_epoch);
    if (!raw) return 0;

    const float*   meta_f = (const float*)raw;
    const int32_t* post_i = (const int32_t*)(raw + stg->off_aux);
    const float*   flds_f = (const float*)(raw + stg->off_fields);

    float cs    = (stg->aux_f1 > 1.0e-30f) ? stg->aux_f1 : 1.0f;
    float f_sc  = (stg->aux_f0 * cs * cs) / 65536.0f;
    float tq_sc = f_sc * cs;
    for (int d = 0; d < 64; d++) {
        float fx = (float)post_i[d * 6 + 0] * f_sc;
        float fy = (float)post_i[d * 6 + 1] * f_sc;
        float fz = (float)post_i[d * 6 + 2] * f_sc;
        float tx = (float)post_i[d * 6 + 3] * tq_sc;
        float ty = (float)post_i[d * 6 + 4] * tq_sc;
        float tz = (float)post_i[d * 6 + 5] * tq_sc;
        dyn_force192[d * 3 + 0]  = isfinite(fx) ? fx : 0.0f;
        dyn_force192[d * 3 + 1]  = isfinite(fy) ? fy : 0.0f;
        dyn_force192[d * 3 + 2]  = isfinite(fz) ? fz : 0.0f;
        dyn_torque192[d * 3 + 0] = isfinite(tx) ? tx : 0.0f;
        dyn_torque192[d * 3 + 1] = isfinite(ty) ? ty : 0.0f;
        dyn_torque192[d * 3 + 2] = isfinite(tz) ? tz : 0.0f;
    }

    float max_pkpa = 0.0f, max_tk = 0.0f, max_spd = 0.0f;
    int has_gas = 0, active_fire = 0;
    int n_out = (stg->na < max_n) ? stg->na : max_n;

    for (int k = 0; k < n_out; k++) {
        int bi  = stg->act_bi[k];
        int pid = stg->act_pid[k];
        out_act[k]   = bi;
        out_dil[k]   = cpde_bitcast_f2i(meta_f[k * 2 + 0]);
        out_peaks[k] = (double)meta_f[k * 2 + 1];

        int ob = 384 + k * 4;
        float b_pk = cpde_bitcast_i2f(post_i[ob + 0]);
        float b_tk = cpde_bitcast_i2f(post_i[ob + 1]);
        float b_sp = cpde_bitcast_i2f(post_i[ob + 2]);
        uint32_t flg = (uint32_t)post_i[ob + 3];
        if (isfinite(b_pk) && b_pk > max_pkpa) max_pkpa = b_pk;
        if (isfinite(b_tk) && b_tk > max_tk)   max_tk   = b_tk;
        if (isfinite(b_sp) && b_sp > max_spd)  max_spd  = b_sp;
        if ((flg & 1u) != 0u) has_gas     = 1;
        if ((flg & 2u) != 0u) active_fire = 1;
        if ((flg & 4u) == 0u) {
            out_dil[k]   = 0;
            out_peaks[k] = 0.0;
        }

        if (bi >= 0 && (uint32_t)bi < TMV_ATMOS_NDIR && pid > 0 && (uint32_t)pid < TMV_ATMOS_PCAP) {
            uint32_t cur_sl = dir[bi];
            if (cur_sl != 0u && (cur_sl & CBLAS_FOLD_BIT) == 0u && (int)(cur_sl & CBLAS_PAYLOAD30) == pid) {
                memcpy(src_f32 + (size_t)pid * TMV_ATMOS_STRIDE_F32,
                       flds_f  + (size_t)k   * TMV_ATMOS_STRIDE_F32,
                       (size_t)TMV_ATMOS_STRIDE_F32 * sizeof(float));
                if ((flg & 4u) == 0u) {
                    cpde_mark_slot(as->core.cpu_dirty_bmap, TMV_ATMOS_PCAP, pid);
                }
            }
        }
    }

    if (fold_pal) {
        for (int bi = 0; bi < 512; bi++) {
            uint32_t sl = dir[bi];
            if ((sl & CBLAS_FOLD_BIT) == 0u) continue;
            uint32_t pay = sl & CBLAS_PAYLOAD30;
            if ((pay & CPDE_FOLD_TAG_MASK) != CPDE_STATE_FOLD_TAG) continue;
            const float* fp = &fold_pal[(size_t)(pay & 0x3Fu) * TMV_ATMOS_NCH];
            float rho = fp[0], co2 = fp[1], cpl = fp[3], tk = fp[4];
            float ux  = fp[5], uy  = fp[6], uz  = fp[7], ctr = fp[10], cfrz = fp[11];
            if (!isfinite(rho) || rho <= 8.0e-3f || !isfinite(tk)) continue;
            float p_pa  = rho * 8.3144626f * tk;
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

    out_stats5[0] = (double)max_pkpa;
    out_stats5[1] = (max_tk > 0.0f) ? (double)max_tk : 2.7;
    out_stats5[2] = (double)max_spd;
    out_stats5[3] = (double)has_gas;
    out_stats5[4] = (double)active_fire;

    cpde_async_end_harvest(stg);
    return n_out;
}

static void tmv_pde_atmos_queue_step(
    TmvGPU* g, int slot, int epoch,
    const uint32_t* dir, const uint32_t* hdr, const uint8_t* mat_pool, const uint8_t* sdf_pool, const float* src_f32,
    const float* mat_lut, const float* fold_pal, double fold_eps,
    const float* wall_kin, int n_wkin, const uint32_t* rpids512, double cs, int wall_mode, int vrim_mode,
    double peak_pres_kpa, double peak_temp_k, double peak_spd, double peak_arc,
    double total_dt, int max_sub,
    const int* unf_slots, int n_unf, int pack_only
) {
    if (!g || !g->pde.ready || slot < 0 || slot >= TMV_PDE_MAX_ATMOS_SLOTS) return;
    TmvAtmosGpuSess* as = &g->pde.atmos[slot];
    as->core.epoch      = epoch;
    as->is_nested_child = 0;

    if (rpids512) {
        memcpy(as->last_rpids, rpids512, 512u * sizeof(uint32_t));
        wgpuQueueWriteBuffer(g->ctx->queue, as->b_rpids, 0ull, rpids512, 512ull * 4ull);
    }

    int do_step = (!pack_only && total_dt > 1.0e-7) ? 1 : 0;
    int na = cpde_async_session_sync_inputs(
        &as->core, g->ctx->queue, dir, hdr, mat_pool, sdf_pool, src_f32, unf_slots, n_unf, 0, do_step);

    if (total_dt > 1.0e-7 && peak_arc > 0.001) {
        float dmul = expf(-7.2f * (float)fmin(0.05, fmax(0.0, total_dt)));
        float acfg[4] = { dmul, 0.0f, 0.0f, 0.0f };
        wgpuQueueWriteBuffer(g->ctx->queue, as->b_arc_uni, 0ull, acfg, 16ull);
        as->queued_arc_decay = 1;
    }

    int wm_eff = (wall_mode == 1) ? 1 : 2;
    static const double aparams[8] = { 8.3144626, 35.7, 2050.0, 95.0, 25016.0, 0.06, 22.0, 0.55 };
    if (na > 0 && do_step) {
        double eff_tk  = (peak_temp_k > 520.0) ? fmax(peak_temp_k, 2800.0) : fmax(300.0, peak_temp_k);
        double u_max   = fmax(22.0, 0.06 * fabs(peak_spd));
        double s_adv   = 3.0 * u_max + 6.0 * 0.55;
        double s_ac    = 3.0 * sqrt(fmax(0.0, 0.06 * 35.7 * 8.3144626 * eff_tk));
        double dt_safe = 0.78 / fmax(1.0, fmax(s_adv, s_ac));
        int m_sub      = (max_sub < 2) ? 2 : ((max_sub > 14) ? 14 : ((max_sub + 1) & ~1));
        int n_need     = (int)ceil(total_dt / fmax(1.0e-9, dt_safe));
        if (n_need < 2) n_need = 2;
        if ((n_need & 1) != 0) n_need++;
        int n_sub      = (n_need <= m_sub) ? n_need : m_sub;
        double dt_sub  = (n_need <= m_sub) ? (total_dt / (double)n_sub) : fmin(total_dt / (double)n_sub, dt_safe);

        uint32_t n_cfg = cpde_pack_cfg(as->core.cfg_scratch[0], TMV_ATMOS_NCH, (int)TMV_ATMOS_BDIM, wm_eff, 1.0, dt_sub, 0.032, na,
                                       (int)TMV_ATMOS_PCAP, 0.0f, aparams, 8, mat_lut, fold_pal, NULL, wall_kin, n_wkin, fold_eps, 0);
        wgpuQueueWriteBuffer(g->ctx->queue, as->core.b_cfg[0], 0ull, as->core.cfg_scratch[0], (uint64_t)n_cfg * 4ull);

        float scale_pa = (float)fmax(1000.0, peak_pres_kpa * 1000.0);
        struct {
            uint32_t n_active;
            uint32_t pool_cap;
            uint32_t vrim_mode;
            uint32_t pad0;
            float    inv_scale_pa;
            float    pad1, pad2, pad3;
        } pcfg = { (uint32_t)na, TMV_ATMOS_PCAP, (uint32_t)vrim_mode, 0u, 1.0f / scale_pa, 0.0f, 0.0f, 0.0f };
        wgpuQueueWriteBuffer(g->ctx->queue, as->b_post_uni, 0ull, &pcfg, 32ull);

        as->core.queued_steps = n_sub;
        as->queued_scale_pa   = scale_pa;
        as->queued_cs         = (float)((cs > 1.0e-30) ? cs : 1.0);
    } else {
        uint32_t n_cfg = cpde_pack_cfg(as->core.cfg_scratch[0], TMV_ATMOS_NCH, (int)TMV_ATMOS_BDIM, wm_eff, 1.0, 0.0, 0.032, 0,
                                       (int)TMV_ATMOS_PCAP, 0.0f, aparams, 8, mat_lut, fold_pal, NULL, wall_kin, n_wkin, fold_eps, 0);
        wgpuQueueWriteBuffer(g->ctx->queue, as->core.b_cfg[0], 0ull, as->core.cfg_scratch[0], (uint64_t)n_cfg * 4ull);
    }

    uint32_t kcfg[4] = { (uint32_t)slot, (peak_arc > 0.012) ? 1u : 0u, 0u, 0u };
    wgpuQueueWriteBuffer(g->ctx->queue, as->b_pack_uni, 0ull, kcfg, 16ull);
    as->queued_pack  = 1;
    as->queued_clear = 0;
}

static int tmv_pde_atmos_queue_nested_pair(
    TmvGPU* g, int c_slot, int f_slot, int k_macro, const int* box6,
    double ox_c, double oy_c, double oz_c, double h_c,
    double ox_f, double oy_f, double oz_f, double h_f,
    const float* fold_pal_c, const float* fold_pal_f
) {
    if (!g || !g->ctx || !g->pde.ready) return 0;
    return tmv_pde_queue_nested_pair_impl(
        g->ctx, &g->pde, c_slot, f_slot, k_macro, box6,
        ox_c, oy_c, oz_c, h_c, ox_f, oy_f, oz_f, h_f,
        fold_pal_c, fold_pal_f);
}

static int tmv_pde_reduce_channel_gpu(
    TmvGPU* g, int domain_kind, int slot, int ch,
    const uint32_t* dir, const uint32_t* hdr, const uint8_t* mat_pool, const uint8_t* sdf_pool,
    const void* cpu_words, const int* unf_slots, int n_unf,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    double* out5
) {
    if (!out5) return 0;
    for (int k = 0; k < 5; k++) out5[k] = 0.0;
    if (!g || !g->ctx || !g->pde.ready) return 0;
    CpdeAsyncSession* s = NULL;
    if (domain_kind == 0) s = &g->pde.acou;
    else if (domain_kind == 1 && slot >= 0 && slot < TMV_PDE_MAX_ATMOS_SLOTS) s = &g->pde.atmos[slot].core;
    else if (domain_kind == 2 && slot >= 0 && slot < TMV_PDE_MAX_SOLID_SLOTS) s = &g->pde.solid[slot];
    if (!s) return 0;
    return cpde_async_reduce_channel_sync(&g->pde.seam_kit, g->ctx, s, ch, dir, hdr, mat_pool, sdf_pool,
                                          cpu_words, unf_slots, n_unf, fold_pal, solid_amb, solid_mask, out5);
}

static void tmv_pde_solid_reset_slot(TmvGPU* g, int slot, int new_epoch) {
    if (!g || !g->pde.ready || slot < 0 || slot >= TMV_PDE_MAX_SOLID_SLOTS) return;
    cpde_async_session_reset(&g->pde.solid[slot], new_epoch);
}

static int tmv_pde_solid_harvest(
    TmvGPU* g, int slot, int expected_epoch,
    const uint32_t* dir, uint32_t* dst_f16, float* src_f32, float* dst_f32,
    int* out_act, int* out_dil, double* out_peaks, int max_n
) {
    if (!g || !g->pde.ready || slot < 0 || slot >= TMV_PDE_MAX_SOLID_SLOTS) return 0;
    return cpde_async_session_harvest(&g->pde.solid[slot], expected_epoch, dir, dst_f16, src_f32, dst_f32,
                                      out_act, out_dil, out_peaks, max_n);
}

static void tmv_pde_solid_queue_step(
    TmvGPU* g, int slot, int epoch,
    const uint32_t* dir, const uint32_t* hdr, const uint8_t* mat_pool, const uint8_t* sdf_pool, const uint32_t* src_f16,
    const float* mat_lut, const float* fold_pal, const float* solid_amb,
    int wall_mode, double cell_h, double wake_eps, double fold_eps,
    const double* params8, double total_dt, int max_sub,
    const int* unf_slots, int n_unf, int cpu_dirty
) {
    if (!g || !g->pde.ready || slot < 0 || slot >= TMV_PDE_MAX_SOLID_SLOTS || total_dt <= 1.0e-7) return;
    double lam     = params8 ? params8[0] : 140.0;
    double mu      = params8 ? params8[1] : 120.0;
    double s_max   = 3.5 * sqrt(fmax(1.0, 1.425 * (lam + 2.0 * mu))) + 4.15;
    double dt_safe = (0.85 * fmax(1.0e-4, cell_h)) / fmax(1.0, s_max);
    int m_sub      = (max_sub < 1) ? 1 : ((max_sub > 6) ? 6 : max_sub);
    int n_need     = (int)ceil(total_dt / fmax(1.0e-9, dt_safe));
    if (n_need < 1) n_need = 1;
    int n_sub      = (n_need <= m_sub) ? n_need : m_sub;
    double dt_sub  = (n_need <= m_sub) ? (total_dt / (double)n_sub) : fmin(total_dt, dt_safe);

    cpde_async_session_queue_substeps(
        &g->pde.solid[slot], g->ctx->queue, dir, hdr, mat_pool, sdf_pool, src_f16,
        mat_lut, fold_pal, solid_amb, NULL, 0, wall_mode, cell_h, wake_eps, fold_eps, 0,
        params8, 8, dt_sub, n_sub, unf_slots, n_unf, cpu_dirty, epoch);
}

#ifndef __EMSCRIPTEN__
static int tmv_headless_draw_verify(
    TmvGPU* g,
    const float* tlas_floats, int num_insts,
    const float* mlas_floats, int num_mlas,
    const float* taylor_floats, double tgrid_half_span,
    const uint32_t* bvh_words, int num_bvh_nodes,
    const uint32_t* bvh_prims, int num_bvh_prims,
    int dag_nodes
) {
    if (!g || !g->ctx || !g->pass_ren || !g->bg_ren) return 0;
    int ni = (num_insts     < 0) ? 0 : ((num_insts     > (int)TMV_MAX_INSTS_GPU)   ? (int)TMV_MAX_INSTS_GPU   : num_insts);
    int nm = (num_mlas      < 0) ? 0 : ((num_mlas      > (int)TMV_MAX_MLAS_GPU)    ? (int)TMV_MAX_MLAS_GPU    : num_mlas);
    int nb = (num_bvh_nodes < 0) ? 0 : ((num_bvh_nodes > (int)TMV_MAX_CWBVH_NODES) ? (int)TMV_MAX_CWBVH_NODES : num_bvh_nodes);

    tmblas_gpu_upload_frame_tables(&g->scene, tlas_floats, ni, mlas_floats, nm,
                                   taylor_floats, tgrid_half_span, bvh_words, nb, bvh_prims, num_bvh_prims);

    float uni[56];
    tmv_pack_uniform_56(uni, tlas_floats, ni, nm, nb,
                        -0.25, -0.16, 0.95, 0.965, 0.0, 0.26, -0.04, 0.987, 0.15,
                        0.57735, 1.0, 0.5, 0.018, dag_nodes, tgrid_half_span,
                        0.0, 1.0, 0);
    wgpuQueueWriteBuffer(g->ctx->queue, g->scene.uni_buf, 0ull, uni, TMV_UNI_BYTES);

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->ctx->device, NULL);
    tmv_pde_encode_passes_impl(&g->pde, enc);
    cpde_parcel_ringpool_encode_pass(&g->parcel, enc);
    g->parcel.num_active_bricks = 0u;
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g->ctx->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    tmv_pde_kick_async_maps_impl(&g->pde);

    return wkit_headless_draw_verify(g->ctx, g->pass_ren, g->bg_ren, 64, 64);
}

static int tmv_verify_fluid_compute_readback(TmvGPU* g, int ring_pool_pid, uint32_t* out_hdr8, uint32_t* out_cells64) {
    if (!g) return 0;
    return cpde_parcel_ringpool_readback_slot_verify(&g->parcel, g->scene.pool_hdr_buf, g->scene.pool_cell_buf,
                                                     ring_pool_pid, out_hdr8, out_cells64);
}

static void tmv_pde_flush_and_wait_verify(TmvGPU* g) {
    if (!g || !g->ctx || !g->ctx->device || !g->pde.ready) return;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->ctx->device, NULL);
    tmv_pde_encode_passes_impl(&g->pde, enc);
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g->ctx->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    tmv_pde_kick_async_maps_impl(&g->pde);
    wgpuDevicePoll(g->ctx->device, 1, NULL);
    for (;;) {
        int busy = (g->pde.acou.stg.in_flight && !g->pde.acou.stg.map_done) ||
                   (g->pde.acou_mon.stg.in_flight && !g->pde.acou_mon.stg.map_done);
        for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS && !busy; i++) {
            if (g->pde.atmos[i].stg.in_flight && !g->pde.atmos[i].stg.map_done) busy = 1;
        }
        for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS && !busy; i++) {
            if (g->pde.solid[i].stg.in_flight && !g->pde.solid[i].stg.map_done) busy = 1;
        }
        if (!busy) break;
        wgpuInstanceProcessEvents(g->ctx->instance);
    }
}

static WGPUBuffer tmv_readback_bound_atmos_bricks(TmvGPU* g, int slot, int* out_n_bound) {
    if (out_n_bound) *out_n_bound = 0;
    if (!g || !g->ctx || !g->scene.pool_hdr_buf || !g->scene.pool_cell_buf || !g->pde.ready ||
        slot < 0 || slot >= TMV_PDE_MAX_ATMOS_SLOTS) return NULL;
    const uint32_t* rpids = g->pde.atmos[slot].last_rpids;
    int n_bound = 0;
    for (int i = 0; i < 512; i++) {
        if (rpids[i] > 0u && rpids[i] < TMV_POOL_CAP_GPU) n_bound++;
    }
    if (n_bound == 0) return NULL;

    uint64_t bytes = (uint64_t)n_bound * 288ull;
    WGPUBuffer stg = wkit_make_buffer(g->ctx, bytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    if (!stg) return NULL;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->ctx->device, NULL);
    int k = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t rpid = rpids[i];
        if (rpid > 0u && rpid < TMV_POOL_CAP_GPU) {
            uint64_t dst = (uint64_t)k * 288ull;
            wgpuCommandEncoderCopyBufferToBuffer(enc, g->scene.pool_hdr_buf,  (uint64_t)rpid * 32ull,  stg, dst,        32ull);
            wgpuCommandEncoderCopyBufferToBuffer(enc, g->scene.pool_cell_buf, (uint64_t)rpid * 256ull, stg, dst + 32ull, 256ull);
            k++;
        }
    }
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g->ctx->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuDevicePoll(g->ctx->device, 1, NULL);
    MapResult mr = {0};
    WGPUBufferMapCallbackInfo map_cb = { .mode = WGPUCallbackMode_AllowSpontaneous, .callback = on_map, .userdata1 = &mr };
    wgpuBufferMapAsync(stg, WGPUMapMode_Read, 0, bytes, map_cb);
    while (!mr.done) wgpuInstanceProcessEvents(g->ctx->instance);
    if (out_n_bound) *out_n_bound = n_bound;
    return stg;
}

static int tmv_verify_atmos_buf_slot_nonzero(TmvGPU* g, int slot) {
    int n_bound = 0;
    WGPUBuffer stg = tmv_readback_bound_atmos_bricks(g, slot, &n_bound);
    if (!stg) return 0;
    uint64_t bytes = (uint64_t)n_bound * 288ull;
    const uint32_t* w = (const uint32_t*)wgpuBufferGetConstMappedRange(stg, 0, bytes);
    int nz = 0;
    if (w) {
        for (int b = 0; b < n_bound; b++) {
            const uint32_t* hdr = &w[(size_t)b * 72u];
            const uint32_t* cls = hdr + 8u;
            for (uint32_t bit = 0u; bit < 64u; bit++) {
                uint32_t occ = (hdr[bit >> 5u] >> (bit & 31u)) & 1u;
                if (occ != 0u && cls[bit] != 0u && ((cls[bit] >> 28u) & 3u) == 2u) nz++;
            }
        }
    }
    wgpuBufferUnmap(stg);
    wgpuBufferRelease(stg);
    return nz;
}

static int tmv_verify_atmos_buf_slot_bad_f16(TmvGPU* g, int slot) {
    if (!g || !g->pde.ready || slot < 0 || slot >= TMV_PDE_MAX_ATMOS_SLOTS) return -1;
    int n_bound = 0;
    WGPUBuffer stg = tmv_readback_bound_atmos_bricks(g, slot, &n_bound);
    if (!stg) return 0;
    uint64_t bytes = (uint64_t)n_bound * 288ull;
    const uint32_t* w = (const uint32_t*)wgpuBufferGetConstMappedRange(stg, 0, bytes);
    int bad = 0;
    if (w) {
        for (int b = 0; b < n_bound; b++) {
            const uint32_t* hdr = &w[(size_t)b * 72u];
            const uint32_t* cls = hdr + 8u;
            if ((hdr[2] | hdr[3]) != 0u) bad++;
            for (uint32_t bit = 0u; bit < 64u; bit++) {
                uint32_t occ = (hdr[bit >> 5u] >> (bit & 31u)) & 1u;
                uint32_t raw = cls[bit];
                if (occ == 0u && raw != 0u) bad++;
                if (occ != 0u && raw == 0u) bad++;
                if (raw != 0u) {
                    uint32_t mat = raw & 0xFFu;
                    uint32_t fq  = (raw >> 23u) & 0x1Fu;
                    if ((raw & 0xF0000000u) != 0x20000000u) bad++;
                    if ((mat < 11u || (mat > 18u && mat != 23u)) || fq == 0u) bad++;
                }
            }
        }
    } else {
        bad = -1;
    }
    wgpuBufferUnmap(stg);
    wgpuBufferRelease(stg);
    return bad;
}

static int tmv_verify_atmos_buf_slot_mat_mask(TmvGPU* g, int slot) {
    int n_bound = 0;
    WGPUBuffer stg = tmv_readback_bound_atmos_bricks(g, slot, &n_bound);
    if (!stg) return 0;
    uint64_t bytes = (uint64_t)n_bound * 288ull;
    const uint32_t* w = (const uint32_t*)wgpuBufferGetConstMappedRange(stg, 0, bytes);
    uint32_t mask = 0u;
    if (w) {
        for (int b = 0; b < n_bound; b++) {
            const uint32_t* cls = &w[(size_t)b * 72u + 8u];
            for (uint32_t bit = 0u; bit < 64u; bit++) {
                uint32_t raw = cls[bit];
                if (raw != 0u) {
                    uint32_t mat = raw & 0xFFu;
                    if (mat < 31u) mask |= (1u << mat);
                }
            }
        }
    }
    wgpuBufferUnmap(stg);
    wgpuBufferRelease(stg);
    return (int)mask;
}

static void tmv_gpu_destroy_verify(TmvGPU* g, WGPUContext* ctx) {
    if (g) {
        tmv_pde_destroy_bank_impl(ctx, &g->pde);
        cpde_parcel_ringpool_destroy(&g->parcel);
        if (g->bg_ren) wgpuBindGroupRelease(g->bg_ren);
        wkit_free_fullscreen_pass(g->pass_ren);
        tmblas_gpu_scene_release(&g->scene);
        free(g);
    }
    wgpu_context_free(ctx);
}
#endif

#endif /* TMBLAS_VOXELS_WGPU_H */
