#ifndef TMBLAS_VOXELS_WGPU_H
#define TMBLAS_VOXELS_WGPU_H

#include <GLFW/glfw3.h>
#include "wgpu_render_helpers.h"
#include "tmv_pde_gpu.h"
#include <math.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef __EMSCRIPTEN__
#include <emscripten.h>
#endif

#define TMV_MAX_BLAS_GPU     160u
#define TMV_BLAS_TOPO_STR    16896ull   /* 128 u32 s1_occ (512B) + 4096 u32 dir (16384B) */
#define TMV_POOL_CAP_GPU     32768u
#define TMV_MAX_INSTS_GPU     160u
#define TMV_MAX_MLAS_GPU      2048u
#define TMV_TAYLOR_GRID_DIM   8u
#define TMV_TAYLOR_GRID_CELLS 512u
#define TMV_MLAS_NODES_BYTES  ((uint64_t)TMV_MAX_MLAS_GPU * 128ull)      /* 262144B (256 KB) */
#define TMV_TAYLOR_GRID_BYTES ((uint64_t)TMV_TAYLOR_GRID_CELLS * 128ull) /*  65536B ( 64 KB) */
#define TMV_MLAS_TOTAL_BYTES  (TMV_MLAS_NODES_BYTES + TMV_TAYLOR_GRID_BYTES) /* 327680B (320 KB) */
#define TMV_MAX_CWBVH_NODES   160u
#define TMV_MAX_CWBVH_PRIMS  160u
#define TMV_CWBVH_NODES_BYTES ((uint64_t)TMV_MAX_CWBVH_NODES * 80ull) /* 12800B */
#define TMV_CWBVH_TOTAL_BYTES (TMV_CWBVH_NODES_BYTES + (uint64_t)TMV_MAX_CWBVH_PRIMS * 4ull) /* 13440B */
#define TMV_MAX_DAG_NODES    65536u
#define TMV_MAX_DAG_CHILDS   2097152u
#define TMV_DAG_NODES_BYTES  ((uint64_t)TMV_MAX_DAG_NODES * 16ull)    /* 1048576B (1 MB) */
#define TMV_DAG_TOTAL_BYTES  (TMV_DAG_NODES_BYTES + (uint64_t)TMV_MAX_DAG_CHILDS * 4ull) /* 9437184B (9 MB) */
#define TMV_MAX_FLUID_PARCELS_GPU 16u
#define TMV_PARCEL_SLICE_BYTES    16384ull  /* 32x32 cells * 16B (vec4<u32> f16x2) */
#define TMV_PARCEL_STRIDE_BYTES   524288ull /* 32 Z-slices * 16 KB = 512 KB / parcel */
#define TMV_PARCELS_TOTAL_BYTES   ((uint64_t)TMV_MAX_FLUID_PARCELS_GPU * TMV_PARCEL_STRIDE_BYTES) /* 8 MB */
#define TMV_MAX_ACTIVE_BRICKS_GPU 4096u
#define TMV_ACTIVE_BRICKS_BYTES   ((uint64_t)TMV_MAX_ACTIVE_BRICKS_GPU * 16ull) /* 64 KB */
#define TMV_MAX_ATMOS_SLOTS_GPU   8u
#define TMV_UNI_BYTES             224ull    /* 112B camera/params (7 vec4<f32>) + 16B gas_cnt + 96B gas_ids (24 inst IDs) */

/* ============================================================================
 * UI <-> Carp State Bridge
 * ============================================================================ */
static float g_tmv_shade_mode   = 0.0f; /* 0 = Lit + Fluids + Heat, 1 = FOLD_BIT & LOD, 2 = MLAS Field, 3 = Thermal & Phase, 4 = SS13 Pressure Isobars */
static float g_tmv_stamp_mat    = 3.0f; /* 1..8 material ID for RMB stamp */
static float g_tmv_brush_rad    = 3.0f; /* Voxel brush radius */
static float g_tmv_shadows      = 1.0f;
static float g_tmv_ao           = 0.90f;
static float g_tmv_tool_mode    = 0.0f; /* 0 = Carve/Stamp, 1 = Boulder/Kick, 2 = Fluid/Heat, 3 = Vortex/WaveCA, 4 = SS13 Atmos Pump/Plasma */
static float g_tmv_fluid_kind   = 0.0f; /* 0 = Water Glob (300 K), 1 = Magma Glob (1820 K) */
static float g_tmv_gas_kind     = 0.0f; /* 0 = Breathable Air (O2/N2), 3 = SS13 Volatile Purple Plasma */
static float g_tmv_sdf_smooth   = 1.0f; /* 1 = Smooth Sub-Voxel SDF (sdf_q8), 0 = Crisp 64-Tree Voxels */
static float g_tmv_atmos_xforms[64] = {0.0f};
static float g_tmv_atmos_max_kpa  = 0.0f;
static int   g_tmv_atmos_bricks   = 0;
static int   g_tmv_paused       = 0;
static int   g_tmv_mouse_over   = 0;
static int   g_tmv_pending_cmd  = 0;    /* 1..5 = Bookmarks, 6 = Lock, 7 = Reset, 8 = Throw Boulder, 9 = Force-Kick */
static float g_tmv_scroll_delta = 0.0f;
static float g_tmv_look_dx      = 0.0f;
static float g_tmv_look_dy      = 0.0f;
static int   g_tmv_ptr_locked   = 0;
static int   g_tmv_mouse_btns   = 0;    /* bit 0 = LMB, bit 1 = RMB */
static float g_tmv_mouse_ndc_x  = 0.0f;
static float g_tmv_mouse_ndc_y  = 0.0f;
static double g_tmv_last_hud_t  = 0.0;
static int   g_tmv_hud_jkind    = 0;
static int   g_tmv_req_jkind    = -1;
static int   g_tmv_jdrive_mode  = 2;    /* 0 = Passive Free (Pure P*dA), 1 = Sprang + Preload (Relief Valve), 2 = Motor + PDE */
static float g_tmv_jspring_sc   = 1.0f; /* 0.2 .. 4.0 multiplier on interactive spring k */
static int   g_tmv_hud_jpend    = 0;
static int   g_tmv_hud_jcnt     = 0;
static int   g_tmv_hud_bp_idx   = 0;
static int   g_tmv_hud_bp_cnt   = 1;
static char  g_tmv_hud_bp_name[64] = "Aether Turbine";
static double g_tmv_hud_loc_ts    = 1.0;
static int    g_tmv_hud_jpend_vis = 0;
static double g_tmv_hud_jpend_nx  = 0.0;
static double g_tmv_hud_jpend_ny  = 0.0;
static double g_tmv_prev_cur_x  = 0.0;
static double g_tmv_prev_cur_y  = 0.0;
static int    g_tmv_has_cur     = 0;
static WGPUContext* g_tmv_active_ctx = NULL;

typedef struct TmvGPU {
    WGPUContext*        ctx;
    WGPUBindGroupLayout bgl_ren;
    WGPUPipelineLayout  pl_ren;
    WGPURenderPipeline  p_render;
    WGPUBindGroup       bg_ren;

    WGPUBindGroupLayout bgl_comp;
    WGPUPipelineLayout  pl_comp;
    WGPUComputePipeline p_comp_fluid;
    WGPUBindGroup       bg_comp;

    WGPUBuffer          uni_buf;
    WGPUBuffer          tlas_buf;
    WGPUBuffer          mlas_buf;
    WGPUBuffer          blas_topo_buf;
    WGPUBuffer          pool_hdr_buf;
    WGPUBuffer          pool_cell_buf;
    WGPUBuffer          cwbvh_buf;
    WGPUBuffer          dag_buf;

    WGPUBuffer          comp_uni_buf;
    WGPUBuffer          active_brick_buf;
    WGPUBuffer          parcel_cells_buf;
    uint32_t            num_active_fluid_bricks;
    uint32_t            comp_tick;
    TmvPdeGpuBank       pde;
} TmvGPU;

#ifdef __EMSCRIPTEN__
static void tmv_notify_js_fatal(const char* raw_msg) {
    char clean[256];
    size_t j = 0;
    if (raw_msg) {
        for (size_t i = 0; raw_msg[i] != '\0' && j + 1 < sizeof(clean); i++) {
            char c = raw_msg[i];
            if (c == '\'' || c == '"' || c == '\\') c = ' ';
            else if (c == '\n' || c == '\r') c = ' ';
            clean[j++] = c;
        }
    }
    clean[j] = '\0';
    char js[360];
    snprintf(js, sizeof(js), "if(window.tmv_on_gpu_fatal)window.tmv_on_gpu_fatal('%s');",
             j > 0 ? clean : "WebGPU adapter or device unavailable");
    emscripten_run_script(js);
}
#endif

static void tmv_on_adapter(WGPURequestAdapterStatus status,
                           WGPUAdapter adapter,
                           WGPUStringView message,
                           void* userdata1, void* userdata2) {
    (void)userdata2;
    AdapterResult* r = (AdapterResult*)userdata1;
    r->adapter = (status == WGPURequestAdapterStatus_Success) ? adapter : NULL;
    if (!r->adapter) {
        if (message.data && message.length > 0) {
            char buf[256];
            size_t n = message.length < sizeof(buf) - 1 ? message.length : sizeof(buf) - 1;
            memcpy(buf, message.data, n);
            buf[n] = '\0';
            wgpu_set_error(buf);
            fprintf(stderr, "wgpu: adapter request failed: %s\n", buf);
        } else {
            wgpu_set_error("WebGPU adapter request returned null");
            fprintf(stderr, "wgpu: adapter request failed\n");
        }
    }
    r->done = 1;
}

static WGPUContext* tmv_create_context(void) {
    WGPUContext* ctx = (WGPUContext*)calloc(1, sizeof(WGPUContext));
    if (!ctx) return NULL;
    ctx->instance = wgpuCreateInstance(NULL);
    if (!ctx->instance) { free(ctx); return NULL; }

    AdapterResult ar = {0};
    WGPURequestAdapterCallbackInfo adapter_cb = {
        .mode = WGPUCallbackMode_AllowSpontaneous, .callback = tmv_on_adapter, .userdata1 = &ar,
    };
    WGPURequestAdapterOptions options = {
        .nextInChain = NULL,
#ifdef __EMSCRIPTEN__
        .featureLevel = WGPUFeatureLevel_Undefined,
        .backendType  = WGPUBackendType_Undefined,
#else
        .featureLevel = WGPUFeatureLevel_Core,
        .backendType  = WGPUBackendType_Vulkan,
#endif
        .powerPreference      = WGPUPowerPreference_HighPerformance,
        .forceFallbackAdapter = false,
    };
    wgpuInstanceRequestAdapter(ctx->instance, &options, adapter_cb);
#ifdef __EMSCRIPTEN__
    while (!ar.done) emscripten_sleep(10);
#else
    while (!ar.done) wgpuInstanceProcessEvents(ctx->instance);
#endif
    if (!ar.adapter) {
        ar.done = 0;
        options.powerPreference = WGPUPowerPreference_Undefined;
        wgpuInstanceRequestAdapter(ctx->instance, &options, adapter_cb);
#ifdef __EMSCRIPTEN__
        while (!ar.done) emscripten_sleep(10);
#else
        while (!ar.done) wgpuInstanceProcessEvents(ctx->instance);
#endif
    }
    if (!ar.adapter) {
#ifdef __EMSCRIPTEN__
        tmv_notify_js_fatal(wgpu_last_error());
#endif
        wgpuInstanceRelease(ctx->instance);
        free(ctx);
        return NULL;
    }
    ctx->adapter = ar.adapter;

    DeviceResult dr = {0};
    WGPUDeviceDescriptor dev_desc = {
        .nextInChain = NULL,
        .uncapturedErrorCallbackInfo = { .callback = on_device_error },
    };
    WGPURequestDeviceCallbackInfo dev_cb = {
        .mode = WGPUCallbackMode_AllowSpontaneous, .callback = on_device, .userdata1 = &dr,
    };
    wgpuAdapterRequestDevice(ctx->adapter, &dev_desc, dev_cb);
#ifdef __EMSCRIPTEN__
    while (!dr.done) emscripten_sleep(10);
#else
    while (!dr.done) wgpuInstanceProcessEvents(ctx->instance);
#endif
    if (!dr.device) {
#ifdef __EMSCRIPTEN__
        tmv_notify_js_fatal(wgpu_last_error());
#endif
        wgpuAdapterRelease(ctx->adapter);
        wgpuInstanceRelease(ctx->instance);
        free(ctx);
        return NULL;
    }
    ctx->device = dr.device;
    ctx->queue  = wgpuDeviceGetQueue(ctx->device);
    g_tmv_active_ctx = ctx;
    return ctx;
}

static WGPUBuffer tmv_make_buf(WGPUDevice dev, uint64_t size, WGPUBufferUsage flags) {
    WGPUBufferDescriptor bd = { .size = size, .usage = flags, .mappedAtCreation = false };
    return wgpuDeviceCreateBuffer(dev, &bd);
}

static TmvGPU* tmv_gpu_create(WGPUContext* ctx, const char* render_wgsl, const char* surf_fmt_str) {
    if (!ctx || !ctx->device) return NULL;
    TmvGPU* g = (TmvGPU*)calloc(1, sizeof(TmvGPU));
    g->ctx = ctx;

    WGPUShaderSourceWGSL wgsl_src = {
        .chain = { .sType = WGPUSType_ShaderSourceWGSL },
        .code  = { .data = render_wgsl, .length = strlen(render_wgsl) },
    };
    WGPUShaderModuleDescriptor smd = { .nextInChain = (WGPUChainedStruct*)&wgsl_src };
    WGPUShaderModule sm = wgpuDeviceCreateShaderModule(ctx->device, &smd);
    if (!sm) { free(g); return NULL; }

    g->uni_buf       = tmv_make_buf(ctx->device, 512ull, WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    g->tlas_buf      = tmv_make_buf(ctx->device, (uint64_t)TMV_MAX_INSTS_GPU * 64ull, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g->mlas_buf      = tmv_make_buf(ctx->device, TMV_MLAS_TOTAL_BYTES,                WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g->blas_topo_buf = tmv_make_buf(ctx->device, (uint64_t)TMV_MAX_BLAS_GPU * TMV_BLAS_TOPO_STR, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g->pool_hdr_buf  = tmv_make_buf(ctx->device, (uint64_t)TMV_POOL_CAP_GPU * 32ull,  WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
    g->pool_cell_buf = tmv_make_buf(ctx->device, (uint64_t)TMV_POOL_CAP_GPU * 256ull, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst | WGPUBufferUsage_CopySrc);
    g->cwbvh_buf     = tmv_make_buf(ctx->device, TMV_CWBVH_TOTAL_BYTES,                WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g->dag_buf       = tmv_make_buf(ctx->device, TMV_DAG_TOTAL_BYTES,                  WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);

    /* 1 Uniform + 7 ReadOnlyStorage = 8 bindings (`7 <= 8` WebGPU default storage buffer limit everywhere!) */
    WGPUBindGroupLayoutEntry entries[8];
    memset(entries, 0, sizeof(entries));
    entries[0].binding = 0;
    entries[0].visibility = WGPUShaderStage_Vertex | WGPUShaderStage_Fragment;
    entries[0].buffer.type = WGPUBufferBindingType_Uniform;
    entries[0].buffer.minBindingSize = TMV_UNI_BYTES;

    for (int i = 1; i < 8; i++) {
        entries[i].binding = (uint32_t)i;
        entries[i].visibility = WGPUShaderStage_Fragment;
        entries[i].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;
    }

    WGPUBindGroupLayoutDescriptor bgld = { .entryCount = 8, .entries = entries };
    g->bgl_ren = wgpuDeviceCreateBindGroupLayout(ctx->device, &bgld);
    WGPUPipelineLayoutDescriptor pld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &g->bgl_ren };
    g->pl_ren = wgpuDeviceCreatePipelineLayout(ctx->device, &pld);

    WGPUTextureFormat fmt = (surf_fmt_str && strcmp(surf_fmt_str, "rgba8unorm") == 0)
        ? WGPUTextureFormat_RGBA8Unorm
        : WGPUTextureFormat_BGRA8Unorm;

    WGPUColorTargetState cts = { .format = fmt, .writeMask = WGPUColorWriteMask_All };
    WGPUFragmentState fs = {
        .module = sm,
        .entryPoint = { .data = "fs_main", .length = 7 },
        .targetCount = 1,
        .targets = &cts,
    };
    WGPURenderPipelineDescriptor rpd = {
        .layout = g->pl_ren,
        .vertex = { .module = sm, .entryPoint = { .data = "vs_main", .length = 7 } },
        .primitive = { .topology = WGPUPrimitiveTopology_TriangleList },
        .multisample = { .count = 1, .mask = 0xFFFFFFFFu },
        .fragment = &fs,
    };
    g->p_render = wgpuDeviceCreateRenderPipeline(ctx->device, &rpd);
    wgpuShaderModuleRelease(sm);
    if (!g->p_render) { free(g); return NULL; }

    WGPUBindGroupEntry bge[8];
    memset(bge, 0, sizeof(bge));
    bge[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = g->uni_buf,       .offset = 0, .size = TMV_UNI_BYTES };
    bge[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = g->tlas_buf,      .offset = 0, .size = (uint64_t)TMV_MAX_INSTS_GPU * 64ull };
    bge[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = g->mlas_buf,      .offset = 0, .size = TMV_MLAS_TOTAL_BYTES };
    bge[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = g->blas_topo_buf, .offset = 0, .size = (uint64_t)TMV_MAX_BLAS_GPU * TMV_BLAS_TOPO_STR };
    bge[4] = (WGPUBindGroupEntry){ .binding = 4, .buffer = g->pool_hdr_buf,  .offset = 0, .size = (uint64_t)TMV_POOL_CAP_GPU * 32ull };
    bge[5] = (WGPUBindGroupEntry){ .binding = 5, .buffer = g->pool_cell_buf, .offset = 0, .size = (uint64_t)TMV_POOL_CAP_GPU * 256ull };
    bge[6] = (WGPUBindGroupEntry){ .binding = 6, .buffer = g->cwbvh_buf,     .offset = 0, .size = TMV_CWBVH_TOTAL_BYTES };
    bge[7] = (WGPUBindGroupEntry){ .binding = 7, .buffer = g->dag_buf,       .offset = 0, .size = TMV_DAG_TOTAL_BYTES };

    WGPUBindGroupDescriptor bgd = { .layout = g->bgl_ren, .entryCount = 8, .entries = bge };
    g->bg_ren = wgpuDeviceCreateBindGroup(ctx->device, &bgd);
    return g;
}

static int tmv_gpu_init_fluid_compute(TmvGPU* g, const char* compute_wgsl) {
    if (!g || !g->ctx || !g->ctx->device || !compute_wgsl) return 0;

    WGPUShaderSourceWGSL wgsl_src = {
        .chain = { .sType = WGPUSType_ShaderSourceWGSL },
        .code  = { .data = compute_wgsl, .length = strlen(compute_wgsl) },
    };
    WGPUShaderModuleDescriptor smd = { .nextInChain = (WGPUChainedStruct*)&wgsl_src };
    WGPUShaderModule sm = wgpuDeviceCreateShaderModule(g->ctx->device, &smd);
    if (!sm) return 0;

    g->comp_uni_buf     = tmv_make_buf(g->ctx->device, 64ull,                  WGPUBufferUsage_Uniform | WGPUBufferUsage_CopyDst);
    g->active_brick_buf = tmv_make_buf(g->ctx->device, TMV_ACTIVE_BRICKS_BYTES, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);
    g->parcel_cells_buf = tmv_make_buf(g->ctx->device, TMV_PARCELS_TOTAL_BYTES, WGPUBufferUsage_Storage | WGPUBufferUsage_CopyDst);

    /* 1 Uniform + 2 ReadOnlyStorage + 2 Storage (`read_write` into `pool_hdr_buf` & `pool_cell_buf`!) = 5 bindings */
    WGPUBindGroupLayoutEntry c_ent[5];
    memset(c_ent, 0, sizeof(c_ent));
    c_ent[0].binding = 0;
    c_ent[0].visibility = WGPUShaderStage_Compute;
    c_ent[0].buffer.type = WGPUBufferBindingType_Uniform;
    c_ent[0].buffer.minBindingSize = 32;

    c_ent[1].binding = 1;
    c_ent[1].visibility = WGPUShaderStage_Compute;
    c_ent[1].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;

    c_ent[2].binding = 2;
    c_ent[2].visibility = WGPUShaderStage_Compute;
    c_ent[2].buffer.type = WGPUBufferBindingType_ReadOnlyStorage;

    c_ent[3].binding = 3;
    c_ent[3].visibility = WGPUShaderStage_Compute;
    c_ent[3].buffer.type = WGPUBufferBindingType_Storage;

    c_ent[4].binding = 4;
    c_ent[4].visibility = WGPUShaderStage_Compute;
    c_ent[4].buffer.type = WGPUBufferBindingType_Storage;

    WGPUBindGroupLayoutDescriptor c_bgld = { .entryCount = 5, .entries = c_ent };
    g->bgl_comp = wgpuDeviceCreateBindGroupLayout(g->ctx->device, &c_bgld);
    WGPUPipelineLayoutDescriptor c_pld = { .bindGroupLayoutCount = 1, .bindGroupLayouts = &g->bgl_comp };
    g->pl_comp = wgpuDeviceCreatePipelineLayout(g->ctx->device, &c_pld);

    WGPUComputePipelineDescriptor cpd = {
        .layout  = g->pl_comp,
        .compute = {
            .module     = sm,
            .entryPoint = { .data = "cs_fluid_bricks", .length = 15 },
        },
    };
    g->p_comp_fluid = wgpuDeviceCreateComputePipeline(g->ctx->device, &cpd);
    wgpuShaderModuleRelease(sm);
    if (!g->p_comp_fluid) return 0;

    WGPUBindGroupEntry c_bge[5];
    memset(c_bge, 0, sizeof(c_bge));
    c_bge[0] = (WGPUBindGroupEntry){ .binding = 0, .buffer = g->comp_uni_buf,     .offset = 0, .size = 32 };
    c_bge[1] = (WGPUBindGroupEntry){ .binding = 1, .buffer = g->active_brick_buf, .offset = 0, .size = TMV_ACTIVE_BRICKS_BYTES };
    c_bge[2] = (WGPUBindGroupEntry){ .binding = 2, .buffer = g->parcel_cells_buf, .offset = 0, .size = TMV_PARCELS_TOTAL_BYTES };
    c_bge[3] = (WGPUBindGroupEntry){ .binding = 3, .buffer = g->pool_hdr_buf,     .offset = 0, .size = (uint64_t)TMV_POOL_CAP_GPU * 32ull };
    c_bge[4] = (WGPUBindGroupEntry){ .binding = 4, .buffer = g->pool_cell_buf,    .offset = 0, .size = (uint64_t)TMV_POOL_CAP_GPU * 256ull };

    WGPUBindGroupDescriptor c_bgd = { .layout = g->bgl_comp, .entryCount = 5, .entries = c_bge };
    g->bg_comp = wgpuDeviceCreateBindGroup(g->ctx->device, &c_bgd);
    return g->bg_comp ? 1 : 0;
}

static void tmv_upload_fluid_parcel_slab(TmvGPU* g, int parcel_slot, int z0, int zcount, const uint32_t* slab_words) {
    if (!g || !g->parcel_cells_buf || !slab_words || zcount <= 0) return;
    if (parcel_slot < 0 || (uint32_t)parcel_slot >= TMV_MAX_FLUID_PARCELS_GPU) return;
    if (z0 < 0 || z0 >= 32) return;
    int zc = (z0 + zcount > 32) ? (32 - z0) : zcount;
    if (zc <= 0) return;
    uint64_t off   = (uint64_t)parcel_slot * TMV_PARCEL_STRIDE_BYTES + (uint64_t)z0 * TMV_PARCEL_SLICE_BYTES;
    uint64_t bytes = (uint64_t)zc * TMV_PARCEL_SLICE_BYTES;
    wgpuQueueWriteBuffer(g->ctx->queue, g->parcel_cells_buf, off, slab_words, bytes);
}

static void tmv_set_active_fluid_bricks(TmvGPU* g, const uint32_t* brick_words, int num_bricks) {
    if (!g) return;
    uint32_t raw_nb = (num_bricks > 0) ? (uint32_t)num_bricks : 0u;
    if (!g->p_comp_fluid || !g->comp_uni_buf || !g->active_brick_buf || raw_nb == 0u || !brick_words) {
        g->num_active_fluid_bricks = 0u;
        return;
    }

    /* Deduplicate `ActiveBrickGPU` descriptors by `r_pid` (`word[2]`) keeping the latest entry per slot
     * (`0` heap allocs via 4 KB stack bitmap, preventing concurrent WGSL workgroup data races in `cs_fluid_bricks`!) */
    uint32_t seen[TMV_POOL_CAP_GPU / 32u];
    memset(seen, 0, sizeof(seen));
    static uint32_t dedup_buf[TMV_MAX_ACTIVE_BRICKS_GPU * 4u];
    uint32_t out_n = 0u;
    for (int i = (int)raw_nb - 1; i >= 0 && out_n < TMV_MAX_ACTIVE_BRICKS_GPU; i--) {
        uint32_t r_pid = brick_words[(size_t)i * 4u + 2u];
        if (r_pid == 0u || r_pid >= TMV_POOL_CAP_GPU) continue;
        uint32_t w = r_pid >> 5u, m = 1u << (r_pid & 31u);
        if ((seen[w] & m) != 0u) continue;
        seen[w] |= m;
        size_t db = (size_t)out_n * 4u, sb = (size_t)i * 4u;
        dedup_buf[db + 0u] = brick_words[sb + 0u];
        dedup_buf[db + 1u] = brick_words[sb + 1u];
        dedup_buf[db + 2u] = brick_words[sb + 2u];
        dedup_buf[db + 3u] = brick_words[sb + 3u];
        out_n++;
    }
    g->num_active_fluid_bricks = out_n;
    if (out_n == 0u) return;

    wgpuQueueWriteBuffer(g->ctx->queue, g->active_brick_buf, 0ull, dedup_buf, (uint64_t)out_n * 16ull);
    g->comp_tick++;
    struct {
        uint32_t num_bricks;
        uint32_t tick;
        float    tau_water;
        float    tau_magma;
        float    c_smag;
        float    g_cohesion;
        float    pad0;
        float    pad1;
    } cuni = { out_n, g->comp_tick, 0.54f, 0.92f, 0.10f, 0.018f, 0.0f, 0.0f };
    wgpuQueueWriteBuffer(g->ctx->queue, g->comp_uni_buf, 0ull, &cuni, 32ull);
}

static void tmv_encode_fluid_compute_pass(TmvGPU* g, WGPUCommandEncoder enc) {
    if (!g || !enc || !g->p_comp_fluid || !g->bg_comp || g->num_active_fluid_bricks == 0u) return;
    WGPUComputePassEncoder cpass = wgpuCommandEncoderBeginComputePass(enc, NULL);
    wgpuComputePassEncoderSetPipeline(cpass, g->p_comp_fluid);
    wgpuComputePassEncoderSetBindGroup(cpass, 0, g->bg_comp, 0, NULL);
    wgpuComputePassEncoderDispatchWorkgroups(cpass, g->num_active_fluid_bricks, 1u, 1u);
    wgpuComputePassEncoderEnd(cpass);
    wgpuComputePassEncoderRelease(cpass);
}

static void tmv_upload_blas_topo(TmvGPU* g, int blas_id, const uint32_t* s1_ptr, const uint32_t* dir_ptr) {
    if (!g || blas_id < 0 || (uint32_t)blas_id >= TMV_MAX_BLAS_GPU) return;
    uint64_t base = (uint64_t)blas_id * TMV_BLAS_TOPO_STR;
    wgpuQueueWriteBuffer(g->ctx->queue, g->blas_topo_buf, base,          s1_ptr,  512ull);
    wgpuQueueWriteBuffer(g->ctx->queue, g->blas_topo_buf, base + 512ull, dir_ptr, 16384ull);
}

static void tmv_upload_pool(TmvGPU* g, const uint32_t* hdr_ptr, const uint32_t* cell_ptr, int cap_slots) {
    if (!g || cap_slots <= 0) return;
    uint64_t n = ((uint32_t)cap_slots < TMV_POOL_CAP_GPU) ? (uint64_t)cap_slots : (uint64_t)TMV_POOL_CAP_GPU;
    wgpuQueueWriteBuffer(g->ctx->queue, g->pool_hdr_buf,  0, hdr_ptr,  n * 32ull);
    wgpuQueueWriteBuffer(g->ctx->queue, g->pool_cell_buf, 0, cell_ptr, n * 256ull);
}

static void tmv_upload_pool_slot(TmvGPU* g, int slot, const uint32_t* hdr_base, const uint32_t* cell_base) {
    if (!g || slot <= 0 || (uint32_t)slot >= TMV_POOL_CAP_GPU || !hdr_base || !cell_base) return;
    wgpuQueueWriteBuffer(g->ctx->queue, g->pool_hdr_buf,  (uint64_t)slot * 32ull,  hdr_base  + (size_t)slot * 8u,  32ull);
    wgpuQueueWriteBuffer(g->ctx->queue, g->pool_cell_buf, (uint64_t)slot * 256ull, cell_base + (size_t)slot * 64u, 256ull);
}

/* Coalesce dirty `RingPool` slot IDs (`0` heap allocs via 4 KB stack bitmap!) into contiguous `[s0..s1]` spans
 * so scorching/cracking hundreds of bricks issues ~5-15 batched `wgpuQueueWriteBuffer` calls instead of thousands! */
static void tmv_upload_pool_slots_batched(
    TmvGPU* g, const int* slots, int num_slots,
    const uint32_t* hdr_base, const uint32_t* cell_base
) {
    if (!g || !slots || num_slots <= 0 || !hdr_base || !cell_base) return;
    if (num_slots == 1) {
        tmv_upload_pool_slot(g, slots[0], hdr_base, cell_base);
        return;
    }
    uint32_t bmap[TMV_POOL_CAP_GPU / 32u];
    memset(bmap, 0, sizeof(bmap));
    int min_w = (int)(TMV_POOL_CAP_GPU / 32u), max_w = -1;
    for (int i = 0; i < num_slots; i++) {
        int s = slots[i];
        if (s > 0 && (uint32_t)s < TMV_POOL_CAP_GPU) {
            int w = s >> 5;
            bmap[w] |= (1u << (uint32_t)(s & 31));
            if (w < min_w) min_w = w;
            if (w > max_w) max_w = w;
        }
    }
    if (min_w > max_w) return;

    int run_start = -1, run_end = -1;
    for (int w = min_w; w <= max_w; w++) {
        uint32_t m = bmap[w];
        while (m != 0u) {
            int bit = __builtin_ctz(m);
            m &= (m - 1u);
            int s = (w << 5) | bit;
            if (run_start < 0) {
                run_start = s;
                run_end   = s;
            } else if (s == run_end + 1) {
                /* Strictly contiguous coalescing so sleeping GPU-synthesized fluid slots in 1..3 gaps are NEVER overwritten! */
                run_end = s;
            } else {
                uint64_t cnt = (uint64_t)(run_end - run_start + 1);
                wgpuQueueWriteBuffer(g->ctx->queue, g->pool_hdr_buf,  (uint64_t)run_start * 32ull,  hdr_base  + (size_t)run_start * 8u,  cnt * 32ull);
                wgpuQueueWriteBuffer(g->ctx->queue, g->pool_cell_buf, (uint64_t)run_start * 256ull, cell_base + (size_t)run_start * 64u, cnt * 256ull);
                run_start = s;
                run_end   = s;
            }
        }
    }
    if (run_start >= 0) {
        uint64_t cnt = (uint64_t)(run_end - run_start + 1);
        wgpuQueueWriteBuffer(g->ctx->queue, g->pool_hdr_buf,  (uint64_t)run_start * 32ull,  hdr_base  + (size_t)run_start * 8u,  cnt * 32ull);
        wgpuQueueWriteBuffer(g->ctx->queue, g->pool_cell_buf, (uint64_t)run_start * 256ull, cell_base + (size_t)run_start * 64u, cnt * 256ull);
    }
}

static void tmv_upload_hashdag(TmvGPU* g, const uint32_t* nodes_ptr, int node_words, const uint32_t* child_ptr, int child_words) {
    if (!g) return;
    uint64_t nw = (node_words  > 0) ? (uint64_t)node_words  : 0ull;
    uint64_t cw = (child_words > 0) ? (uint64_t)child_words : 0ull;
    if (nw * 4ull > TMV_DAG_NODES_BYTES) nw = TMV_DAG_NODES_BYTES / 4ull;
    if (cw > TMV_MAX_DAG_CHILDS)         cw = TMV_MAX_DAG_CHILDS;
    if (nw > 0 && nodes_ptr) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->dag_buf, 0ull, nodes_ptr, nw * 4ull);
    }
    if (cw > 0 && child_ptr) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->dag_buf, TMV_DAG_NODES_BYTES, child_ptr, cw * 4ull);
    }
}

static void tmv_set_atmos_xform(const float* xf64, double max_kpa, int atmos_bricks) {
    (void)xf64;
    g_tmv_atmos_max_kpa = (float)max_kpa;
    g_tmv_atmos_bricks  = atmos_bricks;
}

static void tmv_upload_atmos_vol(TmvGPU* g, int slot, const uint32_t* words65536) {
    (void)g; (void)slot; (void)words65536;
}

static void tmv_upload_cwbvh8(TmvGPU* g, const uint32_t* bvh_words, int num_nodes, const uint32_t* prim_words, int num_prims) {
    if (!g) return;
    uint64_t nn = (num_nodes > 0) ? (uint64_t)num_nodes : 0ull;
    uint64_t np = (num_prims > 0) ? (uint64_t)num_prims : 0ull;
    if (nn > TMV_MAX_CWBVH_NODES) nn = TMV_MAX_CWBVH_NODES;
    if (np > TMV_MAX_CWBVH_PRIMS) np = TMV_MAX_CWBVH_PRIMS;
    if (nn > 0 && bvh_words) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->cwbvh_buf, 0ull, bvh_words, nn * 80ull);
    }
    if (np > 0 && prim_words) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->cwbvh_buf, TMV_CWBVH_NODES_BYTES, prim_words, np * 4ull);
    }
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

static void tmv_pack_gas_inst_uni(uint32_t* u_tail, const float* tlas_floats, int ni) {
    /* Pack `gas_cnt: vec4<u32>` (`x = n_gas_32`, `y = n_vol_32_or_64`) + `gas_ids: array<vec4<u32>, 6>` (`24` inst IDs)
     * directly from `tlas_floats` (`meta_ext.z = layer_mask`) so WGSL never walks `CWBVH8` rock/shard nodes for gas! */
    memset(u_tail, 0, 28u * sizeof(uint32_t));
    if (ni <= 0 || !tlas_floats) return;
    const uint32_t* tu = (const uint32_t*)tlas_floats;
    uint32_t n_vol = 0u;
    uint32_t n_gas = 0u;
    for (int i = 0; i < ni && n_vol < 24u; i++) {
        uint32_t lmask = tu[i * 16 + 14];
        if ((lmask & 32u) != 0u) {
            u_tail[4u + n_vol] = (uint32_t)i;
            n_vol++;
            n_gas++;
        }
    }
    for (int i = 0; i < ni && n_vol < 24u; i++) {
        uint32_t lmask = tu[i * 16 + 14];
        if ((lmask & 32u) == 0u && (lmask & 64u) != 0u) {
            u_tail[4u + n_vol] = (uint32_t)i;
            n_vol++;
        }
    }
    u_tail[0] = n_gas;
    u_tail[1] = n_vol;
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
    if (ni > 0 && tlas_floats) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->tlas_buf, 0, tlas_floats, (size_t)ni * 64u);
    }
    if (nm > 0 && mlas_floats) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->mlas_buf, 0, mlas_floats, (size_t)nm * 128u);
    }
    if (taylor_floats && tgrid_half_span > 0.0) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->mlas_buf, TMV_MLAS_NODES_BYTES, taylor_floats, (size_t)TMV_TAYLOR_GRID_BYTES);
    }
    tmv_upload_cwbvh8(g, bvh_words, nb, bvh_prims, num_bvh_prims);

    float uni[56];
    memset(uni, 0, sizeof(uni));
    uni[0]  = (float)fx;  uni[1]  = (float)fy;  uni[2]  = (float)fz;  uni[3]  = (float)tan_fov;
    uni[4]  = (float)rx;  uni[5]  = (float)ry;  uni[6]  = (float)rz;  uni[7]  = (float)aspect;
    uni[8]  = (float)ux;  uni[9]  = (float)uy;  uni[10] = (float)uz;  uni[11] = (float)time_sec;
    uni[12] = (float)ni;  uni[13] = (float)nm;  uni[14] = g_tmv_shade_mode; uni[15] = g_tmv_shadows;
    uni[16] = g_tmv_ao;   uni[17] = (float)log10_scale; uni[18] = (float)g_const_cam; uni[19] = (locked_flag > 0) ? 1.0f : 0.0f;
    uni[20] = 0.48f;      uni[21] = 0.72f;      uni[22] = -0.50f;     uni[23] = g_tmv_sdf_smooth;
    uni[24] = (float)nb;  uni[25] = (float)cone_tan;    uni[26] = (float)dag_nodes;   uni[27] = (float)tgrid_half_span;
    tmv_pack_gas_inst_uni((uint32_t*)&uni[28], tlas_floats, ni);
    wgpuQueueWriteBuffer(g->ctx->queue, g->uni_buf, 0, uni, TMV_UNI_BYTES);

    WGPUFrameState* frame = wgpu_begin_frame(surf, g->ctx);
    if (!frame) return;

    /* 1. Dispatch GPU-Resident `carp-pde` (`TmvAcousticPde` + `TmvAtmosPde` + `cs_atmos_pack -> atmos_buf` + `TmvSolidPde`)! */
    tmv_pde_encode_passes_impl(&g->pde, frame->encoder);

    /* 2. Dispatch `@workgroup_size(4, 4, 4)` Active-Brick `PdeParcelGrid` + 27-Tap `sdf_q8` Compute Pass into VRAM `RingPool`! */
    tmv_encode_fluid_compute_pass(g, frame->encoder);
    g->num_active_fluid_bricks = 0u;

    WGPURenderPassColorAttachment ca = {
        .view       = frame->swapchain_view,
        .loadOp     = WGPULoadOp_Clear,
        .storeOp    = WGPUStoreOp_Store,
        .clearValue = { 0.012, 0.018, 0.032, 1.0 },
#ifndef __EMSCRIPTEN__
        .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
#endif
    };
#ifdef __EMSCRIPTEN__
    ca.depthSlice = WGPU_DEPTH_SLICE_UNDEFINED;
#endif
    WGPURenderPassDescriptor rpd = { .colorAttachmentCount = 1, .colorAttachments = &ca };
    WGPURenderPassEncoder rpass = wgpuCommandEncoderBeginRenderPass(frame->encoder, &rpd);
    wgpuRenderPassEncoderSetPipeline(rpass, g->p_render);
    wgpuRenderPassEncoderSetBindGroup(rpass, 0, g->bg_ren, 0, NULL);
    wgpuRenderPassEncoderDraw(rpass, 3, 1, 0, 0);
    wgpuRenderPassEncoderEnd(rpass);
    wgpuRenderPassEncoderRelease(rpass);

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
                 g_tmv_paused, g_tmv_hud_jkind, g_tmv_hud_jpend, g_tmv_hud_jcnt,
                 g_tmv_hud_bp_idx, g_tmv_hud_bp_cnt, g_tmv_hud_bp_name, tmv_fin(g_tmv_hud_loc_ts),
                 g->pde.ready, g->pde.last_frame_dispatches,
                 g_tmv_hud_jpend_vis, tmv_fin(g_tmv_hud_jpend_nx), tmv_fin(g_tmv_hud_jpend_ny));
        emscripten_run_script(js);
    }
#else
    (void)fracture_count; (void)fluid_count; (void)fluid_bricks;
    (void)fps; (void)scale_str; (void)vis_pockets; (void)pool_used;
    (void)folded_bricks; (void)amb_gx; (void)amb_gy; (void)amb_gz;
#endif
}

/* ============================================================================
 * Input Helpers & Emscripten JS Bridge
 * ============================================================================ */
static void tmv_scroll_cb(GLFWwindow* w, double xoff, double yoff) {
    (void)w; (void)xoff;
    if (!g_tmv_mouse_over) g_tmv_scroll_delta += (float)yoff;
}

#ifndef __EMSCRIPTEN__
static void tmv_mouse_btn_cb(GLFWwindow* w, int button, int action, int mods) {
    (void)w; (void)mods;
    int bit = (button == GLFW_MOUSE_BUTTON_LEFT) ? 1
            : ((button == GLFW_MOUSE_BUTTON_RIGHT) ? 2
            : ((button == GLFW_MOUSE_BUTTON_MIDDLE) ? 4 : 0));
    if (bit != 0) {
        if (action == GLFW_PRESS) g_tmv_mouse_btns |= bit;
        else if (action == GLFW_RELEASE) g_tmv_mouse_btns &= ~bit;
    }
}

static void tmv_cursor_pos_cb(GLFWwindow* w, double xpos, double ypos) {
    int ww = 1, wh = 1;
    glfwGetWindowSize(w, &ww, &wh);
    if (ww < 1) ww = 1;
    if (wh < 1) wh = 1;
    g_tmv_mouse_ndc_x = (float)((xpos / (double)ww) * 2.0 - 1.0);
    g_tmv_mouse_ndc_y = (float)(1.0 - (ypos / (double)wh) * 2.0);
    if (g_tmv_has_cur && (g_tmv_ptr_locked || glfwGetMouseButton(w, GLFW_MOUSE_BUTTON_MIDDLE) == GLFW_PRESS)) {
        g_tmv_look_dx += (float)(xpos - g_tmv_prev_cur_x);
        g_tmv_look_dy += (float)(ypos - g_tmv_prev_cur_y);
    }
    g_tmv_prev_cur_x = xpos;
    g_tmv_prev_cur_y = ypos;
    g_tmv_has_cur = 1;
}
#endif

static void tmv_install_callbacks(GLFWwindow* win) {
    glfwSetScrollCallback(win, tmv_scroll_cb);
#ifndef __EMSCRIPTEN__
    glfwSetMouseButtonCallback(win, tmv_mouse_btn_cb);
    glfwSetCursorPosCallback(win, tmv_cursor_pos_cb);
#endif
}

static float  tmv_consume_scroll(void)  { float s = g_tmv_scroll_delta; g_tmv_scroll_delta = 0.0f; return s; }
static float  tmv_consume_look_dx(void) { float v = g_tmv_look_dx; g_tmv_look_dx = 0.0f; return v; }
static float  tmv_consume_look_dy(void) { float v = g_tmv_look_dy; g_tmv_look_dy = 0.0f; return v; }
static int    tmv_consume_cmd(void)     { int c = g_tmv_pending_cmd; g_tmv_pending_cmd = 0; return c; }
static int    tmv_pointer_locked(void)  { return g_tmv_ptr_locked; }
static int    tmv_js_mouse_btns(void)   { return g_tmv_mouse_btns; }
static int    tmv_ui_mouse_over(void)   { return g_tmv_ptr_locked ? 0 : g_tmv_mouse_over; }
static int    tmv_stamp_mat(void)       { return (int)roundf(g_tmv_stamp_mat); }
static double tmv_brush_rad(void)       { return (double)g_tmv_brush_rad; }
static int    tmv_tool_mode(void)       { return (int)roundf(g_tmv_tool_mode); }
static int    tmv_fluid_kind(void)      { return (int)roundf(g_tmv_fluid_kind); }
static int    tmv_gas_kind(void)        { return (int)roundf(g_tmv_gas_kind); }
static int    tmv_consume_req_jkind(void) { int k = g_tmv_req_jkind; g_tmv_req_jkind = -1; return k; }
static int    tmv_joint_drive_mode(void)  { return g_tmv_jdrive_mode; }
static double tmv_joint_spring_scale(void){ return (double)g_tmv_jspring_sc; }
static int    tmv_is_paused(void)       { return g_tmv_paused; }
static double tmv_mouse_ndc_x(void)     { return (double)g_tmv_mouse_ndc_x; }
static double tmv_mouse_ndc_y(void)     { return (double)g_tmv_mouse_ndc_y; }
static void   tmv_cycle_shade(void)     { g_tmv_shade_mode = fmodf(g_tmv_shade_mode + 1.0f, 5.0f); }
static void   tmv_cycle_tool(void)      { g_tmv_tool_mode  = fmodf(g_tmv_tool_mode  + 1.0f, 12.0f); }
static void   tmv_toggle_sdf(void)      { g_tmv_sdf_smooth = (g_tmv_sdf_smooth > 0.5f) ? 0.0f : 1.0f; }
static void   tmv_toggle_pause(void)    { g_tmv_paused = !g_tmv_paused; }

static int tmv_key_down(GLFWwindow* w, int key) {
    return ((!g_tmv_mouse_over || g_tmv_ptr_locked) && glfwGetKey(w, key) == GLFW_PRESS) ? 1 : 0;
}

#ifdef __EMSCRIPTEN__
static int g_tmv_req_w = 0;
static int g_tmv_req_h = 0;

EMSCRIPTEN_KEEPALIVE
void tmv_set_param(int id, float val) {
    switch (id) {
        case 0:  g_tmv_shade_mode    = val; break;
        case 1:  g_tmv_stamp_mat     = val; break;
        case 2:  g_tmv_brush_rad     = val; break;
        case 3:  g_tmv_shadows       = val; break;
        case 4:  g_tmv_ao            = val; break;
        case 5:  g_tmv_tool_mode     = val; break;
        case 6:  g_tmv_fluid_kind    = val; break;
        case 7:  g_tmv_paused        = (val > 0.5f) ? 1 : 0; break;
        case 8:  g_tmv_mouse_over    = (val > 0.5f) ? 1 : 0; break;
        case 9:  g_tmv_scroll_delta += val; break;
        case 10: g_tmv_sdf_smooth    = (val > 0.5f) ? 1.0f : 0.0f; break;
        case 11: g_tmv_gas_kind      = val; break;
        case 13: g_tmv_look_dx      += val; break;
        case 14: g_tmv_look_dy      += val; break;
        case 15: g_tmv_ptr_locked    = (val > 0.5f) ? 1 : 0; break;
        case 16: g_tmv_mouse_btns    = (int)roundf(val); break;
        case 17: g_tmv_mouse_ndc_x   = val; break;
        case 18: g_tmv_mouse_ndc_y   = val; break;
        case 19: g_tmv_req_jkind     = (int)roundf(val); break;
        case 20: g_tmv_jdrive_mode   = (int)roundf(val); break;
        case 21: g_tmv_jspring_sc    = val; break;
        default: break;
    }
}

EMSCRIPTEN_KEEPALIVE
void tmv_trigger_cmd(int cmd) { g_tmv_pending_cmd = cmd; }

EMSCRIPTEN_KEEPALIVE
void tmv_resize_canvas(int w, int h) { g_tmv_req_w = w; g_tmv_req_h = h; }

EMSCRIPTEN_KEEPALIVE
void tmv_shutdown_wgpu(void) {
    emscripten_cancel_main_loop();
    g_tmv_active_ctx = NULL;
}
#endif

static void tmv_poll_canvas_size(GLFWwindow* win, int* out_w, int* out_h) {
#ifdef __EMSCRIPTEN__
    if (g_tmv_req_w > 16 && g_tmv_req_h > 16) {
        glfwSetWindowSize(win, g_tmv_req_w, g_tmv_req_h);
        g_tmv_req_w = 0;
        g_tmv_req_h = 0;
    }
#endif
    glfwGetFramebufferSize(win, out_w, out_h);
}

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
    if (!g || !g->ctx || !g->pool_hdr_buf || !g->pool_cell_buf) return 0;
    return tmv_pde_init_bank_impl(g->ctx, g->pool_hdr_buf, g->pool_cell_buf, &g->pde,
                                  acou_wgsl, atmos_wgsl, solid_wgsl, solid_copy_wgsl,
                                  nested_prolong_wgsl, nested_restrict_wgsl,
                                  nested_probe_wgsl, nested_reflux_wgsl,
                                  red_brick_f32_wgsl, red_brick_f16_wgsl, red_final_wgsl);
}

static int tmv_pde_gpu_active(TmvGPU* g) {
    return (g && g->pde.ready) ? 1 : 0;
}

static int tmv_pde_gpu_last_dispatches(TmvGPU* g) {
    return (g && g->pde.ready) ? g->pde.last_frame_dispatches : 0;
}

static void tmv_pde_poll_readbacks(TmvGPU* g) {
    if (!g || !g->pde.ready) return;
    cpde_async_poll(g->ctx);
}

static int tmv_pde_any_readback_ready(TmvGPU* g) {
    if (!g || !g->pde.ready) return 0;
    if (cpde_async_ready(&g->pde.acou.stg)) return 1;
    if (cpde_async_ready(&g->pde.acou_red_stg)) return 1;
    for (int i = 0; i < TMV_PDE_MAX_ATMOS_SLOTS; i++) {
        if (cpde_async_ready(&g->pde.atmos[i].stg)) return 1;
    }
    for (int i = 0; i < TMV_PDE_MAX_SOLID_SLOTS; i++) {
        if (cpde_async_ready(&g->pde.solid[i].stg)) return 1;
    }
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
    if (cpde_async_ready(&g->pde.acou_red_stg)) {
        const float* r6 = (const float*)cpde_async_begin_harvest(&g->pde.acou_red_stg, expected_epoch);
        if (r6) {
            for (int k = 0; k < 6; k++) g->pde.last_acou_obs[k] = isfinite(r6[k]) ? (double)r6[k] : 0.0;
            cpde_async_end_harvest(&g->pde.acou_red_stg);
        }
    }
    return cpde_async_session_harvest(&g->pde.acou, expected_epoch, NULL, NULL, NULL, NULL,
                                      out_act, out_dil, out_peaks, max_n);
}

static int tmv_pde_acou_last_obs(TmvGPU* g, double* out5) {
    if (!g || !g->pde.ready || !out5) return 0;
    for (int k = 0; k < 5; k++) out5[k] = g->pde.last_acou_obs[k];
    return (g->pde.last_acou_obs[5] > 0.5) ? 1 : 0;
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
        float rcfg[8] = { (float)TMV_ACOU_BDIM, (float)na, (float)TMV_ACOU_PCAP, 2.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        wgpuQueueWriteBuffer(g->ctx->queue, g->pde.b_acou_red_cfg, 0ull, rcfg, sizeof(rcfg));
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
    as->core.epoch = epoch;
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

/* 24-Byte VRAM Parallel Channel Observable Reduction (`0` `download-fields!`, `24 B` PCIe readback!):
 *   `domain_kind`: `0 = TmvAcousticPde (:f16)`, `1 = TmvAtmosPde (:f32)`, `2 = TmvSolidPde (:f16)`
 *   Writes `out5 = [vol_sum, l1_vol, l2_vol, min_val, max_val]` matching `PdeGrid.reduce-channel`! */
static int tmv_pde_reduce_channel_gpu(
    TmvGPU* g, int domain_kind, int slot, int ch,
    const uint32_t* dir, const uint32_t* hdr, const uint8_t* mat_pool, const uint8_t* sdf_pool,
    const void* cpu_words, const int* unf_slots, int n_unf,
    const float* fold_pal, const float* solid_amb, int solid_mask,
    double* out5
) {
    if (!out5) return 0;
    for (int k = 0; k < 5; k++) out5[k] = 0.0;
    if (!g || !g->ctx || !g->ctx->device || !g->pde.ready || !dir || !hdr || !mat_pool || ch < 0) return 0;

    CpdeAsyncSession* s = NULL;
    if (domain_kind == 0) {
        s = &g->pde.acou;
    } else if (domain_kind == 1 && slot >= 0 && slot < TMV_PDE_MAX_ATMOS_SLOTS) {
        s = &g->pde.atmos[slot].core;
    } else if (domain_kind == 2 && slot >= 0 && slot < TMV_PDE_MAX_SOLID_SLOTS) {
        s = &g->pde.solid[slot];
    }
    if (!s || (uint32_t)ch >= s->n_ch) return 0;

    int is_sch = (solid_mask == -1) ? 1 : ((ch < 31 && (solid_mask & (1 << ch)) != 0) ? 1 : 0);
    double s_vol = 0.0, s_l1 = 0.0, s_l2 = 0.0, vmin = 0.0, vmax = 0.0;
    int any_v = 0;

    int* unf_bi = (int*)malloc((size_t)s->ndir * sizeof(int));
    if (!unf_bi) return 0;
    int n_unf_bi = 0;

    for (uint32_t bi = 0u; bi < s->ndir; bi++) {
        uint32_t sl = dir[bi];
        if (sl == 0u) {
            if (!any_v) { vmin = vmax = 0.0; any_v = 1; }
            else { if (0.0 < vmin) vmin = 0.0; if (0.0 > vmax) vmax = 0.0; }
        } else if ((sl & CBLAS_FOLD_BIT) != 0u) {
            uint32_t pay  = sl & CBLAS_PAYLOAD30;
            uint32_t ftag = pay & CPDE_FOLD_TAG_MASK;
            int is_stf = (ftag == CPDE_STATE_FOLD_TAG);
            int is_slf = (ftag == CPDE_SOLID_FOLD_TAG);
            int ok     = is_slf ? is_sch : 1;
            double uv  = 0.0;
            if (is_stf && fold_pal) {
                uv = (double)fold_pal[(size_t)(pay & 0x3Fu) * (size_t)s->n_ch + (size_t)ch];
            } else if (is_slf) {
                uv = (is_sch && solid_amb) ? (double)solid_amb[ch] : 0.0;
            } else if (ch == 0) {
                uv = (double)(pay & 0xFFFFu) * (1.0 / 256.0);
            }
            if (ok) {
                s_vol += 64.0 * uv;
                s_l1  += 64.0 * fabs(uv);
                s_l2  += 64.0 * (uv * uv);
                if (!any_v) { vmin = vmax = uv; any_v = 1; }
                else { if (uv < vmin) vmin = uv; if (uv > vmax) vmax = uv; }
            }
        } else {
            unf_bi[n_unf_bi++] = (int)bi;
        }
    }

#ifndef __EMSCRIPTEN__
    if (n_unf_bi > 0) {
        if (cpu_words && (!s->ever_uploaded || n_unf > 0)) {
            if (!s->ever_uploaded) {
                cpde_mark_all_unfolded(dir, s->ndir, s->pcap, s->cpu_dirty_bmap);
                s->ever_uploaded = 1;
            }
            for (int k = 0; k < n_unf; k++) cpde_mark_slot(s->cpu_dirty_bmap, s->pcap, unf_slots[k]);
            cpde_upload_dirty_slots_u32(g->ctx->queue, s->b_pa, s->b_pb, s->b_pc,
                                        (const uint32_t*)cpu_words, s->stride_u32, s->pcap, s->cpu_dirty_bmap);
        }
        uint32_t n_nav = cpde_pack_nav(s->nav_scratch, dir, s->ndir, hdr, s->pcap, mat_pool, sdf_pool,
                                       unf_bi, (uint32_t)n_unf_bi);
        wgpuQueueWriteBuffer(g->ctx->queue, s->b_nav, 0ull, s->nav_scratch, (uint64_t)n_nav * 4ull);

        float rcfg[8] = {
            (float)s->bdim, (float)n_unf_bi, (float)s->pcap, (float)s->n_ch,
            (float)ch, is_sch ? 1.0f : 0.0f, 0.0f, 0.0f
        };
        wgpuQueueWriteBuffer(g->ctx->queue, g->pde.b_red_cfg, 0ull, rcfg, sizeof(rcfg));

        WGPUBuffer act_buf = cpde_async_session_active_buf(s);
        WGPUBuffer b4[4]   = { g->pde.b_red_cfg, s->b_nav, act_buf, g->pde.b_red_meta };
        WGPUBindGroup bg_b = tmv_pde_mk_bg_bufs(g->ctx->device, g->pde.bgl_nested4, b4, NULL, 4u);
        if (bg_b) {
            WGPUComputePipeline p_brk = s->is_f16 ? g->pde.p_red_brick_f16 : g->pde.p_red_brick_f32;
            WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->ctx->device, NULL);
            WGPUComputePassEncoder cpass = wgpuCommandEncoderBeginComputePass(enc, NULL);
            wgpuComputePassEncoderSetPipeline(cpass, p_brk);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, bg_b, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, (uint32_t)n_unf_bi, 1u, 1u);
            wgpuComputePassEncoderSetPipeline(cpass, g->pde.p_red_final);
            wgpuComputePassEncoderSetBindGroup(cpass, 0, g->pde.bg_red_fin, 0, NULL);
            wgpuComputePassEncoderDispatchWorkgroups(cpass, 1u, 1u, 1u);
            wgpuComputePassEncoderEnd(cpass);
            wgpuComputePassEncoderRelease(cpass);
            wgpuCommandEncoderCopyBufferToBuffer(enc, g->pde.b_red_meta, 0ull, g->pde.b_red_stg, 0ull, 24ull);
            WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
            wgpuCommandEncoderRelease(enc);
            wgpuQueueSubmit(g->ctx->queue, 1, &cb);
            wgpuCommandBufferRelease(cb);
            wgpuBindGroupRelease(bg_b);
            wgpuDevicePoll(g->ctx->device, 1, NULL);

            CpdeAsyncStage tmp_stg;
            memset(&tmp_stg, 0, sizeof(tmp_stg));
            WGPUBufferMapCallbackInfo mcb = {
                .mode = WGPUCallbackMode_AllowSpontaneous, .callback = cpde_on_map_cb, .userdata1 = &tmp_stg,
            };
            wgpuBufferMapAsync(g->pde.b_red_stg, WGPUMapMode_Read, 0ull, 24ull, mcb);
            while (!tmp_stg.map_done) wgpuInstanceProcessEvents(g->ctx->instance);
            if (tmp_stg.map_ok) {
                const float* o6 = (const float*)wgpuBufferGetConstMappedRange(g->pde.b_red_stg, 0ull, 24ull);
                if (o6) {
                    s_vol += (double)o6[0];
                    s_l1  += (double)o6[1];
                    s_l2  += (double)o6[2];
                    if (o6[5] > 0.5f) {
                        double gmin = (double)o6[3], gmax = (double)o6[4];
                        if (!any_v) { vmin = gmin; vmax = gmax; any_v = 1; }
                        else { if (gmin < vmin) vmin = gmin; if (gmax > vmax) vmax = gmax; }
                    }
                }
                wgpuBufferUnmap(g->pde.b_red_stg);
            }
        }
    }
#else
    (void)sdf_pool; (void)cpu_words; (void)unf_slots; (void)n_unf;
#endif
    free(unf_bi);
    out5[0] = s_vol;
    out5[1] = s_l1;
    out5[2] = s_l2;
    out5[3] = any_v ? vmin : 0.0;
    out5[4] = any_v ? vmax : 0.0;
    return 1;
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
    if (!g || !g->ctx || !g->ctx->device || !g->p_render) return 0;
    int ni = (num_insts     < 0) ? 0 : ((num_insts     > (int)TMV_MAX_INSTS_GPU)   ? (int)TMV_MAX_INSTS_GPU   : num_insts);
    int nm = (num_mlas      < 0) ? 0 : ((num_mlas      > (int)TMV_MAX_MLAS_GPU)    ? (int)TMV_MAX_MLAS_GPU    : num_mlas);
    int nb = (num_bvh_nodes < 0) ? 0 : ((num_bvh_nodes > (int)TMV_MAX_CWBVH_NODES) ? (int)TMV_MAX_CWBVH_NODES : num_bvh_nodes);
    if (ni > 0 && tlas_floats) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->tlas_buf, 0, tlas_floats, (size_t)ni * 64u);
    }
    if (nm > 0 && mlas_floats) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->mlas_buf, 0, mlas_floats, (size_t)nm * 128u);
    }
    if (taylor_floats && tgrid_half_span > 0.0) {
        wgpuQueueWriteBuffer(g->ctx->queue, g->mlas_buf, TMV_MLAS_NODES_BYTES, taylor_floats, (size_t)TMV_TAYLOR_GRID_BYTES);
    }
    tmv_upload_cwbvh8(g, bvh_words, nb, bvh_prims, num_bvh_prims);

    float uni[56];
    memset(uni, 0, sizeof(uni));
    uni[0]  = -0.25f; uni[1]  = -0.16f; uni[2]  = 0.95f; uni[3]  = 0.57735f;
    uni[4]  = 0.965f; uni[5]  = 0.0f;   uni[6]  = 0.26f; uni[7]  = 1.0f;
    uni[8]  = -0.04f; uni[9]  = 0.987f; uni[10] = 0.15f; uni[11] = 0.5f;
    uni[12] = (float)ni; uni[13] = (float)nm; uni[14] = g_tmv_shade_mode; uni[15] = 1.0f;
    uni[16] = 0.90f;  uni[17] = 0.0f;   uni[18] = 1.0f;  uni[19] = 0.0f;
    uni[20] = 0.48f;  uni[21] = 0.72f;  uni[22] = -0.50f; uni[23] = 1.0f;
    uni[24] = (float)nb; uni[25] = 0.018f; uni[26] = (float)dag_nodes; uni[27] = (float)tgrid_half_span;
    tmv_pack_gas_inst_uni((uint32_t*)&uni[28], tlas_floats, ni);
    wgpuQueueWriteBuffer(g->ctx->queue, g->uni_buf, 0, uni, TMV_UNI_BYTES);

    WGPUTextureDescriptor td;
    memset(&td, 0, sizeof(td));
    td.usage = WGPUTextureUsage_RenderAttachment | WGPUTextureUsage_CopySrc;
    td.dimension = WGPUTextureDimension_2D;
    td.size = (WGPUExtent3D){ .width = 64, .height = 64, .depthOrArrayLayers = 1 };
    td.format = WGPUTextureFormat_BGRA8Unorm;
    td.mipLevelCount = 1;
    td.sampleCount = 1;
    WGPUTexture tex = wgpuDeviceCreateTexture(g->ctx->device, &td);
    if (!tex) return 0;
    WGPUTextureView view = wgpuTextureCreateView(tex, NULL);
    if (!view) { wgpuTextureRelease(tex); return 0; }

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->ctx->device, NULL);
    tmv_pde_encode_passes_impl(&g->pde, enc);
    tmv_encode_fluid_compute_pass(g, enc);
    g->num_active_fluid_bricks = 0u;
    WGPURenderPassColorAttachment ca = {
        .view       = view,
        .loadOp     = WGPULoadOp_Clear,
        .storeOp    = WGPUStoreOp_Store,
        .clearValue = { 0.012, 0.018, 0.032, 1.0 },
        .depthSlice = WGPU_DEPTH_SLICE_UNDEFINED,
    };
    WGPURenderPassDescriptor rpd = { .colorAttachmentCount = 1, .colorAttachments = &ca };
    WGPURenderPassEncoder rpass = wgpuCommandEncoderBeginRenderPass(enc, &rpd);
    wgpuRenderPassEncoderSetPipeline(rpass, g->p_render);
    wgpuRenderPassEncoderSetBindGroup(rpass, 0, g->bg_ren, 0, NULL);
    wgpuRenderPassEncoderDraw(rpass, 3, 1, 0, 0);
    wgpuRenderPassEncoderEnd(rpass);
    wgpuRenderPassEncoderRelease(rpass);

    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g->ctx->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    tmv_pde_kick_async_maps_impl(&g->pde);
    wgpuInstanceProcessEvents(g->ctx->instance);

    wgpuTextureViewRelease(view);
    wgpuTextureRelease(tex);
    return 1;
}

static int tmv_verify_fluid_compute_readback(TmvGPU* g, int ring_pool_pid, uint32_t* out_hdr8, uint32_t* out_cells64) {
    if (!g || !g->ctx || !g->ctx->device || !g->p_comp_fluid || ring_pool_pid <= 0 ||
        (uint32_t)ring_pool_pid >= TMV_POOL_CAP_GPU || !out_hdr8 || !out_cells64) {
        return 0;
    }
    if (g->num_active_fluid_bricks == 0u) return 0;

    WGPUBuffer staging = tmv_make_buf(g->ctx->device, 288ull, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    if (!staging) return 0;

    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->ctx->device, NULL);
    tmv_encode_fluid_compute_pass(g, enc);
    wgpuCommandEncoderCopyBufferToBuffer(enc, g->pool_hdr_buf,  (uint64_t)ring_pool_pid * 32ull,  staging, 0ull,  32ull);
    wgpuCommandEncoderCopyBufferToBuffer(enc, g->pool_cell_buf, (uint64_t)ring_pool_pid * 256ull, staging, 32ull, 256ull);
    WGPUCommandBuffer cb = wgpuCommandEncoderFinish(enc, NULL);
    wgpuCommandEncoderRelease(enc);
    wgpuQueueSubmit(g->ctx->queue, 1, &cb);
    wgpuCommandBufferRelease(cb);
    wgpuDevicePoll(g->ctx->device, 1, NULL);

    MapResult mr = {0};
    WGPUBufferMapCallbackInfo map_cb = {
        .mode = WGPUCallbackMode_AllowSpontaneous, .callback = on_map, .userdata1 = &mr,
    };
    wgpuBufferMapAsync(staging, WGPUMapMode_Read, 0, 288ull, map_cb);
    while (!mr.done) wgpuInstanceProcessEvents(g->ctx->instance);

    const uint8_t* mapped = (const uint8_t*)wgpuBufferGetConstMappedRange(staging, 0, 288ull);
    if (!mapped) {
        wgpuBufferRelease(staging);
        return 0;
    }
    memcpy(out_hdr8,    mapped,        32u);
    memcpy(out_cells64, mapped + 32u, 256u);
    wgpuBufferUnmap(staging);
    wgpuBufferRelease(staging);
    return 1;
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
                   (g->pde.acou_red_stg.in_flight && !g->pde.acou_red_stg.map_done);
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

/* Verify zero-copy GPU `cs_atmos_pack` writes valid `phase == 2u` `BlasVoxel`s & headers directly into `RingPool` VRAM! */
static int tmv_verify_atmos_buf_slot_nonzero(TmvGPU* g, int slot) {
    if (!g || !g->ctx || !g->pool_hdr_buf || !g->pool_cell_buf || !g->pde.ready ||
        slot < 0 || slot >= TMV_PDE_MAX_ATMOS_SLOTS) return 0;
    const uint32_t* rpids = g->pde.atmos[slot].last_rpids;
    int n_bound = 0;
    for (int i = 0; i < 512; i++) {
        if (rpids[i] > 0u && rpids[i] < TMV_POOL_CAP_GPU) n_bound++;
    }
    if (n_bound == 0) return 0;

    uint64_t bytes = (uint64_t)n_bound * 288ull;
    WGPUBuffer stg = tmv_make_buf(g->ctx->device, bytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    if (!stg) return 0;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->ctx->device, NULL);
    int k = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t rpid = rpids[i];
        if (rpid > 0u && rpid < TMV_POOL_CAP_GPU) {
            uint64_t dst = (uint64_t)k * 288ull;
            wgpuCommandEncoderCopyBufferToBuffer(enc, g->pool_hdr_buf,  (uint64_t)rpid * 32ull,  stg, dst,        32ull);
            wgpuCommandEncoderCopyBufferToBuffer(enc, g->pool_cell_buf, (uint64_t)rpid * 256ull, stg, dst + 32ull, 256ull);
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
    if (!g || !g->ctx || !g->pool_hdr_buf || !g->pool_cell_buf || !g->pde.ready ||
        slot < 0 || slot >= TMV_PDE_MAX_ATMOS_SLOTS) return -1;
    const uint32_t* rpids = g->pde.atmos[slot].last_rpids;
    int n_bound = 0;
    for (int i = 0; i < 512; i++) {
        if (rpids[i] > 0u && rpids[i] < TMV_POOL_CAP_GPU) n_bound++;
    }
    if (n_bound == 0) return 0;

    uint64_t bytes = (uint64_t)n_bound * 288ull;
    WGPUBuffer stg = tmv_make_buf(g->ctx->device, bytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    if (!stg) return -1;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->ctx->device, NULL);
    int k = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t rpid = rpids[i];
        if (rpid > 0u && rpid < TMV_POOL_CAP_GPU) {
            uint64_t dst = (uint64_t)k * 288ull;
            wgpuCommandEncoderCopyBufferToBuffer(enc, g->pool_hdr_buf,  (uint64_t)rpid * 32ull,  stg, dst,        32ull);
            wgpuCommandEncoderCopyBufferToBuffer(enc, g->pool_cell_buf, (uint64_t)rpid * 256ull, stg, dst + 32ull, 256ull);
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
    const uint32_t* w = (const uint32_t*)wgpuBufferGetConstMappedRange(stg, 0, bytes);
    int bad = 0;
    if (w) {
        for (int b = 0; b < n_bound; b++) {
            const uint32_t* hdr = &w[(size_t)b * 72u];
            const uint32_t* cls = hdr + 8u;
            if ((hdr[2] | hdr[3]) != 0u) bad++; /* Gas bricks must never set solid_lo/hi! */
            for (uint32_t bit = 0u; bit < 64u; bit++) {
                uint32_t occ = (hdr[bit >> 5u] >> (bit & 31u)) & 1u;
                uint32_t raw = cls[bit];
                if (occ == 0u && raw != 0u) bad++;
                if (occ != 0u && raw == 0u) bad++;
                if (raw != 0u) {
                    uint32_t mat = raw & 0xFFu;
                    uint32_t fq  = (raw >> 23u) & 0x1Fu;
                    if ((raw & 0xF0000000u) != 0x20000000u) bad++; /* phase == 2u (bits 28..29), bit 30 == 0, bit 31 == 0 */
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
    if (!g || !g->ctx || !g->pool_hdr_buf || !g->pool_cell_buf || !g->pde.ready ||
        slot < 0 || slot >= TMV_PDE_MAX_ATMOS_SLOTS) return 0;
    const uint32_t* rpids = g->pde.atmos[slot].last_rpids;
    int n_bound = 0;
    for (int i = 0; i < 512; i++) {
        if (rpids[i] > 0u && rpids[i] < TMV_POOL_CAP_GPU) n_bound++;
    }
    if (n_bound == 0) return 0;

    uint64_t bytes = (uint64_t)n_bound * 288ull;
    WGPUBuffer stg = tmv_make_buf(g->ctx->device, bytes, WGPUBufferUsage_CopyDst | WGPUBufferUsage_MapRead);
    if (!stg) return 0;
    WGPUCommandEncoder enc = wgpuDeviceCreateCommandEncoder(g->ctx->device, NULL);
    int k = 0;
    for (int i = 0; i < 512; i++) {
        uint32_t rpid = rpids[i];
        if (rpid > 0u && rpid < TMV_POOL_CAP_GPU) {
            uint64_t dst = (uint64_t)k * 288ull;
            wgpuCommandEncoderCopyBufferToBuffer(enc, g->pool_hdr_buf,  (uint64_t)rpid * 32ull,  stg, dst,        32ull);
            wgpuCommandEncoderCopyBufferToBuffer(enc, g->pool_cell_buf, (uint64_t)rpid * 256ull, stg, dst + 32ull, 256ull);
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
        if (g->bg_comp)          wgpuBindGroupRelease(g->bg_comp);
        if (g->p_comp_fluid)     wgpuComputePipelineRelease(g->p_comp_fluid);
        if (g->pl_comp)          wgpuPipelineLayoutRelease(g->pl_comp);
        if (g->bgl_comp)         wgpuBindGroupLayoutRelease(g->bgl_comp);
        if (g->comp_uni_buf)     wgpuBufferRelease(g->comp_uni_buf);
        if (g->active_brick_buf) wgpuBufferRelease(g->active_brick_buf);
        if (g->parcel_cells_buf) wgpuBufferRelease(g->parcel_cells_buf);
        if (g->bg_ren)           wgpuBindGroupRelease(g->bg_ren);
        if (g->p_render)         wgpuRenderPipelineRelease(g->p_render);
        if (g->pl_ren)           wgpuPipelineLayoutRelease(g->pl_ren);
        if (g->bgl_ren)          wgpuBindGroupLayoutRelease(g->bgl_ren);
        if (g->uni_buf)          wgpuBufferRelease(g->uni_buf);
        if (g->tlas_buf)         wgpuBufferRelease(g->tlas_buf);
        if (g->mlas_buf)         wgpuBufferRelease(g->mlas_buf);
        if (g->blas_topo_buf)    wgpuBufferRelease(g->blas_topo_buf);
        if (g->pool_hdr_buf)     wgpuBufferRelease(g->pool_hdr_buf);
        if (g->pool_cell_buf)    wgpuBufferRelease(g->pool_cell_buf);
        if (g->cwbvh_buf)        wgpuBufferRelease(g->cwbvh_buf);
        if (g->dag_buf)          wgpuBufferRelease(g->dag_buf);
        free(g);
    }
    if (ctx) {
        if (ctx->queue)    wgpuQueueRelease(ctx->queue);
        if (ctx->device)   wgpuDeviceRelease(ctx->device);
        if (ctx->adapter)  wgpuAdapterRelease(ctx->adapter);
        if (ctx->instance) wgpuInstanceRelease(ctx->instance);
        free(ctx);
    }
}
#endif

#endif /* TMBLAS_VOXELS_WGPU_H */
