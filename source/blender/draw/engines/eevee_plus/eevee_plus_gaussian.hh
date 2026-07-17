/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee_plus
 *
 * 3D Gaussian Splatting rendering.
 *
 * Point-cloud objects flagged with #PT_GAUSSIAN_SPLAT and carrying the `gs_*` attributes are
 * rendered as view-aligned, alpha-blended elliptical gaussians following the global-sort +
 * procedural-quad + hardware-blending approach (aras-p UnityGaussianSplatting style).
 *
 * Per object we bake, at sync time, the world-space center, opacity, the 6 unique coefficients of
 * the world-space 3D covariance and the DC (plus optional rest) spherical harmonics coefficients
 * into SSBOs. Each frame, if the view changed, the splats of every object are sorted back-to-front
 * on the CPU and their indices uploaded, then a single procedural draw per object expands 6
 * vertices per splat and blends premultiplied color into the combined buffer.
 */

#pragma once

#include <memory>

#include "BLI_map.hh"
#include "BLI_math_vector_types.hh"
#include "BLI_vector.hh"

#include "DRW_gpu_wrapper.hh"
#include "DRW_render.hh"

#include "draw_handle.hh"
#include "draw_pass.hh"

#include "eevee_plus_gaussian_shared.hh"
#include "eevee_plus_sync.hh"

namespace blender::eevee_plus {

using namespace draw;

class Instance;

/* -------------------------------------------------------------------- */
/** \name Gaussian Splatting
 * \{ */

/* Default lengths are chosen so `sizeof(T) * len` is a multiple of 16 bytes (buffer alignment). */
using GaussianSplatBuf = draw::StorageArrayBuffer<GaussianSplat, 1>;
using GaussianShRestBuf = draw::StorageArrayBuffer<float4, 1>;
using GaussianIndexBuf = draw::StorageArrayBuffer<uint32_t, 4>;
/** Scratch buffers for the GPU radix sort (keys, ping-pong payload, per-block histograms). */
using GaussianSortBuf = draw::StorageArrayBuffer<uint32_t, 4>;
using GaussianSortOffsetBuf = draw::StorageArrayBuffer<uint32_t, GAUSSIAN_RADIX_BINS>;

/**
 * GPU data for a single splat point-cloud object.
 * Stored by value behind a `unique_ptr` because the underlying storage buffers are non-movable.
 */
struct GaussianSplatObject {
  /** Packed per-splat data (world position, opacity, covariance, DC SH). */
  GaussianSplatBuf splats = {"gaussian_splats"};
  /** SH rest coefficients: #GAUSSIAN_SH_COEFS_MAX `float4` per splat. Bound only when degree > 0. */
  GaussianShRestBuf sh_rest = {"gaussian_sh_rest"};
  /** View-sorted splat indices (radix sort payload output, read by the draw). */
  GaussianIndexBuf sorted_index = {"gaussian_sorted_index"};
  /** Indirect draw command; keygen fills `vertex_len` = 6 * survivor count after culling. */
  draw::DrawIndirectBuf draw_command = {"gaussian_draw_command"};

  int splat_count = 0;
  /** Number of radix work-groups = `ceil(splat_count / GAUSSIAN_SORT_GROUP_SIZE)`. */
  int block_count = 0;
  /** Spherical harmonics degree actually present (0..3). */
  int sh_degree = 0;

  bool initialized = false;
  bool used = false;
};

/**
 * The gaussian splatting module. Member of #Instance by value like the other modules.
 */
class GaussianSplatModule {
 private:
  Instance &inst_;

  /** Per-object splat data, keyed like the other object maps. */
  Map<ObjectKey, std::unique_ptr<GaussianSplatObject>> splat_map_;

  /** One procedural draw per object, rebuilt at #end_sync. */
  PassSimple splat_ps_ = {"GaussianSplat"};
  /** GPU radix sort (keygen + per-digit histogram/scan/scatter), rebuilt at #end_sync. */
  PassSimple sort_ps_ = {"GaussianSplat.Sort"};

  /** Sort scratch, shared across objects and sized to the largest object (sorts run serially). */
  GaussianSortBuf sort_keys_ping_ = {"gaussian_sort_keys_ping"};
  GaussianSortBuf sort_keys_pong_ = {"gaussian_sort_keys_pong"};
  GaussianSortBuf sort_payload_pong_ = {"gaussian_sort_payload_pong"};
  GaussianSortBuf sort_block_hist_ = {"gaussian_sort_block_hist"};
  GaussianSortOffsetBuf sort_digit_offset_ = {"gaussian_sort_digit_offset"};

  /** Total number of splat objects with a non-zero splat count after the last sync. */
  int active_object_count_ = 0;

  /** View origin / forward / render extent at the last sort. Used to detect when a re-sort (and
   * hence a re-cull, which also depends on the projected pixel size) is needed. */
  float3 last_sort_position_ = float3(0.0f);
  float3 last_sort_forward_ = float3(0.0f);
  float2 last_sort_extent_ = float2(0.0f);
  /** Projected-size cull factor at the last sort. A change re-triggers the cull (and re-sort) even
   * when the view is unchanged, so adjusting the setting takes effect immediately. */
  float last_max_size_factor_ = -1.0f;
  bool needs_first_sort_ = true;

  /** Render-buffer resolution in pixels. Pushed to the shader, refreshed at #render. */
  float2 viewport_size_ = float2(0.0f);
  /** Projected-size cull factor (fraction of the smaller viewport dimension). Refreshed from the
   * scene's Gaussian Splatting settings each #begin_sync and pushed to the keygen; a huge value
   * disables the cull. Initialized to the DNA default (#SceneEEVEEPlus::gaussian_max_splat_size)
   * until the first sync overwrites it. */
  float max_size_factor_ = 0.5f;

 public:
  GaussianSplatModule(Instance &inst) : inst_(inst) {};
  ~GaussianSplatModule() {};

  void begin_sync();
  /**
   * Detect and (re)pack a splat point-cloud. Returns true if `ob_ref` was handled as a splat cloud
   * (the caller should then skip the regular point-cloud material path).
   */
  bool object_sync(const ObjectRef &ob_ref, const ObjectHandle &ob_handle);
  void end_sync();

  /** Sort (if needed) and draw all splat objects into `fb`. */
  void render(View &view, Framebuffer &fb);

 private:
  /** Fill the GPU buffers of `object` from the point-cloud attributes. */
  bool pack_object(GaussianSplatObject &object, const ObjectRef &ob_ref);
  /** Append one object's keygen + radix sort dispatches to `sort_ps_`. */
  void sort_sync_object(GaussianSplatObject &object);
};

/** \} */

}  // namespace blender::eevee_plus
