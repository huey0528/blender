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
#include "eevee_plus_shadow.hh"
#include "eevee_plus_sync.hh"

namespace blender::eevee_plus {

using namespace draw;

class Instance;

/* -------------------------------------------------------------------- */
/** \name Gaussian Splatting
 * \{ */

/* Default lengths are chosen so `sizeof(T) * len` is a multiple of 16 bytes (buffer alignment). */
using GaussianSplatBuf = draw::StorageArrayBuffer<GaussianSplat, 1>;
using GaussianAuxBuf = draw::StorageArrayBuffer<GaussianSplatAux, 1>;
/** Relit radiance, one `float4` per splat. Written by the relight pass, read by the draw. */
using GaussianLitColorBuf = draw::StorageArrayBuffer<float4, 1>;
using GaussianShRestBuf = draw::StorageArrayBuffer<float4, 1>;
/** Shadow-casting proxies produced by the voxel aggregation. */
using GaussianShadowProxyBuf = draw::StorageArrayBuffer<GaussianShadowProxy, 1>;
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
  /** Per-splat surface attributes for relighting (normal, AO, albedo, confidence). */
  GaussianAuxBuf aux = {"gaussian_aux"};
  /** Per-splat radiance from the scene lights. Only allocated when relighting is enabled. */
  GaussianLitColorBuf lit_color = {"gaussian_lit_color"};
  /** SH rest coefficients: #GAUSSIAN_SH_COEFS_MAX `float4` per splat. Bound only when degree > 0. */
  GaussianShRestBuf sh_rest = {"gaussian_sh_rest"};
  /** View-sorted splat indices (radix sort payload output, read by the draw). */
  GaussianIndexBuf sorted_index = {"gaussian_sorted_index"};
  /** Indirect draw command; keygen fills `vertex_len` = 6 * survivor count after culling. */
  draw::DrawIndirectBuf draw_command = {"gaussian_draw_command"};
  /** Voxel-aggregated shadow casters, in world space. Empty when shadow casting is off. */
  GaussianShadowProxyBuf shadow_proxies = {"gaussian_shadow_proxies"};
  int shadow_proxy_count = 0;
  /**
   * The same proxies in object space, cached across syncs.
   *
   * The voxel aggregation is the expensive half and is transform independent, so it is kept here
   * and only the (cheap) transform to world space is redone when the object moves. Mirrors how
   * #ao_cache is handled, and matters for the same reason: `object_sync` re-packs on any dependency
   * graph update, transforms included.
   */
  Vector<GaussianShadowProxy> shadow_proxy_cache;
  /** Voxel size and threshold the cache was built with; a change invalidates it. */
  float shadow_proxy_voxel_size = -1.0f;
  float shadow_proxy_quantile = -1.0f;

  /**
   * Per-splat ambient occlusion, cached across syncs.
   *
   * Derived from the neighbourhood density in *object* space, which costs a kd-tree build plus a
   * k-nearest query over every splat. Object space is what makes the cache viable: translating or
   * rotating the object does not change which splats are neighbours, and a uniform scale cancels
   * out because the distances are normalized against their own median. Only a change to the point
   * cloud itself invalidates it.
   */
  Array<float> ao_cache;
  /**
   * Median neighbourhood radius in object space, a by-product of the #ao_cache build.
   *
   * This is the cloud's characteristic sampling distance, and the only cheap measure of the scale
   * at which the capture actually resolves structure. The shadow proxies size their voxels off it;
   * 0 means it could not be measured. Cached with #ao_cache and invalidated with it.
   */
  float splat_spacing = 0.0f;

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
  /** Per-splat lighting evaluation, submitted before the draw. */
  PassSimple relight_ps_ = {"GaussianSplat.Relight"};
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
  /** Per-splat attribute visualization, see #GAUSSIAN_DEBUG_OFF and friends. Read from the
   * `EEVEE_PLUS_GAUSSIAN_DEBUG` environment variable at #begin_sync until the UI lands. */
  int debug_mode_ = GAUSSIAN_DEBUG_OFF;
  /** Blend towards the scene-lit radiance: 0 keeps the baked spherical harmonics (and skips the
   * relight pass entirely), 1 is fully relit. Read from the `EEVEE_PLUS_GAUSSIAN_RELIGHT`
   * environment variable at #begin_sync until the UI lands. */
  float relight_blend_ = 0.0f;
  /** Scales the view-dependent spherical harmonics residual kept as a cheap specular layer.
   * From `EEVEE_PLUS_GAUSSIAN_SPEC`, defaults to 1. */
  float relight_spec_scale_ = 1.0f;
  /** Exponent applied to the ambient occlusion when removing captured shading from the base color.
   * From `EEVEE_PLUS_GAUSSIAN_DELIGHT`. Deliberately a strength, not a toggle: studio-lit captures
   * need almost none while harsh outdoor ones need a lot. */
  float delight_strength_ = 0.5f;
  /** Manual base color corrections, from `EEVEE_PLUS_GAUSSIAN_GAIN` / `_SAT`. */
  float albedo_gain_ = 1.0f;
  float albedo_saturation_ = 1.0f;
  /** Weight of the inferred specular lobe; zero leaves the splats purely diffuse. */
  float specular_weight_ = 0.0f;
  /** Remap applied to the inferred roughness before it reaches the specular closure. */
  float roughness_min_ = 0.1f;
  float roughness_max_ = 1.0f;
  /** Let the splats cast shadows onto the rest of the scene. */
  bool shadow_cast_enabled_ = false;
  /** Fraction of the occupied voxels to discard as too sparse to cast, lowest density first. */
  float shadow_density_quantile_ = 0.5f;
  /** Multiplier on the automatically derived voxel size. Below 1 gives finer shadows for more
   * proxies. */
  float shadow_detail_ = 1.0f;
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

  /**
   * Add the splat shadow-tile tagging dispatches to the shadow module's usage pass.
   *
   * Called by #ShadowModule because the tagging has to happen before the shadow maps are rendered,
   * whereas the splat draw runs at the very end of the view. Lives here so the splat buffers stay
   * private to this module.
   */
  /**
   * Build the pass that writes the splat proxies into the shadow atlas.
   *
   * Submitted by #ShadowModule right after the rasterized casters, since it targets the same atlas.
   */
  void shadow_cast_sync(PassSimple &pass,
                        StorageArrayBuffer<uint, SHADOW_RENDER_MAP_SIZE, true> &render_map_buf,
                        ShadowRenderViewBuf &render_view_buf,
                        Texture &atlas_tx,
                        Framebuffer &render_fb,
                        int view_count,
                        int page_size);

  /** True when the splats should cast shadows and there is something to cast. */
  bool needs_shadow_casting() const
  {
    return shadow_cast_enabled_ && active_object_count_ > 0;
  }

  /**
   * True when splat shadow casting is on, without requiring the draw passes to exist yet.
   *
   * `active_object_count_` is only incremented while the passes are built in #end_sync, so
   * #needs_shadow_casting still reads false during object sync. Callers that run at sync time, such
   * as shadow caster registration, have to ask this instead.
   */
  bool shadow_casting_enabled() const
  {
    return shadow_cast_enabled_;
  }

  void shadow_tag_usage_sync(PassMain &pass,
                             ShadowTileMapDataBuf &tilemaps_buf,
                             ShadowTileDataBuf &tiles_buf,
                             int directional_level);

  /**
   * Edge length of the aggregation voxels, in object space.
   *
   * Derived from the cloud's own measured sampling distance, so the proxies track the scale of the
   * structures the capture resolved rather than the scale of its bounding box. The user-facing
   * detail multiplier rides on top.
   */
  float shadow_voxel_size_get(const GaussianSplatObject &object,
                              const PointCloud &pointcloud) const;

  /** True when at least one splat object will be relit, i.e. when tagging is worth doing. */
  bool needs_shadow_tagging() const
  {
    return relight_blend_ > 0.0f && active_object_count_ > 0;
  }

 private:
  /** Fill the GPU buffers of `object` from the point-cloud attributes. */
  bool pack_object(GaussianSplatObject &object, const ObjectRef &ob_ref);
  /** Rebuild `object`'s shadow proxies if the scene-level settings that shape them changed. */
  void shadow_proxies_sync(GaussianSplatObject &object, const ObjectRef &ob_ref);
  /** Append one object's keygen + radix sort dispatches to `sort_ps_`. */
  void sort_sync_object(GaussianSplatObject &object);
};

/** \} */

}  // namespace blender::eevee_plus
