/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee_plus
 */

#include <string>

#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_vector.hh"

#include "BKE_attribute.hh"

#include "DNA_pointcloud_types.h"

#include "eevee_plus_gaussian.hh"
#include "eevee_plus_instance.hh"

namespace blender::eevee_plus {

/* -------------------------------------------------------------------- */
/** \name Gaussian Splatting
 * \{ */

/* Number of SH rest coefficients present for a given degree. */
static int sh_rest_count_get(int degree)
{
  switch (degree) {
    case 1:
      return 3;
    case 2:
      return 8;
    case 3:
      return 15;
    default:
      return 0;
  }
}

bool GaussianSplatModule::pack_object(GaussianSplatObject &object, const ObjectRef &ob_ref)
{
  const PointCloud &pointcloud = DRW_object_get_data_for_drawing<const PointCloud>(*ob_ref.object);
  const int count = pointcloud.totpoint;
  if (count == 0) {
    return false;
  }

  const bke::AttributeAccessor attributes = pointcloud.attributes();
  const Span<float3> positions = pointcloud.positions();

  /* The `gs_*` attributes are the input contract with the importer. Missing any of the mandatory
   * ones means this is not a splat cloud, so the caller falls back to the regular material path. */
  const bke::AttributeReader<float3> scales = attributes.lookup<float3>("gs_scale",
                                                                        bke::AttrDomain::Point);
  const bke::AttributeReader<math::Quaternion> rotations =
      attributes.lookup<math::Quaternion>("gs_rot", bke::AttrDomain::Point);
  const bke::AttributeReader<float> opacities = attributes.lookup<float>("gs_opacity",
                                                                         bke::AttrDomain::Point);
  const bke::AttributeReader<float3> sh0s = attributes.lookup<float3>("gs_sh0",
                                                                      bke::AttrDomain::Point);
  if (!scales || !rotations || !opacities || !sh0s) {
    return false;
  }

  const VArraySpan<float3> scale_span(scales.varray);
  const VArraySpan<math::Quaternion> rotation_span(rotations.varray);
  const VArraySpan<float> opacity_span(opacities.varray);
  const VArraySpan<float3> sh0_span(sh0s.varray);

  /* Detect the highest spherical harmonics degree present. Missing rest coefficients simply lowers
   * the degree (degree 0/1/2 are all valid). */
  int sh_degree = 0;
  if (attributes.contains("gs_sh1")) {
    sh_degree = 1;
  }
  if (attributes.contains("gs_sh4")) {
    sh_degree = 2;
  }
  if (attributes.contains("gs_sh9")) {
    sh_degree = 3;
  }

  const float4x4 object_to_world = ob_ref.object_to_world();
  /* Linear part of the object matrix. Applied to the local covariance so the shader receives the
   * world-space covariance directly. */
  const float3x3 linear = float3x3(object_to_world);

  object.splats.resize(count);
  /* The sort output payload. Written by the GPU radix sort each time it runs; no CPU init needed. */
  object.sorted_index.resize(count);
  object.splat_count = count;
  object.block_count = (count + GAUSSIAN_SORT_GROUP_SIZE - 1) / GAUSSIAN_SORT_GROUP_SIZE;
  object.sh_degree = sh_degree;

  for (const int i : IndexRange(count)) {
    const float3 position_world = math::transform_point(object_to_world, positions[i]);

    /* Sigma_local = R * S^2 * R^T with `M = linear * R * S`, then Sigma_world = M * M^T. */
    const float3x3 rot = math::from_rotation<float3x3>(math::normalize(rotation_span[i]));
    const float3x3 scale = math::from_scale<float3x3>(scale_span[i]);
    const float3x3 m = linear * rot * scale;
    const float3x3 sigma = m * math::transpose(m);

    GaussianSplat &splat = object.splats[i];
    splat.position_opacity = float4(position_world, opacity_span[i]);
    /* Symmetric covariance: (xx, xy, xz, yy) and (yz, zz). */
    splat.cov_a = float4(sigma[0][0], sigma[1][0], sigma[2][0], sigma[1][1]);
    splat.cov_b = float4(sigma[2][1], sigma[2][2], 0.0f, 0.0f);
    splat.sh0 = float4(sh0_span[i], 0.0f);
  }

  /* SH rest coefficients. Uses a fixed stride of #GAUSSIAN_SH_COEFS_MAX per splat to keep the
   * shader indexing simple; unused coefficients for degree < 3 are left as zero.
   * NOTE(perf): this wastes some memory for low degrees, acceptable for the MVP. */
  if (sh_degree > 0) {
    const int coef_count = sh_rest_count_get(sh_degree);
    object.sh_rest.resize(count * GAUSSIAN_SH_COEFS_MAX);
    for (const int j : IndexRange(count * GAUSSIAN_SH_COEFS_MAX)) {
      object.sh_rest[j] = float4(0.0f);
    }
    for (const int coef : IndexRange(coef_count)) {
      const std::string name = "gs_sh" + std::to_string(coef + 1);
      const bke::AttributeReader<float3> reader = attributes.lookup<float3>(name,
                                                                            bke::AttrDomain::Point);
      if (!reader) {
        continue;
      }
      const VArraySpan<float3> span(reader.varray);
      for (const int i : IndexRange(count)) {
        object.sh_rest[i * GAUSSIAN_SH_COEFS_MAX + coef] = float4(span[i], 0.0f);
      }
    }
    object.sh_rest.push_update();
  }

  object.splats.push_update();
  /* `sorted_index` is filled by the GPU sort, so it is only allocated here, never uploaded. */

  return true;
}

void GaussianSplatModule::begin_sync()
{
  const SceneEEVEEPlus &sce_eevee = inst_.scene->eevee_plus;
  /* A huge factor effectively disables the projected-size cull. The frustum and behind-camera culls
   * in the keygen stay unconditional. */
  max_size_factor_ = (sce_eevee.gaussian_flag & GAUSSIAN_SPLATS_SIZE_CULL) ?
                         clamp_f(sce_eevee.gaussian_max_splat_size, 0.01f, 1.0f) :
                         1.0e9f;

  for (std::unique_ptr<GaussianSplatObject> &object : splat_map_.values()) {
    object->used = false;
  }
}

bool GaussianSplatModule::object_sync(const ObjectRef &ob_ref, const ObjectHandle &ob_handle)
{
  const PointCloud &pointcloud = DRW_object_get_data_for_drawing<const PointCloud>(*ob_ref.object);
  if ((pointcloud.flag & PT_GAUSSIAN_SPLAT) == 0) {
    return false;
  }

  const ObjectKey key(ob_ref);
  std::unique_ptr<GaussianSplatObject> &object_ptr = splat_map_.lookup_or_add_cb(
      key, []() { return std::make_unique<GaussianSplatObject>(); });
  GaussianSplatObject &object = *object_ptr;
  object.used = true;

  if (ob_handle.recalc != 0 || !object.initialized) {
    if (!pack_object(object, ob_ref)) {
      /* Flagged as a splat cloud but missing the mandatory `gs_*` attributes. Drop it and let the
       * caller render it through the normal point-cloud path. */
      splat_map_.remove(key);
      return false;
    }
    object.initialized = true;
    /* Positions changed: force a re-sort on the next render. */
    needs_first_sort_ = true;
  }

  return true;
}

void GaussianSplatModule::end_sync()
{
  /* Prune objects that were not synced this frame. */
  auto it_end = splat_map_.items().end();
  for (auto it = splat_map_.items().begin(); it != it_end; ++it) {
    if (!(*it).value->used) {
      splat_map_.remove(it);
    }
  }

  active_object_count_ = 0;
  int max_splat_count = 0;
  int max_block_count = 0;

  splat_ps_.init();
  /* No depth write: splats are transparent and blended over the opaque scene, but still depth
   * tested against it (read-only). BLEND_TRANSPARENCY matches EEVEE's forward transparent pass so
   * the combined buffer alpha (transmittance) stays correct: the fragment outputs premultiplied
   * radiance and `(1 - alpha)` transmittance (see `eevee_plus_gaussian.bsl.hh`).
   * `film.depth.test_state` accounts for reverse-Z. */
  splat_ps_.state_set(DRW_STATE_WRITE_COLOR | DRW_STATE_BLEND_TRANSPARENCY |
                      DRW_STATE_CLIP_CONTROL_UNIT_RANGE | inst_.film.depth.test_state);
  splat_ps_.shader_set(inst_.shaders.static_shader_get(GAUSSIAN_SPLAT));
  splat_ps_.push_constant("viewport_size", &viewport_size_);

  for (std::unique_ptr<GaussianSplatObject> &object_ptr : splat_map_.values()) {
    GaussianSplatObject &object = *object_ptr;
    if (object.splat_count == 0) {
      continue;
    }
    /* One indirect draw per object. The vertex shader derives the splat index from `vertex_id / 6`
     * and the quad corner from `vertex_id % 6`; the keygen-filled command limits the draw to
     * `6 * survivor_count` vertices, so only the (sorted, non-culled) survivors are rendered. */
    PassSimple::Sub &sub = splat_ps_.sub("SplatObject");
    sub.bind_ssbo("splat_buf", &object.splats);
    sub.bind_ssbo("sorted_index_buf", &object.sorted_index);
    sub.bind_ssbo("sh_rest_buf", &object.sh_rest);
    sub.push_constant("splat_count", object.splat_count);
    /* Clamp the SH degree present on the object to the scene's maximum (lower = cheaper, flatter
     * view-dependent color). */
    sub.push_constant("sh_degree",
                      min_ii(object.sh_degree, inst_.scene->eevee_plus.gaussian_sh_degree));
    sub.draw_procedural_indirect(GPU_PRIM_TRIS, object.draw_command);
    active_object_count_++;
    max_splat_count = max_ii(max_splat_count, object.splat_count);
    max_block_count = max_ii(max_block_count, object.block_count);
  }

  /* Build the GPU radix sort pass. Scratch buffers are shared across objects (their sorts run
   * sequentially with storage barriers between) and sized to the largest object. */
  sort_ps_.init();
  if (active_object_count_ > 0) {
    sort_keys_ping_.resize(max_splat_count);
    sort_keys_pong_.resize(max_splat_count);
    sort_payload_pong_.resize(max_splat_count);
    sort_block_hist_.resize(int64_t(max_block_count) * GAUSSIAN_RADIX_BINS);

    for (std::unique_ptr<GaussianSplatObject> &object_ptr : splat_map_.values()) {
      GaussianSplatObject &object = *object_ptr;
      if (object.splat_count == 0) {
        continue;
      }
      sort_sync_object(object);
    }
  }
}

void GaussianSplatModule::sort_sync_object(GaussianSplatObject &object)
{
  const int count = object.splat_count;
  const int blocks = object.block_count;

  /* Keygen: view-depth keys into `keys_ping`, identity payload into `sorted_index`. The camera is
   * read from the `draw::View` resource table (auto-bound at submit), so no per-frame push. */
  {
    PassSimple::Sub &sub = sort_ps_.sub("Keygen");
    sub.shader_set(inst_.shaders.static_shader_get(GAUSSIAN_SORT_KEYGEN));
    sub.bind_ssbo("splat_buf", &object.splats);
    sub.bind_ssbo("keys_out", &sort_keys_ping_);
    sub.bind_ssbo("payload_out", &object.sorted_index);
    sub.bind_ssbo("draw_command", &object.draw_command);
    sub.push_constant("splat_count", count);
    sub.push_constant("viewport_size", &viewport_size_);
    sub.push_constant("max_size_factor", &max_size_factor_);
    sub.dispatch(int3(blocks, 1, 1));
    sub.barrier(GPU_BARRIER_SHADER_STORAGE);
  }

  /* Ping-pong the key and payload buffers each digit pass. Keygen wrote into (`keys_ping`,
   * `sorted_index`), so even passes read those and odd passes read the alternates; with
   * #GAUSSIAN_RADIX_PASSES (even) the final payload lands back in `sorted_index`, which the draw
   * reads. Selection is done with references bound via `&` (the wrappers overload `operator&` to
   * the `gpu::StorageBuf **` that `bind_ssbo` expects; taking a plain C++ pointer would give the
   * wrong type). `GaussianIndexBuf` and `GaussianSortBuf` alias the same buffer type, so the
   * object's index buffer can take part in the ping-pong. */
  for (int pass_index = 0; pass_index < GAUSSIAN_RADIX_PASSES; pass_index++) {
    const int shift = pass_index * GAUSSIAN_RADIX_BITS;
    const bool odd = (pass_index & 1) != 0;

    GaussianSortBuf &keys_in = odd ? sort_keys_pong_ : sort_keys_ping_;
    GaussianSortBuf &keys_out = odd ? sort_keys_ping_ : sort_keys_pong_;
    GaussianSortBuf &payload_in = odd ? sort_payload_pong_ : object.sorted_index;
    GaussianSortBuf &payload_out = odd ? object.sorted_index : sort_payload_pong_;

    {
      PassSimple::Sub &sub = sort_ps_.sub("Histogram");
      sub.shader_set(inst_.shaders.static_shader_get(GAUSSIAN_SORT_HISTOGRAM));
      sub.bind_ssbo("keys_in", &keys_in);
      sub.bind_ssbo("block_hist", &sort_block_hist_);
      sub.push_constant("splat_count", count);
      sub.push_constant("shift", shift);
      sub.dispatch(int3(blocks, 1, 1));
      sub.barrier(GPU_BARRIER_SHADER_STORAGE);
    }
    {
      PassSimple::Sub &sub = sort_ps_.sub("Scan");
      sub.shader_set(inst_.shaders.static_shader_get(GAUSSIAN_SORT_SCAN));
      sub.bind_ssbo("block_hist", &sort_block_hist_);
      sub.bind_ssbo("digit_offset", &sort_digit_offset_);
      sub.push_constant("num_blocks", blocks);
      sub.dispatch(int3(1, 1, 1));
      sub.barrier(GPU_BARRIER_SHADER_STORAGE);
    }
    {
      PassSimple::Sub &sub = sort_ps_.sub("Scatter");
      sub.shader_set(inst_.shaders.static_shader_get(GAUSSIAN_SORT_SCATTER));
      sub.bind_ssbo("keys_in", &keys_in);
      sub.bind_ssbo("payload_in", &payload_in);
      sub.bind_ssbo("block_hist", &sort_block_hist_);
      sub.bind_ssbo("digit_offset", &sort_digit_offset_);
      sub.bind_ssbo("keys_out", &keys_out);
      sub.bind_ssbo("payload_out", &payload_out);
      sub.push_constant("splat_count", count);
      sub.push_constant("shift", shift);
      sub.dispatch(int3(blocks, 1, 1));
      sub.barrier(GPU_BARRIER_SHADER_STORAGE);
    }
  }
}

void GaussianSplatModule::render(View &view, Framebuffer &fb)
{
  if (active_object_count_ == 0) {
    return;
  }

  viewport_size_ = float2(inst_.film.render_extent_get());

  const float3 view_position = view.location();
  const float3 view_forward = view.forward();

  /* Re-sort when the camera moved/rotated enough to change the back-to-front order, when the render
   * extent changed (the projected-size cull is in pixels, so it depends on the viewport), or when an
   * object was (re)packed this frame (`needs_first_sort_`). The sorted indices + cull result persist
   * in VRAM between frames, so an unchanged view/extent can reuse them. */
  constexpr float position_eps = 1e-6f;
  constexpr float forward_eps = 1e-8f;
  const bool view_changed = needs_first_sort_ ||
                            math::length_squared(view_position - last_sort_position_) >
                                position_eps ||
                            math::length_squared(view_forward - last_sort_forward_) > forward_eps ||
                            viewport_size_ != last_sort_extent_ ||
                            max_size_factor_ != last_max_size_factor_;

  if (view_changed) {
    /* Reset each object's indirect draw command; keygen re-accumulates `vertex_len` from the
     * surviving splats. When the view is unchanged the previous frame's command + sorted indices
     * are reused as-is, so the clear must only happen alongside the re-sort. */
    for (std::unique_ptr<GaussianSplatObject> &object_ptr : splat_map_.values()) {
      if (object_ptr->splat_count != 0) {
        object_ptr->draw_command.clear_to_zero();
      }
    }
    /* Runs keygen (cull + key) + radix sort for every object into their `sorted_index` buffers,
     * entirely on the GPU. The final storage barrier makes the result visible to the draw; the
     * indirect command-buffer barrier is inserted automatically by the GPU backend. */
    inst_.manager->submit(sort_ps_, view);
    last_sort_position_ = view_position;
    last_sort_forward_ = view_forward;
    last_sort_extent_ = viewport_size_;
    last_max_size_factor_ = max_size_factor_;
    needs_first_sort_ = false;
  }

  fb.bind();
  inst_.manager->submit(splat_ps_, view);
}

/** \} */

}  // namespace blender::eevee_plus
