/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/** \file
 * \ingroup eevee_plus
 */

#include <algorithm>
#include <cstdlib>
#include <string>

#include "BLI_path_utils.hh"

#include "BLI_kdtree.hh"
#include "BLI_math_matrix.hh"
#include "BLI_math_quaternion.hh"
#include "BLI_math_vector.hh"
#include "BLI_task.hh"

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

/**
 * Derive the per-splat surface attributes used for relighting.
 *
 * \param m: The world-space ellipsoid matrix `linear * rotation * scale`. Column `k` is the k-th
 * principal axis scaled by its world-space radius, so `length(m[k])` orders the axes directly.
 * \param sh0: Raw DC spherical harmonics coefficient.
 *
 * The normal is the shortest principal axis: a gaussian that is flat along one axis approximates a
 * surface patch whose normal is that axis. The sign is left as-is here; it is ambiguous by
 * construction and resolved at shading time (see the relight pass).
 *
 * NOTE: Column `k` of `m` is only a true eigenvector of the covariance when the object matrix
 * linear part is orthogonal (rigid transform or uniform scale), which is the common case. Under
 * shear or non-uniform object scale the axes are no longer orthogonal and both the normal and the
 * flatness are approximations.
 */
static GaussianSplatAux splat_aux_get(const float3x3 &m, const float3 &sh0, const float ao)
{
  /* Spherical harmonics band 0 normalization factor, matching the shader constant. */
  constexpr float sh_c0 = 0.28209479177387814f;

  float extent[3];
  for (const int k : IndexRange(3)) {
    extent[k] = math::length(m[k]);
  }

  /* Sort the three axes by world-space radius. Only 3 elements, so an explicit ordering beats a
   * generic sort. */
  int shortest = 0, middle = 1;
  if (extent[1] < extent[shortest]) {
    shortest = 1;
    middle = 0;
  }
  if (extent[2] < extent[shortest]) {
    middle = shortest;
    shortest = 2;
  }
  else if (extent[2] < extent[middle]) {
    middle = 2;
  }

  GaussianSplatAux aux;

  const float3 normal = math::normalize(m[shortest]);
  /* Flatness in [0..1]: 1 when the splat is a thin disc (shortest axis is a meaningful normal),
   * 0 when it is isotropic (the shortest axis is just noise). */
  const float confidence = (extent[middle] > 1e-12f) ?
                               (1.0f - extent[shortest] / extent[middle]) :
                               0.0f;
  aux.normal_ao = float4(normal, ao);

  /* Base color from the DC term, in the same display space as the shader's spherical harmonics
   * evaluation (which converts to linear at the end). Stored with the captured lighting still
   * baked in; delighting happens in the relight pass so that tweaking its strength does not
   * require re-running the neighbourhood search. */
  const float3 albedo = math::max(sh_c0 * sh0 + 0.5f, float3(0.0f));
  aux.albedo_confidence = float4(albedo, math::clamp(confidence, 0.0f, 1.0f));
  /* Filled in by the caller once the spherical harmonics rest coefficients are available. */
  aux.material = float4(1.0f, 0.0f, 0.0f, 0.0f);

  return aux;
}

/**
 * Estimate ambient occlusion from the local point density.
 *
 * A splat sitting in a crevice has many neighbours close by, one on an exposed surface has few, so
 * the mean distance to the `k` nearest neighbours is a cheap proxy for openness. The distances are
 * normalized against the cloud's own median so the result is independent of the capture scale, then
 * remapped so the median density lands near mid-occlusion.
 *
 * Runs in object space: neighbourhood relations are unaffected by the object transform, and the
 * median normalization cancels a uniform scale, which lets the caller cache the result.
 *
 * This is the cheapest of the approaches considered. Handing the job to EEVEE's own ambient
 * occlusion is not an option: the splat pass does not write depth, so screen-space occlusion never
 * sees the splats at all.
 *
 * \param r_ao: Filled with one value in [0..1] per splat, 1 meaning fully open.
 * \return The median neighbourhood radius, in object space, or 0 when there were too few points to
 * measure one. This is the cloud's characteristic sampling distance; the shadow proxies size their
 * voxels off it (see #GaussianSplatModule::shadow_voxel_size_get).
 */
static float splat_ao_compute(const Span<float3> positions_world, MutableSpan<float> r_ao)
{
  const int count = positions_world.size();
  /* Enough neighbours to be robust against a single stray point, few enough to stay cheap. */
  constexpr int neighbour_count = 8;
  if (count <= neighbour_count) {
    r_ao.fill(1.0f);
    return 0.0f;
  }

  KDTree<float3> *tree = kdtree_new<float3>(count);
  for (const int i : IndexRange(count)) {
    kdtree_insert(tree, i, positions_world[i]);
  }
  kdtree_balance(tree);

  /* Mean distance to the k nearest neighbours, per splat. */
  Array<float> mean_dist(count);
  threading::parallel_for(IndexRange(count), 4096, [&](const IndexRange range) {
    /* +1 because the query returns the splat itself as the first hit. */
    KDTreeNearest<float3> nearest[neighbour_count + 1];
    for (const int i : range) {
      const int found = kdtree_find_nearest_n(tree, positions_world[i], nearest, neighbour_count + 1);
      float sum = 0.0f;
      int used = 0;
      for (const int n : IndexRange(found)) {
        if (nearest[n].index == i) {
          continue;
        }
        sum += nearest[n].dist;
        used++;
      }
      mean_dist[i] = (used > 0) ? (sum / used) : 0.0f;
    }
  });

  kdtree_free(tree);

  /* Median as the reference scale: robust to the sparse outliers common in captured clouds, which
   * would wreck a mean-based normalization. */
  Array<float> sorted(count);
  std::copy(mean_dist.begin(), mean_dist.end(), sorted.begin());
  std::nth_element(sorted.begin(), sorted.begin() + count / 2, sorted.end());
  const float median = sorted[count / 2];
  if (median <= 1e-12f) {
    r_ao.fill(1.0f);
    return 0.0f;
  }

  threading::parallel_for(IndexRange(count), 8192, [&](const IndexRange range) {
    for (const int i : range) {
      /* Denser than the median -> more occluded. Mapped through `x / (x + k)` rather than a scaled
       * clamp: it approaches 1 asymptotically instead of hitting it, so the open regions keep some
       * spread instead of all flattening onto the same value. `k = 0.5` puts the median cloud
       * density around 0.67, leaving room both for crevices and for exposed fringes. */
      const float relative = mean_dist[i] / median;
      r_ao[i] = relative / (relative + 0.5f);
    }
  });

  return median;
}

/**
 * Aggregate splats into voxels and keep the densest ones as casters.
 *
 * Shadow maps store a single depth per texel, so a caster is necessarily binary: it either occludes
 * or it does not. Splats are not: a captured surface is typically built from many overlapping,
 * individually transparent splats. Thresholding them one by one therefore answers the wrong
 * question; aggregating per voxel answers the right one, "is this piece of space solid enough to
 * cast".
 *
 * The density measure is the opacity sum over the voxel, and the threshold is a *quantile* of that
 * sum over the whole cloud rather than an absolute value.
 *
 * The obvious measure, accumulated coverage `1 - prod(1 - opacity)`, does not work at capture
 * scale. It saturates: on a 2.9M splat scan, half the occupied voxels land on exactly 1.0 and three
 * quarters above 0.999, so the threshold has no discriminating power anywhere in its useful range
 * and "occupied" collapses into "opaque" -- which turns the whole captured volume into a solid
 * block that shadows everything, itself included. The opacity sum on the same data spans 0.06 to
 * 2700, so quantiles over it separate real surfaces from thin haze and stray floaters.
 *
 * \param voxel_size: Edge length in object space. Meant to track the world size of a shadow map
 * texel: finer than that spends work the shadow map cannot represent.
 * \param density_quantile: Fraction of the occupied voxels to discard, lowest density first. 0
 * keeps every voxel that holds a splat, 0.9 keeps only the densest tenth.
 * \param r_proxies: One proxy per solid voxel, in object space.
 */
static void splat_shadow_proxies_compute(const Span<float3> positions,
                                         const Span<float> opacities,
                                         const float voxel_size,
                                         const float density_quantile,
                                         Vector<GaussianShadowProxy> &r_proxies)
{
  r_proxies.clear();
  if (positions.is_empty() || voxel_size <= 0.0f) {
    return;
  }

  struct VoxelAccum {
    /* Opacity-weighted position sum, so the proxy sits where the solid part is. */
    float3 weighted_position = float3(0.0f);
    /* Opacity-weighted second moments, `sum(w * P * P)`. Diagonal then off-diagonal (xy, xz, yz).
     * With the centroid they give the covariance the proxy ellipsoid is fitted to. */
    float3 weighted_moment_diag = float3(0.0f);
    float3 weighted_moment_off = float3(0.0f);
    /* Opacity sum, used both as the centroid weight and as the density measure. */
    float weight = 0.0f;
  };

  const float inv_voxel_size = 1.0f / voxel_size;
  Map<int3, VoxelAccum> voxels;
  /* Captured clouds are mostly surfaces, so the occupied voxel count lands far below the splat
   * count; this only avoids the early rehashes. */
  voxels.reserve(positions.size() / 16);

  for (const int i : positions.index_range()) {
    const float3 &P = positions[i];
    const int3 key = int3(math::floor(P * inv_voxel_size));
    const float opacity = math::clamp(opacities[i], 0.0f, 1.0f);

    VoxelAccum &accum = voxels.lookup_or_add_default(key);
    accum.weighted_position += P * opacity;
    accum.weighted_moment_diag += P * P * opacity;
    accum.weighted_moment_off += float3(P.x * P.y, P.x * P.z, P.y * P.z) * opacity;
    accum.weight += opacity;
  }

  /* Density cut, expressed as a quantile of the opacity sum. Absolute thresholds do not transfer
   * between captures: the same physical wall lands anywhere from a weight of 2 to 2000 depending on
   * how densely the cloud was reconstructed. Ranking within the cloud is scale free. */
  float weight_cutoff = 0.0f;
  if (density_quantile > 0.0f) {
    Vector<float> weights;
    weights.reserve(voxels.size());
    for (const auto item : voxels.items()) {
      weights.append(item.value.weight);
    }
    const int cut = math::clamp(
        int(density_quantile * (weights.size() - 1)), 0, int(weights.size()) - 1);
    std::nth_element(weights.begin(), weights.begin() + cut, weights.end());
    weight_cutoff = weights[cut];
  }

  /* How many standard deviations out the ellipsoid's surface sits.
   *
   * Two covers the bulk of a voxel's splats and leaves adjacent proxies overlapping along the
   * captured surface, so the cast sheet has no pinholes. Larger reintroduces the fat-sphere problem
   * this fit exists to avoid; smaller starts letting light through between proxies. */
  constexpr float sigmas = 3.0f;
  /* Floor on every axis, as a fraction of the voxel.
   *
   * A voxel sitting on a flat wall has almost no spread along the normal, and one holding a handful
   * of near-coincident splats has almost none in any direction. Both give a singular covariance,
   * which has no inverse. The floor also keeps the ellipsoid from collapsing below what a shadow
   * texel can resolve, where it would be filtered away to nothing. */
  const float min_variance = math::square(voxel_size * 0.15f / sigmas);

  for (const auto item : voxels.items()) {
    const VoxelAccum &accum = item.value;
    if (accum.weight < weight_cutoff || accum.weight <= 1e-8f) {
      continue;
    }
    const float inv_weight = 1.0f / accum.weight;
    const float3 center = accum.weighted_position * inv_weight;

    /* Covariance of the voxel's splats, `E[P P^T] - E[P] E[P]^T`, scaled so the surface lands at
     * `sigmas` deviations. The floor goes on the diagonal, where a degenerate axis shows up. */
    const float3 diag = math::max(accum.weighted_moment_diag * inv_weight - center * center,
                                  float3(0.0f)) *
                            math::square(sigmas) +
                        float3(min_variance);
    const float3 off = (accum.weighted_moment_off * inv_weight -
                        float3(center.x * center.y, center.x * center.z, center.y * center.z)) *
                       math::square(sigmas);

    /* `cov` is symmetric positive definite after the floor, so its inverse is too and admits a
     * Cholesky factorization `inv = L L^T`. Then
     * `length(L^T (x - c))^2 == (x - c)^T inv (x - c)`, which is exactly the ellipsoid test the
     * shader needs, so `W = L^T` is what to store -- and no eigendecomposition is needed. */
    const float3x3 cov = float3x3(float3(diag.x, off.x, off.y),
                                  float3(off.x, diag.y, off.z),
                                  float3(off.y, off.z, diag.z));
    const float3x3 inv = math::invert(cov);

    /* Cholesky of `inv`, in closed form. The square-root arguments are positive for a positive
     * definite matrix; they are still guarded because a near-singular covariance can lose the
     * property to rounding, and a NaN here would silently poison the whole shadow map. */
    const float l00 = std::sqrt(math::max(inv[0][0], 1e-20f));
    const float l10 = inv[1][0] / l00;
    const float l20 = inv[2][0] / l00;
    const float l11 = std::sqrt(math::max(inv[1][1] - l10 * l10, 1e-20f));
    const float l21 = (inv[2][1] - l20 * l10) / l11;
    const float l22 = std::sqrt(math::max(inv[2][2] - l20 * l20 - l21 * l21, 1e-20f));

    GaussianShadowProxy proxy;
    /* `trace(cov)` is the sum of the squared semi-axes, so its root bounds the longest of them.
     * Cheaper than solving for the largest eigenvalue, and only ever conservative. */
    proxy.position_radius = float4(center, std::sqrt(diag.x + diag.y + diag.z));
    /* Rows of `L^T`. */
    proxy.to_unit_x = float4(l00, l10, l20, 0.0f);
    proxy.to_unit_y = float4(0.0f, l11, l21, 0.0f);
    proxy.to_unit_z = float4(0.0f, 0.0f, l22, 0.0f);
    r_proxies.append(proxy);
  }
}

float GaussianSplatModule::shadow_voxel_size_get(const GaussianSplatObject &object,
                                                 const PointCloud &pointcloud) const
{
  /* A voxel a couple of sampling distances across holds enough splats for the aggregation to mean
   * something, while still resolving the structures the capture actually resolved.
   *
   * The sampling distance is measured, not inferred from the bounds. Deriving it as
   * `extent / cbrt(count)` -- the spacing a cloud would have if it filled its bounding box
   * uniformly -- is wrong for exactly the clouds this feature exists for. Captures are surfaces in
   * mostly empty space, so the true spacing is far finer than that estimate, and the error grows
   * with the size of the scene. On a 31 m industrial scan it produced 0.57 m voxels, hence 0.49 m
   * proxy spheres, to represent 0.16 m structural bars: six times too fat. Proxies that oversized
   * swallow nearby receivers whole, and a receiver inside the occluder can only go uniformly black,
   * which reads as a broken shadow rather than a coarse one.
   *
   * `splat_ao_compute` already pays for the KD-tree that answers this, so the median neighbourhood
   * radius comes for free and adapts to the capture instead of to its bounding box.
   *
   * Sizing against a shadow map constant instead (a page, a tilemap) is what the first attempt did,
   * and it is not a length that has anything to do with the cloud: it produced voxels far finer
   * than the splat spacing, so every splat landed in its own voxel and the aggregation was a no-op.
   * The proxies then covered about one texel each, which the receiver's filtering erases entirely. */
  const std::optional<Bounds<float3>> bounds = pointcloud.bounds_min_max();
  if (!bounds) {
    return 0.0f;
  }
  const float extent = math::reduce_max(bounds->max - bounds->min);

  float spacing = object.splat_spacing;
  if (spacing <= 0.0f) {
    /* Too few points to measure a neighbourhood, or every point coincident. Fall back to the
     * bounding-box estimate; it is poor, but it is the only length available. */
    spacing = extent / math::max(std::cbrt(float(pointcloud.totpoint)), 1.0f);
  }

  /* Sized so a voxel lying on a captured surface holds a few dozen splats.
   *
   * A capture is a surface, so its splats are locally two dimensional: a voxel of edge
   * `n * spacing` covers about `n^2` of them, not `n^3`. Six spacings is therefore ~36 splats,
   * enough for the opacity sum to be a statistic rather than a coin flip.
   *
   * Both bounds are tight. Coarser and the ellipsoid fitted to a voxel stops resembling the
   * structure inside it -- the proxy becomes a blob spanning several features and swallows nearby
   * receivers. Finer and nearly every splat gets its own voxel, the aggregation degenerates into a
   * no-op, and the proxies shrink until the gaps between them let light through: on a 31 m scan the
   * mottling on a receiver cleared up as the voxel came down to a few centimetres and reappeared as
   * it grew past ten. */
  constexpr float spacings_per_voxel = 6.0f;
  /* But a cloud only has 256 splats to put in a voxel if it has many times that in total. On a
   * sparse or small cloud the rule above overshoots badly -- on a 1.2 m, 1728 point test blob it
   * asked for a 1.9 m voxel, wider than the cloud itself, collapsing the whole thing into one
   * proxy sphere that blacked out most of the frame. Capping the grid at eight voxels across the
   * cloud keeps the aggregation meaningful without letting it degenerate into a single blob.
   *
   * The cap deliberately bounds the derived size only, not the result: `shadow_detail_` is the
   * user asking for something else and is applied afterwards. */
  constexpr float min_voxels_across = 8.0f;
  const float voxel_size = math::min(spacing * spacings_per_voxel, extent / min_voxels_across);
  return math::max(voxel_size, 1e-6f) * shadow_detail_;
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
  object.aux.resize(count);
  /* Written by the relight pass each time it runs, so it is only allocated here. */
  object.lit_color.resize(count);
  /* The sort output payload. Written by the GPU radix sort each time it runs; no CPU init needed. */
  object.sorted_index.resize(count);
  object.splat_count = count;
  object.block_count = (count + GAUSSIAN_SORT_GROUP_SIZE - 1) / GAUSSIAN_SORT_GROUP_SIZE;
  object.sh_degree = sh_degree;

  /* Ambient occlusion is computed in object space and cached, so that merely moving the object
   * does not re-run the neighbourhood search over millions of points. `object_sync` re-packs on
   * any dependency graph update, transforms included, and the search is by far the most expensive
   * part of packing. */
  if (object.ao_cache.size() != count) {
    object.ao_cache.reinitialize(count);
    object.splat_spacing = splat_ao_compute(positions, object.ao_cache);
  }
  const Span<float> ao = object.ao_cache;

  threading::parallel_for(IndexRange(count), 2048, [&](const IndexRange range) {
    for (const int i : range) {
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

      object.aux[i] = splat_aux_get(m, sh0_span[i], ao[i]);
    }
  });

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

    /* Roughness from the view-dependent energy. The higher bands describe how much the color
     * swings with the viewing angle, which is what a sharp highlight looks like once baked into
     * spherical harmonics, so more energy there is read as a smoother surface.
     *
     * Needs the rest coefficients, hence a second pass here rather than inside `splat_aux_get`. */
    Array<float> view_dependency(count);
    threading::parallel_for(IndexRange(count), 4096, [&](const IndexRange range) {
      for (const int i : range) {
        float rest_energy = 0.0f;
        for (const int coef : IndexRange(coef_count)) {
          const float3 c = float3(object.sh_rest[i * GAUSSIAN_SH_COEFS_MAX + coef]);
          rest_energy += math::dot(c, c);
        }
        const float3 dc = sh0_span[i];
        const float dc_energy = math::dot(dc, dc);
        /* Relative to the DC term, so overall brightness does not leak into the estimate. */
        view_dependency[i] = math::sqrt(rest_energy / math::max(dc_energy, 1e-8f));
      }
    });

    /* Normalized against the cloud's own median rather than used as an absolute quantity: captured
     * higher-band coefficients sit one to two orders of magnitude below the DC term, so an absolute
     * mapping collapses nearly every splat onto "fully rough" and the estimate carries no
     * information. The median makes it a ranking within this capture instead. */
    Array<float> sorted_vd(count);
    std::copy(view_dependency.begin(), view_dependency.end(), sorted_vd.begin());
    std::nth_element(sorted_vd.begin(), sorted_vd.begin() + count / 2, sorted_vd.end());
    const float vd_median = sorted_vd[count / 2];

    threading::parallel_for(IndexRange(count), 8192, [&](const IndexRange range) {
      for (const int i : range) {
        /* Same asymptotic mapping as the occlusion estimate, for the same reason: it keeps the
         * distribution spread out instead of piling up at the extremes. The median splat lands at
         * 0.5 roughness, and the scene-level remap takes it from there. */
        const float relative = view_dependency[i] / math::max(vd_median, 1e-12f);
        object.aux[i].material.x = math::clamp(1.0f - relative / (relative + 1.0f), 0.0f, 1.0f);
      }
    });
  }
  else {
    /* No view-dependent data at all: nothing suggests a highlight, so treat it as fully rough. */
    threading::parallel_for(IndexRange(count), 8192, [&](const IndexRange range) {
      for (const int i : range) {
        object.aux[i].material.x = 1.0f;
      }
    });
  }

  object.splats.push_update();
  object.aux.push_update();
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

  /* Relighting settings come from the scene. The environment variables stay as an override so the
   * attributes can be inspected without touching the file, which is how the regression renders are
   * driven. */
  debug_mode_ = clamp_i(sce_eevee.gaussian_debug_mode, GAUSSIAN_DEBUG_OFF, GAUSSIAN_DEBUG_ROUGHNESS);
  relight_blend_ = clamp_f(sce_eevee.gaussian_relight_blend, 0.0f, 1.0f);
  relight_spec_scale_ = max_ff(sce_eevee.gaussian_relight_spec, 0.0f);
  delight_strength_ = clamp_f(sce_eevee.gaussian_delight, 0.0f, 2.0f);
  albedo_gain_ = max_ff(sce_eevee.gaussian_albedo_gain, 0.0f);
  albedo_saturation_ = max_ff(sce_eevee.gaussian_albedo_saturation, 0.0f);
  specular_weight_ = max_ff(sce_eevee.gaussian_specular, 0.0f);
  roughness_min_ = clamp_f(sce_eevee.gaussian_roughness_min, 0.01f, 1.0f);
  roughness_max_ = clamp_f(sce_eevee.gaussian_roughness_max, 0.01f, 1.0f);
  shadow_cast_enabled_ = (sce_eevee.gaussian_flag & GAUSSIAN_SPLATS_CAST_SHADOW) != 0;
  shadow_density_quantile_ = clamp_f(sce_eevee.gaussian_shadow_threshold, 0.0f, 1.0f);
  shadow_detail_ = clamp_f(sce_eevee.gaussian_shadow_detail, 0.1f, 8.0f);

  if (const char *env = BLI_getenv("EEVEE_PLUS_GAUSSIAN_DEBUG")) {
    debug_mode_ = clamp_i(atoi(env), GAUSSIAN_DEBUG_OFF, GAUSSIAN_DEBUG_ROUGHNESS);
  }
  if (const char *env = BLI_getenv("EEVEE_PLUS_GAUSSIAN_RELIGHT")) {
    relight_blend_ = clamp_f(atof(env), 0.0f, 1.0f);
  }
  if (const char *env = BLI_getenv("EEVEE_PLUS_GAUSSIAN_SPEC")) {
    relight_spec_scale_ = max_ff(atof(env), 0.0f);
  }
  if (const char *env = BLI_getenv("EEVEE_PLUS_GAUSSIAN_DELIGHT")) {
    delight_strength_ = clamp_f(atof(env), 0.0f, 2.0f);
  }
  if (const char *env = BLI_getenv("EEVEE_PLUS_GAUSSIAN_GAIN")) {
    albedo_gain_ = max_ff(atof(env), 0.0f);
  }
  if (const char *env = BLI_getenv("EEVEE_PLUS_GAUSSIAN_SAT")) {
    albedo_saturation_ = max_ff(atof(env), 0.0f);
  }
  if (const char *env = BLI_getenv("EEVEE_PLUS_GAUSSIAN_SPECULAR")) {
    specular_weight_ = max_ff(atof(env), 0.0f);
  }

  for (std::unique_ptr<GaussianSplatObject> &object : splat_map_.values()) {
    object->used = false;
  }
}

/**
 * Rebuild the shadow-casting proxies when the settings that shape them changed.
 *
 * Kept out of #pack_object deliberately. The voxel size and the density quantile come from the
 * scene, not from the object, so changing either leaves the object's depsgraph recalc flag clear
 * and #pack_object is never re-run -- which made the Density slider do nothing at all until the
 * cloud happened to be tagged for some unrelated reason. This runs on every sync instead, and the
 * cached parameters below make it a pair of float comparisons when nothing moved.
 */
void GaussianSplatModule::shadow_proxies_sync(GaussianSplatObject &object, const ObjectRef &ob_ref)
{
  if (!shadow_cast_enabled_) {
    /* Leave the cache alone: toggling the feature back on should not pay for the aggregation
     * again. Only the count the draw reads is cleared. */
    object.shadow_proxy_count = 0;
    return;
  }

  const PointCloud &pointcloud = DRW_object_get_data_for_drawing<const PointCloud>(*ob_ref.object);
  const float voxel_size = shadow_voxel_size_get(object, pointcloud);

  if (object.shadow_proxy_voxel_size != voxel_size ||
      object.shadow_proxy_quantile != shadow_density_quantile_)
  {
    const bke::AttributeAccessor attributes = pointcloud.attributes();
    const bke::AttributeReader<float> opacities = attributes.lookup<float>("gs_opacity",
                                                                          bke::AttrDomain::Point);
    if (!opacities) {
      object.shadow_proxy_count = 0;
      return;
    }
    splat_shadow_proxies_compute(pointcloud.positions(),
                                 VArraySpan<float>(opacities.varray),
                                 voxel_size,
                                 shadow_density_quantile_,
                                 object.shadow_proxy_cache);
    object.shadow_proxy_voxel_size = voxel_size;
    object.shadow_proxy_quantile = shadow_density_quantile_;
  }

  object.shadow_proxy_count = object.shadow_proxy_cache.size();
  if (object.shadow_proxy_count == 0) {
    return;
  }

  /* Only the aggregation is cached; the transform is redone every sync, since the object may have
   * moved without the grid itself changing. */
  const float4x4 object_to_world = ob_ref.object_to_world();
  /* The ellipsoid maps world space onto a unit sphere, so it composes with the *inverse* of the
   * object's linear part: `|W_obj * M^-1 * (x - c_world)| <= 1`. Shear and non-uniform scale are
   * carried exactly, unlike the sphere this replaced. */
  const float3x3 world_to_object_linear = math::invert(float3x3(object_to_world));
  /* The bounding radius is still one number, so the largest axis is used: it errs towards a
   * slightly oversized quad rather than one that clips the ellipsoid. */
  const float radius_scale = math::reduce_max(math::to_scale(object_to_world));
  object.shadow_proxies.resize(object.shadow_proxy_count);
  threading::parallel_for(IndexRange(object.shadow_proxy_count), 4096, [&](const IndexRange range) {
    for (const int i : range) {
      const GaussianShadowProxy &src = object.shadow_proxy_cache[i];
      GaussianShadowProxy &dst = object.shadow_proxies[i];

      const float3 world_p = math::transform_point(object_to_world, float3(src.position_radius));
      dst.position_radius = float4(world_p, src.position_radius.w * radius_scale);

      /* Rows of `W_obj`, each transformed as a covector by the inverse linear part. */
      for (const int row : IndexRange(3)) {
        const float3 src_row = float3((&src.to_unit_x)[row]);
        (&dst.to_unit_x)[row] = float4(src_row * world_to_object_linear, 0.0f);
      }
    }
  });
  object.shadow_proxies.push_update();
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

  shadow_proxies_sync(object, ob_ref);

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
  splat_ps_.push_constant("debug_mode", debug_mode_);
  splat_ps_.push_constant("relight_blend", relight_blend_);
  splat_ps_.push_constant("relight_spec_scale", relight_spec_scale_);
  splat_ps_.push_constant("delight_strength", delight_strength_);
  splat_ps_.push_constant("albedo_gain", albedo_gain_);
  splat_ps_.push_constant("albedo_saturation", albedo_saturation_);

  /* Per-splat lighting. One dispatch per object, all submitted before the draw so the draw only
   * has to read the resulting radiance. */
  const bool use_relight = relight_blend_ > 0.0f;
  if (use_relight) {
    relight_ps_.init();
    relight_ps_.shader_set(inst_.shaders.static_shader_get(GAUSSIAN_RELIGHT));
    relight_ps_.bind_texture(RBUFS_UTILITY_TEX_SLOT, inst_.pipelines.utility_tx);
    relight_ps_.bind_resources(inst_.uniform_data);
    relight_ps_.bind_resources(inst_.lights);
    relight_ps_.bind_resources(inst_.shadows);
    relight_ps_.bind_resources(inst_.volume_probes);

    for (std::unique_ptr<GaussianSplatObject> &object_ptr : splat_map_.values()) {
      GaussianSplatObject &object = *object_ptr;
      if (object.splat_count == 0) {
        continue;
      }
      PassSimple::Sub &sub = relight_ps_.sub("RelightObject");
      sub.bind_ssbo("splat_buf", &object.splats);
      sub.bind_ssbo("aux_buf", &object.aux);
      sub.bind_ssbo("lit_color_buf", &object.lit_color);
      sub.push_constant("splat_count", object.splat_count);
      sub.push_constant("delight_strength", delight_strength_);
      sub.push_constant("albedo_gain", albedo_gain_);
      sub.push_constant("albedo_saturation", albedo_saturation_);
      sub.push_constant("roughness_min", roughness_min_);
      sub.push_constant("roughness_max", roughness_max_);
      sub.push_constant("specular_weight", specular_weight_);
      sub.dispatch(int3(divide_ceil_u(object.splat_count, GAUSSIAN_RELIGHT_GROUP_SIZE), 1, 1));
    }
    /* The draw reads `lit_color_buf` written by the dispatches above. */
    relight_ps_.barrier(GPU_BARRIER_SHADER_STORAGE);
  }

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
    sub.bind_ssbo("aux_buf", &object.aux);
    sub.bind_ssbo("lit_color_buf", &object.lit_color);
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

void GaussianSplatModule::shadow_tag_usage_sync(PassMain &pass,
                                                ShadowTileMapDataBuf &tilemaps_buf,
                                                ShadowTileDataBuf &tiles_buf,
                                                const int directional_level)
{
  for (std::unique_ptr<GaussianSplatObject> &object_ptr : splat_map_.values()) {
    GaussianSplatObject &object = *object_ptr;
    if (object.splat_count == 0) {
      continue;
    }

    /* Splats are orders of magnitude denser than shadow tiles, so tagging every one of them is
     * pure overhead: neighbouring splats resolve to the same tile. Sampling a subset keeps the
     * dispatch bounded on multi-million-splat captures while still covering the volume, because
     * the stride only thins a cloud that is already far denser than the tile grid.
     *
     * The cap is what bounds the cost: beyond it the stride grows with the splat count. */
    constexpr int max_tagged_splats = 262144;
    const int stride = max_ii(1, divide_ceil_u(object.splat_count, max_tagged_splats));
    const int dispatch_count = divide_ceil_u(object.splat_count / stride,
                                             GAUSSIAN_RELIGHT_GROUP_SIZE);

    PassMain::Sub &sub = pass.sub("GaussianSplats");
    sub.shader_set(inst_.shaders.static_shader_get(GAUSSIAN_SHADOW_TAG_USAGE));
    sub.bind_ssbo("tilemaps_buf", &tilemaps_buf);
    sub.bind_ssbo("tiles_buf", &tiles_buf);
    sub.bind_resources(inst_.uniform_data);
    sub.bind_resources(inst_.lights);
    sub.bind_ssbo("splat_buf", &object.splats);
    sub.push_constant("splat_count", object.splat_count);
    sub.push_constant("directional_level", directional_level);
    sub.push_constant("stride", stride);
    sub.dispatch(int3(max_ii(dispatch_count, 1), 1, 1));
  }
}

void GaussianSplatModule::shadow_cast_sync(
    PassSimple &pass,
    StorageArrayBuffer<uint, SHADOW_RENDER_MAP_SIZE, true> &render_map_buf,
    ShadowRenderViewBuf &render_view_buf,
    Texture &atlas_tx,
    Framebuffer & /*render_fb*/,
    const int view_count,
    const int page_size)
{
  pass.init();

  for (std::unique_ptr<GaussianSplatObject> &object_ptr : splat_map_.values()) {
    GaussianSplatObject &object = *object_ptr;
    if (object.shadow_proxy_count == 0) {
      continue;
    }
    /* Everything is configured on the sub-pass, mirroring how the shadow module's own page clear
     * dispatches into this atlas. */
    /* A PassSimple, deliberately. PassMain's multi-view command generation discards the requested
     * instance count and substitutes the popcount of the visibility bits
     * (`draw_command_generate_comp.glsl`, "assumes proto.instance_len is 1"). A procedural draw owns
     * no resource handle, so it falls back to resource slot 0, whose bits are clear, and the draw is
     * culled away entirely. PassSimple skips visibility and honours `instance_len` verbatim, which
     * is what the per-view instancing here depends on. */
    PassSimple::Sub &sub = pass.sub("CastObject");
    /* No `framebuffer_set` here: the caller binds the shadow framebuffer and re-arms its
     * multi-viewport configuration, which `viewport_index` depends on. Rebinding would reset it.
     *
     * Same state as the surface caster. The shadow framebuffer is attachment-less and the depth is
     * written through image atomics, but the rasterizer still needs a depth-write state to produce
     * fragments at all; asking for color writes on a target with no color attachment produces
     * none. */
    sub.state_set(DRW_STATE_WRITE_DEPTH | DRW_STATE_DEPTH_LESS);
    sub.shader_set(inst_.shaders.static_shader_get(GAUSSIAN_SHADOW_CAST));
    sub.bind_ssbo("proxy_buf", &object.shadow_proxies);
    sub.bind_ssbo("render_map_buf", &render_map_buf);
    sub.bind_ssbo("render_view_buf", &render_view_buf);
    sub.bind_image("shadow_atlas_img", atlas_tx);
    sub.push_constant("proxy_count", object.shadow_proxy_count);
    sub.push_constant("page_size", page_size);
    /* One instance per shadow view, which is what stands in for the view index a procedural draw
     * cannot get from the draw manager. Unused view slots have zeroed matrices and are dropped in
     * the vertex stage. Six vertices per proxy, as in the splat draw. */
    sub.draw_procedural(GPU_PRIM_TRIS, view_count, object.shadow_proxy_count * 6);
  }

  /* The shadow tracing that follows reads the atlas this just wrote. */
  pass.barrier(GPU_BARRIER_SHADER_IMAGE_ACCESS);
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

  /* Must run after the shadow maps are rendered (they are, this is called at the end of the view)
   * and before the draw reads the radiance. Light culling, shadow atlas and probe data are all
   * still resident at this point. */
  if (relight_blend_ > 0.0f) {
    inst_.manager->submit(relight_ps_, view);
  }

  fb.bind();
  inst_.manager->submit(splat_ps_, view);
}

/** \} */

}  // namespace blender::eevee_plus
