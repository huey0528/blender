/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Shared code between host and client code-bases for 3D Gaussian Splatting.
 */

#pragma once

#include "GPU_shader_shared_utils.hh"

#include "eevee_plus_defines.hh"

#ifndef GPU_SHADER
namespace blender::eevee_plus {
#endif

/* Maximum supported spherical harmonics degree (0..3). Degree 3 uses 15 SH rest coefficients. */
#define GAUSSIAN_SH_COEFS_MAX 15

/**
 * One shadow-casting proxy, produced by aggregating splats into voxels.
 *
 * A single splat is usually far too transparent to occlude anything on its own; captures build up
 * solidity by stacking many of them. Aggregating per voxel and accumulating coverage recovers the
 * property that actually matters for shadows, which is whether a region of space is dense enough to
 * block light, rather than whether any individual splat is.
 */
struct [[host_shared]] GaussianShadowProxy {
  /**
   * World-space center (xyz) and bounding radius (w).
   *
   * The radius bounds the ellipsoid below; it only sizes the raster quad, and erring large costs a
   * few fragments that fail the intersection test.
   */
  float4 position_radius;
  /**
   * Rows of the world-to-unit-sphere matrix `W`. The proxy is the ellipsoid
   * `{x : length(W * (x - center)) <= 1}`.
   *
   * A sphere is the wrong shape for a captured surface. Sized to cover its voxel it is far fatter
   * than the geometry inside, so a thin structure casts the shadow of a sausage and any receiver
   * within half a voxel of it is swallowed whole. Fitting the ellipsoid to the second moments of
   * the splats in the voxel makes the proxy flat where the capture is flat and thin where it is
   * thin, at the cost of three more `float4` per proxy.
   *
   * Stored as a full 3x3 even though the fit produces an upper triangular matrix: the object
   * transform applied at upload does not preserve that structure. The `w` components are padding.
   */
  float4 to_unit_x;
  float4 to_unit_y;
  float4 to_unit_z;
};

/**
 * Per-splat attribute visualization, used to inspect the relighting inputs.
 * Debugging the derived normals is impractical without this.
 */
#define GAUSSIAN_DEBUG_OFF 0
#define GAUSSIAN_DEBUG_NORMAL 1
#define GAUSSIAN_DEBUG_AO 2
#define GAUSSIAN_DEBUG_ALBEDO 3
#define GAUSSIAN_DEBUG_CONFIDENCE 4
#define GAUSSIAN_DEBUG_ROUGHNESS 5

/* GPU radix sort configuration. The work-group size is also the radix bin count (256 == 8-bit
 * digit), so one thread maps to one bin in the scan/scatter phases. A 32-bit key is sorted in
 * #GAUSSIAN_RADIX_PASSES passes of #GAUSSIAN_RADIX_BITS bits each.
 * NOTE: The constants live in eevee_plus_defines.hh so the generated create-info
 * compilation unit can see them (it includes the defines, not this header). */

/**
 * One 3D gaussian splat, packed CPU-side at sync time and consumed by the splat shader.
 *
 * The world-space 3D covariance (`Sigma = A * R * S^2 * R^T * A^T`, with `A` the linear part of the
 * object matrix) is precomputed on the host so the shader never touches quaternions or scales.
 * Only the 6 unique coefficients of the symmetric covariance are stored.
 *
 * Layout is 4 `float4` (64 bytes) to keep a clean 16-byte / std430 alignment without relying on
 * `packed_float3` padding rules.
 */
struct [[host_shared]] GaussianSplat {
  /** World-space center (xyz) and linear opacity (w) in [0..1]. */
  float4 position_opacity;
  /** Covariance coefficients: (Sigma_xx, Sigma_xy, Sigma_xz, Sigma_yy). */
  float4 cov_a;
  /** Covariance coefficients: (Sigma_yz, Sigma_zz, unused, unused). */
  float4 cov_b;
  /** Raw DC spherical harmonics coefficient (rgb) in xyz. w unused. */
  float4 sh0;
};

/**
 * Per-splat surface attributes derived on the host, used to relight the splat with the scene
 * lights instead of the baked spherical harmonics.
 *
 * Kept in a parallel buffer rather than extending #GaussianSplat so the 64-byte layout the sort
 * key generation reads stays untouched.
 *
 * Layout is 2 `float4` (32 bytes) for std430 alignment.
 */
struct [[host_shared]] GaussianSplatAux {
  /**
   * World-space normal (xyz), taken from the shortest ellipsoid axis, and ambient occlusion (w).
   * The normal sign is ambiguous by construction; see the relight shader for how it is resolved.
   */
  float4 normal_ao;
  /**
   * Delighted base color (rgb) and normal confidence (w) in [0..1].
   *
   * Confidence is the ellipsoid flatness `1 - s_min / s_mid`: near 1 for flat, disc-like splats
   * whose shortest axis is a meaningful normal, near 0 for isotropic splats where it is noise.
   */
  float4 albedo_confidence;
  /**
   * Surface response: roughness in x, the rest reserved.
   *
   * Roughness is inferred from how much energy sits in the higher spherical harmonics bands
   * relative to the DC term: a strongly view-dependent splat was capturing a sharp highlight, so it
   * is treated as smooth. Purely empirical, with a user-facing remap, not a physical measurement.
   */
  float4 material;
};

#ifndef GPU_SHADER
}  // namespace blender::eevee_plus
#endif
