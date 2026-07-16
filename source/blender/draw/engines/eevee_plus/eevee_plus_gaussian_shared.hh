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

#ifndef GPU_SHADER
}  // namespace blender::eevee_plus
#endif
