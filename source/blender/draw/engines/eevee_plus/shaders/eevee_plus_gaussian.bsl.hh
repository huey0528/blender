/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_plus_gaussian_shared.hh"
#include "eevee_plus_reverse_z_lib.bsl.hh"
#include "gpu_shader_common_color_utils.glsl"
#include "gpu_shader_math_base_lib.glsl"
#include "gpu_shader_math_matrix_lib.glsl"

/**
 * 3D Gaussian Splatting.
 *
 * One procedural draw per object expands 6 vertices (2 triangles) per splat. The vertex stage
 * performs the perspective EWA projection of the world-space 3D covariance into a 2D screen
 * covariance, sizes a view-aligned quad to a few standard deviations and evaluates the
 * view-dependent color from the spherical harmonics. The fragment stage evaluates the 2D gaussian
 * and outputs premultiplied radiance plus transmittance for BLEND_TRANSPARENCY compositing into the
 * combined buffer (matching EEVEE's forward transparent pass).
 *
 * \note The world covariance is baked host-side (`eevee_plus_gaussian.cc`). Known limitation: the
 * spherical harmonics are NOT rotated by the object matrix, so view-dependent colors are slightly
 * wrong for rotated objects. This matches most real-time 3DGS engine integrations.
 */

namespace eevee_plus::gaussian {

/* Standard real spherical harmonics constants (same as the 3DGS reference implementation). */
constexpr float SH_C0 = 0.28209479177387814f;
constexpr float SH_C1 = 0.4886025119029199f;
constexpr float SH_C2_0 = 1.0925484305920792f;
constexpr float SH_C2_1 = -1.0925484305920792f;
constexpr float SH_C2_2 = 0.31539156525252005f;
constexpr float SH_C2_3 = -1.0925484305920792f;
constexpr float SH_C2_4 = 0.5462742152960396f;
constexpr float SH_C3_0 = -0.5900435899266435f;
constexpr float SH_C3_1 = 2.890611442640554f;
constexpr float SH_C3_2 = -0.4570457994644658f;
constexpr float SH_C3_3 = 0.3731763325901154f;
constexpr float SH_C3_4 = -0.4570457994644658f;
constexpr float SH_C3_5 = 1.445305721320277f;
constexpr float SH_C3_6 = -0.5900435899266435f;

struct VertOut {
  /* Screen-space center of the splat, in render-buffer pixels. */
  [[flat]] float2 center_px;
  /* Inverse 2D covariance (a, b, c) forming the quadratic form a*dx^2 + 2*b*dx*dy + c*dy^2. */
  [[flat]] float3 conic;
  /* View-dependent color evaluated from the spherical harmonics. */
  [[flat]] float3 color;
  /* Linear opacity. */
  [[flat]] float opacity;
};

struct FragOut {
  [[frag_color(0)]] float4 out_color;
};

struct Resources {
  [[storage(0, read)]] const GaussianSplat (&splat_buf)[];
  [[storage(1, read)]] const uint (&sorted_index_buf)[];
  /* #GAUSSIAN_SH_COEFS_MAX entries per splat. Only read when `sh_degree > 0`. */
  [[storage(2, read)]] const float4 (&sh_rest_buf)[];
  /* Per-splat relighting attributes. Only read when `debug_mode > 0`. */
  [[storage(3, read)]] const GaussianSplatAux (&aux_buf)[];
  /* Per-splat radiance from the scene lights. Only read when `use_relight` is true. */
  [[storage(4, read)]] const float4 (&lit_color_buf)[];

  [[push_constant]] const int splat_count;
  [[push_constant]] const int sh_degree;
  /* Render-buffer resolution in pixels. */
  [[push_constant]] const float2 viewport_size;
  /* Attribute visualization, see #GAUSSIAN_DEBUG_OFF. 0 renders the splats normally. */
  [[push_constant]] const int debug_mode;
  /* Blend towards the scene-lit radiance. 0 renders the baked spherical harmonics unchanged and is
   * the regression baseline; 1 is fully relit. */
  [[push_constant]] const float relight_blend;
  /* Scales the view-dependent spherical harmonics residual kept as a cheap specular layer. */
  [[push_constant]] const float relight_spec_scale;
  /* Mirror of the relight pass' base color controls, so the albedo debug view shows what the
   * lighting actually consumes rather than the raw stored value. */
  [[push_constant]] const float delight_strength;
  [[push_constant]] const float albedo_gain;
  [[push_constant]] const float albedo_saturation;
};

/* Corners of the two-triangle quad, in [-1..1] range. */
float2 quad_corner_get(int vertex_id)
{
  constexpr float2 corners[6] = float2_array(float2(-1.0f, -1.0f),
                                             float2(1.0f, -1.0f),
                                             float2(-1.0f, 1.0f),

                                             float2(1.0f, -1.0f),
                                             float2(1.0f, 1.0f),
                                             float2(-1.0f, 1.0f));
  return corners[vertex_id % 6];
}

/* Rebuild the symmetric world-space covariance matrix from the 6 packed coefficients. */
float3x3 covariance_get(GaussianSplat splat)
{
  float xx = splat.cov_a.x, xy = splat.cov_a.y, xz = splat.cov_a.z, yy = splat.cov_a.w;
  float yz = splat.cov_b.x, zz = splat.cov_b.y;
  return float3x3(float3(xx, xy, xz), float3(xy, yy, yz), float3(xz, yz, zz));
}

[[vertex]] [[clip_control]]
void vert_main([[resource_table]] const Resources &srt,
               [[resource_table]] const draw::View &views,
               [[vertex_id]] const int vertex_id,
               [[position]] float4 &out_position,
               [[out]] VertOut &v_out)
{
  v_out.center_px = float2(0.0f);
  v_out.conic = float3(0.0f);
  v_out.color = float3(0.0f);
  v_out.opacity = 0.0f;
  /* Degenerate position (clipped) used for culled splats. */
  out_position = float4(0.0f, 0.0f, 100.0f, 1.0f);

  int draw_index = vertex_id / 6;
  if (draw_index >= srt.splat_count) {
    return;
  }

  uint splat_index = srt.sorted_index_buf[draw_index];
  GaussianSplat splat = srt.splat_buf[splat_index];

  const ViewMatrices view = views.get(0);

  float3 P_world = splat.position_opacity.xyz;
  float3 t = view.point_world_to_view(P_world);

  float4 center_clip = view.point_view_to_homogenous(t);
  /* Cull splats behind (or too close to) the camera. */
  if (center_clip.w < 1e-4f) {
    return;
  }

  bool is_persp = view.is_perspective();
  /* Focal length in pixels. `winmat[0][0]`/`winmat[1][1]` hold the projection scale on x/y. */
  float focal_x = view.winmat[0][0] * srt.viewport_size.x * 0.5f;
  float focal_y = view.winmat[1][1] * srt.viewport_size.y * 0.5f;

  /* EWA projection jacobian rows (2x3). For the ortho fallback the perspective-divide terms
   * vanish, matching a simple pinhole with no depth dependency. */
  float3 jac_x, jac_y;
  if (is_persp) {
    float inv_z = 1.0f / t.z;
    jac_x = float3(focal_x * inv_z, 0.0f, -focal_x * t.x * inv_z * inv_z);
    jac_y = float3(0.0f, focal_y * inv_z, -focal_y * t.y * inv_z * inv_z);
  }
  else {
    jac_x = float3(focal_x, 0.0f, 0.0f);
    jac_y = float3(0.0f, focal_y, 0.0f);
  }

  /* World -> view rotation (3x3 of viewmat). */
  float3x3 W = float3x3(view.viewmat[0].xyz, view.viewmat[1].xyz, view.viewmat[2].xyz);
  float3x3 sigma_world = covariance_get(splat);
  float3x3 sigma_cam = W * sigma_world * transpose(W);

  /* 2D screen covariance = J * sigma_cam * J^T (symmetric 2x2). */
  float3 sc_jx = sigma_cam * jac_x;
  float3 sc_jy = sigma_cam * jac_y;
  float cov_xx = dot(jac_x, sc_jx);
  float cov_xy = dot(jac_x, sc_jy);
  float cov_yy = dot(jac_y, sc_jy);
  /* Low-pass filter (dilation) so tiny splats stay at least ~1px wide and remain anti-aliased. */
  cov_xx += 0.3f;
  cov_yy += 0.3f;

  float det = cov_xx * cov_yy - cov_xy * cov_xy;
  if (abs(det) < 1e-9f) {
    return;
  }
  float inv_det = 1.0f / det;
  v_out.conic = float3(cov_yy * inv_det, -cov_xy * inv_det, cov_xx * inv_det);

  /* Eigen-decomposition of the 2D covariance to size the quad (antimatter15 shortcut). */
  float mid = 0.5f * (cov_xx + cov_yy);
  float delta = sqrt(max(mid * mid - det, 0.1f));
  float lambda1 = mid + delta;
  float lambda2 = mid - delta;
  float2 major_dir = normalize(float2(cov_xy, lambda1 - cov_xx));
  float2 minor_dir = float2(major_dir.y, -major_dir.x);

  /* Adaptive quad extent in standard deviations. The fragment keeps a pixel while
   * `alpha = opacity * exp(-d^2 / 2) >= 1/255`, i.e. out to `d = sqrt(2 * ln(255 * opacity))`. Sizing
   * the quad to that radius is lossless w.r.t. the 1/255 discard (trimmed pixels are sub-cutoff and
   * discarded anyway) while cutting overdraw for the many low-opacity splats. Clamped to
   * [0.5, GAUSSIAN_QUAD_EXTENT_SIGMA]: the floor keeps a tiny quad from missing its own center pixel
   * (and guards `ln` precision near the cutoff), the ceiling caps a malformed opacity > 1. Splats at
   * or below the 1/255 cutoff everywhere (255 * opacity <= 1) degenerate to nothing. */
  float opacity = splat.position_opacity.w;
  float extent_sigma = 0.0f;
  if (255.0f * opacity > 1.0f) {
    extent_sigma = clamp(sqrt(2.0f * log(255.0f * opacity)), 0.5f, GAUSSIAN_QUAD_EXTENT_SIGMA);
  }
  float2 axis1 = min(extent_sigma * sqrt(lambda1), 1024.0f) * major_dir;
  float2 axis2 = min(extent_sigma * sqrt(max(lambda2, 0.0f)), 1024.0f) * minor_dir;

  float3 center_ndc = center_clip.xyz / center_clip.w;
  v_out.center_px = (center_ndc.xy * 0.5f + 0.5f) * srt.viewport_size;

  float2 corner = quad_corner_get(vertex_id);
  float2 corner_px = v_out.center_px + corner.x * axis1 + corner.y * axis2;
  float2 corner_ndc = corner_px / srt.viewport_size * 2.0f - 1.0f;

  /* View-dependent color from the spherical harmonics. SH is not rotated by the object matrix (see
   * file header). Inlined here (not a helper) because the BSL translator does not allow accessing
   * the resource table through a plain function parameter. */
  float3 view_dir = normalize(P_world - view.position());
  float3 sh_color = SH_C0 * splat.sh0.xyz;
  if (srt.sh_degree >= 1) {
    int base = int(splat_index) * GAUSSIAN_SH_COEFS_MAX;
    float x = view_dir.x, y = view_dir.y, z = view_dir.z;

    float3 sh1 = srt.sh_rest_buf[base + 0].xyz;
    float3 sh2 = srt.sh_rest_buf[base + 1].xyz;
    float3 sh3 = srt.sh_rest_buf[base + 2].xyz;
    sh_color += -SH_C1 * y * sh1 + SH_C1 * z * sh2 - SH_C1 * x * sh3;

    if (srt.sh_degree >= 2) {
      float xx = x * x, yy = y * y, zz = z * z;
      float xy = x * y, yz = y * z, xz = x * z;
      float3 sh4 = srt.sh_rest_buf[base + 3].xyz;
      float3 sh5 = srt.sh_rest_buf[base + 4].xyz;
      float3 sh6 = srt.sh_rest_buf[base + 5].xyz;
      float3 sh7 = srt.sh_rest_buf[base + 6].xyz;
      float3 sh8 = srt.sh_rest_buf[base + 7].xyz;
      sh_color += SH_C2_0 * xy * sh4 + SH_C2_1 * yz * sh5 +
                  SH_C2_2 * (2.0f * zz - xx - yy) * sh6 + SH_C2_3 * xz * sh7 +
                  SH_C2_4 * (xx - yy) * sh8;

      if (srt.sh_degree >= 3) {
        float3 sh9 = srt.sh_rest_buf[base + 8].xyz;
        float3 sh10 = srt.sh_rest_buf[base + 9].xyz;
        float3 sh11 = srt.sh_rest_buf[base + 10].xyz;
        float3 sh12 = srt.sh_rest_buf[base + 11].xyz;
        float3 sh13 = srt.sh_rest_buf[base + 12].xyz;
        float3 sh14 = srt.sh_rest_buf[base + 13].xyz;
        float3 sh15 = srt.sh_rest_buf[base + 14].xyz;
        sh_color += SH_C3_0 * y * (3.0f * xx - yy) * sh9 + SH_C3_1 * xy * z * sh10 +
                    SH_C3_2 * y * (4.0f * zz - xx - yy) * sh11 +
                    SH_C3_3 * z * (2.0f * zz - 3.0f * xx - 3.0f * yy) * sh12 +
                    SH_C3_4 * x * (4.0f * zz - xx - yy) * sh13 + SH_C3_5 * z * (xx - yy) * sh14 +
                    SH_C3_6 * x * (xx - 3.0f * yy) * sh15;
      }
    }
  }
  v_out.color = max(sh_color + 0.5f, float3(0.0f));
  /* 3DGS checkpoints store sRGB display-space colors (trained against sRGB photo pixels); convert
   * to linear for the render pipeline, since EEVEE's combined buffer is scene-linear and would
   * otherwise apply the display sRGB curve a second time. Applied after the max(0) clamp so
   * negatives never reach the pow; values >1 are legal HDR-ish SH and the piecewise EOTF extends
   * fine, so we do not clamp above. */
  v_out.color = srgb_to_linear_rgb(v_out.color);

  if (srt.relight_blend > 0.0f) {
    /* The relight pass output is already scene-linear. */
    const float3 relit = srt.lit_color_buf[splat_index].rgb;
    const GaussianSplatAux aux = srt.aux_buf[splat_index];

    /* Splats whose shortest axis is not a meaningful normal (near-isotropic ones) keep more of
     * their baked appearance, since their relit result is driven by a noisy normal. */
    const float weight = srt.relight_blend * aux.albedo_confidence.w;
    const float3 base = mix(v_out.color, relit, weight);

    /* The higher-order bands encode how the color changes with the viewing angle, which is
     * essentially the captured environment's specular response. Relighting replaces the lighting,
     * so this residual is faded out with the blend; it is kept available because there is no GGX
     * lobe yet and dropping it entirely leaves the splats looking chalky. */
    const float3 dc_only = srgb_to_linear_rgb(max(SH_C0 * splat.sh0.xyz + 0.5f, float3(0.0f)));
    const float3 spec_residual = max(v_out.color - dc_only, float3(0.0f));
    const float spec_keep = 1.0f - srt.relight_blend;

    v_out.color = base + srt.relight_spec_scale * spec_keep * spec_residual;
  }

  if (srt.debug_mode != GAUSSIAN_DEBUG_OFF) {
    GaussianSplatAux aux = srt.aux_buf[splat_index];
    float3 debug_color = float3(0.0f);
    switch (srt.debug_mode) {
      case GAUSSIAN_DEBUG_NORMAL:
        /* Remapped to [0..1] for display. Because the normal sign is ambiguous, opposite sides of
         * a flat surface show as complementary colors; that is expected, not a defect. */
        debug_color = aux.normal_ao.xyz * 0.5f + 0.5f;
        break;
      case GAUSSIAN_DEBUG_AO:
        debug_color = float3(aux.normal_ao.w);
        break;
      case GAUSSIAN_DEBUG_ALBEDO: {
        /* Same chain as the relight pass, so what is shown here is what the lighting is fed. */
        float3 a = aux.albedo_confidence.xyz;
        if (srt.delight_strength > 0.0f) {
          a = min(a / pow(max(aux.normal_ao.w, 0.15f), srt.delight_strength), float3(1.0f));
        }
        float l = dot(a, float3(0.2126f, 0.7152f, 0.0722f));
        debug_color = max(mix(float3(l), a, srt.albedo_saturation) * srt.albedo_gain, float3(0.0f));
        break;
      }
      case GAUSSIAN_DEBUG_CONFIDENCE:
        debug_color = float3(aux.albedo_confidence.w);
        break;
      case GAUSSIAN_DEBUG_ROUGHNESS:
        debug_color = float3(aux.material.x);
        break;
    }
    /* These are display-space quantities, so convert like the spherical harmonics color above. */
    v_out.color = srgb_to_linear_rgb(debug_color);
  }
  v_out.opacity = opacity;

  out_position = reverse_z::transform(float4(corner_ndc, center_ndc.z, 1.0f));
}

[[fragment]]
void frag_main([[resource_table]] const Resources & /*srt*/,
               [[frag_coord]] const float4 frag_co,
               [[in]] const VertOut &v_out,
               [[out]] FragOut &frag_out)
{
  float2 d = frag_co.xy - v_out.center_px;
  float power = -0.5f * (v_out.conic.x * d.x * d.x + v_out.conic.z * d.y * d.y) -
                v_out.conic.y * d.x * d.y;
  if (power > 0.0f) {
    gpu_discard_fragment();
    return;
  }

  float alpha = min(0.99f, v_out.opacity * exp(power));
  if (alpha < 1.0f / 255.0f) {
    gpu_discard_fragment();
    return;
  }

  /* Match EEVEE's forward transparency convention (see `eevee_plus_surf_forward.bsl.hh`): the
   * combined-buffer alpha channel stores TRANSMITTANCE, and the pass uses BLEND_TRANSPARENCY
   * (src_rgb=ONE, dst_rgb=SRC_ALPHA, src_alpha=ZERO, dst_alpha=SRC_ALPHA). We therefore emit the
   * premultiplied radiance in rgb and this splat's transmittance `(1 - alpha)` in the alpha
   * channel, which composites color as `over` and multiplies the transmittance down. */
  frag_out.out_color = float4(v_out.color * alpha, 1.0f - alpha);
}

}  // namespace eevee_plus::gaussian

PipelineGraphic eevee_plus_gaussian_splat(eevee_plus::gaussian::vert_main,
                                          eevee_plus::gaussian::frag_main);
