/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Relight 3D gaussian splats with the scene lights instead of their baked spherical harmonics.
 *
 * Splats are drawn by a dedicated pass and never go through a material, so the nodetree code
 * generation that normally fills `g_closure_bins` never runs and `forward_lighting_eval()` cannot
 * be used. This shader takes the same route as `eevee_plus_surfel_light.bsl.hh`: build a closure
 * and an #EvalCtx by hand and call the light loop directly, which keeps EEVEE's multi-light
 * iteration, shadow ray-marching and irradiance lookup intact.
 *
 * Runs once per splat and writes to `lit_color_buf`, which the draw's vertex shader reads. Doing
 * this in the vertex shader instead would evaluate the lights six times per splat, since a splat
 * is drawn as six vertices.
 *
 * The normal derived from the ellipsoid's shortest axis has an arbitrary sign, so both facings are
 * evaluated and the one pointing towards the viewer is kept. This sidesteps the usual normal
 * orientation pass (kNN graph + minimum spanning tree) entirely.
 */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_plus_closure.bsl.hh"
#include "eevee_plus_gaussian_shared.hh"
#include "eevee_plus_light_eval.bsl.hh"
#include "eevee_plus_lightprobe_volume.bsl.hh"
#include "gpu_shader_common_color_utils.glsl"

namespace eevee_plus::gaussian {

struct RelightConstants {
  /* WORKAROUND: no screen tile context here, so light culling cannot be used. */
  [[compilation_constant]] bool light_iter_force_no_culling;
  /* WORKAROUND: disables random jitter on shadow ray-tracing. */
  [[compilation_constant]] bool shadow_no_random;
};

/* Slots 0-7 are occupied by the light culling / probe / sampling resources this pass binds, hence
 * the offset. See #GAUSSIAN_RELIGHT_SPLAT_BUF_SLOT. */
struct RelightResources {
  [[storage(GAUSSIAN_RELIGHT_SPLAT_BUF_SLOT, read)]] const GaussianSplat (&splat_buf)[];
  [[storage(GAUSSIAN_RELIGHT_AUX_BUF_SLOT, read)]] const GaussianSplatAux (&aux_buf)[];
  [[storage(GAUSSIAN_RELIGHT_LIT_COLOR_BUF_SLOT, read_write)]] float4 (&lit_color_buf)[];

  [[push_constant]] const int splat_count;
  /* Exponent applied to the ambient occlusion when removing the captured shading from the base
   * color. 0 leaves it untouched. */
  [[push_constant]] const float delight_strength;
  /* Manual base color corrections applied after delighting: automatic separation is never exact,
   * so these are the escape hatch. */
  [[push_constant]] const float albedo_gain;
  [[push_constant]] const float albedo_saturation;
  /* Remap of the estimated roughness, and the weight of the resulting specular lobe. A zero weight
   * skips the second closure entirely. */
  [[push_constant]] const float roughness_min;
  [[push_constant]] const float roughness_max;
  [[push_constant]] const float specular_weight;
};

[[compute, local_size(GAUSSIAN_RELIGHT_GROUP_SIZE)]]
void relight([[resource_table]] RelightConstants & /*constants*/,
             [[resource_table]] RelightResources &srt,
             [[resource_table]] const draw::View &views,
             [[resource_table]] LightEvalIterator &lights,
             [[resource_table]] const EeveePlusUtilityTexture &util_tx,
             [[resource_table]] const LightprobeVolumeRenderData &volume_probes,
             [[global_invocation_id]] const uint3 global_id)
{
  const int index = int(global_id.x);
  if (index >= srt.splat_count) {
    return;
  }

  const GaussianSplat splat = srt.splat_buf[index];
  const GaussianSplatAux aux = srt.aux_buf[index];
  const ViewMatrices view = views.get(0);

  const float3 P = splat.position_opacity.xyz;
  const float ao = aux.normal_ao.w;

  /* Delighting. The DC term is `true_albedo * captured_lighting` and a single capture cannot
   * separate the two, so this only undoes the part of the shading that ambient occlusion models:
   * darkening from geometry crevices. Directional light baked into the capture stays behind, which
   * is the ceiling of this whole approach.
   *
   * The occlusion is clamped well away from zero, otherwise dense dark regions blow up. */
  float3 albedo = aux.albedo_confidence.xyz;
  if (srt.delight_strength > 0.0f) {
    albedo = min(albedo / pow(max(ao, 0.15f), srt.delight_strength), float3(1.0f));
  }
  /* Manual corrections. Automatic delighting is never exact, so leave the user a way out. */
  const float luma = dot(albedo, float3(0.2126f, 0.7152f, 0.0722f));
  albedo = max(mix(float3(luma), albedo, srt.albedo_saturation) * srt.albedo_gain, float3(0.0f));

  /* Resolve the sign ambiguity by facing the viewer. A splat is a flat disc, so the side we can
   * see is the side that should catch the light. */
  const float3 V = view.world_incident_vector(P);
  float3 N = aux.normal_ao.xyz;
  if (dot(N, V) < 0.0f) {
    N = -N;
  }

  /* View-space depth, used by the light loop for shadow biasing. */
  const float vPz = dot(view.forward(), P) - dot(view.forward(), view.position());

  light::EvalCtx<false> ctx;
  ctx.P = P;
  ctx.Ng = N;
  ctx.V = V;
  /* No screen tile context: culling and shadow jitter are disabled by the compilation constants. */
  ctx.texel = float2(0.0f);
  ctx.thickness = Thickness::zero();
  ctx.receiver_light_set = 0u;
  ctx.terminator_normal_offset = 0.0f;
  ctx.terminator_geometry_offset = 0.0f;

  ClosureUndetermined cl_diffuse;
  cl_diffuse.N = N;
  cl_diffuse.type = CLOSURE_BSDF_DIFFUSE_ID;
  ctx.stack.cl[0] = closure_light_new(util_tx, cl_diffuse, V);

  /* Specular lobe driven by the roughness inferred from the capture. The closure count is a
   * compilation constant, so this slot is always filled even when the weight is zero: leaving it
   * uninitialized would feed garbage to the light loop. The weight gates the contribution instead.
   *
   * It is far more sensitive to normal error than the diffuse term — a noisy normal shows up as
   * speckle here long before it does in the diffuse — which is why it defaults to off. */
  const float roughness = mix(srt.roughness_min, srt.roughness_max, aux.material.x);
  ClosureUndetermined cl_specular;
  cl_specular.N = N;
  cl_specular.type = CLOSURE_BSDF_MICROFACET_GGX_REFLECTION_ID;
  cl_specular.data.x = clamp(roughness, 0.01f, 1.0f);
  ctx.stack.cl[1] = closure_light_new(util_tx, cl_specular, V);

  lights.eval_reflection(ctx, vPz);

  /* `light_shadowed` already carries the cosine term and the 1/pi normalization, and
   * `evaluate_lambert` is cosine-convolved as well, so neither needs a manual /pi.
   * Ambient occlusion only attenuates the environment term; direct light is already occluded by
   * the shadow maps. */
  const float3 direct = ctx.stack.cl[0].light_shadowed;
  const float3 indirect = volume_probes.sample_probe_no_dithered_no_biases(P)
                              .evaluate_lambert(N)
                              .rgb;

  /* The stored base color is in the same display space as the spherical harmonics evaluation in
   * the draw shader, so convert it to linear before it meets the (linear) lighting. */
  const float3 albedo_linear = srgb_to_linear_rgb(albedo);

  /* Captures carry no reflectance information, so the highlight is left uncolored rather than
   * inventing a tint. */
  const float3 specular = srt.specular_weight * ctx.stack.cl[1].light_shadowed;

  srt.lit_color_buf[index] = float4(albedo_linear * (direct + ao * indirect) + specular, 1.0f);
}

}  // namespace eevee_plus::gaussian

PipelineCompute eevee_plus_gaussian_relight(eevee_plus::gaussian::relight,
                                            eevee_plus::gaussian::RelightConstants{
                                                .light_iter_force_no_culling = true,
                                                .shadow_no_random = false,
                                            },
                                            eevee_plus::ShadowRenderData{
                                                .shadow_random = false,
                                                /* Splats must not shadow themselves: the captured
                                                 * cloud is its own occluder everywhere, so honouring
                                                 * the proxies here darkens the whole scene instead
                                                 * of casting onto it. */
                                                .skip_splat_proxies = true,
                                            },
                                            eevee_plus::LightEvalData{
                                                /* Diffuse plus the inferred specular lobe. */
                                                .light_closure_eval_count_reflect = 2,
                                                .light_closure_eval_count_transmit = 0,
                                            });
