/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

/**
 * Make gaussian splats cast shadows, without giving them any geometry.
 *
 * The voxel-aggregated proxies are rasterized into the shadow atlas as view-facing quads, using the
 * same procedural trick as the splat draw itself: no vertex buffer, no mesh, positions derived from
 * `vertex_id`.
 *
 * Rasterizing rather than writing the atlas from a compute pass is what makes this work at all. The
 * shadow view matrices are produced on the GPU during the shadow update and handed to the
 * rasterization pipeline; a compute pass cannot reach them, and binding the buffer by hand only
 * overwrites what the GPU computed with an empty host-side copy.
 *
 * The usual multi-view dispatch relies on a view index packed into the draw manager's resource id,
 * which a procedural draw does not have. Instancing replaces it: one instance per shadow view, with
 * `instance_id` acting as the view index. That needs a #PassSimple: #PassMain's multi-view command
 * generation substitutes the visibility popcount for the requested instance count, and a procedural
 * draw owns no resource handle, so it falls back to a slot whose bits are clear and is culled away.
 *
 * Three things about this pass are easy to get wrong and all of them fail silently, producing an
 * unchanged image rather than any error:
 *
 * - The rasterizer's depth must not carry the projected z (see #out_position below).
 * - The stored depth must be a length, never the signed near-plane offset (see #gs_shadow.depth).
 * - The cloud has to be registered as a shadow caster, in #SyncModule::sync_pointcloud, or the
 *   light's near plane is fitted without it and every write loses the atomic minimum.
 */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_plus_gaussian_shared.hh"
#include "eevee_plus_shadow_shared.hh"
#include "eevee_plus_shadow_tilemap_lib.bsl.hh"

namespace eevee_plus::gaussian {

struct ShadowCastResources {
  [[legacy_info]] ShaderCreateInfo eevee_plus_gaussian_shadow_iface_info;

  [[storage(GAUSSIAN_SHADOW_PROXY_BUF_SLOT, read)]] const GaussianShadowProxy (&proxy_buf)[];
  [[storage(SHADOW_RENDER_VIEW_BUF_SLOT,
            read)]] const ShadowRenderView (&render_view_buf)[SHADOW_VIEW_MAX];
  [[storage(SHADOW_RENDER_MAP_BUF_SLOT,
            read)]] const uint (&render_map_buf)[SHADOW_RENDER_MAP_SIZE];

  [[image(SHADOW_ATLAS_IMG_SLOT, read_write, UINT_32)]] uimage2DArrayAtomic shadow_atlas_img;

  [[push_constant]] const int proxy_count;
  /** Shadow page resolution in texels, needed to size this view's viewport. */
  [[push_constant]] const int page_size;
};

/* Corners of the two-triangle quad, in [-1..1]. */
float2 shadow_quad_corner_get(int vertex_id)
{
  constexpr float2 corners[6] = float2_array(float2(-1.0f, -1.0f),
                                             float2(1.0f, -1.0f),
                                             float2(-1.0f, 1.0f),

                                             float2(1.0f, -1.0f),
                                             float2(1.0f, 1.0f),
                                             float2(-1.0f, 1.0f));
  return corners[vertex_id % 6];
}

[[vertex]]
void shadow_cast_vert([[resource_table]] const ShadowCastResources &srt,
                      [[resource_table]] const draw::View &views,
                      [[vertex_id]] const int vertex_id,
                      [[instance_id]] const int instance_id,
                      [[position]] float4 &out_position,
                      [[viewport_index]] int &out_viewport)
{
  auto &gs_shadow = interface_get(eevee_plus_gaussian_shadow_iface_info, gs_shadow);

  /* Degenerate position, used to drop everything that must not be drawn. */
  out_position = float4(0.0f, 0.0f, 100.0f, 1.0f);
  out_viewport = 0;
  gs_shadow.view_id = 0;
  gs_shadow.center_vs = float3(0.0f);
  gs_shadow.extent_vs = float2(0.0f);
  gs_shadow.to_unit_x = float3(0.0f);
  gs_shadow.to_unit_y = float3(0.0f);
  gs_shadow.to_unit_z = float3(0.0f);
  gs_shadow.center_frag = float2(0.0f);
  gs_shadow.inv_extent_frag = float2(0.0f);

  const int proxy_id = vertex_id / 6;
  if (proxy_id >= srt.proxy_count) {
    return;
  }

  /* One instance per shadow view. */
  const int view_id = instance_id;
  const ViewMatrices view = views.get(uint(view_id));
  const ShadowRenderView render_view = srt.render_view_buf[view_id];

  const GaussianShadowProxy proxy = srt.proxy_buf[proxy_id];
  const float3 P = proxy.position_radius.xyz;
  const float radius = proxy.position_radius.w;

  const float3 vP = view.point_world_to_view(P);
  const float4 center_clip = view.point_view_to_homogenous(vP);
  /* Also rejects the unused view slots: their matrices are cleared every frame, which shows up here
   * as a zero or negative w. */
  if (center_clip.w <= 0.0f) {
    return;
  }

  gs_shadow.center_vs = vP;
  gs_shadow.view_id = view_id;
  out_viewport = int(render_view.viewport_index);

  /* Fold the world-space ellipsoid matrix through the view rotation so the fragment can work
   * entirely in view space. For a view-space point `p` the world point is `R * p + t` and the
   * center is `R * vP + t`, so `W * (x - c) == (W * R) * (p - vP)` and the translation drops out.
   * `viewinv`'s linear part is exactly that `R`. */
  const float3x3 view_to_world = float3x3(view.viewinv);
  gs_shadow.to_unit_x = proxy.to_unit_x.xyz * view_to_world;
  gs_shadow.to_unit_y = proxy.to_unit_y.xyz * view_to_world;
  gs_shadow.to_unit_z = proxy.to_unit_z.xyz * view_to_world;
  gs_shadow.extent_vs = float2(radius);

  /* Expand into a view-facing quad covering the proxy's extent. */
  const float2 corner = shadow_quad_corner_get(vertex_id);
  const float2 ndc_radius = float2(radius * view.winmat[0][0], radius * view.winmat[1][1]) /
                            center_clip.w;
  const float3 center_ndc = center_clip.xyz / center_clip.w;
  const float2 corner_ndc = center_ndc.xy + corner * ndc_radius;

  /* Hand the fragment stage the quad's footprint in fragment coordinates rather than a per-vertex
   * quad coordinate to interpolate.
   *
   * A `SMOOTH` varying does not survive this pass: every fragment receives a corner value verbatim.
   * Measured with atomic counters over 33M fragments, `abs(quad_uv.x)` was exactly 1 for every
   * single one, and since all six corners have `abs(x) == 1` the interpolation had simply not
   * happened. That silently disabled the spherical bulge below -- `1 - min(dot(uv, uv), 1)` is
   * always 0 -- so the proxies had been casting as flat discs all along.
   *
   * Deriving the position from `frag_coord` sidesteps interpolation entirely, and `frag_coord` is
   * already trusted here: the page lookup further down has always used it. The shadow viewports all
   * start at the origin and are square, sized by the tilemap LOD this view renders at (see
   * `ShadowModule::init`), so the viewport transform is reconstructible from the view alone. */
  const int viewport_tiles = min(1 << int(render_view.viewport_index), SHADOW_TILEMAP_RES);
  const float viewport_size = float(viewport_tiles * srt.page_size);
  gs_shadow.center_frag = (center_ndc.xy * 0.5f + 0.5f) * viewport_size;
  gs_shadow.inv_extent_frag = 1.0f / max(ndc_radius * 0.5f * viewport_size, float2(1e-6f));

  /* Depth is deliberately pinned to the middle of the clip range rather than carrying the
   * projected z. The shadow framebuffer is attachment-less, so nothing consumes the rasterizer's
   * depth; the value that matters travels in `gs_shadow.depth` and is written to the atlas by the
   * fragment stage. Passing the projected z through only exposes the quad to depth clipping: the
   * shadow projections put it far outside [-1..1], which discarded every fragment. */
  out_position = float4(corner_ndc, 0.0f, 1.0f);
}

[[fragment]] [[texture_atomic]]
void shadow_cast_frag([[resource_table]] ShadowCastResources &srt,
                      [[frag_coord]] const float4 frag_co)
{
  auto &gs_shadow = interface_get(eevee_plus_gaussian_shadow_iface_info, gs_shadow);

  const ShadowRenderView render_view = srt.render_view_buf[gs_shadow.view_id];

  /* Position within the quad, in [-1..1] from its center. Derived from `frag_coord` rather than
   * interpolated; see the vertex stage for why. */
  const float2 quad_uv = (frag_co.xy - gs_shadow.center_frag) * gs_shadow.inv_extent_frag;

  /* Intersect the light ray through this fragment with the proxy ellipsoid and store the depth of
   * the surface facing the light.
   *
   * This is what makes a thin structure cast a thin shadow. The sphere it replaces wrote a depth
   * over its whole disc whatever was actually inside the voxel, so a 0.16 m bar occluded like a
   * 0.5 m sausage and any receiver within half a voxel of it went uniformly black.
   *
   * `to_unit` maps the ellipsoid to the unit sphere, so the quadratic below is a ray-sphere
   * intersection in that space; only the ray needs mapping, not the shape.
   *
   * The ray is taken along the view axis rather than from the light through the fragment. Over a
   * proxy a few texels wide the two differ by far less than a texel, and the view axis costs no
   * reconstruction: the quad is view-facing, so this fragment's offset from the center is just its
   * quad coordinate scaled by the quad's half-extent. */
  const float3 ray_origin = gs_shadow.center_vs + float3(quad_uv * gs_shadow.extent_vs, 0.0f);
  const float3 ray_direction = float3(0.0f, 0.0f, -1.0f);

  /* Applied as explicit dot products rather than through a `float3x3`: the interface carries the
   * matrix as rows while the constructor takes columns, so building one here would transpose it. */
  const float3 offset = ray_origin - gs_shadow.center_vs;
  const float3 unit_origin = float3(dot(gs_shadow.to_unit_x, offset),
                                    dot(gs_shadow.to_unit_y, offset),
                                    dot(gs_shadow.to_unit_z, offset));
  const float3 unit_direction = float3(dot(gs_shadow.to_unit_x, ray_direction),
                                       dot(gs_shadow.to_unit_y, ray_direction),
                                       dot(gs_shadow.to_unit_z, ray_direction));

  const float a = dot(unit_direction, unit_direction);
  const float b = 2.0f * dot(unit_origin, unit_direction);
  const float c = dot(unit_origin, unit_origin) - 1.0f;
  const float discriminant = b * b - 4.0f * a * c;

  /* The quad bounds the ellipsoid, so fragments outside it are expected and simply write nothing.
   * Returning rather than discarding is deliberate: `gpu_discard_fragment` in this pass silently
   * suppressed every atlas write, not just the discarded ones. */
  if (discriminant < 0.0f || a <= 0.0f) {
    return;
  }

  /* The ray starts on the plane through the center and runs away from the light, so the surface
   * that occludes is the one it entered through: the smaller root, which is negative. Clamping it
   * to zero -- the obvious reflex -- would pin every fragment to the center plane and throw away
   * the shape the ellipsoid was fitted for. */
  const float hit_t = (-b - sqrt(discriminant)) / (2.0f * a);
  const float3 hit_vs = ray_origin + ray_direction * hit_t;

  /* Match what the surface caster stores, `length(shadow_position_vector_get(vP, render_view))`: a
   * directional light keeps a linear distance along its Z axis offset by the near plane, a punctual
   * one the radial distance.
   *
   * Taking the length is not cosmetic. The directional expression goes negative for anything on the
   * near side of the clip plane, and the atlas holds depths as float bits compared as unsigned, so a
   * negative value reads as a huge unsigned one and `imageAtomicMin` silently keeps whatever was
   * there. Dropping the `length` made every write a no-op. */
  const float3 shadow_vector = render_view.is_directional ?
                                   float3(0.0f, 0.0f, -hit_vs.z - render_view.clip_near) :
                                   hit_vs;
  /* Clamped at zero: a proxy straddling the near plane would otherwise land at a negative depth,
   * whose float bits compare as a huge unsigned value and lose every atomic minimum. */
  const float depth = max(length(shadow_vector), 0.0f);

  /* Same page lookup as the surface caster: the viewport transform already placed this fragment
   * inside the view's tilemap, so its coordinate is the texel to write. */
  constexpr int page_shift = SHADOW_PAGE_LOD;
  constexpr int page_mask = ~(0xFFFFFFFF << SHADOW_PAGE_LOD);

  const int2 texel_co = int2(frag_co.xy);
  const int2 tile_co = texel_co >> page_shift;
  const int2 texel_page = texel_co & page_mask;

  const int render_page_index = shadow_render_page_index_get(gs_shadow.view_id, tile_co);
  const uint page_packed = srt.render_map_buf[render_page_index];

  int3 page = int3(shadow_page_unpack(page_packed));
  /* `shadow_page_unpack` clamps to a valid page, so an unbacked tile has to be pushed out of bounds
   * instead, exactly as the surface caster does. */
  page.z = page_packed < SHADOW_MAX_PAGE ? page.z : -1;

  const int3 out_texel = int3((page.xy << page_shift) | texel_page, page.z);

  /* Same 2 ULP bias as the surface caster, against rounding at large clip values. Then the low bit
   * is forced, tagging this depth as coming from a proxy rather than real geometry; readers that
   * must ignore the splats' own occlusion test it (see `ShadowRenderData::skip_splat_proxies`).
   * Surface casters clear the same bit, so where the two land on one texel at equal depth the
   * surface compares smaller and wins the atomic minimum. */
  const uint u_depth = (floatBitsToUint(depth) + 2u) | 1u;

  imageAtomicMin(srt.shadow_atlas_img, out_texel, u_depth);
}

}  // namespace eevee_plus::gaussian

PipelineGraphic eevee_plus_gaussian_shadow_cast(eevee_plus::gaussian::shadow_cast_vert,
                                                eevee_plus::gaussian::shadow_cast_frag);
