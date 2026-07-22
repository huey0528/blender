/* SPDX-FileCopyrightText: 2023 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#ifdef GPU_SHADER
#  pragma once
#  include "BLI_utildefines_variadic.hh"

#  include "gpu_shader_compat.hh"

#  include "draw_object_infos_infos.hh"
#  include "draw_view_infos.hh"

#  include "eevee_plus_common_infos.hh"
#  include "eevee_plus_uniform_shared.hh"
#endif

#ifdef GLSL_CPP_STUBS
#  define CURVES_SHADER
#  define DRW_HAIR_INFO

#  define POINTCLOUD_SHADER
#  define DRW_POINTCLOUD_INFO

#  define MAT_TRANSPARENT
#  define MAT_SHADER_TO_RGBA
#endif

#include "eevee_plus_defines.hh"
#include "gpu_shader_create_info.hh"

/* Common interface */
GPU_SHADER_NAMED_INTERFACE_INFO(eevee_plus_surf_iface, interp)
/* World Position. */
SMOOTH(float3, P)
/* World Normal. */
SMOOTH(float3, N)
GPU_SHADER_NAMED_INTERFACE_END(interp)

GPU_SHADER_NAMED_INTERFACE_INFO(eevee_plus_surf_flat_iface, interp_flat)
FLAT(uint, resource_id_raw)
GPU_SHADER_NAMED_INTERFACE_END(interp_flat)

GPU_SHADER_NAMED_INTERFACE_INFO(eevee_plus_surf_shadow_iface, shadow_iface)
FLAT(int, shadow_view_id)
GPU_SHADER_NAMED_INTERFACE_END(shadow_iface)

/* Gaussian splat shadow casters. Needs a named interface because writing `viewport_index` can fall
 * back to a geometry shader, and that path requires one. */
GPU_SHADER_NAMED_INTERFACE_INFO(eevee_plus_gaussian_shadow_iface, gs_shadow)
FLAT(int, view_id)
/* Proxy center in view space. */
FLAT(float3, center_vs)
/* Half-extent of the quad in view space, i.e. what a quad coordinate of 1 is worth in metres. */
FLAT(float2, extent_vs)
/* Rows of the view-space-to-unit-sphere matrix: the world-space one folded through the view
 * rotation, so the fragment can intersect the ellipsoid without leaving view space. */
FLAT(float3, to_unit_x)
FLAT(float3, to_unit_y)
FLAT(float3, to_unit_z)
/* The quad's center and inverse half-extent, both in fragment coordinates, so the fragment can
 * derive its own position within the quad from `frag_coord`. See the shader for why this is not a
 * `SMOOTH` varying. */
FLAT(float2, center_frag)
FLAT(float2, inv_extent_frag)
GPU_SHADER_NAMED_INTERFACE_END(gs_shadow)

GPU_SHADER_CREATE_INFO(eevee_plus_gaussian_shadow_iface_info)
VERTEX_OUT(eevee_plus_gaussian_shadow_iface)
GPU_SHADER_CREATE_END()

GPU_SHADER_NAMED_INTERFACE_INFO(eevee_plus_surf_shadow_clipping_iface, shadow_clip)
SMOOTH(float3, position)
SMOOTH(float3, vector)
GPU_SHADER_NAMED_INTERFACE_END(shadow_clip)

GPU_SHADER_NAMED_INTERFACE_INFO(eevee_plus_surf_curve_iface, curve_interp)
SMOOTH(float3, tangent)
SMOOTH(float3, binormal)
SMOOTH(float, time)
SMOOTH(float, time_width)
SMOOTH(float, radius)
SMOOTH(float, point_id) /* Smooth to be used for barycentric. */
GPU_SHADER_NAMED_INTERFACE_END(curve_interp)

GPU_SHADER_NAMED_INTERFACE_INFO(eevee_plus_surf_curve_flat_iface, curve_interp_flat)
FLAT(int, strand_id)
GPU_SHADER_NAMED_INTERFACE_END(curve_interp_flat)

GPU_SHADER_NAMED_INTERFACE_INFO(eevee_plus_surf_pointcloud_iface, pointcloud_interp)
SMOOTH(float, radius)
SMOOTH(float3, position)
GPU_SHADER_NAMED_INTERFACE_END(pointcloud_interp)

GPU_SHADER_NAMED_INTERFACE_INFO(eevee_plus_surf_pointcloud_flat_iface, pointcloud_interp_flat)
FLAT(int, id)
GPU_SHADER_NAMED_INTERFACE_END(pointcloud_interp_flat)

/* WORKAROUND: Until we get condition support for interfaces. */
GPU_SHADER_CREATE_INFO(eevee_plus_shadow_iface_info)
VERTEX_OUT(eevee_plus_surf_shadow_iface)
VERTEX_OUT(eevee_plus_surf_shadow_clipping_iface)
GPU_SHADER_CREATE_END()

/* WORKAROUND: Until we get condition support for interfaces. */
GPU_SHADER_CREATE_INFO(eevee_plus_geom_curves_iface_info)
VERTEX_OUT(eevee_plus_surf_curve_iface)
VERTEX_OUT(eevee_plus_surf_curve_flat_iface)
GPU_SHADER_CREATE_END()

/* WORKAROUND: Until we get condition support for interfaces. */
GPU_SHADER_CREATE_INFO(eevee_plus_geom_pointcloud_iface_info)
VERTEX_OUT(eevee_plus_surf_pointcloud_iface)
VERTEX_OUT(eevee_plus_surf_pointcloud_flat_iface)
GPU_SHADER_CREATE_END()

/* WORKAROUND: Until we remove global accesses to the interface. */
GPU_SHADER_CREATE_INFO(eevee_plus_geom_iface_info)
VERTEX_OUT(eevee_plus_surf_iface)
VERTEX_OUT(eevee_plus_surf_flat_iface)
GPU_SHADER_CREATE_END()

GPU_SHADER_NAMED_INTERFACE_INFO(eevee_plus_clip_plane_iface, clip_interp)
SMOOTH(float, clip_distance)
GPU_SHADER_NAMED_INTERFACE_END(clip_interp)

/* WORKAROUND: Until we remove global accesses to the interface. */
GPU_SHADER_CREATE_INFO(eevee_plus_clip_plane)
VERTEX_OUT(eevee_plus_clip_plane_iface)
TYPEDEF_SOURCE("eevee_plus_uniform_shared.hh")
UNIFORM_BUF(CLIP_PLANE_BUF, ClipPlaneData, clip_plane)
GPU_SHADER_CREATE_END()
