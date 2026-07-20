/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "BLI_math_vector_types.hh"
#include "BLI_span.hh"

namespace blender::gpu {

/**
 * G0 reference path: integrate point positions and velocities on the GPU and read both buffers
 * back to host memory. This intentionally performs no contact generation yet.
 */
bool GPU_sdt_sand_integrate(MutableSpan<float4> positions,
                            MutableSpan<float4> velocities,
                            float delta_time,
                            const float3 &gravity);

/** Build a GPU spatial hash grid and count unique radius-overlap pairs. */
bool GPU_sdt_sand_count_contacts(Span<float4> positions,
                                 float particle_radius,
                                 int &r_contact_count);

/** Integrate and solve radius-based particle contacts using a GPU Jacobi XPBD step. */
bool GPU_sdt_sand_step(MutableSpan<float4> positions,
                       MutableSpan<float4> velocities,
                       MutableSpan<int> sleep_counters,
                       Span<float4> collider_triangle_vertices,
                       Span<float4> previous_collider_triangle_vertices,
                       Span<float4> collider_bvh_data,
                       float delta_time,
                       const float3 &gravity,
                       float particle_radius,
                       float contact_compliance,
                       int constraint_iterations,
                       bool collider_double_sided,
                       float correction_velocity_influence,
                       float contact_damping,
                       float static_friction,
                       float dynamic_friction,
                       bool enable_sleep,
                       float sleep_speed,
                       float wake_speed,
                       int sleep_frames,
                       int &r_contact_count,
                       int &r_sleeping_count,
                       int substeps = 1);

/** Run the deterministic G0 round-trip check when SDT_GPU_SELF_TEST is set. */
void GPU_sdt_sand_self_test_from_environment();

/** Release cached SDT sand shaders and work buffers on the compute worker context. */
void GPU_sdt_sand_cache_clear();

}  // namespace blender::gpu
