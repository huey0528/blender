/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/gpu_sdt_sand_infos.hh"

COMPUTE_SHADER_CREATE_INFO(sdt_sand_contact_solve)

float3 sdt_zero_distance_normal(uint first, uint second)
{
  const uint low = min(first, second);
  const uint high = max(first, second);
  const uint hash = (low * 1664525u) ^ (high * 1013904223u);
  float3 axis = float3(0.0f);
  axis[int(hash % 3u)] = first < second ? 1.0f : -1.0f;
  return axis;
}

void main()
{
  const uint index = gl_GlobalInvocationID.x;
  if (index >= uint(particle_count)) {
    return;
  }

  const float3 position = positions_in[index].xyz;
  float3 correction_sum = float3(0.0f);
  int overlap_count = 0;
  bool sleeping = enable_sleep && sleep_counters[index] >= sleep_frames;
  const int count = min(neighbor_counts[index], max_neighbors);
  const float target_distance = max(contact_diameter - contact_slop, 0.0f);

  for (int neighbor = 0; neighbor < count; neighbor++) {
    const int slot = int(index) * max_neighbors + neighbor;
    const int other = neighbor_indices[slot];
    const float3 delta = position - positions_in[other].xyz;
    const float distance_squared = dot(delta, delta);
    if (distance_squared < contact_diameter * contact_diameter) {
      const float distance = sqrt(max(distance_squared, 0.0f));
      const float3 normal = distance > 1.0e-8f ?
                                delta / distance :
                                sdt_zero_distance_normal(index, uint(other));
      if (support_flags[index] != 2 && dot(normal, support_direction) > 0.5f &&
          support_flags[other] == 1)
      {
        support_flags[index] = 1;
      }
      if (distance >= target_distance) {
        continue;
      }
      const float constraint = distance - target_distance;
      if (sleeping && -constraint > contact_diameter * 0.05f &&
          sleep_counters[other] == 0 && length(velocities[other].xyz) > wake_speed)
      {
        sleeping = false;
        sleep_counters[index] = 0;
      }
      const float old_lambda = contact_lambdas[slot];
      const float delta_lambda = max(
          (-constraint - contact_alpha * old_lambda) /
              (2.0f + contact_alpha),
          -old_lambda);
      contact_lambdas[slot] = old_lambda + delta_lambda;
      if (!sleeping && delta_lambda > 0.0f) {
        correction_sum += normal * delta_lambda;
        overlap_count++;
      }
    }
  }

  if (overlap_count > 0) {
    correction_sum *= correction_relaxation / float(overlap_count);
  }
  positions_out[index] = float4(
      sleeping ? position : position + correction_sum, positions_in[index].w);
}
