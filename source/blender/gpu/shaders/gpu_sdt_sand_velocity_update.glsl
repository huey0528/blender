/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/gpu_sdt_sand_infos.hh"

COMPUTE_SHADER_CREATE_INFO(sdt_sand_velocity_update)

void main()
{
  const uint index = gl_GlobalInvocationID.x;
  if (index >= uint(particle_count)) {
    return;
  }
  if (!enable_sleep) {
    sleep_counters[index] = 0;
  }
  else if (sleep_counters[index] >= sleep_frames && support_flags[index] == 1) {
    velocities[index] = float4(0.0f);
    return;
  }
  else if (support_flags[index] != 1) {
    sleep_counters[index] = 0;
  }
  const float3 integrated_velocity = velocities[index].xyz;
  const float3 predicted_position = previous_positions[index].xyz +
                                    integrated_velocity * delta_time;
  const float3 correction_velocity = (solved_positions[index].xyz - predicted_position) /
                                     delta_time;
  float3 velocity = integrated_velocity + correction_velocity * correction_velocity_influence;
  const float correction_length = length(correction_velocity);
  if (correction_length > 1.0e-8f) {
    const float3 contact_normal = correction_velocity / correction_length;
    const float inward_speed = min(dot(velocity, contact_normal), 0.0f);
    const float normal_speed_removed = -inward_speed * contact_damping;
    velocity += contact_normal * normal_speed_removed;

    const float3 tangential_velocity = velocity - contact_normal * dot(velocity, contact_normal);
    const float tangential_speed = length(tangential_velocity);
    if (tangential_speed > 1.0e-8f && normal_speed_removed > 0.0f) {
      const float static_limit = max(static_friction, 0.0f) * normal_speed_removed;
      if (tangential_speed <= static_limit) {
        velocity -= tangential_velocity;
      }
      else {
        const float dynamic_drop = min(
            tangential_speed, max(dynamic_friction, 0.0f) * normal_speed_removed);
        velocity -= tangential_velocity * (dynamic_drop / tangential_speed);
      }
    }
  }
  if (enable_sleep) {
    if (support_flags[index] == 1 && length(velocity) <= sleep_speed) {
      const int next_counter = min(sleep_counters[index] + 1, sleep_frames);
      sleep_counters[index] = next_counter;
      if (next_counter >= sleep_frames) {
        velocity = float3(0.0f);
      }
    }
    else {
      sleep_counters[index] = 0;
    }
  }
  velocities[index] = float4(velocity, 0.0f);
}
