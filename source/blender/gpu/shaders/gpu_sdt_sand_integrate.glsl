/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/gpu_sdt_sand_infos.hh"

COMPUTE_SHADER_CREATE_INFO(sdt_sand_integrate)

void main()
{
  const uint index = gl_GlobalInvocationID.x;
  if (index >= uint(particle_count)) {
    return;
  }

  previous_positions[index] = positions[index];

  int sleep_counter = sleep_counters[index];
  if (!enable_sleep) {
    sleep_counter = 0;
    sleep_counters[index] = 0;
  }
  else if (sleep_counter >= sleep_frames) {
    const float3 position = positions[index].xyz;
    const bool moving_collider_wake = collider_wake_active &&
                                      all(greaterThanEqual(position, collider_wake_minimum)) &&
                                      all(lessThanEqual(position, collider_wake_maximum));
    if (moving_collider_wake || length(velocities[index].xyz) > wake_speed) {
      sleep_counter = 0;
      sleep_counters[index] = 0;
    }
    else {
      velocities[index] = float4(0.0f);
      return;
    }
  }

  float3 velocity = velocities[index].xyz + gravity * delta_time;
  velocities[index] = float4(velocity, velocities[index].w);
  positions[index] = float4(positions[index].xyz + velocity * delta_time, positions[index].w);
}
