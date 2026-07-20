/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/gpu_sdt_sand_infos.hh"

COMPUTE_SHADER_CREATE_INFO(sdt_sand_contact_count)

uint sdt_hash_cell(int3 cell)
{
  return (uint(cell.x) * 73856093u) ^ (uint(cell.y) * 19349663u) ^
         (uint(cell.z) * 83492791u);
}

void main()
{
  const uint index = gl_GlobalInvocationID.x;
  if (index >= uint(particle_count)) {
    return;
  }

  const int3 own_cell = particle_cells[index].xyz;
  const float diameter_squared = contact_diameter * contact_diameter;

  for (int z = -1; z <= 1; z++) {
    for (int y = -1; y <= 1; y++) {
      for (int x = -1; x <= 1; x++) {
        const int3 neighbor_cell = own_cell + int3(x, y, z);
        const uint bucket = sdt_hash_cell(neighbor_cell) & uint(bucket_mask);
        int other = bucket_heads[bucket];
        while (other >= 0) {
          if (other > int(index) &&
              all(equal(particle_cells[other].xyz, neighbor_cell)))
          {
            const float3 delta = positions[index].xyz - positions[other].xyz;
            const float distance_squared = dot(delta, delta);
            if (distance_squared < diameter_squared) {
              atomicAdd(contact_count[0], 1u);
            }
          }
          other = particle_next[other];
        }
      }
    }
  }
}
