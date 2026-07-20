/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/gpu_sdt_sand_infos.hh"

COMPUTE_SHADER_CREATE_INFO(sdt_sand_grid_build)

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

  const int3 cell = int3(floor(positions[index].xyz / cell_size));
  particle_cells[index] = int4(cell, 0);
  const uint bucket = sdt_hash_cell(cell) & uint(bucket_mask);
  particle_next[index] = atomicExchange(bucket_heads[bucket], int(index));
}
