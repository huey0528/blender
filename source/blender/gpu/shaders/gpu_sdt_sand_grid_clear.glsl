/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/gpu_sdt_sand_infos.hh"

COMPUTE_SHADER_CREATE_INFO(sdt_sand_grid_clear)

void main()
{
  const uint index = gl_GlobalInvocationID.x;
  if (index < uint(bucket_count)) {
    bucket_heads[index] = -1;
  }
  if (index == 0u && reset_contact_count) {
    contact_count[0] = 0u;
  }
}
