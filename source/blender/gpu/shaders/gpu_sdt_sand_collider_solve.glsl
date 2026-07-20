/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "infos/gpu_sdt_sand_infos.hh"

COMPUTE_SHADER_CREATE_INFO(sdt_sand_collider_solve)

float3 closest_point_on_triangle(float3 p, float3 a, float3 b, float3 c)
{
  const float3 ab = b - a;
  const float3 ac = c - a;
  const float3 ap = p - a;
  const float d1 = dot(ab, ap);
  const float d2 = dot(ac, ap);
  if (d1 <= 0.0f && d2 <= 0.0f) {
    return a;
  }

  const float3 bp = p - b;
  const float d3 = dot(ab, bp);
  const float d4 = dot(ac, bp);
  if (d3 >= 0.0f && d4 <= d3) {
    return b;
  }

  const float vc = d1 * d4 - d3 * d2;
  if (vc <= 0.0f && d1 >= 0.0f && d3 <= 0.0f) {
    return a + ab * (d1 / (d1 - d3));
  }

  const float3 cp = p - c;
  const float d5 = dot(ab, cp);
  const float d6 = dot(ac, cp);
  if (d6 >= 0.0f && d5 <= d6) {
    return c;
  }

  const float vb = d5 * d2 - d1 * d6;
  if (vb <= 0.0f && d2 >= 0.0f && d6 <= 0.0f) {
    return a + ac * (d2 / (d2 - d6));
  }

  const float va = d3 * d6 - d5 * d4;
  if (va <= 0.0f && (d4 - d3) >= 0.0f && (d5 - d6) >= 0.0f) {
    const float3 bc = c - b;
    return b + bc * ((d4 - d3) / ((d4 - d3) + (d5 - d6)));
  }

  const float denominator = 1.0f / (va + vb + vc);
  return a + ab * (vb * denominator) + ac * (vc * denominator);
}

bool point_in_triangle(float3 p, float3 a, float3 b, float3 c, float3 normal)
{
  const float e0 = dot(cross(b - a, p - a), normal);
  const float e1 = dot(cross(c - b, p - b), normal);
  const float e2 = dot(cross(a - c, p - c), normal);
  return e0 >= -1.0e-6f && e1 >= -1.0e-6f && e2 >= -1.0e-6f;
}

bool aabb_overlaps(float3 query_minimum,
                   float3 query_maximum,
                   float3 node_minimum,
                   float3 node_maximum)
{
  return all(greaterThanEqual(query_maximum, node_minimum)) &&
         all(lessThanEqual(query_minimum, node_maximum));
}

void solve_triangle(int triangle,
                    float3 previous,
                    float3 current,
                    float3 motion,
                    _ref(float3, result),
                    _ref(float, best_correction_squared),
                    _ref(float, earliest_t),
                    _ref(bool, moving_contact),
                    _ref(float, contact_collider_motion),
                    _ref(float3, contact_normal_result),
                    _ref(float3, contact_collider_delta),
                    _ref(bool, statically_supported),
                    _ref(bool, active_contact))
{
    const bool triangle_is_active = triangle_vertices[triangle * 3 + 0].w > 0.5f;
    const float3 frame_a = triangle_vertices[triangle * 3 + 0].xyz;
    const float3 frame_b = triangle_vertices[triangle * 3 + 1].xyz;
    const float3 frame_c = triangle_vertices[triangle * 3 + 2].xyz;
    const float3 frame_previous_a = previous_triangle_vertices[triangle * 3 + 0].xyz;
    const float3 frame_previous_b = previous_triangle_vertices[triangle * 3 + 1].xyz;
    const float3 frame_previous_c = previous_triangle_vertices[triangle * 3 + 2].xyz;
    const float3 previous_a = mix(frame_previous_a, frame_a, collider_time_start);
    const float3 previous_b = mix(frame_previous_b, frame_b, collider_time_start);
    const float3 previous_c = mix(frame_previous_c, frame_c, collider_time_start);
    const float3 a = mix(frame_previous_a, frame_a, collider_time_end);
    const float3 b = mix(frame_previous_b, frame_b, collider_time_end);
    const float3 c = mix(frame_previous_c, frame_c, collider_time_end);
    const float triangle_motion = max(length(a - previous_a),
                                      max(length(b - previous_b), length(c - previous_c)));
    const float3 raw_normal = cross(b - a, c - a);
    const float normal_length = length(raw_normal);
    if (normal_length < 1.0e-12f) {
      return;
    }
    const float3 normal = raw_normal / normal_length;
    const float3 previous_raw_normal = cross(previous_b - previous_a, previous_c - previous_a);
    const float previous_normal_length = length(previous_raw_normal);
    const float3 previous_normal = previous_normal_length > 1.0e-12f ?
                                       previous_raw_normal / previous_normal_length :
                                       normal;
    const float previous_distance = dot(previous - previous_a, previous_normal);
    const float original_current_distance = dot(current - a, normal);
    /* A two-sided surface still needs temporal side continuity. Testing both offset
     * planes independently can snap a particle from +radius to -radius after another
     * constraint nudges it slightly through the contact shell. */
    float contact_side = 1.0f;
    if (collider_double_sided) {
      contact_side = previous_distance >= 0.0f ? 1.0f : -1.0f;
      const float normal_motion = dot(motion, normal);
      if (abs(previous_distance) <= particle_radius * 1.5f && abs(normal_motion) > 1.0e-8f) {
        /* Temporary stateless thin-shell mode. Persistent contact IDs will replace this
         * inference in the GPU-resident-state stage. */
        contact_side = normal_motion < 0.0f ? 1.0f : -1.0f;
      }
    }

    const float solved_distance = dot(result - a, normal);

    /* Persistent face contact. A solved position can be a few ULP inside the offset plane.
     * On the next iteration, a particle contact may push it farther through the surface, making
     * the swept hit time slightly negative. Preserve the prior contact side before the general
     * discrete and swept tests. */
    const float3 current_on_plane = result - normal * solved_distance;
    const float signed_previous = contact_side * previous_distance;
    const float signed_current = contact_side * solved_distance;
    if (signed_previous <= particle_radius * 1.5f &&
        signed_previous >= -particle_radius * 1.5f && signed_current < particle_radius &&
        point_in_triangle(current_on_plane, a, b, c, normal))
    {
      const float3 correction = normal * contact_side * (particle_radius - signed_current);
      const float correction_squared = dot(correction, correction);
      result += correction;
      best_correction_squared = max(best_correction_squared, correction_squared);
      contact_normal_result = normal * contact_side;
      contact_collider_delta = ((a - previous_a) + (b - previous_b) +
                                (c - previous_c)) /
                               3.0f;
      moving_contact = true;
      contact_collider_motion = max(contact_collider_motion, triangle_motion);
    }

    const float3 closest = closest_point_on_triangle(result, a, b, c);
    const float3 delta = result - closest;
    const float distance = length(delta);
    float3 closest_normal = distance > 1.0e-8f ? delta / distance : normal * contact_side;
    if (dot(closest_normal, normal * contact_side) < 0.0f) {
      closest_normal = -closest_normal;
    }
    if (!triangle_is_active && distance <= particle_radius * 1.05f &&
        dot(closest_normal, support_direction) > 0.5f)
    {
      statically_supported = true;
    }
    if (triangle_is_active && distance <= particle_radius * 1.25f) {
      active_contact = true;
    }
    if (distance < particle_radius) {
      const float3 contact_normal = closest_normal;
      const float3 correction = contact_normal * (particle_radius - distance);
      const float correction_squared = dot(correction, correction);
      result += correction;
      best_correction_squared = max(best_correction_squared, correction_squared);
      contact_normal_result = contact_normal;
      contact_collider_delta = ((a - previous_a) + (b - previous_b) +
                                (c - previous_c)) /
                               3.0f;
      moving_contact = true;
      contact_collider_motion = max(contact_collider_motion, triangle_motion);
    }

    const float denominator = original_current_distance - previous_distance;
    if (abs(denominator) > 1.0e-12f) {
      const float target_distance = contact_side * particle_radius;
      const float t = (target_distance - previous_distance) / denominator;
      if (t >= -1.0e-5f && t <= 1.0f && max(t, 0.0f) < earliest_t) {
        const float clamped_t = max(t, 0.0f);
        const float3 center_at_hit = previous + motion * clamped_t;
        const float3 hit_a = mix(previous_a, a, clamped_t);
        const float3 hit_b = mix(previous_b, b, clamped_t);
        const float3 hit_c = mix(previous_c, c, clamped_t);
        const float3 hit_raw_normal = cross(hit_b - hit_a, hit_c - hit_a);
        const float hit_normal_length = length(hit_raw_normal);
        const float3 hit_normal = hit_normal_length > 1.0e-12f ?
                                      hit_raw_normal / hit_normal_length :
                                      normal;
        const float3 point_on_face = center_at_hit - hit_normal * target_distance;
        if (point_in_triangle(point_on_face, hit_a, hit_b, hit_c, hit_normal)) {
          const float3 collider_motion = ((a - previous_a) + (b - previous_b) +
                                          (c - previous_c)) /
                                         3.0f;
          const float3 relative_motion = motion - collider_motion;
          const float3 tangential_relative_motion = relative_motion -
                                                    hit_normal * dot(relative_motion, hit_normal);
          result = center_at_hit +
                   (collider_motion + tangential_relative_motion) * (1.0f - clamped_t);
          earliest_t = clamped_t;
          moving_contact = true;
          contact_collider_motion = max(contact_collider_motion, triangle_motion);
          contact_normal_result = hit_normal * contact_side;
          contact_collider_delta = collider_motion;
          active_contact = active_contact || triangle_is_active;
        }
      }
    }

}

void main()
{
  const uint index = gl_GlobalInvocationID.x;
  if (index >= uint(particle_count)) {
    return;
  }

  const float3 previous = previous_positions[index].xyz;
  const float3 current = positions_in[index].xyz;
  const float3 motion = current - previous;
  float3 result = current;
  float best_correction_squared = 0.0f;
  float earliest_t = 2.0f;
  bool moving_contact = false;
  float contact_collider_motion = 0.0f;
  float3 contact_normal_result = float3(0.0f, 0.0f, 1.0f);
  float3 contact_collider_delta = float3(0.0f);
  bool statically_supported = false;
  bool active_contact = false;

  if (bvh_node_count <= 0) {
    for (int triangle = 0; triangle < triangle_count; triangle++) {
      solve_triangle(triangle,
                     previous,
                     current,
                     motion,
                     result,
                     best_correction_squared,
                     earliest_t,
                     moving_contact,
                     contact_collider_motion,
                     contact_normal_result,
                     contact_collider_delta,
                     statically_supported,
                     active_contact);
    }
  }
  else {
    const float3 query_minimum = min(previous, current) - float3(particle_radius);
    const float3 query_maximum = max(previous, current) + float3(particle_radius);
    int stack[64];
    int stack_size = 1;
    stack[0] = 0;
    while (stack_size > 0) {
      const int node_index = stack[--stack_size];
      if (node_index < 0 || node_index >= bvh_node_count) {
        continue;
      }
      const float3 node_minimum = bvh_data[node_index * 3 + 0].xyz;
      const float3 node_maximum = bvh_data[node_index * 3 + 1].xyz;
      if (!aabb_overlaps(query_minimum, query_maximum, node_minimum, node_maximum)) {
        continue;
      }
      const int4 data = floatBitsToInt(bvh_data[node_index * 3 + 2]);
      if (data.w > 0) {
        const int end = min(data.z + data.w, triangle_count);
        for (int triangle = data.z; triangle < end; triangle++) {
          solve_triangle(triangle,
                         previous,
                         current,
                         motion,
                         result,
                         best_correction_squared,
                         earliest_t,
                         moving_contact,
                         contact_collider_motion,
                         contact_normal_result,
                         contact_collider_delta,
                         statically_supported,
                         active_contact);
        }
      }
      else {
        if (data.x >= 0 && stack_size < 64) {
          stack[stack_size++] = data.x;
        }
        if (data.y >= 0 && stack_size < 64) {
          stack[stack_size++] = data.y;
        }
      }
    }
  }

  /* Transfer tangential collider motion once per solver step. Normal motion is already handled
   * by the penetration and swept constraints above. This is displacement-level Coulomb friction:
   * static friction locks sufficiently small relative motion, while dynamic friction limits slip. */
  if (moving_contact && constraint_iteration == 0 &&
      dot(contact_collider_delta, contact_collider_delta) > 1.0e-16f)
  {
    const float3 normal = normalize(contact_normal_result);
    const float3 relative_motion = motion - contact_collider_delta;
    const float3 relative_tangent = relative_motion - normal * dot(relative_motion, normal);
    const float tangent_length = length(relative_tangent);
    if (tangent_length > 1.0e-8f) {
      const float support_distance = particle_radius + abs(dot(relative_motion, normal));
      const float static_limit = max(static_friction, 0.0f) * support_distance;
      const float dynamic_limit = max(dynamic_friction, 0.0f) * support_distance;
      const float correction_length = tangent_length <= static_limit ?
                                          tangent_length :
                                          min(tangent_length, dynamic_limit);
      result -= relative_tangent * (correction_length / tangent_length);
    }
  }

  if (moving_contact && enable_sleep && contact_collider_motion > wake_speed * delta_time) {
    sleep_counters[index] = 0;
  }
  if (active_contact) {
    sleep_counters[index] = 0;
    support_flags[index] = 2;
  }
  else if (statically_supported) {
    support_flags[index] = 1;
  }
  positions_out[index] = float4(result, positions_in[index].w);
}
