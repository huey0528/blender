/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "GPU_sdt_sand.hh"

#include "GPU_compute.hh"
#include "GPU_compute_worker.hh"
#include "GPU_shader.hh"
#include "GPU_state.hh"
#include "GPU_storage_buffer.hh"

#include "BLI_math_vector.hh"

#include <array>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cfloat>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

namespace blender::gpu {

bool GPU_sdt_sand_integrate(MutableSpan<float4> positions,
                            MutableSpan<float4> velocities,
                            const float delta_time,
                            const float3 &gravity)
{
  if (positions.is_empty() || positions.size() != velocities.size() || delta_time < 0.0f) {
    return false;
  }

  bool succeeded = false;
  const bool submitted = GPU_compute_worker_sync([&]() {
    Shader *shader = GPU_shader_create_from_info_name("sdt_sand_integrate");
    if (shader == nullptr) {
      return;
    }

    StorageBuf *position_buffer = GPU_storagebuf_create_ex(positions.size_in_bytes(),
                                                            positions.data(),
                                                            GPU_USAGE_DYNAMIC,
                                                            "SDT sand positions");
    StorageBuf *velocity_buffer = GPU_storagebuf_create_ex(velocities.size_in_bytes(),
                                                            velocities.data(),
                                                            GPU_USAGE_DYNAMIC,
                                                            "SDT sand velocities");
    StorageBuf *sleep_buffer = GPU_storagebuf_create_ex(sizeof(int) * positions.size(),
                                                         nullptr,
                                                         GPU_USAGE_DYNAMIC,
                                                         "SDT sand sleep counters");
    StorageBuf *previous_buffer = GPU_storagebuf_create_ex(positions.size_in_bytes(),
                                                            nullptr,
                                                            GPU_USAGE_DYNAMIC,
                                                            "SDT previous positions");

    GPU_shader_bind(shader);
    GPU_storagebuf_bind(position_buffer, GPU_shader_get_ssbo_binding(shader, "positions"));
    GPU_storagebuf_bind(velocity_buffer, GPU_shader_get_ssbo_binding(shader, "velocities"));
    GPU_storagebuf_bind(sleep_buffer, GPU_shader_get_ssbo_binding(shader, "sleep_counters"));
    GPU_storagebuf_bind(previous_buffer,
                        GPU_shader_get_ssbo_binding(shader, "previous_positions"));
    GPU_shader_uniform_1i(shader, "particle_count", int(positions.size()));
    GPU_shader_uniform_1f(shader, "delta_time", delta_time);
    GPU_shader_uniform_3f(shader, "gravity", gravity.x, gravity.y, gravity.z);
    GPU_shader_uniform_1b(shader, "enable_sleep", false);
    GPU_shader_uniform_1f(shader, "wake_speed", 0.0f);
    GPU_shader_uniform_1i(shader, "sleep_frames", 1);
    GPU_shader_uniform_1b(shader, "collider_wake_active", false);
    GPU_shader_uniform_3f(shader, "collider_wake_minimum", 0.0f, 0.0f, 0.0f);
    GPU_shader_uniform_3f(shader, "collider_wake_maximum", 0.0f, 0.0f, 0.0f);

    constexpr int group_size = 256;
    const int group_count = (positions.size() + group_size - 1) / group_size;
    GPU_compute_dispatch(shader, group_count, 1, 1);
    GPU_memory_barrier(GPU_BARRIER_BUFFER_UPDATE);

    GPU_storagebuf_read(position_buffer, positions.data());
    GPU_storagebuf_read(velocity_buffer, velocities.data());
    succeeded = true;

    GPU_shader_unbind();
    GPU_storagebuf_free(position_buffer);
    GPU_storagebuf_free(velocity_buffer);
    GPU_storagebuf_free(sleep_buffer);
    GPU_storagebuf_free(previous_buffer);
    GPU_shader_free(shader);
  });

  return submitted && succeeded;
}

bool GPU_sdt_sand_count_contacts(const Span<float4> positions,
                                 const float particle_radius,
                                 int &r_contact_count)
{
  r_contact_count = 0;
  if (positions.is_empty() || particle_radius <= 0.0f || positions.size() > (1 << 29)) {
    return false;
  }

  const uint32_t requested_bucket_count = std::max<uint32_t>(
      1024u, uint32_t(positions.size()) * 2u);
  const uint32_t bucket_count = std::bit_ceil(requested_bucket_count);
  bool succeeded = false;

  const bool submitted = GPU_compute_worker_sync([&]() {
    Shader *clear_shader = GPU_shader_create_from_info_name("sdt_sand_grid_clear");
    Shader *build_shader = GPU_shader_create_from_info_name("sdt_sand_grid_build");
    Shader *count_shader = GPU_shader_create_from_info_name("sdt_sand_contact_count");
    if (clear_shader == nullptr || build_shader == nullptr || count_shader == nullptr) {
      if (clear_shader != nullptr) {
        GPU_shader_free(clear_shader);
      }
      if (build_shader != nullptr) {
        GPU_shader_free(build_shader);
      }
      if (count_shader != nullptr) {
        GPU_shader_free(count_shader);
      }
      return;
    }

    uint32_t zero = 0;
    StorageBuf *position_buffer = GPU_storagebuf_create_ex(positions.size_in_bytes(),
                                                            positions.data(),
                                                            GPU_USAGE_DYNAMIC,
                                                            "SDT grid positions");
    StorageBuf *cell_buffer = GPU_storagebuf_create_ex(sizeof(int4) * positions.size(),
                                                        nullptr,
                                                        GPU_USAGE_DEVICE_ONLY,
                                                        "SDT grid particle cells");
    StorageBuf *next_buffer = GPU_storagebuf_create_ex(sizeof(int32_t) * positions.size(),
                                                        nullptr,
                                                        GPU_USAGE_DEVICE_ONLY,
                                                        "SDT grid linked list");
    StorageBuf *head_buffer = GPU_storagebuf_create_ex(sizeof(int32_t) * bucket_count,
                                                        nullptr,
                                                        GPU_USAGE_DEVICE_ONLY,
                                                        "SDT grid bucket heads");
    StorageBuf *count_buffer = GPU_storagebuf_create_ex(
        sizeof(uint32_t), &zero, GPU_USAGE_DYNAMIC, "SDT contact count");

    constexpr int group_size = 256;
    const int particle_groups = (int(positions.size()) + group_size - 1) / group_size;
    const int bucket_groups = (int(bucket_count) + group_size - 1) / group_size;

    GPU_shader_bind(clear_shader);
    GPU_storagebuf_bind(head_buffer,
                        GPU_shader_get_ssbo_binding(clear_shader, "bucket_heads"));
    GPU_storagebuf_bind(count_buffer,
                        GPU_shader_get_ssbo_binding(clear_shader, "contact_count"));
    GPU_shader_uniform_1i(clear_shader, "bucket_count", int(bucket_count));
    GPU_shader_uniform_1b(clear_shader, "reset_contact_count", true);
    GPU_compute_dispatch(clear_shader, bucket_groups, 1, 1);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(build_shader);
    GPU_storagebuf_bind(position_buffer,
                        GPU_shader_get_ssbo_binding(build_shader, "positions"));
    GPU_storagebuf_bind(cell_buffer,
                        GPU_shader_get_ssbo_binding(build_shader, "particle_cells"));
    GPU_storagebuf_bind(next_buffer,
                        GPU_shader_get_ssbo_binding(build_shader, "particle_next"));
    GPU_storagebuf_bind(head_buffer,
                        GPU_shader_get_ssbo_binding(build_shader, "bucket_heads"));
    GPU_shader_uniform_1i(build_shader, "particle_count", int(positions.size()));
    GPU_shader_uniform_1i(build_shader, "bucket_mask", int(bucket_count - 1));
    GPU_shader_uniform_1f(build_shader, "cell_size", particle_radius * 2.0f);
    GPU_compute_dispatch(build_shader, particle_groups, 1, 1);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    GPU_shader_bind(count_shader);
    GPU_storagebuf_bind(position_buffer,
                        GPU_shader_get_ssbo_binding(count_shader, "positions"));
    GPU_storagebuf_bind(cell_buffer,
                        GPU_shader_get_ssbo_binding(count_shader, "particle_cells"));
    GPU_storagebuf_bind(next_buffer,
                        GPU_shader_get_ssbo_binding(count_shader, "particle_next"));
    GPU_storagebuf_bind(head_buffer,
                        GPU_shader_get_ssbo_binding(count_shader, "bucket_heads"));
    GPU_storagebuf_bind(count_buffer,
                        GPU_shader_get_ssbo_binding(count_shader, "contact_count"));
    GPU_shader_uniform_1i(count_shader, "particle_count", int(positions.size()));
    GPU_shader_uniform_1i(count_shader, "bucket_mask", int(bucket_count - 1));
    GPU_shader_uniform_1f(count_shader, "contact_diameter", particle_radius * 2.0f);
    GPU_compute_dispatch(count_shader, particle_groups, 1, 1);
    GPU_memory_barrier(GPU_BARRIER_BUFFER_UPDATE);

    uint32_t contact_count = 0;
    GPU_storagebuf_read(count_buffer, &contact_count);
    r_contact_count = int(std::min<uint32_t>(contact_count, uint32_t(INT32_MAX)));
    succeeded = true;

    GPU_shader_unbind();
    GPU_storagebuf_free(position_buffer);
    GPU_storagebuf_free(cell_buffer);
    GPU_storagebuf_free(next_buffer);
    GPU_storagebuf_free(head_buffer);
    GPU_storagebuf_free(count_buffer);
    GPU_shader_free(clear_shader);
    GPU_shader_free(build_shader);
    GPU_shader_free(count_shader);
  });

  return submitted && succeeded;
}

struct SDTSandWorkspace {
  Shader *integrate_shader = nullptr;
  Shader *clear_shader = nullptr;
  Shader *build_shader = nullptr;
  Shader *neighbor_shader = nullptr;
  Shader *solve_shader = nullptr;
  Shader *collider_shader = nullptr;
  Shader *velocity_shader = nullptr;

  StorageBuf *previous_buffer = nullptr;
  StorageBuf *working_buffer = nullptr;
  StorageBuf *scratch_buffer = nullptr;
  StorageBuf *velocity_buffer = nullptr;
  StorageBuf *sleep_buffer = nullptr;
  StorageBuf *cell_buffer = nullptr;
  StorageBuf *next_buffer = nullptr;
  StorageBuf *head_buffer = nullptr;
  StorageBuf *count_buffer = nullptr;
  StorageBuf *neighbor_count_buffer = nullptr;
  StorageBuf *neighbor_index_buffer = nullptr;
  StorageBuf *contact_lambda_buffer = nullptr;
  StorageBuf *support_buffer = nullptr;
  StorageBuf *triangle_buffer = nullptr;
  StorageBuf *previous_triangle_buffer = nullptr;
  StorageBuf *bvh_buffer = nullptr;

  int64_t particle_count = 0;
  uint32_t bucket_count = 0;
  int64_t triangle_vertex_count = 0;
  int64_t bvh_float4_count = 0;
  float3 previous_gravity = float3(0.0f);
  bool has_previous_gravity = false;
};

static SDTSandWorkspace sdt_sand_workspace;

static void sdt_sand_workspace_free_particle_buffers(SDTSandWorkspace &workspace)
{
  auto free_buffer = [](StorageBuf *&buffer) {
    if (buffer != nullptr) {
      GPU_storagebuf_free(buffer);
      buffer = nullptr;
    }
  };
  free_buffer(workspace.previous_buffer);
  free_buffer(workspace.working_buffer);
  free_buffer(workspace.scratch_buffer);
  free_buffer(workspace.velocity_buffer);
  free_buffer(workspace.sleep_buffer);
  free_buffer(workspace.cell_buffer);
  free_buffer(workspace.next_buffer);
  free_buffer(workspace.head_buffer);
  free_buffer(workspace.count_buffer);
  free_buffer(workspace.neighbor_count_buffer);
  free_buffer(workspace.neighbor_index_buffer);
  free_buffer(workspace.contact_lambda_buffer);
  free_buffer(workspace.support_buffer);
  workspace.particle_count = 0;
  workspace.bucket_count = 0;
}

static void sdt_sand_workspace_free_triangle_buffer(SDTSandWorkspace &workspace)
{
  if (workspace.triangle_buffer != nullptr) {
    GPU_storagebuf_free(workspace.triangle_buffer);
    workspace.triangle_buffer = nullptr;
  }
  if (workspace.previous_triangle_buffer != nullptr) {
    GPU_storagebuf_free(workspace.previous_triangle_buffer);
    workspace.previous_triangle_buffer = nullptr;
  }
  if (workspace.bvh_buffer != nullptr) {
    GPU_storagebuf_free(workspace.bvh_buffer);
    workspace.bvh_buffer = nullptr;
  }
  workspace.triangle_vertex_count = 0;
  workspace.bvh_float4_count = 0;
  workspace.has_previous_gravity = false;
}

static void sdt_sand_workspace_clear_on_worker()
{
  SDTSandWorkspace &workspace = sdt_sand_workspace;
  sdt_sand_workspace_free_particle_buffers(workspace);
  sdt_sand_workspace_free_triangle_buffer(workspace);
  auto free_shader = [](Shader *&shader) {
    if (shader != nullptr) {
      GPU_shader_free(shader);
      shader = nullptr;
    }
  };
  free_shader(workspace.integrate_shader);
  free_shader(workspace.clear_shader);
  free_shader(workspace.build_shader);
  free_shader(workspace.neighbor_shader);
  free_shader(workspace.solve_shader);
  free_shader(workspace.collider_shader);
  free_shader(workspace.velocity_shader);
}

void GPU_sdt_sand_cache_clear()
{
  GPU_compute_worker_sync([]() { sdt_sand_workspace_clear_on_worker(); });
}

bool GPU_sdt_sand_step(MutableSpan<float4> positions,
                       MutableSpan<float4> velocities,
                       MutableSpan<int> sleep_counters,
                       const Span<float4> collider_triangle_vertices,
                       const Span<float4> previous_collider_triangle_vertices,
                       const Span<float4> collider_bvh_data,
                       const float delta_time,
                       const float3 &gravity,
                       const float particle_radius,
                       const float contact_compliance,
                       const int constraint_iterations,
                       const bool collider_double_sided,
                       const float correction_velocity_influence,
                       const float contact_damping,
                       const float static_friction,
                       const float dynamic_friction,
                       const bool enable_sleep,
                       const float sleep_speed,
                       const float wake_speed,
                       const int sleep_frames,
                       int &r_contact_count,
                       int &r_sleeping_count,
                       const int substeps)
{
  r_contact_count = 0;
  r_sleeping_count = 0;
  if (std::getenv("SDT_GPU_NODE_DEBUG") != nullptr) {
    std::printf("SDT_GPU_STEP_ENTRY: particles=%lld velocities=%lld sleep=%lld triangles=%lld previous_triangles=%lld bvh=%lld dt=%.9f radius=%.9f iterations=%d sleep_frames=%d substeps=%d\n",
                static_cast<long long>(positions.size()),
                static_cast<long long>(velocities.size()),
                static_cast<long long>(sleep_counters.size()),
                static_cast<long long>(collider_triangle_vertices.size()),
                static_cast<long long>(previous_collider_triangle_vertices.size()),
                static_cast<long long>(collider_bvh_data.size()),
                double(delta_time),
                double(particle_radius),
                constraint_iterations,
                sleep_frames,
                substeps);
  }
  if (positions.is_empty() || positions.size() != velocities.size() ||
      positions.size() != sleep_counters.size() || delta_time <= 0.0f ||
      particle_radius <= 0.0f || constraint_iterations < 1 || positions.size() > (1 << 29) ||
      collider_triangle_vertices.size() % 3 != 0 || collider_bvh_data.size() % 3 != 0 ||
      sleep_frames < 1 || substeps < 1 || substeps > 16)
  {
    return false;
  }
  if (!previous_collider_triangle_vertices.is_empty() &&
      previous_collider_triangle_vertices.size() != collider_triangle_vertices.size())
  {
    return false;
  }
  const Span<float4> effective_previous_collider =
      previous_collider_triangle_vertices.is_empty() ? collider_triangle_vertices :
                                                       previous_collider_triangle_vertices;
  bool collider_wake_active = false;
  float3 collider_wake_minimum(FLT_MAX);
  float3 collider_wake_maximum(-FLT_MAX);
  for (int triangle = 0; triangle < int(collider_triangle_vertices.size() / 3); triangle++) {
    if (collider_triangle_vertices[triangle * 3].w <= 0.5f) {
      continue;
    }
    bool triangle_moved = false;
    for (const int vertex : IndexRange(3)) {
      const int index = triangle * 3 + vertex;
      const float3 motion = collider_triangle_vertices[index].xyz() -
                            effective_previous_collider[index].xyz();
      triangle_moved |= math::dot(motion, motion) > 1.0e-12f;
    }
    if (!triangle_moved) {
      continue;
    }
    collider_wake_active = true;
    for (const int vertex : IndexRange(3)) {
      const int index = triangle * 3 + vertex;
      collider_wake_minimum = math::min(
          collider_wake_minimum,
          math::min(collider_triangle_vertices[index].xyz(),
                    effective_previous_collider[index].xyz()));
      collider_wake_maximum = math::max(
          collider_wake_maximum,
          math::max(collider_triangle_vertices[index].xyz(),
                    effective_previous_collider[index].xyz()));
    }
  }
  if (collider_wake_active) {
    const float wake_margin = particle_radius * 2.0f;
    collider_wake_minimum -= float3(wake_margin);
    collider_wake_maximum += float3(wake_margin);
  }

  const uint32_t requested_bucket_count = std::max<uint32_t>(
      1024u, uint32_t(positions.size()) * 2u);
  const uint32_t bucket_count = std::bit_ceil(requested_bucket_count);
  bool succeeded = false;

  const bool submitted = GPU_compute_worker_sync([&]() {
    SDTSandWorkspace &workspace = sdt_sand_workspace;
    std::array<Shader *, 7> cached_shaders = {workspace.integrate_shader,
                                              workspace.clear_shader,
                                              workspace.build_shader,
                                              workspace.neighbor_shader,
                                              workspace.solve_shader,
                                              workspace.collider_shader,
                                              workspace.velocity_shader};
    if (std::any_of(cached_shaders.begin(),
                    cached_shaders.end(),
                    [](Shader *shader) { return shader == nullptr; }))
    {
      sdt_sand_workspace_clear_on_worker();
      workspace.integrate_shader = GPU_shader_create_from_info_name("sdt_sand_integrate");
      workspace.clear_shader = GPU_shader_create_from_info_name("sdt_sand_grid_clear");
      workspace.build_shader = GPU_shader_create_from_info_name("sdt_sand_grid_build");
      workspace.neighbor_shader = GPU_shader_create_from_info_name("sdt_sand_contact_build");
      workspace.solve_shader = GPU_shader_create_from_info_name("sdt_sand_contact_solve");
      workspace.collider_shader = GPU_shader_create_from_info_name("sdt_sand_collider_solve");
      workspace.velocity_shader = GPU_shader_create_from_info_name("sdt_sand_velocity_update");
      cached_shaders = {workspace.integrate_shader,
                        workspace.clear_shader,
                        workspace.build_shader,
                        workspace.neighbor_shader,
                        workspace.solve_shader,
                        workspace.collider_shader,
                        workspace.velocity_shader};
      if (std::any_of(cached_shaders.begin(),
                      cached_shaders.end(),
                      [](Shader *shader) { return shader == nullptr; }))
      {
        if (std::getenv("SDT_GPU_NODE_DEBUG") != nullptr) {
          std::printf("SDT_GPU_SHADER_FAILURE: integrate=%s clear=%s build=%s neighbor=%s solve=%s collider=%s velocity=%s\n",
                      workspace.integrate_shader ? "yes" : "no",
                      workspace.clear_shader ? "yes" : "no",
                      workspace.build_shader ? "yes" : "no",
                      workspace.neighbor_shader ? "yes" : "no",
                      workspace.solve_shader ? "yes" : "no",
                      workspace.collider_shader ? "yes" : "no",
                      workspace.velocity_shader ? "yes" : "no");
        }
        sdt_sand_workspace_clear_on_worker();
        return;
      }
    }

    const bool gravity_changed = workspace.has_previous_gravity &&
                                 math::distance_squared(workspace.previous_gravity, gravity) >
                                     1.0e-10f;
    workspace.previous_gravity = gravity;
    workspace.has_previous_gravity = true;

    if (workspace.particle_count != int64_t(positions.size()) ||
        workspace.bucket_count != bucket_count)
    {
      sdt_sand_workspace_free_particle_buffers(workspace);
      workspace.previous_buffer = GPU_storagebuf_create_ex(
          positions.size_in_bytes(), nullptr, GPU_USAGE_DYNAMIC, "SDT previous positions");
      workspace.working_buffer = GPU_storagebuf_create_ex(
          positions.size_in_bytes(), nullptr, GPU_USAGE_DYNAMIC, "SDT working positions");
      workspace.scratch_buffer = GPU_storagebuf_create_ex(
          positions.size_in_bytes(), nullptr, GPU_USAGE_DEVICE_ONLY, "SDT scratch positions");
      workspace.velocity_buffer = GPU_storagebuf_create_ex(
          velocities.size_in_bytes(), nullptr, GPU_USAGE_DYNAMIC, "SDT sand velocities");
      workspace.sleep_buffer = GPU_storagebuf_create_ex(
          sleep_counters.size_in_bytes(), nullptr, GPU_USAGE_DYNAMIC, "SDT sand sleep counters");
      workspace.cell_buffer = GPU_storagebuf_create_ex(
          sizeof(int4) * positions.size(), nullptr, GPU_USAGE_DEVICE_ONLY, "SDT grid cells");
      workspace.next_buffer = GPU_storagebuf_create_ex(sizeof(int32_t) * positions.size(),
                                                        nullptr,
                                                        GPU_USAGE_DEVICE_ONLY,
                                                        "SDT grid linked list");
      workspace.head_buffer = GPU_storagebuf_create_ex(sizeof(int32_t) * bucket_count,
                                                        nullptr,
                                                        GPU_USAGE_DEVICE_ONLY,
                                                        "SDT grid bucket heads");
      workspace.count_buffer = GPU_storagebuf_create_ex(
          sizeof(uint32_t), nullptr, GPU_USAGE_DYNAMIC, "SDT contact count");
      constexpr int max_neighbors = 32;
      workspace.neighbor_count_buffer = GPU_storagebuf_create_ex(sizeof(int32_t) * positions.size(),
                                                                  nullptr,
                                                                  GPU_USAGE_DEVICE_ONLY,
                                                                  "SDT neighbor counts");
      workspace.neighbor_index_buffer = GPU_storagebuf_create_ex(
          sizeof(int32_t) * positions.size() * max_neighbors,
          nullptr,
          GPU_USAGE_DEVICE_ONLY,
          "SDT neighbor indices");
      workspace.contact_lambda_buffer = GPU_storagebuf_create_ex(
          sizeof(float) * positions.size() * max_neighbors,
          nullptr,
          GPU_USAGE_DEVICE_ONLY,
          "SDT contact lambdas");
      workspace.support_buffer = GPU_storagebuf_create_ex(sizeof(int32_t) * positions.size(),
                                                           nullptr,
                                                           GPU_USAGE_DEVICE_ONLY,
                                                           "SDT support flags");
      workspace.particle_count = int64_t(positions.size());
      workspace.bucket_count = bucket_count;
    }

    if (workspace.triangle_vertex_count != int64_t(collider_triangle_vertices.size())) {
      sdt_sand_workspace_free_triangle_buffer(workspace);
      if (!collider_triangle_vertices.is_empty()) {
        workspace.triangle_buffer = GPU_storagebuf_create_ex(
            collider_triangle_vertices.size_in_bytes(),
            nullptr,
            GPU_USAGE_DYNAMIC,
            "SDT collider triangles");
        workspace.previous_triangle_buffer = GPU_storagebuf_create_ex(
            collider_triangle_vertices.size_in_bytes(),
            nullptr,
            GPU_USAGE_DYNAMIC,
            "SDT previous collider triangles");
        workspace.triangle_vertex_count = int64_t(collider_triangle_vertices.size());
      }
    }

    if (workspace.bvh_buffer == nullptr ||
        workspace.bvh_float4_count != int64_t(collider_bvh_data.size()))
    {
      if (workspace.bvh_buffer != nullptr) {
        GPU_storagebuf_free(workspace.bvh_buffer);
      }
      workspace.bvh_buffer = GPU_storagebuf_create_ex(
          size_t(std::max<int64_t>(sizeof(float4), collider_bvh_data.size_in_bytes())),
          nullptr,
          GPU_USAGE_DYNAMIC,
          "SDT collider BVH");
      workspace.bvh_float4_count = int64_t(collider_bvh_data.size());
    }

    StorageBuf *previous_buffer = workspace.previous_buffer;
    StorageBuf *working_buffer = workspace.working_buffer;
    StorageBuf *scratch_buffer = workspace.scratch_buffer;
    StorageBuf *velocity_buffer = workspace.velocity_buffer;
    StorageBuf *sleep_buffer = workspace.sleep_buffer;
    StorageBuf *cell_buffer = workspace.cell_buffer;
    StorageBuf *next_buffer = workspace.next_buffer;
    StorageBuf *head_buffer = workspace.head_buffer;
    StorageBuf *count_buffer = workspace.count_buffer;
    StorageBuf *neighbor_count_buffer = workspace.neighbor_count_buffer;
    StorageBuf *neighbor_index_buffer = workspace.neighbor_index_buffer;
    StorageBuf *contact_lambda_buffer = workspace.contact_lambda_buffer;
    StorageBuf *support_buffer = workspace.support_buffer;
    StorageBuf *triangle_buffer = workspace.triangle_buffer;
    StorageBuf *previous_triangle_buffer = workspace.previous_triangle_buffer;
    StorageBuf *bvh_buffer = workspace.bvh_buffer;
    Shader *integrate_shader = workspace.integrate_shader;
    Shader *clear_shader = workspace.clear_shader;
    Shader *build_shader = workspace.build_shader;
    Shader *neighbor_shader = workspace.neighbor_shader;
    Shader *solve_shader = workspace.solve_shader;
    Shader *collider_shader = workspace.collider_shader;
    Shader *velocity_shader = workspace.velocity_shader;

    if (previous_buffer == nullptr || working_buffer == nullptr || scratch_buffer == nullptr ||
        velocity_buffer == nullptr || sleep_buffer == nullptr || cell_buffer == nullptr ||
        next_buffer == nullptr || head_buffer == nullptr || count_buffer == nullptr ||
        neighbor_count_buffer == nullptr || neighbor_index_buffer == nullptr ||
        contact_lambda_buffer == nullptr || support_buffer == nullptr ||
        (!collider_triangle_vertices.is_empty() &&
         (triangle_buffer == nullptr || previous_triangle_buffer == nullptr ||
          bvh_buffer == nullptr)))
    {
      if (std::getenv("SDT_GPU_NODE_DEBUG") != nullptr) {
        std::printf("SDT_GPU_BUFFER_FAILURE: previous=%s working=%s scratch=%s velocity=%s sleep=%s cell=%s next=%s head=%s count=%s neighbor_count=%s neighbor_index=%s lambda=%s support=%s triangle=%s previous_triangle=%s bvh=%s\n",
                    previous_buffer ? "yes" : "no",
                    working_buffer ? "yes" : "no",
                    scratch_buffer ? "yes" : "no",
                    velocity_buffer ? "yes" : "no",
                    sleep_buffer ? "yes" : "no",
                    cell_buffer ? "yes" : "no",
                    next_buffer ? "yes" : "no",
                    head_buffer ? "yes" : "no",
                    count_buffer ? "yes" : "no",
                    neighbor_count_buffer ? "yes" : "no",
                    neighbor_index_buffer ? "yes" : "no",
                    contact_lambda_buffer ? "yes" : "no",
                    support_buffer ? "yes" : "no",
                    triangle_buffer ? "yes" : "no",
                    previous_triangle_buffer ? "yes" : "no",
                    bvh_buffer ? "yes" : "no");
      }
      sdt_sand_workspace_clear_on_worker();
      return;
    }

    GPU_storagebuf_update(previous_buffer, positions.data());
    GPU_storagebuf_update(working_buffer, positions.data());
    GPU_storagebuf_update(velocity_buffer, velocities.data());
    GPU_storagebuf_update(sleep_buffer, sleep_counters.data());
    if (gravity_changed) {
      GPU_storagebuf_clear_to_zero(sleep_buffer);
    }
    if (triangle_buffer != nullptr) {
      GPU_storagebuf_update(triangle_buffer, collider_triangle_vertices.data());
      GPU_storagebuf_update(previous_triangle_buffer, effective_previous_collider.data());
      if (!collider_bvh_data.is_empty()) {
        GPU_storagebuf_update(bvh_buffer, collider_bvh_data.data());
      }
    }

    constexpr int group_size = 256;
    constexpr int max_neighbors = 32;
    const int particle_groups = (int(positions.size()) + group_size - 1) / group_size;
    const int bucket_groups = (int(bucket_count) + group_size - 1) / group_size;
    const int bucket_mask = int(bucket_count - 1);
    const float diameter = particle_radius * 2.0f;
    const float substep_delta_time = delta_time / float(substeps);
    const float contact_alpha = std::max(contact_compliance, 0.0f) /
                                (substep_delta_time * substep_delta_time);
    const int effective_sleep_frames = sleep_frames * substeps;
    float3 support_direction(0.0f, 0.0f, 1.0f);
    if (math::length_squared(gravity) > 1.0e-12f) {
      support_direction = math::normalize(-gravity);
    }

    auto clear_grid = [&](const bool reset_count) {
      GPU_shader_bind(clear_shader);
      GPU_storagebuf_bind(head_buffer,
                          GPU_shader_get_ssbo_binding(clear_shader, "bucket_heads"));
      GPU_storagebuf_bind(count_buffer,
                          GPU_shader_get_ssbo_binding(clear_shader, "contact_count"));
      GPU_shader_uniform_1i(clear_shader, "bucket_count", int(bucket_count));
      GPU_shader_uniform_1b(clear_shader, "reset_contact_count", reset_count);
      GPU_compute_dispatch(clear_shader, bucket_groups, 1, 1);
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    };

    auto build_grid = [&](StorageBuf *position_buffer) {
      GPU_shader_bind(build_shader);
      GPU_storagebuf_bind(position_buffer,
                          GPU_shader_get_ssbo_binding(build_shader, "positions"));
      GPU_storagebuf_bind(cell_buffer,
                          GPU_shader_get_ssbo_binding(build_shader, "particle_cells"));
      GPU_storagebuf_bind(next_buffer,
                          GPU_shader_get_ssbo_binding(build_shader, "particle_next"));
      GPU_storagebuf_bind(head_buffer,
                          GPU_shader_get_ssbo_binding(build_shader, "bucket_heads"));
      GPU_shader_uniform_1i(build_shader, "particle_count", int(positions.size()));
      GPU_shader_uniform_1i(build_shader, "bucket_mask", bucket_mask);
      GPU_shader_uniform_1f(build_shader, "cell_size", diameter);
      GPU_compute_dispatch(build_shader, particle_groups, 1, 1);
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    };

    auto build_contacts = [&]() {
      GPU_shader_bind(neighbor_shader);
      GPU_storagebuf_bind(working_buffer,
                          GPU_shader_get_ssbo_binding(neighbor_shader, "positions"));
      GPU_storagebuf_bind(cell_buffer,
                          GPU_shader_get_ssbo_binding(neighbor_shader, "particle_cells"));
      GPU_storagebuf_bind(next_buffer,
                          GPU_shader_get_ssbo_binding(neighbor_shader, "particle_next"));
      GPU_storagebuf_bind(head_buffer,
                          GPU_shader_get_ssbo_binding(neighbor_shader, "bucket_heads"));
      GPU_storagebuf_bind(neighbor_count_buffer,
                          GPU_shader_get_ssbo_binding(neighbor_shader, "neighbor_counts"));
      GPU_storagebuf_bind(neighbor_index_buffer,
                          GPU_shader_get_ssbo_binding(neighbor_shader, "neighbor_indices"));
      GPU_storagebuf_bind(contact_lambda_buffer,
                          GPU_shader_get_ssbo_binding(neighbor_shader, "contact_lambdas"));
      GPU_storagebuf_bind(count_buffer,
                          GPU_shader_get_ssbo_binding(neighbor_shader, "contact_count"));
      GPU_shader_uniform_1i(neighbor_shader, "particle_count", int(positions.size()));
      GPU_shader_uniform_1i(neighbor_shader, "bucket_mask", bucket_mask);
      GPU_shader_uniform_1f(neighbor_shader, "contact_diameter", diameter);
      GPU_shader_uniform_1i(neighbor_shader, "max_neighbors", max_neighbors);
      GPU_compute_dispatch(neighbor_shader, particle_groups, 1, 1);
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
    };

    auto solve_colliders = [&](const int iteration,
                               const float collider_time_start,
                               const float collider_time_end) {
      if (triangle_buffer == nullptr) {
        return;
      }
      GPU_shader_bind(collider_shader);
      GPU_storagebuf_bind(previous_buffer,
                          GPU_shader_get_ssbo_binding(collider_shader, "previous_positions"));
      GPU_storagebuf_bind(working_buffer,
                          GPU_shader_get_ssbo_binding(collider_shader, "positions_in"));
      GPU_storagebuf_bind(scratch_buffer,
                          GPU_shader_get_ssbo_binding(collider_shader, "positions_out"));
      GPU_storagebuf_bind(triangle_buffer,
                          GPU_shader_get_ssbo_binding(collider_shader, "triangle_vertices"));
      GPU_storagebuf_bind(previous_triangle_buffer,
                          GPU_shader_get_ssbo_binding(collider_shader,
                                                      "previous_triangle_vertices"));
      GPU_storagebuf_bind(sleep_buffer,
                          GPU_shader_get_ssbo_binding(collider_shader, "sleep_counters"));
      GPU_storagebuf_bind(bvh_buffer,
                          GPU_shader_get_ssbo_binding(collider_shader, "bvh_data"));
      GPU_storagebuf_bind(support_buffer,
                          GPU_shader_get_ssbo_binding(collider_shader, "support_flags"));
      GPU_shader_uniform_1i(collider_shader, "particle_count", int(positions.size()));
      GPU_shader_uniform_1i(
          collider_shader, "triangle_count", int(collider_triangle_vertices.size() / 3));
      GPU_shader_uniform_1f(collider_shader, "particle_radius", particle_radius);
      GPU_shader_uniform_1b(collider_shader, "collider_double_sided", collider_double_sided);
      GPU_shader_uniform_1f(collider_shader, "delta_time", substep_delta_time);
      GPU_shader_uniform_1b(collider_shader, "enable_sleep", enable_sleep);
      GPU_shader_uniform_1f(collider_shader, "wake_speed", std::max(wake_speed, 0.0f));
      GPU_shader_uniform_1i(collider_shader, "sleep_frames", effective_sleep_frames);
      GPU_shader_uniform_1i(
          collider_shader, "bvh_node_count", int(collider_bvh_data.size() / 3));
      GPU_shader_uniform_1i(collider_shader, "constraint_iteration", iteration);
      GPU_shader_uniform_1f(
          collider_shader, "static_friction", std::max(static_friction, 0.0f));
      GPU_shader_uniform_1f(
          collider_shader, "dynamic_friction", std::max(dynamic_friction, 0.0f));
      GPU_shader_uniform_1f(collider_shader, "collider_time_start", collider_time_start);
      GPU_shader_uniform_1f(collider_shader, "collider_time_end", collider_time_end);
      GPU_shader_uniform_3f(collider_shader,
                            "support_direction",
                            support_direction.x,
                            support_direction.y,
                            support_direction.z);
      GPU_compute_dispatch(collider_shader, particle_groups, 1, 1);
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
      std::swap(working_buffer, scratch_buffer);
    };

    GPU_storagebuf_clear_to_zero(support_buffer);
    GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

    for (int substep = 0; substep < substeps; substep++) {
      const float collider_time_start = float(substep) / float(substeps);
      const float collider_time_end = float(substep + 1) / float(substeps);

      GPU_shader_bind(integrate_shader);
      GPU_storagebuf_bind(working_buffer,
                          GPU_shader_get_ssbo_binding(integrate_shader, "positions"));
      GPU_storagebuf_bind(velocity_buffer,
                          GPU_shader_get_ssbo_binding(integrate_shader, "velocities"));
      GPU_storagebuf_bind(sleep_buffer,
                          GPU_shader_get_ssbo_binding(integrate_shader, "sleep_counters"));
      GPU_storagebuf_bind(previous_buffer,
                          GPU_shader_get_ssbo_binding(integrate_shader, "previous_positions"));
      GPU_shader_uniform_1i(integrate_shader, "particle_count", int(positions.size()));
      GPU_shader_uniform_1f(integrate_shader, "delta_time", substep_delta_time);
      GPU_shader_uniform_3f(integrate_shader, "gravity", gravity.x, gravity.y, gravity.z);
      GPU_shader_uniform_1b(integrate_shader, "enable_sleep", enable_sleep);
      GPU_shader_uniform_1f(integrate_shader, "wake_speed", std::max(wake_speed, 0.0f));
      GPU_shader_uniform_1i(integrate_shader, "sleep_frames", effective_sleep_frames);
      GPU_shader_uniform_1b(integrate_shader, "collider_wake_active", collider_wake_active);
      GPU_shader_uniform_3f(integrate_shader,
                            "collider_wake_minimum",
                            collider_wake_minimum.x,
                            collider_wake_minimum.y,
                            collider_wake_minimum.z);
      GPU_shader_uniform_3f(integrate_shader,
                            "collider_wake_maximum",
                            collider_wake_maximum.x,
                            collider_wake_maximum.y,
                            collider_wake_maximum.z);
      GPU_compute_dispatch(integrate_shader, particle_groups, 1, 1);
      GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);

      clear_grid(true);
      build_grid(working_buffer);
      build_contacts();

      for (int iteration = 0; iteration < constraint_iterations; iteration++) {
        GPU_shader_bind(solve_shader);
        GPU_storagebuf_bind(working_buffer,
                            GPU_shader_get_ssbo_binding(solve_shader, "positions_in"));
        GPU_storagebuf_bind(scratch_buffer,
                            GPU_shader_get_ssbo_binding(solve_shader, "positions_out"));
        GPU_storagebuf_bind(neighbor_count_buffer,
                            GPU_shader_get_ssbo_binding(solve_shader, "neighbor_counts"));
        GPU_storagebuf_bind(neighbor_index_buffer,
                            GPU_shader_get_ssbo_binding(solve_shader, "neighbor_indices"));
        GPU_storagebuf_bind(contact_lambda_buffer,
                            GPU_shader_get_ssbo_binding(solve_shader, "contact_lambdas"));
        GPU_storagebuf_bind(sleep_buffer,
                            GPU_shader_get_ssbo_binding(solve_shader, "sleep_counters"));
        GPU_storagebuf_bind(velocity_buffer,
                            GPU_shader_get_ssbo_binding(solve_shader, "velocities"));
        GPU_storagebuf_bind(support_buffer,
                            GPU_shader_get_ssbo_binding(solve_shader, "support_flags"));
        GPU_shader_uniform_1i(solve_shader, "particle_count", int(positions.size()));
        GPU_shader_uniform_1f(solve_shader, "contact_diameter", diameter);
        GPU_shader_uniform_1f(solve_shader, "contact_alpha", contact_alpha);
        GPU_shader_uniform_1f(solve_shader, "correction_relaxation", 1.0f);
        GPU_shader_uniform_1b(solve_shader, "enable_sleep", enable_sleep);
        GPU_shader_uniform_1i(solve_shader, "sleep_frames", effective_sleep_frames);
        GPU_shader_uniform_1f(solve_shader, "wake_speed", std::max(wake_speed, 0.0f));
        GPU_shader_uniform_1i(solve_shader, "max_neighbors", max_neighbors);
        GPU_shader_uniform_1f(solve_shader, "contact_slop", diameter * 0.005f);
        GPU_shader_uniform_3f(solve_shader,
                              "support_direction",
                              support_direction.x,
                              support_direction.y,
                              support_direction.z);
        GPU_compute_dispatch(solve_shader, particle_groups, 1, 1);
        GPU_memory_barrier(GPU_BARRIER_SHADER_STORAGE);
        std::swap(working_buffer, scratch_buffer);

        solve_colliders(iteration, collider_time_start, collider_time_end);

      }

      GPU_shader_bind(velocity_shader);
      GPU_storagebuf_bind(previous_buffer,
                          GPU_shader_get_ssbo_binding(velocity_shader, "previous_positions"));
      GPU_storagebuf_bind(working_buffer,
                          GPU_shader_get_ssbo_binding(velocity_shader, "solved_positions"));
      GPU_storagebuf_bind(velocity_buffer,
                          GPU_shader_get_ssbo_binding(velocity_shader, "velocities"));
      GPU_storagebuf_bind(sleep_buffer,
                          GPU_shader_get_ssbo_binding(velocity_shader, "sleep_counters"));
      GPU_storagebuf_bind(support_buffer,
                          GPU_shader_get_ssbo_binding(velocity_shader, "support_flags"));
      GPU_shader_uniform_1i(velocity_shader, "particle_count", int(positions.size()));
      GPU_shader_uniform_1f(velocity_shader, "delta_time", substep_delta_time);
      GPU_shader_uniform_1f(velocity_shader,
                            "correction_velocity_influence",
                            std::clamp(correction_velocity_influence, 0.0f, 1.0f));
      GPU_shader_uniform_1f(
          velocity_shader, "contact_damping", std::clamp(contact_damping, 0.0f, 1.0f));
      GPU_shader_uniform_1f(
          velocity_shader, "static_friction", std::max(static_friction, 0.0f));
      GPU_shader_uniform_1f(
          velocity_shader, "dynamic_friction", std::max(dynamic_friction, 0.0f));
      GPU_shader_uniform_1b(velocity_shader, "enable_sleep", enable_sleep);
      GPU_shader_uniform_1f(velocity_shader, "sleep_speed", std::max(sleep_speed, 0.0f));
      GPU_shader_uniform_1i(velocity_shader, "sleep_frames", effective_sleep_frames);
      GPU_compute_dispatch(velocity_shader, particle_groups, 1, 1);
      GPU_memory_barrier(substep + 1 < substeps ? GPU_BARRIER_SHADER_STORAGE :
                                                 GPU_BARRIER_BUFFER_UPDATE);
    }

    uint32_t contact_count = 0;
    GPU_storagebuf_read(working_buffer, positions.data());
    GPU_storagebuf_read(velocity_buffer, velocities.data());
    GPU_storagebuf_read(sleep_buffer, sleep_counters.data());
    GPU_storagebuf_read(count_buffer, &contact_count);
    r_contact_count = int(std::min<uint32_t>(contact_count, uint32_t(INT32_MAX)));
    r_sleeping_count = int(std::count_if(sleep_counters.begin(),
                                         sleep_counters.end(),
                                         [&](const int counter) {
                                           return counter >= effective_sleep_frames;
                                         }));
    succeeded = true;

    GPU_shader_unbind();
  });

  return submitted && succeeded;
}

void GPU_sdt_sand_self_test_from_environment()
{
  const bool integration_test = std::getenv("SDT_GPU_SELF_TEST") != nullptr;
  const bool grid_test = std::getenv("SDT_GPU_GRID_SELF_TEST") != nullptr;
  const bool solver_test = std::getenv("SDT_GPU_SOLVER_SELF_TEST") != nullptr;
  const bool collider_test = std::getenv("SDT_GPU_COLLIDER_SELF_TEST") != nullptr;
  const bool collider_dense_test = std::getenv("SDT_GPU_COLLIDER_DENSE_SELF_TEST") != nullptr;
  const bool sleep_test = std::getenv("SDT_GPU_SLEEP_SELF_TEST") != nullptr;
  const bool moving_collider_test = std::getenv("SDT_GPU_MOVING_COLLIDER_SELF_TEST") != nullptr;

  if (integration_test) {
    std::array<float4, 4> positions = {
      float4(0.0f, 0.0f, 1.0f, 1.0f),
      float4(1.0f, 0.0f, 2.0f, 1.0f),
      float4(0.0f, 1.0f, 3.0f, 1.0f),
      float4(1.0f, 1.0f, 4.0f, 1.0f),
  };
    std::array<float4, 4> velocities = {
      float4(0.0f), float4(0.0f), float4(0.0f), float4(0.0f)};

    const bool dispatched = GPU_sdt_sand_integrate(
        positions, velocities, 0.5f, float3(0, 0, -2));
    bool correct = dispatched;
    for (int i = 0; i < int(positions.size()); i++) {
      correct &= std::abs(velocities[i].z + 1.0f) < 1.0e-6f;
      correct &= std::abs(positions[i].z - (float(i) + 0.5f)) < 1.0e-6f;
    }

    std::printf("SDT_GPU_SELF_TEST: %s (dispatch=%s, z0=%.6f, vz0=%.6f)\n",
                correct ? "PASS" : "FAIL",
                dispatched ? "true" : "false",
                positions[0].z,
                velocities[0].z);
  }

  if (grid_test) {
    const std::array<float4, 4> positions = {
        float4(0.0f, 0.0f, 0.0f, 1.0f),
        float4(1.0f, 0.0f, 0.0f, 1.0f),
        float4(0.0f, 1.0f, 0.0f, 1.0f),
        float4(1.0f, 1.0f, 0.0f, 1.0f),
    };
    int contact_count = 0;
    const bool dispatched = GPU_sdt_sand_count_contacts(positions, 0.6f, contact_count);
    const bool correct = dispatched && contact_count == 4;
    std::printf("SDT_GPU_GRID_SELF_TEST: %s (dispatch=%s, contacts=%d, expected=4)\n",
                correct ? "PASS" : "FAIL",
                dispatched ? "true" : "false",
                contact_count);
  }

  if (solver_test) {
    std::array<float4, 2> positions = {
        float4(0.0f, 0.0f, 0.0f, 1.0f), float4(0.5f, 0.0f, 0.0f, 1.0f)};
    std::array<float4, 2> velocities = {float4(0.0f), float4(0.0f)};
    std::array<int, 2> sleep_counters = {0, 0};
    int contact_count = 0;
    int sleeping_count = 0;
    const bool dispatched = GPU_sdt_sand_step(
        positions,
        velocities,
        sleep_counters,
        {},
        {},
        {},
        0.1f,
        float3(0.0f),
        0.5f,
        0.0f,
        4,
        false,
        0.0f,
        1.0f,
        0.6f,
        0.4f,
        false,
        0.02f,
        0.05f,
        12,
        contact_count,
        sleeping_count);
    const float distance = math::distance(positions[0].xyz(), positions[1].xyz());
    /* The production solver intentionally keeps a 0.5% contact slop to prevent resting-contact
     * chatter, so a unit contact diameter converges to 0.995 rather than 1.0 exactly. */
    const bool correct = dispatched && contact_count == 1 && distance >= 0.9949f;
    std::printf(
        "SDT_GPU_SOLVER_SELF_TEST: %s (dispatch=%s, contacts=%d, distance=%.6f)\n",
        correct ? "PASS" : "FAIL",
        dispatched ? "true" : "false",
        contact_count,
        distance);
  }

  if (collider_test) {
    std::array<float4, 1> positions = {float4(0.0f, 0.0f, 0.166666627f, 1.0f)};
    std::array<float4, 1> velocities = {float4(0.0f, 0.0f, -20.0f, 0.0f)};
    std::array<int, 1> sleep_counters = {0};
    const std::array<float4, 3> triangles = {
        float4(-10.0f, -10.0f, 0.0f, 1.0f),
        float4(10.0f, -10.0f, 0.0f, 1.0f),
        float4(0.0f, 10.0f, 0.0f, 1.0f),
    };
    int contact_count = 0;
    int sleeping_count = 0;
    const bool dispatched = GPU_sdt_sand_step(positions,
                                               velocities,
                                               sleep_counters,
                                               triangles,
                                               {},
                                               {},
                                               1.0f / 24.0f,
                                               float3(0.0f),
                                               0.02f,
                                               0.0f,
                                               4,
                                               false,
                                               0.0f,
                                               1.0f,
                                               0.6f,
                                               0.4f,
                                               false,
                                               0.02f,
                                               0.05f,
                                               12,
                                               contact_count,
                                               sleeping_count);
    const bool correct = dispatched && std::abs(positions[0].z - 0.02f) < 1.0e-5f &&
                         std::abs(velocities[0].z) < 1.0e-5f;
    std::printf("SDT_GPU_COLLIDER_SELF_TEST: %s (dispatch=%s, z=%.6f, vz=%.6f)\n",
                correct ? "PASS" : "FAIL",
                dispatched ? "true" : "false",
                positions[0].z,
                velocities[0].z);
  }

  if (collider_dense_test) {
    constexpr int nx = 20;
    constexpr int ny = 20;
    constexpr int nz = 10;
    constexpr float spacing = 0.045f;
    Vector<float4> positions;
    Vector<float4> velocities;
    Vector<int> sleep_counters;
    positions.reserve(nx * ny * nz);
    velocities.reserve(nx * ny * nz);
    sleep_counters.reserve(nx * ny * nz);
    for (int z = 0; z < nz; z++) {
      for (int y = 0; y < ny; y++) {
        for (int x = 0; x < nx; x++) {
          positions.append(float4((x - (nx - 1) * 0.5f) * spacing,
                                  (y - (ny - 1) * 0.5f) * spacing,
                                  0.8f + z * spacing,
                                  1.0f));
          velocities.append(float4(0.0f));
          sleep_counters.append(0);
        }
      }
    }
    const std::array<float4, 6> triangles = {
        float4(-2.0f, -2.0f, 0.0f, 1.0f),
        float4(2.0f, -2.0f, 0.0f, 1.0f),
        float4(2.0f, 2.0f, 0.0f, 1.0f),
        float4(-2.0f, -2.0f, 0.0f, 1.0f),
        float4(2.0f, 2.0f, 0.0f, 1.0f),
        float4(-2.0f, 2.0f, 0.0f, 1.0f),
    };
    bool dispatched = true;
    int contact_count = 0;
    int sleeping_count = 0;
    for (int frame = 2; frame <= 12; frame++) {
      dispatched &= GPU_sdt_sand_step(positions,
                                      velocities,
                                      sleep_counters,
                                      triangles,
                                      {},
                                      {},
                                      1.0f / 24.0f,
                                      float3(0.0f, 0.0f, -9.81f),
                                      0.02f,
                                      0.0f,
                                      4,
                                      false,
                                      0.0f,
                                      1.0f,
                                      0.6f,
                                      0.4f,
                                      false,
                                      0.02f,
                                      0.05f,
                                      12,
                                      contact_count,
                                      sleeping_count);
    }
    float minimum_z = FLT_MAX;
    int below_plane = 0;
    for (const float4 &position : positions) {
      minimum_z = std::min(minimum_z, position.z);
      below_plane += position.z < -1.0e-4f ? 1 : 0;
    }
    const bool correct = dispatched && below_plane == 0 && minimum_z >= 0.019f;
    std::printf(
        "SDT_GPU_COLLIDER_DENSE_SELF_TEST: %s (dispatch=%s, points=%lld, min_z=%.6f, below_plane=%d)\n",
        correct ? "PASS" : "FAIL",
        dispatched ? "true" : "false",
        static_cast<long long>(positions.size()),
        minimum_z,
        below_plane);
  }

  if (sleep_test) {
    std::array<float4, 1> positions = {float4(0.0f, 0.0f, 0.02f, 1.0f)};
    std::array<float4, 1> velocities = {float4(0.0f)};
    std::array<int, 1> sleep_counters = {0};
    const std::array<float4, 3> triangles = {
        float4(-10.0f, -10.0f, 0.0f, 0.0f),
        float4(10.0f, -10.0f, 0.0f, 0.0f),
        float4(0.0f, 10.0f, 0.0f, 0.0f),
    };
    bool dispatched = true;
    int contact_count = 0;
    int sleeping_count = 0;
    for (int frame = 0; frame < 4; frame++) {
      dispatched &= GPU_sdt_sand_step(positions,
                                      velocities,
                                      sleep_counters,
                                      triangles,
                                      {},
                                      {},
                                      1.0f / 24.0f,
                                      float3(0.0f, 0.0f, -9.81f),
                                      0.02f,
                                      0.0f,
                                      4,
                                      false,
                                      0.0f,
                                      1.0f,
                                      0.6f,
                                      0.4f,
                                      true,
                                      0.02f,
                                      0.05f,
                                      3,
                                      contact_count,
                                      sleeping_count);
    }
    const bool slept = sleeping_count == 1 && sleep_counters[0] >= 3 &&
                       math::length(velocities[0].xyz()) < 1.0e-6f;
    velocities[0] = float4(1.0f, 0.0f, 0.0f, 0.0f);
    dispatched &= GPU_sdt_sand_step(positions,
                                    velocities,
                                    sleep_counters,
                                    triangles,
                                    {},
                                    {},
                                    1.0f / 24.0f,
                                    float3(0.0f, 0.0f, -9.81f),
                                    0.02f,
                                    0.0f,
                                    4,
                                    false,
                                    0.0f,
                                    1.0f,
                                    0.6f,
                                    0.4f,
                                    true,
                                    0.02f,
                                    0.05f,
                                    3,
                                    contact_count,
                                    sleeping_count);
    const bool woke = sleeping_count == 0 && sleep_counters[0] == 0 &&
                      positions[0].x > 0.01f;
    std::array<float4, 2> contact_positions = {
        float4(0.0f, 0.0f, 0.0f, 1.0f), float4(0.9f, 0.0f, 0.0f, 1.0f)};
    std::array<float4, 2> contact_velocities = {
        float4(0.0f), float4(-1.0f, 0.0f, 0.0f, 0.0f)};
    std::array<int, 2> contact_sleep_counters = {3, 0};
    dispatched &= GPU_sdt_sand_step(contact_positions,
                                    contact_velocities,
                                    contact_sleep_counters,
                                    {},
                                    {},
                                    {},
                                    0.1f,
                                    float3(0.0f),
                                    0.5f,
                                    0.0f,
                                    4,
                                    false,
                                    0.0f,
                                    1.0f,
                                    0.6f,
                                    0.4f,
                                    true,
                                    0.02f,
                                    0.05f,
                                    3,
                                    contact_count,
                                    sleeping_count);
    const bool contact_woke = contact_sleep_counters[0] < 3 && sleeping_count == 0;
    const bool correct = dispatched && slept && woke && contact_woke;
    std::printf(
        "SDT_GPU_SLEEP_SELF_TEST: %s (dispatch=%s, slept=%s, velocity_woke=%s, contact_woke=%s, x=%.6f, counter=%d)\n",
        correct ? "PASS" : "FAIL",
        dispatched ? "true" : "false",
        slept ? "true" : "false",
        woke ? "true" : "false",
        contact_woke ? "true" : "false",
        positions[0].x,
        sleep_counters[0]);
  }

  if (moving_collider_test) {
    std::array<float4, 1> positions = {float4(0.0f, 0.0f, 0.0f, 1.0f)};
    std::array<float4, 1> velocities = {float4(0.0f)};
    std::array<int, 1> sleep_counters = {3};
    const std::array<float4, 3> previous_triangles = {
        float4(-10.0f, -10.0f, -1.0f, 1.0f),
        float4(10.0f, -10.0f, -1.0f, 1.0f),
        float4(0.0f, 10.0f, -1.0f, 1.0f),
    };
    const std::array<float4, 3> triangles = {
        float4(-10.0f, -10.0f, 1.0f, 1.0f),
        float4(10.0f, -10.0f, 1.0f, 1.0f),
        float4(0.0f, 10.0f, 1.0f, 1.0f),
    };
    int contact_count = 0;
    int sleeping_count = 0;
    const bool dispatched = GPU_sdt_sand_step(positions,
                                               velocities,
                                               sleep_counters,
                                               triangles,
                                               previous_triangles,
                                               {},
                                               0.1f,
                                               float3(0.0f),
                                               0.1f,
                                               0.0f,
                                               4,
                                               false,
                                               0.0f,
                                               1.0f,
                                               0.6f,
                                               0.4f,
                                               true,
                                               0.02f,
                                               0.05f,
                                               3,
                                               contact_count,
                                               sleeping_count);
    const bool correct = dispatched && positions[0].z > 1.09f && sleep_counters[0] < 3 &&
                         sleeping_count == 0;
    std::printf(
        "SDT_GPU_MOVING_COLLIDER_SELF_TEST: %s (dispatch=%s, z=%.6f, sleeping=%d, counter=%d)\n",
        correct ? "PASS" : "FAIL",
        dispatched ? "true" : "false",
        positions[0].z,
        sleeping_count,
        sleep_counters[0]);
  }
}

}  // namespace blender::gpu
