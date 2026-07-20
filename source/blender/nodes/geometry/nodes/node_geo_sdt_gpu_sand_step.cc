/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "BKE_attribute.hh"
#include "BKE_mesh.hh"
#include "BKE_pointcloud.hh"

#include "BLI_vector.hh"

#include "DNA_mesh_types.h"
#include "DNA_pointcloud_types.h"

#include "GPU_sdt_sand.hh"

#include "node_geometry_util.hh"

#include <algorithm>
#include <bit>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>

namespace blender::nodes::node_geo_sdt_gpu_sand_step_cc {

static void node_declare(NodeDeclarationBuilder &b)
{
  b.add_input<decl::Geometry>("Geometry"_ustr)
      .supported_type(GeometryComponent::Type::PointCloud)
      .description("Point cloud state to advance by one simulation step");
  b.add_input<decl::Geometry>("Static Collider"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Immobile collision geometry; only particles supported by this geometry may sleep");
  b.add_input<decl::Geometry>("Active Collider"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Interactive collision geometry; nearby and contacting particles remain awake");
  b.add_input<decl::Geometry>("Previous Active Collider"_ustr)
      .supported_type(GeometryComponent::Type::Mesh)
      .description("Previous-frame active collider state for swept collision and local wake-up");
  b.add_input<decl::Float>("Delta Time"_ustr)
      .default_value(1.0f / 24.0f)
      .min(0.0f)
      .subtype(PROP_TIME_ABSOLUTE);
  b.add_input<decl::Vector>("Gravity"_ustr).default_value(float3(0.0f, 0.0f, -9.81f));
  b.add_input<decl::Float>("Particle Radius"_ustr)
      .default_value(0.02f)
      .min(0.0f)
      .subtype(PROP_DISTANCE);
  b.add_input<decl::Float>("Contact Compliance"_ustr).default_value(0.0f).min(0.0f);
  b.add_input<decl::Int>("Constraint Iterations"_ustr).default_value(4).min(1).max(100);
  b.add_input<decl::Int>("Substeps"_ustr)
      .default_value(1)
      .min(1)
      .max(16)
      .description("GPU-resident simulation substeps per frame; improves small-particle collision robustness");
  b.add_input<decl::Bool>("Double Sided Collider"_ustr)
      .default_value(false)
      .description("Use both mesh sides; leave disabled for robust oriented container surfaces");
  b.add_input<decl::Float>("Correction Velocity Influence"_ustr)
      .default_value(0.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("How much positional penetration correction is converted into velocity");
  b.add_input<decl::Float>("Contact Damping"_ustr)
      .default_value(1.0f)
      .min(0.0f)
      .max(1.0f)
      .subtype(PROP_FACTOR)
      .description("Remove velocity directed into active particle or collider contacts");
  b.add_input<decl::Float>("Static Friction"_ustr)
      .default_value(0.6f)
      .min(0.0f)
      .description("Stop low-speed tangential motion at active contacts");
  b.add_input<decl::Float>("Dynamic Friction"_ustr)
      .default_value(0.4f)
      .min(0.0f)
      .description("Reduce sliding speed at active contacts");
  b.add_input<decl::Bool>("Enable Sleep"_ustr).default_value(true);
  b.add_input<decl::Float>("Sleep Speed"_ustr)
      .default_value(0.02f)
      .min(0.0f)
      .subtype(PROP_VELOCITY);
  b.add_input<decl::Float>("Wake Speed"_ustr)
      .default_value(0.05f)
      .min(0.0f)
      .subtype(PROP_VELOCITY);
  b.add_input<decl::Int>("Sleep Frames"_ustr).default_value(12).min(1).max(1000);

  b.add_output<decl::Geometry>("Geometry"_ustr).propagate_all();
  b.add_output<decl::Bool>("GPU Active"_ustr)
      .description("True when this step was executed by the GPU backend");
  b.add_output<decl::Int>("Contacts"_ustr)
      .description("Unique overlapping particle pairs found by the GPU uniform grid");
  b.add_output<decl::Int>("Sleeping"_ustr)
      .description("Particles currently skipping integration until woken by velocity or contact");
  b.add_output<decl::Geometry>("Active Collider State"_ustr)
      .description("Current active collider to store as the next simulation frame's previous state");
}

static void append_collider_triangles(const GeometrySet &geometry,
                                      const bool is_active,
                                      Vector<float4> &triangles)
{
  if (const Mesh *mesh = geometry.get_mesh()) {
    const Span<float3> positions = mesh->vert_positions();
    const Span<int> corner_verts = mesh->corner_verts();
    const Span<int3> corner_tris = mesh->corner_tris();
    triangles.reserve(corner_tris.size() * 3);
    for (const int3 &corner_tri : corner_tris) {
      const float collider_class = is_active ? 1.0f : 0.0f;
      triangles.append(float4(positions[corner_verts[corner_tri.x]], collider_class));
      triangles.append(float4(positions[corner_verts[corner_tri.y]], collider_class));
      triangles.append(float4(positions[corner_verts[corner_tri.z]], collider_class));
    }
  }
}

struct ColliderTriangleBounds {
  float3 minimum;
  float3 maximum;
  float3 centroid;
};

static void build_collider_bvh(Vector<float4> &triangles,
                               Vector<float4> &previous_triangles,
                               Vector<float4> &r_bvh_data)
{
  const int triangle_count = int(triangles.size() / 3);
  if (triangle_count == 0) {
    return;
  }

  const Span<float4> previous = previous_triangles.is_empty() ? Span<float4>(triangles) :
                                                                Span<float4>(previous_triangles);
  Vector<ColliderTriangleBounds> bounds(triangle_count);
  Vector<int> order(triangle_count);
  for (const int triangle : IndexRange(triangle_count)) {
    float3 minimum(std::numeric_limits<float>::max());
    float3 maximum(std::numeric_limits<float>::lowest());
    for (const int vertex : IndexRange(3)) {
      const float3 current = triangles[triangle * 3 + vertex].xyz();
      const float3 old = previous[triangle * 3 + vertex].xyz();
      minimum = math::min(minimum, math::min(current, old));
      maximum = math::max(maximum, math::max(current, old));
    }
    bounds[triangle] = {minimum, maximum, (minimum + maximum) * 0.5f};
    order[triangle] = triangle;
  }

  struct Node {
    float3 minimum;
    float3 maximum;
    int4 data;
  };
  Vector<Node> nodes;
  constexpr int leaf_size = 4;
  std::function<int(int, int)> build_node = [&](const int first, const int count) {
    float3 minimum(std::numeric_limits<float>::max());
    float3 maximum(std::numeric_limits<float>::lowest());
    float3 centroid_minimum(std::numeric_limits<float>::max());
    float3 centroid_maximum(std::numeric_limits<float>::lowest());
    for (const int i : IndexRange(first, count)) {
      const ColliderTriangleBounds &item = bounds[order[i]];
      minimum = math::min(minimum, item.minimum);
      maximum = math::max(maximum, item.maximum);
      centroid_minimum = math::min(centroid_minimum, item.centroid);
      centroid_maximum = math::max(centroid_maximum, item.centroid);
    }

    const int node_index = int(nodes.size());
    nodes.append({minimum, maximum, int4(-1, -1, first, count)});
    if (count <= leaf_size) {
      return node_index;
    }

    const float3 extent = centroid_maximum - centroid_minimum;
    const int axis = extent.y > extent.x ? (extent.z > extent.y ? 2 : 1) :
                                           (extent.z > extent.x ? 2 : 0);
    const int middle = first + count / 2;
    std::nth_element(order.begin() + first,
                     order.begin() + middle,
                     order.begin() + first + count,
                     [&](const int a, const int b) {
                       return bounds[a].centroid[axis] < bounds[b].centroid[axis];
                     });
    const int left = build_node(first, middle - first);
    const int right = build_node(middle, first + count - middle);
    nodes[node_index].data = int4(left, right, 0, 0);
    return node_index;
  };
  build_node(0, triangle_count);

  Vector<float4> sorted_triangles(triangles.size());
  Vector<float4> sorted_previous(previous_triangles.size());
  for (const int sorted_index : IndexRange(triangle_count)) {
    const int source = order[sorted_index];
    for (const int vertex : IndexRange(3)) {
      sorted_triangles[sorted_index * 3 + vertex] = triangles[source * 3 + vertex];
      if (!previous_triangles.is_empty()) {
        sorted_previous[sorted_index * 3 + vertex] = previous_triangles[source * 3 + vertex];
      }
    }
  }
  triangles = std::move(sorted_triangles);
  if (!previous_triangles.is_empty()) {
    previous_triangles = std::move(sorted_previous);
  }

  r_bvh_data.reserve(nodes.size() * 3);
  for (const Node &node : nodes) {
    r_bvh_data.append(float4(node.minimum, 0.0f));
    r_bvh_data.append(float4(node.maximum, 0.0f));
    r_bvh_data.append(std::bit_cast<float4>(node.data));
  }
}

static void integrate_cpu(MutableSpan<float3> positions,
                          MutableSpan<float3> velocities,
                          const float delta_time,
                          const float3 &gravity)
{
  for (const int i : positions.index_range()) {
    velocities[i] += gravity * delta_time;
    positions[i] += velocities[i] * delta_time;
  }
}

static void node_geo_exec(GeoNodeExecParams params)
{
  GeometrySet geometry = params.extract_input<GeometrySet>("Geometry"_ustr);
  GeometrySet static_collider_geometry = params.extract_input<GeometrySet>("Static Collider"_ustr);
  GeometrySet active_collider_geometry = params.extract_input<GeometrySet>("Active Collider"_ustr);
  GeometrySet previous_active_collider_geometry = params.extract_input<GeometrySet>(
      "Previous Active Collider"_ustr);
  const float delta_time = params.extract_input<float>("Delta Time"_ustr);
  const float3 gravity = params.extract_input<float3>("Gravity"_ustr);
  const float particle_radius = params.extract_input<float>("Particle Radius"_ustr);
  const float contact_compliance = params.extract_input<float>("Contact Compliance"_ustr);
  const int constraint_iterations = params.extract_input<int>("Constraint Iterations"_ustr);
  const int substeps = params.extract_input<int>("Substeps"_ustr);
  const bool collider_double_sided = params.extract_input<bool>("Double Sided Collider"_ustr);
  const float correction_velocity_influence = params.extract_input<float>(
      "Correction Velocity Influence"_ustr);
  const float contact_damping = params.extract_input<float>("Contact Damping"_ustr);
  const float static_friction = params.extract_input<float>("Static Friction"_ustr);
  const float dynamic_friction = params.extract_input<float>("Dynamic Friction"_ustr);
  const bool enable_sleep = params.extract_input<bool>("Enable Sleep"_ustr);
  const float sleep_speed = params.extract_input<float>("Sleep Speed"_ustr);
  const float wake_speed = params.extract_input<float>("Wake Speed"_ustr);
  const int sleep_frames = params.extract_input<int>("Sleep Frames"_ustr);

  PointCloud *pointcloud = geometry.get_pointcloud_for_write();
  if (pointcloud == nullptr || pointcloud->totpoint == 0 || delta_time == 0.0f) {
    params.set_output("Geometry"_ustr, std::move(geometry));
    params.set_output("GPU Active"_ustr, false);
    params.set_output("Contacts"_ustr, 0);
    params.set_output("Sleeping"_ustr, 0);
    params.set_output("Active Collider State"_ustr, std::move(active_collider_geometry));
    return;
  }

  MutableSpan<float3> positions = pointcloud->positions_for_write();
  bke::SpanAttributeWriter<float3> velocity_writer =
      pointcloud->attributes_for_write().lookup_or_add_for_write_span<float3>(
          "velocity", bke::AttrDomain::Point);
  MutableSpan<float3> velocities = velocity_writer.span;
  bke::SpanAttributeWriter<int> sleep_writer =
      pointcloud->attributes_for_write().lookup_or_add_for_write_span<int>(
          "sdt_sleep_counter", bke::AttrDomain::Point);

  Vector<float4> gpu_positions(pointcloud->totpoint);
  Vector<float4> gpu_velocities(pointcloud->totpoint);
  for (const int i : positions.index_range()) {
    gpu_positions[i] = float4(positions[i], 1.0f);
    gpu_velocities[i] = float4(velocities[i], 0.0f);
  }

  Vector<float4> collider_triangles;
  Vector<float4> previous_collider_triangles;
  append_collider_triangles(static_collider_geometry, false, collider_triangles);
  append_collider_triangles(static_collider_geometry, false, previous_collider_triangles);
  const int64_t current_active_start = collider_triangles.size();
  append_collider_triangles(active_collider_geometry, true, collider_triangles);
  append_collider_triangles(previous_active_collider_geometry, true, previous_collider_triangles);
  if (previous_collider_triangles.size() != collider_triangles.size()) {
    previous_collider_triangles.resize(current_active_start);
    for (const int i : IndexRange(current_active_start, collider_triangles.size() - current_active_start)) {
      previous_collider_triangles.append(collider_triangles[i]);
    }
  }
  Vector<float4> collider_bvh_data;
  build_collider_bvh(
      collider_triangles, previous_collider_triangles, collider_bvh_data);
  if (std::getenv("SDT_GPU_NODE_DEBUG") != nullptr) {
    std::printf("SDT_GPU_NODE_DEBUG: points=%d collider_mesh=%s collider_triangles=%lld previous_triangles=%lld dt=%.9f\n",
                pointcloud->totpoint,
                (static_collider_geometry.get_mesh() != nullptr ||
                 active_collider_geometry.get_mesh() != nullptr) ? "yes" : "no",
                static_cast<long long>(collider_triangles.size() / 3),
                static_cast<long long>(previous_collider_triangles.size() / 3),
                double(delta_time));
    if (collider_triangles.size() >= 3) {
      const float4 &a = collider_triangles[0];
      const float4 &b = collider_triangles[1];
      const float4 &c = collider_triangles[2];
      std::printf("SDT_GPU_NODE_DEBUG_TRI: a=(%.6f,%.6f,%.6f) b=(%.6f,%.6f,%.6f) c=(%.6f,%.6f,%.6f)\n",
                  a.x,
                  a.y,
                  a.z,
                  b.x,
                  b.y,
                  b.z,
                  c.x,
                  c.y,
                  c.z);
    }
  }

  int contact_count = 0;
  int sleeping_count = 0;
  const bool debug_gpu_node = std::getenv("SDT_GPU_NODE_DEBUG") != nullptr;
  if (debug_gpu_node) {
    std::printf("SDT_GPU_NODE_DEBUG_BEFORE: p0=(%.9f,%.9f,%.9f) v0=(%.9f,%.9f,%.9f) radius=%.9f\n",
                gpu_positions[0].x,
                gpu_positions[0].y,
                gpu_positions[0].z,
                gpu_velocities[0].x,
                gpu_velocities[0].y,
                gpu_velocities[0].z,
                double(particle_radius));
  }
  const bool gpu_active = gpu::GPU_sdt_sand_step(gpu_positions,
                                                 gpu_velocities,
                                                 sleep_writer.span,
                                                 collider_triangles,
                                                 previous_collider_triangles,
                                                 collider_bvh_data,
                                                 delta_time,
                                                 gravity,
                                                 particle_radius,
                                                 contact_compliance,
                                                 constraint_iterations,
                                                 collider_double_sided,
                                                 correction_velocity_influence,
                                                 contact_damping,
                                                 static_friction,
                                                 dynamic_friction,
                                                 enable_sleep,
                                                 sleep_speed,
                                                 wake_speed,
                                                 sleep_frames,
                                                 contact_count,
                                                 sleeping_count,
                                                 substeps);
  if (debug_gpu_node) {
    std::printf("SDT_GPU_NODE_DEBUG_AFTER: active=%s p0=(%.9f,%.9f,%.9f) v0=(%.9f,%.9f,%.9f)\n",
                gpu_active ? "yes" : "no",
                gpu_positions[0].x,
                gpu_positions[0].y,
                gpu_positions[0].z,
                gpu_velocities[0].x,
                gpu_velocities[0].y,
                gpu_velocities[0].z);
  }
  if (gpu_active) {
    for (const int i : positions.index_range()) {
      positions[i] = gpu_positions[i].xyz();
      velocities[i] = gpu_velocities[i].xyz();
    }
  }
  else {
    integrate_cpu(positions, velocities, delta_time, gravity);
    sleep_writer.span.fill(0);
    params.error_message_add(NodeWarningType::Warning,
                             "GPU compute unavailable; SDT Sand Step used the CPU fallback");
  }
  velocity_writer.finish();
  sleep_writer.finish();
  pointcloud->tag_positions_changed();

  params.set_output("Geometry"_ustr, std::move(geometry));
  params.set_output("GPU Active"_ustr, gpu_active);
  params.set_output("Contacts"_ustr, contact_count);
  params.set_output("Sleeping"_ustr, sleeping_count);
  params.set_output("Active Collider State"_ustr, std::move(active_collider_geometry));
}

static void node_register()
{
  static bke::bNodeType ntype;

  geo_node_type_base(&ntype, "GeometryNodeSDTGPUSandStep"_ustr);
  ntype.ui_name = "SDT GPU Sand Step";
  ntype.ui_description = "Advance point positions and velocities using the SDT GPU sand backend";
  ntype.nclass = NODE_CLASS_GEOMETRY;
  ntype.geometry_node_execute = node_geo_exec;
  ntype.declare = node_declare;
  ntype.default_width = bke::NodeWidth::_180;
  bke::node_register_type(ntype);
}
NOD_REGISTER_NODE(node_register)

}  // namespace blender::nodes::node_geo_sdt_gpu_sand_step_cc
