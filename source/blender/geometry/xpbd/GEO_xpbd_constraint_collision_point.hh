/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "GEO_xpbd_constraint_coloring_utils.hh"
#include "GEO_xpbd_constraint_set_templated.hh"

namespace blender::xpbd {

/** Unilateral sphere contact between two simulated points. */
class CollisionPointConstraintSet : public TemplatedConstraintSet<CollisionPointConstraintSet> {
 private:
  int geo_i_;
  Span<int2> point_pairs_;
  Span<float> radius_sums_;
  Span<float> static_frictions_;
  float compliance_term_;
  MutableSpan<bool> active_states_;
  MutableSpan<float> lambdas_normal_;

 public:
  static constexpr StringRefNull debug_name = "Particle Self Collision";

  CollisionPointConstraintSet(const int geo_i,
                              const Span<int2> point_pairs,
                              const Span<float> radius_sums,
                              const Span<float> static_frictions,
                              const float compliance_term,
                              MutableSpan<bool> active_states,
                              MutableSpan<float> lambdas_normal)
      : TemplatedConstraintSet<CollisionPointConstraintSet>(point_pairs.size(), {geo_i}),
        geo_i_(geo_i),
        point_pairs_(point_pairs),
        radius_sums_(radius_sums),
        static_frictions_(static_frictions),
        compliance_term_(compliance_term),
        active_states_(active_states),
        lambdas_normal_(lambdas_normal)
  {
  }

  void reset_force(const int constraint_i) const
  {
    active_states_[constraint_i] = false;
    lambdas_normal_[constraint_i] = 0.0f;
  }

  template<typename UpdaterT>
  void solve_single(const ConstraintSetParams &params,
                    UpdaterT &updater,
                    const int constraint_i) const
  {
    const int2 pair = point_pairs_[constraint_i];
    const float inv_m0 = params.inv_mass(geo_i_, pair.x);
    const float inv_m1 = params.inv_mass(geo_i_, pair.y);
    const float inv_mass_sum = inv_m0 + inv_m1;
    if (inv_mass_sum <= 0.0f) {
      active_states_[constraint_i] = false;
      return;
    }

    const float3 &p0 = params.position(geo_i_, pair.x);
    const float3 &p1 = params.position(geo_i_, pair.y);
    float distance;
    float3 normal = math::normalize_and_get_length(p1 - p0, distance);
    if (distance <= 1e-8f) {
      /* Deterministic fallback for coincident particles. */
      normal = (pair.x ^ pair.y) & 1 ? float3(1.0f, 0.0f, 0.0f) : float3(0.0f, 1.0f, 0.0f);
    }

    const float penetration_constraint = distance - radius_sums_[constraint_i];
    float &lambda_normal = lambdas_normal_[constraint_i];
    const float delta_lambda = std::max(
        -lambda_normal,
        (-penetration_constraint - compliance_term_ * lambda_normal) /
            (inv_mass_sum + compliance_term_));
    lambda_normal += delta_lambda;
    const bool is_active = lambda_normal > 0.0f;
    active_states_[constraint_i] = is_active;
    if (!is_active) {
      return;
    }

    float3 offset0 = -delta_lambda * inv_m0 * normal;
    float3 offset1 = delta_lambda * inv_m1 * normal;

    /* Static Coulomb friction is solved in the same positional iteration. */
    const float3 displacement0 = p0 - params.prev_position(geo_i_, pair.x);
    const float3 displacement1 = p1 - params.prev_position(geo_i_, pair.y);
    const float3 relative_displacement = displacement1 - displacement0;
    const float3 tangent = relative_displacement -
                           math::dot(relative_displacement, normal) * normal;
    const float tangent_length = math::length(tangent);
    const float max_static_correction = static_frictions_[constraint_i] * lambda_normal;
    if (tangent_length > 1e-8f && tangent_length / inv_mass_sum < max_static_correction) {
      const float3 tangent_correction = tangent / inv_mass_sum;
      offset0 += inv_m0 * tangent_correction;
      offset1 -= inv_m1 * tangent_correction;
    }

    updater.update_position(geo_i_, pair.x, offset0);
    updater.update_position(geo_i_, pair.y, offset1);
    updater.add_residual_error(geo_i_, math::square(std::min(0.0f, penetration_constraint)));
  }

  ConstraintColoring color_constraints(LinearAllocator<> &memory) const override
  {
    return color_constraints__binary(point_pairs_, memory);
  }
};

}  // namespace blender::xpbd
