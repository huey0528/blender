/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "GEO_xpbd_constraint_set_templated.hh"

namespace blender::xpbd {

/** Granular normal dissipation and dynamic Coulomb friction for point-point
 * contacts. */
class FrictionPointConstraintSet
    : public TemplatedVelocityConstraintSet<FrictionPointConstraintSet> {
 private:
  int geo_i_;
  Span<int2> point_pairs_;
  Span<float> dynamic_frictions_;
  Span<float> lambdas_normal_;
  float normal_dissipation_;
  MutableSpan<float> lambdas_;

 public:
  static constexpr StringRefNull debug_name = "Particle Friction";

  FrictionPointConstraintSet(const int geo_i,
                             const Span<int2> point_pairs,
                             const Span<float> dynamic_frictions,
                             const Span<float> lambdas_normal,
                             const float normal_dissipation,
                             MutableSpan<float> lambdas)
      : TemplatedVelocityConstraintSet<FrictionPointConstraintSet>(point_pairs.size(), {geo_i}),
        geo_i_(geo_i),
        point_pairs_(point_pairs),
        dynamic_frictions_(dynamic_frictions),
        lambdas_normal_(lambdas_normal),
        normal_dissipation_(normal_dissipation),
        lambdas_(lambdas)
  {
  }

  void reset_force(const int constraint_i) const
  {
    lambdas_[constraint_i] = 0.0f;
  }

  template<typename UpdaterT>
  void solve_single(const ConstraintSetParams &params,
                    UpdaterT &updater,
                    const int constraint_i) const
  {
    if (lambdas_normal_[constraint_i] <= 0.0f) {
      return;
    }
    const int2 pair = point_pairs_[constraint_i];
    const float inv_m0 = params.inv_mass(geo_i_, pair.x);
    const float inv_m1 = params.inv_mass(geo_i_, pair.y);
    const float inv_mass_sum = inv_m0 + inv_m1;
    if (inv_mass_sum <= 0.0f) {
      return;
    }

    const float3 position_delta = params.position(geo_i_, pair.y) -
                                  params.position(geo_i_, pair.x);
    const float3 normal = math::normalize(position_delta);
    const float3 relative_velocity = params.velocity(geo_i_, pair.y) -
                                     params.velocity(geo_i_, pair.x);
    /* Damp a small part of the separating velocity created by positional
     * projection. Fully cancelling it makes dense point clouds lose the
     * velocity needed to maintain contact spacing; a partial inelastic response
     * dissipates granular collision energy while keeping the unilateral sphere
     * constraint well conditioned. */
    const float normal_speed = math::dot(relative_velocity, normal);
    if (normal_speed > 0.0f) {
      const float impulse = normal_dissipation_ * normal_speed / inv_mass_sum;
      updater.update_velocity(geo_i_, pair.x, inv_m0 * impulse * normal);
      updater.update_velocity(geo_i_, pair.y, -inv_m1 * impulse * normal);
    }
    const float3 tangent_velocity = relative_velocity -
                                    math::dot(relative_velocity, normal) * normal;
    float tangent_speed;
    const float3 tangent_direction = math::normalize_and_get_length(tangent_velocity,
                                                                    tangent_speed);
    if (tangent_speed <= 1e-8f) {
      return;
    }

    const float max_impulse = dynamic_frictions_[constraint_i] * params.dynamic_friction_factor *
                              lambdas_normal_[constraint_i];
    const float impulse = std::min(max_impulse, tangent_speed / inv_mass_sum);
    lambdas_[constraint_i] += impulse;
    updater.update_velocity(geo_i_, pair.x, inv_m0 * impulse * tangent_direction);
    updater.update_velocity(geo_i_, pair.y, -inv_m1 * impulse * tangent_direction);
  }
};

}  // namespace blender::xpbd
