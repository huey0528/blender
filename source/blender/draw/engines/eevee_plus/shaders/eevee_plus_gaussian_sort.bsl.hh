/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include "draw_view.bsl.hh"
#include "eevee_plus_gaussian_shared.hh"
#include "gpu_shader_math_base_lib.glsl"

/**
 * GPU depth sort for 3D gaussian splats. Replaces the previous CPU `parallel_sort`, keeping all
 * data in VRAM.
 *
 * A least-significant-digit (LSD) radix sort over a 32-bit key, in #GAUSSIAN_RADIX_PASSES passes of
 * #GAUSSIAN_RADIX_BITS bits. Each pass is three dispatches:
 *   - histogram: per work-group (block) count of each radix bin for the current digit.
 *   - scan:      turn the per-block counts into per-block, per-bin global output offsets
 *                (bin-major exclusive prefix sum).
 *   - scatter:   move each (key, payload) to its sorted position. Stable within a block via a
 *                parallel local rank, which makes the multi-pass radix correct.
 * A one-off keygen dispatch produces the initial keys (order-preserving map of the view depth) and
 * the identity payload (splat index). After all passes the payload buffer holds the splat indices
 * ordered back-to-front (farthest first) for premultiplied over-blending.
 */

namespace eevee_plus::gaussian::sort {

/* Map an IEEE-754 float to a uint that preserves ordering (ascending uint == ascending float).
 * Negatives get all bits flipped, positives get only the sign bit set. */
uint float_to_sortable_uint(float f)
{
  uint u = floatBitsToUint(f);
  uint mask = (u >> 31u) != 0u ? 0xFFFFFFFFu : 0x80000000u;
  return u ^ mask;
}

/* Radix key for a splat depth. `depth` is the distance in front of the camera (larger == farther).
 * We invert the order-preserving map so that ascending radix order is farthest-first, matching the
 * back-to-front draw order. */
uint depth_to_key(float depth)
{
  /* Guard non-finite depth (invalid splats are culled in the vertex shader, so their order is
   * irrelevant; we only need a well-defined, NaN-free key). */
  if (!(depth == depth)) {
    depth = 0.0f;
  }
  return ~float_to_sortable_uint(depth);
}

/* -------------------------------------------------------------------- */
/** \name Key generation
 * \{ */

namespace keygen {

struct Resources {
  [[storage(0, read)]] const GaussianSplat (&splat_buf)[];
  [[storage(1, write)]] uint (&keys_out)[];
  [[storage(2, write)]] uint (&payload_out)[];

  [[push_constant]] const int splat_count;
};

/* The camera comes from the `draw::View` resource table (bound at submit), not a push constant, so
 * the sync-time-recorded pass picks up the current view every frame it is replayed. */
[[compute]] [[local_size(GAUSSIAN_SORT_GROUP_SIZE)]]
void keygen_comp([[resource_table]] Resources &srt,
                 [[resource_table]] const draw::View &views,
                 [[global_invocation_id]] const uint3 global_id)
{
  uint i = global_id.x;
  if (i >= uint(srt.splat_count)) {
    return;
  }
  float3 P = srt.splat_buf[i].position_opacity.xyz;
  const ViewMatrices view = views.get(0);
  /* View looks down -Z, so `-Zview` is the (positive) distance in front of the camera. */
  float depth = -view.point_world_to_view(P).z;
  srt.keys_out[i] = depth_to_key(depth);
  srt.payload_out[i] = i;
}

}  // namespace keygen

/** \} */

/* -------------------------------------------------------------------- */
/** \name Histogram
 * \{ */

namespace histogram {

struct Resources {
  /* Shared LDS must be declared as a resource-table member (BSL translator restriction). */
  [[shared]] uint s_hist[GAUSSIAN_RADIX_BINS];

  [[storage(0, read)]] const uint (&keys_in)[];
  /* `num_blocks * GAUSSIAN_RADIX_BINS`, block-major. */
  [[storage(1, write)]] uint (&block_hist)[];

  [[push_constant]] const int splat_count;
  [[push_constant]] const int shift;
};

[[compute]] [[local_size(GAUSSIAN_SORT_GROUP_SIZE)]]
void histogram_comp([[resource_table]] Resources &srt,
                    [[work_group_id]] const uint3 group_id,
                    [[local_invocation_id]] const uint3 local_id,
                    [[global_invocation_id]] const uint3 global_id)
{
  uint lid = local_id.x;
  srt.s_hist[lid] = 0u;
  barrier();

  uint i = global_id.x;
  if (i < uint(srt.splat_count)) {
    uint digit = (srt.keys_in[i] >> uint(srt.shift)) & 0xFFu;
    atomicAdd(srt.s_hist[digit], 1u);
  }
  barrier();

  srt.block_hist[group_id.x * uint(GAUSSIAN_RADIX_BINS) + lid] = srt.s_hist[lid];
}

}  // namespace histogram

/** \} */

/* -------------------------------------------------------------------- */
/** \name Scan
 * \{ */

namespace scan {

struct Resources {
  /* Shared LDS must be declared as a resource-table member (BSL translator restriction). */
  [[shared]] uint s_bin_total[GAUSSIAN_RADIX_BINS];

  /* In place: per-block counts become per-block exclusive prefix within each bin. */
  [[storage(0, read_write)]] uint (&block_hist)[];
  /* Exclusive prefix over the per-bin totals. Size #GAUSSIAN_RADIX_BINS. */
  [[storage(1, write)]] uint (&digit_offset)[];

  [[push_constant]] const int num_blocks;
};

/* Single work-group. Thread `bin` walks all blocks accumulating that bin's exclusive prefix. */
[[compute]] [[local_size(GAUSSIAN_SORT_GROUP_SIZE)]]
void scan_comp([[resource_table]] Resources &srt, [[local_invocation_id]] const uint3 local_id)
{
  uint bin = local_id.x;
  uint nblocks = uint(srt.num_blocks);
  uint running = 0u;
  for (uint b = 0u; b < nblocks; b++) {
    uint idx = b * uint(GAUSSIAN_RADIX_BINS) + bin;
    uint c = srt.block_hist[idx];
    srt.block_hist[idx] = running;
    running += c;
  }
  srt.s_bin_total[bin] = running;
  barrier();

  /* Exclusive scan of the 256 bin totals, done serially by thread 0 (cheap). */
  if (bin == 0u) {
    uint acc = 0u;
    for (uint k = 0u; k < uint(GAUSSIAN_RADIX_BINS); k++) {
      uint total = srt.s_bin_total[k];
      srt.digit_offset[k] = acc;
      acc += total;
    }
  }
}

}  // namespace scan

/** \} */

/* -------------------------------------------------------------------- */
/** \name Scatter
 * \{ */

namespace scatter {

struct Resources {
  /* Shared LDS must be declared as resource-table members (BSL translator restriction). */
  [[shared]] uint s_digit[GAUSSIAN_SORT_GROUP_SIZE];
  [[shared]] uint s_base[GAUSSIAN_RADIX_BINS];

  [[storage(0, read)]] const uint (&keys_in)[];
  [[storage(1, read)]] const uint (&payload_in)[];
  [[storage(2, read)]] const uint (&block_hist)[];
  [[storage(3, read)]] const uint (&digit_offset)[];
  [[storage(4, write)]] uint (&keys_out)[];
  [[storage(5, write)]] uint (&payload_out)[];

  [[push_constant]] const int splat_count;
  [[push_constant]] const int shift;
};

[[compute]] [[local_size(GAUSSIAN_SORT_GROUP_SIZE)]]
void scatter_comp([[resource_table]] Resources &srt,
                  [[work_group_id]] const uint3 group_id,
                  [[local_invocation_id]] const uint3 local_id,
                  [[global_invocation_id]] const uint3 global_id)
{
  uint lid = local_id.x;
  uint i = global_id.x;
  bool valid = i < uint(srt.splat_count);

  uint key = valid ? srt.keys_in[i] : 0u;
  uint digit = (key >> uint(srt.shift)) & 0xFFu;
  srt.s_digit[lid] = valid ? digit : 0xFFFFFFFFu;
  /* Global output base for this block's elements of bin `lid`. */
  srt.s_base[lid] = srt.digit_offset[lid] +
                    srt.block_hist[group_id.x * uint(GAUSSIAN_RADIX_BINS) + lid];
  barrier();

  if (valid) {
    /* Stable local rank: number of strictly-earlier elements in this block with the same digit. */
    uint local_rank = 0u;
    for (uint t = 0u; t < lid; t++) {
      if (srt.s_digit[t] == digit) {
        local_rank++;
      }
    }
    uint pos = srt.s_base[digit] + local_rank;
    srt.keys_out[pos] = key;
    srt.payload_out[pos] = srt.payload_in[i];
  }
}

}  // namespace scatter

/** \} */

}  // namespace eevee_plus::gaussian::sort

PipelineCompute eevee_plus_gaussian_sort_keygen(eevee_plus::gaussian::sort::keygen::keygen_comp);
PipelineCompute eevee_plus_gaussian_sort_histogram(
    eevee_plus::gaussian::sort::histogram::histogram_comp);
PipelineCompute eevee_plus_gaussian_sort_scan(eevee_plus::gaussian::sort::scan::scan_comp);
PipelineCompute eevee_plus_gaussian_sort_scatter(eevee_plus::gaussian::sort::scatter::scatter_comp);
