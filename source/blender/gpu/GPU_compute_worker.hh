/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#pragma once

#include <functional>

namespace blender::gpu {

/**
 * A single secondary-context GPU worker intended for synchronous compute jobs submitted from
 * dependency-graph and node-evaluation threads.
 *
 * The worker is created and destroyed together with the GPU module. Callers retain ownership of
 * all data captured by the callback and may release it as soon as this function returns.
 */
void GPU_compute_worker_init();
void GPU_compute_worker_exit();

bool GPU_compute_worker_is_available();

/** Run \a work on the compute worker and block until the GPU callback has completed. */
bool GPU_compute_worker_sync(std::function<void()> work);

}  // namespace blender::gpu
