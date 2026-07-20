/* SPDX-FileCopyrightText: 2026 Blender Authors
 *
 * SPDX-License-Identifier: GPL-2.0-or-later */

#include "GPU_compute_worker.hh"

#include "BLI_assert.hh"
#include "BLI_threads.hh"

#include "GPU_capabilities.hh"
#include "GPU_context.hh"
#include "GPU_worker.hh"

#include <condition_variable>
#include <memory>
#include <mutex>
#include <utility>

namespace blender::gpu {

struct ComputeWork {
  std::function<void()> callback;
  std::mutex mutex;
  std::condition_variable condition;
  bool finished = false;
};

static std::unique_ptr<GPUWorker> compute_worker;

static void compute_work_callback(void *work_data)
{
  ComputeWork &work = *static_cast<ComputeWork *>(work_data);

  GPU_render_begin();
  work.callback();
  GPU_render_end();

  {
    std::lock_guard lock(work.mutex);
    work.finished = true;
  }
  work.condition.notify_one();
}

void GPU_compute_worker_init()
{
  BLI_assert(BLI_thread_is_main());
  BLI_assert(compute_worker == nullptr);

  /* Secondary contexts are not reliable on hardware that requires the legacy main-context
   * workaround. Keep the API unavailable there so callers can use their CPU fallback. */
  if (GPU_use_main_context_workaround()) {
    return;
  }

  compute_worker = std::make_unique<GPUWorker>(
      1, GPUWorker::ContextType::PerThread, compute_work_callback);
}

void GPU_compute_worker_exit()
{
  BLI_assert(BLI_thread_is_main());
  compute_worker.reset();
}

bool GPU_compute_worker_is_available()
{
  return compute_worker != nullptr;
}

bool GPU_compute_worker_sync(std::function<void()> callback)
{
  if (compute_worker == nullptr || !callback) {
    return false;
  }

  ComputeWork work{.callback = std::move(callback)};
  compute_worker->push_work(&work, BLI_THREAD_QUEUE_WORK_PRIORITY_NORMAL);

  std::unique_lock lock(work.mutex);
  work.condition.wait(lock, [&work]() { return work.finished; });
  return true;
}

}  // namespace blender::gpu
