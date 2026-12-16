// Command recording. A `Recorder` wraps one command buffer plus a timestamp
// query pool: record dispatches and barriers once, then `submit_and_wait()` as
// many times as needed (decode steps are replayed, not re-recorded).
#pragma once

#include "vk/pipeline.h"

#include <string>
#include <vector>

namespace vkc {

struct Recorder {
    VkCommandPool pool = VK_NULL_HANDLE;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    VkFence fence = VK_NULL_HANDLE;
    VkQueryPool queries = VK_NULL_HANDLE;
    uint32_t max_timestamps = 0;
    std::vector<std::string> timestamp_labels;  // label of timestamp i (i >= 1)

    static Recorder create(const Context& ctx, uint32_t max_timestamps = 0);
    void destroy(const Context& ctx);

    void begin(const Context& ctx);
    void end();

    // Bind + push constants + dispatch.
    void dispatch(const Pipeline& p, VkDescriptorSet set, const void* push, uint32_t gx,
                  uint32_t gy = 1, uint32_t gz = 1);
    // Full compute->compute memory barrier (writes visible to later reads).
    void barrier();
    // Copies src (offset/size in bytes) to dst at dst_offset (debug checkpoints).
    void copy(const BufferRange& src, const Buffer& dst, VkDeviceSize dst_offset);
    // Writes a timestamp after all previous work; `label` names the interval
    // since the previous timestamp.
    void timestamp(const std::string& label);

    // expected_ms > 3: sleep until ~2 ms before the expected finish, then poll the fence.
    void submit_and_wait(const Context& ctx, double expected_ms = 0);
    // Seconds between consecutive timestamps of the last submission.
    std::vector<double> read_intervals(const Context& ctx);
};

}  // namespace vkc
