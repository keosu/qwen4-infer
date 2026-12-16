#include "vk/commands.h"

namespace vkc {

Recorder Recorder::create(const Context& ctx, uint32_t max_timestamps) {
    Recorder r;
    VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    pci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pci.queueFamilyIndex = ctx.queue_family;
    VK_CHECK(vkCreateCommandPool(ctx.device, &pci, nullptr, &r.pool));

    VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    ai.commandPool = r.pool;
    ai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    ai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(ctx.device, &ai, &r.cmd));

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(ctx.device, &fci, nullptr, &r.fence));

    if (max_timestamps) {
        VkQueryPoolCreateInfo q{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        q.queryType = VK_QUERY_TYPE_TIMESTAMP;
        q.queryCount = max_timestamps;
        VK_CHECK(vkCreateQueryPool(ctx.device, &q, nullptr, &r.queries));
        r.max_timestamps = max_timestamps;
    }
    return r;
}

void Recorder::destroy(const Context& ctx) {
    if (queries) vkDestroyQueryPool(ctx.device, queries, nullptr);
    if (fence) vkDestroyFence(ctx.device, fence, nullptr);
    if (pool) vkDestroyCommandPool(ctx.device, pool, nullptr);
    *this = Recorder{};
}

void Recorder::begin(const Context& ctx) {
    VK_CHECK(vkResetCommandBuffer(cmd, 0));
    VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
    timestamp_labels.clear();
    if (queries) {
        vkResetQueryPool(ctx.device, queries, 0, max_timestamps);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, 0);
        timestamp_labels.push_back("start");
    }
}

void Recorder::end() { VK_CHECK(vkEndCommandBuffer(cmd)); }

void Recorder::dispatch(const Pipeline& p, VkDescriptorSet set, const void* push, uint32_t gx,
                        uint32_t gy, uint32_t gz) {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.pipeline);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, p.layout, 0, 1, &set, 0, nullptr);
    if (p.push_size)
        vkCmdPushConstants(cmd, p.layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, p.push_size, push);
    vkCmdDispatch(cmd, gx, gy, gz);
}

void Recorder::barrier() {
    VkMemoryBarrier mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER};
    mb.srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    mb.dstAccessMask = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                       VK_ACCESS_TRANSFER_READ_BIT;
    vkCmdPipelineBarrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 1,
                         &mb, 0, nullptr, 0, nullptr);
}

void Recorder::copy(const BufferRange& src, const Buffer& dst, VkDeviceSize dst_offset) {
    VkDeviceSize size = src.size == VK_WHOLE_SIZE ? src.buffer->size - src.offset : src.size;
    VkBufferCopy region{src.offset, dst_offset, size};
    vkCmdCopyBuffer(cmd, src.buffer->buffer, dst.buffer, 1, &region);
}

void Recorder::timestamp(const std::string& label) {
    if (!queries || timestamp_labels.size() >= max_timestamps)
        throw std::runtime_error("timestamp pool too small");
    vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries,
                        (uint32_t)timestamp_labels.size());
    timestamp_labels.push_back(label);
}

void Recorder::submit_and_wait(const Context& ctx, double expected_ms) {
    VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
    si.commandBufferCount = 1;
    si.pCommandBuffers = &cmd;
    VK_CHECK(vkQueueSubmit(ctx.queue, 1, &si, fence));
    if (expected_ms > 3.0) {
        // Sleep in the driver until shortly before the expected finish, then poll:
        // a plain blocking wait wakes the thread up to ~1.5 ms late on Windows.
        const uint64_t sleep_ns = (uint64_t)((expected_ms - 2.0) * 1e6);
        const VkResult r = vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, sleep_ns);
        if (r == VK_TIMEOUT) {
            while (vkGetFenceStatus(ctx.device, fence) == VK_NOT_READY) {}
        } else {
            VK_CHECK(r);
        }
    } else {
        VK_CHECK(vkWaitForFences(ctx.device, 1, &fence, VK_TRUE, UINT64_MAX));
    }
    VK_CHECK(vkResetFences(ctx.device, 1, &fence));
}

std::vector<double> Recorder::read_intervals(const Context& ctx) {
    uint32_t n = (uint32_t)timestamp_labels.size();
    std::vector<uint64_t> ticks(n);
    VK_CHECK(vkGetQueryPoolResults(ctx.device, queries, 0, n, n * sizeof(uint64_t), ticks.data(),
                                   sizeof(uint64_t),
                                   VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
    std::vector<double> sec;
    for (uint32_t i = 1; i < n; ++i)
        sec.push_back((double)(ticks[i] - ticks[i - 1]) * ctx.timestamp_period_ns * 1e-9);
    return sec;
}

}  // namespace vkc
