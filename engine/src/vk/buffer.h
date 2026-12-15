// GPU buffers. One VkDeviceMemory per buffer (simple; the model uses a few
// dozen large buffers, well under the allocation-count limit).
//
// Memory kinds on the Radeon 890M (an APU: every heap is the same LPDDR5X):
//   DeviceLocal   - device-local heap (VGM carve-out), host-mappable here, so
//                   weights are memcpy'd straight in without a staging copy.
//   Host          - system-memory heap, host-visible + coherent.
//   HostCached    - system-memory heap, CPU-cached (best for GPU->CPU readback).
#pragma once

#include "vk/context.h"

#include <cstddef>

namespace vkc {

enum class MemKind { DeviceLocal, Host, HostCached };

struct Buffer {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0;
    void* mapped = nullptr;  // non-null when the memory is host-visible
    MemKind kind = MemKind::DeviceLocal;

    static Buffer create(const Context& ctx, VkDeviceSize size, MemKind kind);
    void destroy(const Context& ctx);

    template <class T> T* data() { return static_cast<T*>(mapped); }
};

const char* mem_kind_name(MemKind k);

}  // namespace vkc
