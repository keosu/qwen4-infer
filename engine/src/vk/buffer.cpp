#include "vk/buffer.h"

namespace vkc {

const char* mem_kind_name(MemKind k) {
    switch (k) {
        case MemKind::DeviceLocal: return "device-local";
        case MemKind::Host: return "host";
        case MemKind::HostCached: return "host-cached";
    }
    return "?";
}

Buffer Buffer::create(const Context& ctx, VkDeviceSize size, MemKind kind) {
    Buffer b;
    b.size = size;
    b.kind = kind;

    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = size;
    bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(ctx.device, &bci, nullptr, &b.buffer));

    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(ctx.device, b.buffer, &req);

    // AMD-specific "device coherent/uncached" types are avoided: they bypass
    // the GPU caches and are much slower for weights.
    const VkMemoryPropertyFlags amd_uncached =
        VK_MEMORY_PROPERTY_DEVICE_COHERENT_BIT_AMD | VK_MEMORY_PROPERTY_DEVICE_UNCACHED_BIT_AMD;
    uint32_t type = 0;
    switch (kind) {
        case MemKind::DeviceLocal:
            type = ctx.find_memory_type(req.memoryTypeBits,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT |
                                            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                                        amd_uncached);
            break;
        case MemKind::Host:
            type = ctx.find_memory_type(
                req.memoryTypeBits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT |
                    amd_uncached);
            break;
        case MemKind::HostCached:
            type = ctx.find_memory_type(req.memoryTypeBits,
                                        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT |
                                            VK_MEMORY_PROPERTY_HOST_COHERENT_BIT |
                                            VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
                                        VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | amd_uncached);
            break;
    }

    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = req.size;
    mai.memoryTypeIndex = type;
    VK_CHECK(vkAllocateMemory(ctx.device, &mai, nullptr, &b.memory));
    VK_CHECK(vkBindBufferMemory(ctx.device, b.buffer, b.memory, 0));
    VK_CHECK(vkMapMemory(ctx.device, b.memory, 0, VK_WHOLE_SIZE, 0, &b.mapped));
    return b;
}

void Buffer::destroy(const Context& ctx) {
    if (mapped) vkUnmapMemory(ctx.device, memory);
    if (buffer) vkDestroyBuffer(ctx.device, buffer, nullptr);
    if (memory) vkFreeMemory(ctx.device, memory, nullptr);
    *this = Buffer{};
}

}  // namespace vkc
