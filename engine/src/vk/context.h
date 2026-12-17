// Vulkan device context: instance, the GPU, one compute queue, and the device
// features the kernels rely on (16/8-bit storage, fp16/int8 arithmetic,
// subgroup size control, integer dot product).
#pragma once

#include <vulkan/vulkan.h>

#include <stdexcept>
#include <string>

#define VK_CHECK(expr)                                                              \
    do {                                                                            \
        VkResult vk_check_result_ = (expr);                                         \
        if (vk_check_result_ != VK_SUCCESS)                                         \
            throw std::runtime_error(std::string(#expr) + " failed: VkResult " +    \
                                     std::to_string((int)vk_check_result_));        \
    } while (0)

namespace vkc {

struct Context {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue queue = VK_NULL_HANDLE;
    uint32_t queue_family = 0;

    VkPhysicalDeviceProperties props{};
    VkPhysicalDeviceMemoryProperties mem_props{};
    uint32_t subgroup_min = 0, subgroup_max = 0;
    float timestamp_period_ns = 1.0f;  // nanoseconds per timestamp tick
    // VK_KHR_cooperative_matrix with 16x16x16 f16 x f16 -> f32 (subgroup scope)
    bool coopmat_f16 = false;

    // Creates the context on the first discrete-or-integrated GPU found.
    // `validation` enables VK_LAYER_KHRONOS_validation (slow; for debugging).
    static Context create(bool validation = false);
    void destroy();

    // Index of a memory type allowed by `type_bits` that has all `want` flags
    // and none of the `avoid` flags. Throws if there is none.
    uint32_t find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags want,
                              VkMemoryPropertyFlags avoid = 0) const;

    // Prints per-heap size / budget / usage (VK_EXT_memory_budget).
    void print_memory_budget() const;
    // Prints the cooperative matrix shapes / types the GPU supports.
    void print_cooperative_matrix_properties() const;
};

}  // namespace vkc
