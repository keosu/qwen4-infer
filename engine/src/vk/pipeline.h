// Compute pipelines. A kernel is a SPIR-V file plus:
//   - `num_buffers` storage-buffer bindings (binding 0..n-1, set 0),
//   - an optional push-constant block of `push_size` bytes,
//   - optional uint32 specialization constants (constant_id 0..k-1),
//   - an optional required subgroup size (32 or 64 on RDNA; 0 = driver default).
#pragma once

#include "vk/buffer.h"

#include <string>
#include <vector>

namespace vkc {

struct PipelineDesc {
    std::string shader;             // file name in the shader dir, e.g. "bench_read.spv"
    uint32_t num_buffers = 1;
    uint32_t push_size = 0;         // bytes, multiple of 4
    std::vector<uint32_t> spec;     // specialization constants, ids 0..spec.size()-1
    uint32_t subgroup_size = 0;     // 0 = let the driver choose
};

struct Pipeline {
    VkPipeline pipeline = VK_NULL_HANDLE;
    VkPipelineLayout layout = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout = VK_NULL_HANDLE;
    uint32_t num_buffers = 0;
    uint32_t push_size = 0;
    std::string name;

    static Pipeline create(const Context& ctx, const PipelineDesc& desc);
    void destroy(const Context& ctx);
};

// A pool that hands out descriptor sets binding whole buffers to a pipeline's
// bindings in order. Sets live until the pool is destroyed (decode steps are
// recorded once and replayed, so sets are never freed individually).
struct DescriptorPool {
    VkDescriptorPool pool = VK_NULL_HANDLE;

    static DescriptorPool create(const Context& ctx, uint32_t max_sets, uint32_t max_buffers);
    VkDescriptorSet bind(const Context& ctx, const Pipeline& p,
                         const std::vector<const Buffer*>& buffers);
    void destroy(const Context& ctx);
};

// Directory the .spv files are loaded from (env QWEN4_SHADER_DIR overrides the
// compile-time default).
std::string shader_dir();

}  // namespace vkc
