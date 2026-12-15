#include "vk/pipeline.h"

#include <cstdlib>
#include <fstream>

namespace vkc {

std::string shader_dir() {
    if (const char* env = std::getenv("QWEN4_SHADER_DIR")) return env;
    return QWEN4_SHADER_DIR;
}

static std::vector<uint32_t> read_spirv(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("cannot open shader " + path);
    size_t n = (size_t)f.tellg();
    std::vector<uint32_t> code(n / 4);
    f.seekg(0);
    f.read(reinterpret_cast<char*>(code.data()), (std::streamsize)n);
    return code;
}

Pipeline Pipeline::create(const Context& ctx, const PipelineDesc& d) {
    Pipeline p;
    p.num_buffers = d.num_buffers;
    p.push_size = d.push_size;
    p.name = d.shader;

    std::vector<VkDescriptorSetLayoutBinding> bindings(d.num_buffers);
    for (uint32_t i = 0; i < d.num_buffers; ++i) {
        bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT,
                       nullptr};
    }
    VkDescriptorSetLayoutCreateInfo dl{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dl.bindingCount = d.num_buffers;
    dl.pBindings = bindings.data();
    VK_CHECK(vkCreateDescriptorSetLayout(ctx.device, &dl, nullptr, &p.set_layout));

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, d.push_size};
    VkPipelineLayoutCreateInfo pl{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    pl.setLayoutCount = 1;
    pl.pSetLayouts = &p.set_layout;
    pl.pushConstantRangeCount = d.push_size ? 1 : 0;
    pl.pPushConstantRanges = &pcr;
    VK_CHECK(vkCreatePipelineLayout(ctx.device, &pl, nullptr, &p.layout));

    auto code = read_spirv(shader_dir() + "/" + d.shader);
    VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
    smci.codeSize = code.size() * 4;
    smci.pCode = code.data();
    VkShaderModule module;
    VK_CHECK(vkCreateShaderModule(ctx.device, &smci, nullptr, &module));

    std::vector<VkSpecializationMapEntry> entries(d.spec.size());
    for (uint32_t i = 0; i < d.spec.size(); ++i) entries[i] = {i, i * 4, 4};
    VkSpecializationInfo si{(uint32_t)entries.size(), entries.data(), d.spec.size() * 4,
                            d.spec.data()};

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO};
    sg.requiredSubgroupSize = d.subgroup_size;

    VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
    cpci.stage = {VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
    cpci.stage.pNext = d.subgroup_size ? &sg : nullptr;
    cpci.stage.flags = d.subgroup_size ? VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT : 0;
    cpci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
    cpci.stage.module = module;
    cpci.stage.pName = "main";
    cpci.stage.pSpecializationInfo = d.spec.empty() ? nullptr : &si;
    cpci.layout = p.layout;
    VK_CHECK(vkCreateComputePipelines(ctx.device, VK_NULL_HANDLE, 1, &cpci, nullptr, &p.pipeline));
    vkDestroyShaderModule(ctx.device, module, nullptr);
    return p;
}

void Pipeline::destroy(const Context& ctx) {
    if (pipeline) vkDestroyPipeline(ctx.device, pipeline, nullptr);
    if (layout) vkDestroyPipelineLayout(ctx.device, layout, nullptr);
    if (set_layout) vkDestroyDescriptorSetLayout(ctx.device, set_layout, nullptr);
    *this = Pipeline{};
}

DescriptorPool DescriptorPool::create(const Context& ctx, uint32_t max_sets, uint32_t max_buffers) {
    DescriptorPool dp;
    VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, max_buffers};
    VkDescriptorPoolCreateInfo ci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    ci.maxSets = max_sets;
    ci.poolSizeCount = 1;
    ci.pPoolSizes = &size;
    VK_CHECK(vkCreateDescriptorPool(ctx.device, &ci, nullptr, &dp.pool));
    return dp;
}

VkDescriptorSet DescriptorPool::bind(const Context& ctx, const Pipeline& p,
                                     const std::vector<BufferRange>& buffers) {
    if (buffers.size() != p.num_buffers)
        throw std::runtime_error(p.name + ": wrong number of buffers");
    VkDescriptorSetAllocateInfo ai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    ai.descriptorPool = pool;
    ai.descriptorSetCount = 1;
    ai.pSetLayouts = &p.set_layout;
    VkDescriptorSet set;
    VK_CHECK(vkAllocateDescriptorSets(ctx.device, &ai, &set));

    std::vector<VkDescriptorBufferInfo> infos(buffers.size());
    std::vector<VkWriteDescriptorSet> writes(buffers.size());
    for (size_t i = 0; i < buffers.size(); ++i) {
        infos[i] = {buffers[i].buffer->buffer, buffers[i].offset, buffers[i].size};
        writes[i] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET};
        writes[i].dstSet = set;
        writes[i].dstBinding = (uint32_t)i;
        writes[i].descriptorCount = 1;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &infos[i];
    }
    vkUpdateDescriptorSets(ctx.device, (uint32_t)writes.size(), writes.data(), 0, nullptr);
    return set;
}

void DescriptorPool::destroy(const Context& ctx) {
    if (pool) vkDestroyDescriptorPool(ctx.device, pool, nullptr);
    pool = VK_NULL_HANDLE;
}

}  // namespace vkc
