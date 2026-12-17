#include "vk/context.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace vkc {

static bool has_extension(const std::vector<VkExtensionProperties>& exts, const char* name) {
    for (const auto& e : exts)
        if (std::strcmp(e.extensionName, name) == 0) return true;
    return false;
}

Context Context::create(bool validation) {
    Context c;

    // --- instance ---------------------------------------------------------
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.pApplicationName = "qwen4-infer";
    app.apiVersion = VK_API_VERSION_1_3;

    const char* layers[] = {"VK_LAYER_KHRONOS_validation"};
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    if (validation) {
        ici.enabledLayerCount = 1;
        ici.ppEnabledLayerNames = layers;
    }
    VK_CHECK(vkCreateInstance(&ici, nullptr, &c.instance));

    // --- physical device: prefer an AMD GPU -------------------------------
    uint32_t n = 0;
    vkEnumeratePhysicalDevices(c.instance, &n, nullptr);
    std::vector<VkPhysicalDevice> devs(n);
    vkEnumeratePhysicalDevices(c.instance, &n, devs.data());
    for (auto d : devs) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(d, &p);
        if (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU ||
            p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) {
            c.phys = d;
            if (p.vendorID == 0x1002) break;  // AMD
        }
    }
    if (!c.phys) throw std::runtime_error("no Vulkan GPU found");
    vkGetPhysicalDeviceProperties(c.phys, &c.props);
    vkGetPhysicalDeviceMemoryProperties(c.phys, &c.mem_props);
    c.timestamp_period_ns = c.props.limits.timestampPeriod;

    VkPhysicalDeviceSubgroupSizeControlProperties sg{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES};
    VkPhysicalDeviceProperties2 p2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2, &sg};
    vkGetPhysicalDeviceProperties2(c.phys, &p2);
    c.subgroup_min = sg.minSubgroupSize;
    c.subgroup_max = sg.maxSubgroupSize;

    // --- one compute queue ------------------------------------------------
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &n, nullptr);
    std::vector<VkQueueFamilyProperties> qf(n);
    vkGetPhysicalDeviceQueueFamilyProperties(c.phys, &n, qf.data());
    bool found = false;
    for (uint32_t i = 0; i < n; ++i) {
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) {
            c.queue_family = i;
            found = true;
            break;
        }
    }
    if (!found) throw std::runtime_error("no compute queue");

    // --- device features (Vulkan 1.1/1.2/1.3 core structs) ----------------
    VkPhysicalDeviceVulkan13Features f13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    f13.subgroupSizeControl = VK_TRUE;
    f13.computeFullSubgroups = VK_TRUE;
    f13.shaderIntegerDotProduct = VK_TRUE;
    f13.maintenance4 = VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES, &f13};
    f12.storageBuffer8BitAccess = VK_TRUE;
    f12.uniformAndStorageBuffer8BitAccess = VK_TRUE;
    f12.shaderFloat16 = VK_TRUE;
    f12.shaderInt8 = VK_TRUE;
    f12.shaderSubgroupExtendedTypes = VK_TRUE;
    f12.hostQueryReset = VK_TRUE;
    VkPhysicalDeviceVulkan11Features f11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    f11.storageBuffer16BitAccess = VK_TRUE;
    f11.uniformAndStorageBuffer16BitAccess = VK_TRUE;
    VkPhysicalDeviceFeatures2 feats{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    feats.features.shaderInt16 = VK_TRUE;
    feats.features.shaderInt64 = VK_TRUE;

    std::vector<const char*> dev_exts;
    vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n, nullptr);
    std::vector<VkExtensionProperties> avail(n);
    vkEnumerateDeviceExtensionProperties(c.phys, nullptr, &n, avail.data());
    if (has_extension(avail, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME))
        dev_exts.push_back(VK_EXT_MEMORY_BUDGET_EXTENSION_NAME);
    // cooperative matrices (prefill matmuls): enabled if 16x16x16 f16 -> f32 is supported
    VkPhysicalDeviceCooperativeMatrixFeaturesKHR coop{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR};
    if (has_extension(avail, VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME) && !std::getenv("QWEN4_NO_COOPMAT")) {
        auto get = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
            c.instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
        uint32_t np = 0;
        if (get) get(c.phys, &np, nullptr);
        std::vector<VkCooperativeMatrixPropertiesKHR> props(np, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
        if (np) get(c.phys, &np, props.data());
        for (const auto& p : props)
            if (p.MSize == 16 && p.NSize == 16 && p.KSize == 16 && p.AType == VK_COMPONENT_TYPE_FLOAT16_KHR &&
                p.BType == VK_COMPONENT_TYPE_FLOAT16_KHR && p.CType == VK_COMPONENT_TYPE_FLOAT32_KHR &&
                p.ResultType == VK_COMPONENT_TYPE_FLOAT32_KHR && p.scope == VK_SCOPE_SUBGROUP_KHR)
                c.coopmat_f16 = true;
        if (c.coopmat_f16) {
            dev_exts.push_back(VK_KHR_COOPERATIVE_MATRIX_EXTENSION_NAME);
            coop.cooperativeMatrix = VK_TRUE;
            coop.pNext = feats.pNext;
            feats.pNext = &coop;
        }
    }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = c.queue_family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO, &feats};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = (uint32_t)dev_exts.size();
    dci.ppEnabledExtensionNames = dev_exts.data();
    VK_CHECK(vkCreateDevice(c.phys, &dci, nullptr, &c.device));
    vkGetDeviceQueue(c.device, c.queue_family, 0, &c.queue);

    std::printf("GPU: %s | subgroup %u-%u | timestamp %.1f ns/tick%s\n", c.props.deviceName,
                c.subgroup_min, c.subgroup_max, c.timestamp_period_ns,
                c.coopmat_f16 ? " | cooperative matrix f16" : "");
    return c;
}

void Context::destroy() {
    if (device) vkDestroyDevice(device, nullptr);
    if (instance) vkDestroyInstance(instance, nullptr);
    device = VK_NULL_HANDLE;
    instance = VK_NULL_HANDLE;
}

uint32_t Context::find_memory_type(uint32_t type_bits, VkMemoryPropertyFlags want,
                                   VkMemoryPropertyFlags avoid) const {
    for (uint32_t i = 0; i < mem_props.memoryTypeCount; ++i) {
        VkMemoryPropertyFlags f = mem_props.memoryTypes[i].propertyFlags;
        if ((type_bits & (1u << i)) && (f & want) == want && (f & avoid) == 0) return i;
    }
    throw std::runtime_error("no matching memory type");
}

void Context::print_cooperative_matrix_properties() const {
    auto get = (PFN_vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR)vkGetInstanceProcAddr(
        instance, "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR");
    if (!get) {
        std::printf("no VK_KHR_cooperative_matrix\n");
        return;
    }
    uint32_t n = 0;
    get(phys, &n, nullptr);
    std::vector<VkCooperativeMatrixPropertiesKHR> props(n, {VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR});
    get(phys, &n, props.data());
    auto name = [](VkComponentTypeKHR t) {
        switch (t) {
            case VK_COMPONENT_TYPE_FLOAT16_KHR: return "f16";
            case VK_COMPONENT_TYPE_FLOAT32_KHR: return "f32";
            case VK_COMPONENT_TYPE_SINT8_KHR: return "s8";
            case VK_COMPONENT_TYPE_UINT8_KHR: return "u8";
            case VK_COMPONENT_TYPE_SINT32_KHR: return "s32";
            case VK_COMPONENT_TYPE_UINT32_KHR: return "u32";
            default: return "other";
        }
    };
    for (const auto& p : props)
        std::printf("  M%u N%u K%u  A %s  B %s  C %s  result %s  scope %d\n", p.MSize, p.NSize, p.KSize,
                    name(p.AType), name(p.BType), name(p.CType), name(p.ResultType), (int)p.scope);
}

void Context::print_memory_budget() const {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{
        VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
                                          &budget};
    vkGetPhysicalDeviceMemoryProperties2(phys, &mp2);
    for (uint32_t h = 0; h < mem_props.memoryHeapCount; ++h) {
        const auto& heap = mem_props.memoryHeaps[h];
        std::printf("  heap %u (%s): size %.2f GiB, budget %.2f GiB, used %.2f GiB\n", h,
                    (heap.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) ? "device-local" : "host",
                    heap.size / 1073741824.0, budget.heapBudget[h] / 1073741824.0,
                    budget.heapUsage[h] / 1073741824.0);
    }
}

}  // namespace vkc
