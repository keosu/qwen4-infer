// Vulkan -> HIP memory sharing and what it costs in memory budget.
//
// Allocates exportable 1 GiB Vulkan buffers (the only exportable type on this
// driver is device-local, not host-visible), imports each into HIP, checks that
// a HIP kernel's writes are seen through Vulkan, and prints the budgets after
// each import. On the Radeon 890M (Windows 11, driver 32.0.32029, 16 GB VGM)
// every imported GiB reduces HIP's free memory by 2 GiB and Vulkan allocations
// fail after ~11 GiB: the shared memory is counted twice, so the 13.3 GB of
// device-local weights cannot be shared (see README.md).
//
// Usage: interop_budget [buffers=14]
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#define VK_USE_PLATFORM_WIN32_KHR
#include <vulkan/vulkan.h>
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>
#include <vector>

#define VKC(x)                                                       \
    do {                                                             \
        VkResult r_ = (x);                                           \
        if (r_ != VK_SUCCESS) {                                      \
            std::printf("%s failed: VkResult %d\n", #x, (int)r_);    \
            return 1;                                                \
        }                                                            \
    } while (0)

__global__ void fill(uint32_t* dst, uint32_t n) {
    for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += gridDim.x * blockDim.x) dst[i] = i * 3u + 7u;
}

int main(int argc, char** argv) {
    setvbuf(stdout, nullptr, _IONBF, 0);
    const int n_buf = argc > 1 ? std::atoi(argv[1]) : 14;
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    VKC(vkCreateInstance(&ici, nullptr, &inst));
    uint32_t n = 1;
    VkPhysicalDevice phys;
    vkEnumeratePhysicalDevices(inst, &n, &phys);
    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);
    float prio = 1;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    const char* exts[] = {VK_KHR_EXTERNAL_MEMORY_WIN32_EXTENSION_NAME, VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = 2;
    dci.ppEnabledExtensionNames = exts;
    VkDevice dev;
    VKC(vkCreateDevice(phys, &dci, nullptr, &dev));
    VkQueue queue;
    vkGetDeviceQueue(dev, 0, 0, &queue);
    auto get_handle = (PFN_vkGetMemoryWin32HandleKHR)vkGetDeviceProcAddr(dev, "vkGetMemoryWin32HandleKHR");
    auto budget = [&] {
        VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
        VkPhysicalDeviceMemoryProperties2 m2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &b};
        vkGetPhysicalDeviceMemoryProperties2(phys, &m2);
        for (uint32_t h = 0; h < mp.memoryHeapCount; ++h) {
            if (!(mp.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)) continue;
            size_t f = 0, t = 0;
            (void)hipMemGetInfo(&f, &t);
            std::printf("  Vulkan device heap: used %.2f of %.2f GiB budget | HIP: %.2f of %.2f GiB free\n",
                        b.heapUsage[h] / 1073741824.0, b.heapBudget[h] / 1073741824.0, f / 1073741824.0,
                        t / 1073741824.0);
        }
    };
    (void)hipSetDevice(0);
    budget();

    // a host-visible buffer + command buffer to read the shared memory through Vulkan
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    VkCommandPool cpool;
    VKC(vkCreateCommandPool(dev, &cpci, nullptr, &cpool));
    VkBufferCreateInfo sbci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    sbci.size = 1 << 20;
    sbci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT;
    VkBuffer stage;
    VKC(vkCreateBuffer(dev, &sbci, nullptr, &stage));
    VkMemoryRequirements sreq;
    vkGetBufferMemoryRequirements(dev, stage, &sreq);
    VkMemoryAllocateInfo smai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    smai.allocationSize = sreq.size;
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i)
        if ((sreq.memoryTypeBits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            smai.memoryTypeIndex = i;
            break;
        }
    VkDeviceMemory smem;
    VKC(vkAllocateMemory(dev, &smai, nullptr, &smem));
    VKC(vkBindBufferMemory(dev, stage, smem, 0));
    uint32_t* staged;
    VKC(vkMapMemory(dev, smem, 0, VK_WHOLE_SIZE, 0, (void**)&staged));

    const VkDeviceSize size = 1ull << 30;
    for (int i = 0; i < n_buf; ++i) {
        VkExternalMemoryBufferCreateInfo ebci{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
        ebci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO, &ebci};
        bci.size = size;
        bci.usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        VkBuffer buf;
        VKC(vkCreateBuffer(dev, &bci, nullptr, &buf));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(dev, buf, &req);
        uint32_t type = 0;
        while (!(req.memoryTypeBits & (1u << type))) ++type;  // (only type 0 is offered: device-local)
        VkExportMemoryAllocateInfo emai{VK_STRUCTURE_TYPE_EXPORT_MEMORY_ALLOCATE_INFO};
        emai.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO, &emai};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = type;
        VkDeviceMemory mem;
        std::printf("buffer %d (type bits 0x%x): ", i, req.memoryTypeBits);
        VKC(vkAllocateMemory(dev, &mai, nullptr, &mem));
        VKC(vkBindBufferMemory(dev, buf, mem, 0));
        VkMemoryGetWin32HandleInfoKHR ghi{VK_STRUCTURE_TYPE_MEMORY_GET_WIN32_HANDLE_INFO_KHR};
        ghi.memory = mem;
        ghi.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_WIN32_BIT;
        HANDLE h;
        VKC(get_handle(dev, &ghi, &h));
        hipExternalMemoryHandleDesc hd{};
        hd.type = hipExternalMemoryHandleTypeOpaqueWin32;
        hd.handle.win32.handle = h;
        hd.size = req.size;
        hipExternalMemory_t ext;
        hipError_t e = hipImportExternalMemory(&ext, &hd);
        CloseHandle(h);
        if (e != hipSuccess) {
            std::printf("import failed: %s\n", hipGetErrorString(e));
            break;
        }
        hipExternalMemoryBufferDesc bd{};
        bd.size = size;
        void* ptr;
        e = hipExternalMemoryGetMappedBuffer(&ptr, ext, &bd);
        if (e != hipSuccess) {
            std::printf("map failed: %s\n", hipGetErrorString(e));
            break;
        }
        // HIP writes, Vulkan copies to the host-visible buffer, the CPU checks
        const uint32_t words = 1u << 18;
        fill<<<64, 256>>>((uint32_t*)ptr, words);
        (void)hipDeviceSynchronize();
        VkCommandBufferAllocateInfo cai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
        cai.commandPool = cpool;
        cai.commandBufferCount = 1;
        VkCommandBuffer cb;
        VKC(vkAllocateCommandBuffers(dev, &cai, &cb));
        VkCommandBufferBeginInfo cbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VKC(vkBeginCommandBuffer(cb, &cbi));
        VkBufferCopy region{0, 0, words * 4};
        vkCmdCopyBuffer(cb, buf, stage, 1, &region);
        VKC(vkEndCommandBuffer(cb));
        VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
        si.commandBufferCount = 1;
        si.pCommandBuffers = &cb;
        VKC(vkQueueSubmit(queue, 1, &si, VK_NULL_HANDLE));
        VKC(vkQueueWaitIdle(queue));
        bool ok = true;
        for (uint32_t j = 0; j < words; ++j) ok = ok && staged[j] == j * 3u + 7u;
        std::printf("imported into HIP, HIP writes seen by Vulkan: %s\n", ok ? "yes" : "NO");
        budget();
    }
    return 0;
}
