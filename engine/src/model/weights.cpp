#include "model/weights.h"

#include "model/repack.h"

#include <cstdio>
#include <cstring>

namespace qwen4 {

namespace {
constexpr uint64_t kArenaBytes = 1ull << 30;     // 1 GiB per arena buffer
constexpr uint64_t kAlign = 256;                 // offset alignment inside an arena
constexpr uint64_t kDeviceMargin = 1536ull << 20; // keep 1.5 GiB of device budget free

// Free bytes of the device-local heap according to VK_EXT_memory_budget.
uint64_t device_budget_left(const vkc::Context& ctx) {
    VkPhysicalDeviceMemoryBudgetPropertiesEXT b{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT};
    VkPhysicalDeviceMemoryProperties2 mp{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2, &b};
    vkGetPhysicalDeviceMemoryProperties2(ctx.phys, &mp);
    for (uint32_t h = 0; h < ctx.mem_props.memoryHeapCount; ++h) {
        if (ctx.mem_props.memoryHeaps[h].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
            return b.heapBudget[h] > b.heapUsage[h] ? b.heapBudget[h] - b.heapUsage[h] : 0;
    }
    return 0;
}

float bf16_to_f32(uint16_t v) {
    uint32_t u = (uint32_t)v << 16;
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}
}  // namespace

WeightStore::~WeightStore() {
    for (auto& a : arenas_) a.buf.destroy(ctx_);
    aux_buf_.destroy(ctx_);
}

vkc::BufferRange WeightStore::alloc(uint64_t bytes) {
    if (bytes > kArenaBytes) throw std::runtime_error("tensor larger than an arena");
    if (arenas_.empty() || arenas_.back().used + bytes > kArenaBytes) {
        const bool device = device_budget_left(ctx_) > kArenaBytes + kDeviceMargin;
        Arena a;
        a.buf = vkc::Buffer::create(ctx_, kArenaBytes, device ? vkc::MemKind::DeviceLocal : vkc::MemKind::Host);
        arenas_.push_back(std::move(a));
    }
    Arena& a = arenas_.back();
    vkc::BufferRange r(a.buf, a.used, bytes);
    a.used = (a.used + bytes + kAlign - 1) / kAlign * kAlign;
    (a.buf.kind == vkc::MemKind::DeviceLocal ? bytes_device_ : bytes_host_) += bytes;
    return r;
}

QMatrix WeightStore::load_into(const gguf::Tensor& t, vkc::BufferRange range) {
    QMatrix m;
    m.type = t.type;
    m.K = (uint32_t)t.dims[0];
    m.N = t.dims.size() > 1 ? (uint32_t)t.dims[1] : 1;  // a 1-D tensor is one row (a dot product)
    const uint64_t packed_row = packed_row_bytes(t.type, t.dims[0]);
    if (t.dims.size() == 3) m.expert_stride = (uint32_t)(packed_row * t.dims[1]);
    m.data = range;
    char* dst = static_cast<char*>(m.data.buffer->mapped) + m.data.offset;
    if (packed_row == gguf::row_bytes(t.type, t.dims[0])) {
        file_.read(t, dst);  // layout unchanged: read straight into GPU memory
    } else {
        std::vector<uint8_t> raw(t.bytes);
        file_.read(t, raw.data());
        const uint64_t n_blocks = t.elements() / gguf::type_info(t.type).block_elems;
        repack_blocks(t.type, raw.data(), reinterpret_cast<uint8_t*>(dst), n_blocks);
    }
    return m;
}

static uint64_t packed_bytes(const gguf::Tensor& t) { return packed_row_bytes(t.type, t.dims[0]) * t.rows(); }

QMatrix WeightStore::matrix(const std::string& name) {
    const gguf::Tensor& t = file_.tensor(name);
    return load_into(t, alloc(packed_bytes(t)));
}

std::pair<QMatrix, QMatrix> WeightStore::matrix_pair(const std::string& a, const std::string& b) {
    const gguf::Tensor& ta = file_.tensor(a);
    const gguf::Tensor& tb = file_.tensor(b);
    const uint64_t na = packed_bytes(ta), nb = packed_bytes(tb);
    vkc::BufferRange both = alloc(na + nb);
    QMatrix ma = load_into(ta, vkc::BufferRange(*both.buffer, both.offset, na));
    QMatrix mb = load_into(tb, vkc::BufferRange(*both.buffer, both.offset + na, nb));
    return {ma, mb};
}

uint32_t WeightStore::aux(const std::string& name) {
    const gguf::Tensor& t = file_.tensor(name);
    const uint64_t n = t.elements();
    const uint32_t off = (uint32_t)aux_host_.size();
    aux_host_.resize(aux_host_.size() + n);
    float* dst = aux_host_.data() + off;
    if (t.type == gguf::Type::F32) {
        file_.read(t, dst);
    } else if (t.type == gguf::Type::BF16) {
        std::vector<uint16_t> tmp(n);
        file_.read(t, tmp.data());
        for (uint64_t i = 0; i < n; ++i) dst[i] = bf16_to_f32(tmp[i]);
    } else {
        throw std::runtime_error("aux tensor " + name + " must be F32 or BF16");
    }
    return off;
}

void WeightStore::finish_aux() {
    aux_buf_ = vkc::Buffer::create(ctx_, aux_host_.size() * 4, vkc::MemKind::DeviceLocal);
    std::memcpy(aux_buf_.mapped, aux_host_.data(), aux_host_.size() * 4);
    aux_host_.clear();
    aux_host_.shrink_to_fit();
}

void WeightStore::print_summary() const {
    std::printf("weights: %.2f GB device-local + %.2f GB host heap in %zu arenas, aux %.1f MB\n",
                bytes_device_ / 1e9, bytes_host_ / 1e9, arenas_.size(), aux_buf_.size / 1e6);
}

}  // namespace qwen4
