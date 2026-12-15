#include "gguf/gguf.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace gguf {

const TypeInfo& type_info(Type t) {
    static const TypeInfo F32{"F32", 1, 4}, F16{"F16", 1, 2}, BF16{"BF16", 1, 2},
        Q4_0{"Q4_0", 32, 18}, Q8_0{"Q8_0", 32, 34}, Q4_K{"Q4_K", 256, 144}, Q5_K{"Q5_K", 256, 176},
        Q6_K{"Q6_K", 256, 210}, IQ2_XXS{"IQ2_XXS", 256, 66}, IQ2_XS{"IQ2_XS", 256, 74},
        IQ3_XXS{"IQ3_XXS", 256, 98}, IQ1_S{"IQ1_S", 256, 50}, IQ4_NL{"IQ4_NL", 32, 18},
        IQ3_S{"IQ3_S", 256, 110}, IQ2_S{"IQ2_S", 256, 82}, IQ4_XS{"IQ4_XS", 256, 136},
        IQ1_M{"IQ1_M", 256, 56};
    switch (t) {
        case Type::F32: return F32;
        case Type::F16: return F16;
        case Type::BF16: return BF16;
        case Type::Q4_0: return Q4_0;
        case Type::Q8_0: return Q8_0;
        case Type::Q4_K: return Q4_K;
        case Type::Q5_K: return Q5_K;
        case Type::Q6_K: return Q6_K;
        case Type::IQ2_XXS: return IQ2_XXS;
        case Type::IQ2_XS: return IQ2_XS;
        case Type::IQ3_XXS: return IQ3_XXS;
        case Type::IQ1_S: return IQ1_S;
        case Type::IQ4_NL: return IQ4_NL;
        case Type::IQ3_S: return IQ3_S;
        case Type::IQ2_S: return IQ2_S;
        case Type::IQ4_XS: return IQ4_XS;
        case Type::IQ1_M: return IQ1_M;
    }
    throw std::runtime_error("unsupported ggml type " + std::to_string((uint32_t)t));
}

uint64_t row_bytes(Type t, uint64_t n) {
    const TypeInfo& ti = type_info(t);
    if (n % ti.block_elems) throw std::runtime_error("row not a whole number of blocks");
    return n / ti.block_elems * ti.block_bytes;
}

uint64_t Tensor::elements() const {
    uint64_t n = 1;
    for (uint64_t d : dims) n *= d;
    return n;
}

// ---------------------------------------------------------------------------
// low-level readers
// ---------------------------------------------------------------------------
namespace {

struct Reader {
    std::FILE* f;
    template <class T> T get() {
        T v;
        if (std::fread(&v, sizeof(T), 1, f) != 1) throw std::runtime_error("gguf: truncated file");
        return v;
    }
    std::string str() {
        uint64_t n = get<uint64_t>();
        std::string s(n, '\0');
        if (n && std::fread(s.data(), 1, n, f) != n) throw std::runtime_error("gguf: truncated string");
        return s;
    }
};

enum : uint32_t { U8, I8, U16, I16, U32, I32, F32, BOOL, STRING, ARRAY, U64, I64, F64 };

bool is_float(uint32_t t) { return t == F32 || t == F64; }
bool is_unsigned(uint32_t t) { return t == U8 || t == U16 || t == U32 || t == U64; }

// Reads one scalar of metadata type `t` as int64/uint64/double/bool.
Value scalar(Reader& r, uint32_t t) {
    switch (t) {
        case U8: return (uint64_t)r.get<uint8_t>();
        case I8: return (int64_t)r.get<int8_t>();
        case U16: return (uint64_t)r.get<uint16_t>();
        case I16: return (int64_t)r.get<int16_t>();
        case U32: return (uint64_t)r.get<uint32_t>();
        case I32: return (int64_t)r.get<int32_t>();
        case F32: return (double)r.get<float>();
        case BOOL: return r.get<uint8_t>() != 0;
        case U64: return r.get<uint64_t>();
        case I64: return r.get<int64_t>();
        case F64: return r.get<double>();
        case STRING: return r.str();
    }
    throw std::runtime_error("gguf: bad metadata type");
}

Value read_value(Reader& r, uint32_t t) {
    if (t != ARRAY) return scalar(r, t);
    uint32_t et = r.get<uint32_t>();
    uint64_t n = r.get<uint64_t>();
    if (et == STRING) {
        std::vector<std::string> v(n);
        for (auto& s : v) s = r.str();
        return v;
    }
    if (et == BOOL) {
        std::vector<bool> v(n);
        for (uint64_t i = 0; i < n; ++i) v[i] = r.get<uint8_t>() != 0;
        return v;
    }
    if (is_float(et)) {
        std::vector<double> v(n);
        for (auto& x : v) x = std::get<double>(scalar(r, et));
        return v;
    }
    std::vector<int64_t> v(n);
    for (auto& x : v) {
        Value s = scalar(r, et);
        x = is_unsigned(et) ? (int64_t)std::get<uint64_t>(s) : std::get<int64_t>(s);
    }
    return v;
}

}  // namespace

// ---------------------------------------------------------------------------
// File
// ---------------------------------------------------------------------------
File::File(const std::vector<std::string>& paths) {
    for (size_t i = 0; i < paths.size(); ++i) {
        std::FILE* f = std::fopen(paths[i].c_str(), "rb");
        if (!f) throw std::runtime_error("cannot open " + paths[i]);
        files_.push_back(f);
        parse((int)i, i == 0);
    }
}

File::~File() {
    for (auto* f : files_) std::fclose(f);
}

void File::parse(int fi, bool keep_meta) {
    Reader r{files_[fi]};
    char magic[4];
    if (std::fread(magic, 1, 4, r.f) != 4 || std::memcmp(magic, "GGUF", 4) != 0)
        throw std::runtime_error("not a GGUF file");
    uint32_t version = r.get<uint32_t>();
    if (version < 3) throw std::runtime_error("GGUF v3+ required");
    uint64_t n_tensors = r.get<uint64_t>();
    uint64_t n_kv = r.get<uint64_t>();

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key = r.str();
        uint32_t t = r.get<uint32_t>();
        Value v = read_value(r, t);
        if (key == "general.alignment") alignment = std::get<uint64_t>(v);
        if (keep_meta) meta_[key] = std::move(v);
    }

    std::vector<Tensor> list(n_tensors);
    for (auto& t : list) {
        t.name = r.str();
        uint32_t nd = r.get<uint32_t>();
        t.dims.resize(nd);
        for (auto& d : t.dims) d = r.get<uint64_t>();
        t.type = (Type)r.get<uint32_t>();
        t.offset = r.get<uint64_t>();  // relative to the data section for now
        t.file = fi;
        t.bytes = row_bytes(t.type, t.dims[0]) * t.rows();
    }
    uint64_t pos = (uint64_t)_ftelli64(r.f);
    uint64_t data_start = (pos + alignment - 1) / alignment * alignment;
    for (auto& t : list) {
        t.offset += data_start;
        tensors_[t.name] = std::move(t);
    }
}

const Value& File::value(const std::string& key) const {
    auto it = meta_.find(key);
    if (it == meta_.end()) throw std::runtime_error("missing metadata " + key);
    return it->second;
}

int64_t File::i64(const std::string& key) const {
    const Value& v = value(key);
    if (auto p = std::get_if<int64_t>(&v)) return *p;
    if (auto p = std::get_if<uint64_t>(&v)) return (int64_t)*p;
    if (auto p = std::get_if<bool>(&v)) return *p;
    throw std::runtime_error(key + " is not an integer");
}

double File::f64(const std::string& key) const {
    const Value& v = value(key);
    if (auto p = std::get_if<double>(&v)) return *p;
    return (double)i64(key);
}

std::string File::str(const std::string& key) const { return std::get<std::string>(value(key)); }

std::vector<int64_t> File::i64s(const std::string& key) const {
    return std::get<std::vector<int64_t>>(value(key));
}

std::vector<bool> File::bools(const std::string& key) const {
    return std::get<std::vector<bool>>(value(key));
}

const std::vector<std::string>& File::strs(const std::string& key) const {
    return std::get<std::vector<std::string>>(value(key));
}

const Tensor& File::tensor(const std::string& name) const {
    auto it = tensors_.find(name);
    if (it == tensors_.end()) throw std::runtime_error("missing tensor " + name);
    return it->second;
}

void File::read(const Tensor& t, void* dst, uint64_t start, uint64_t bytes) const {
    if (bytes == UINT64_MAX) bytes = t.bytes - start;
    if (start + bytes > t.bytes) throw std::runtime_error("read past end of " + t.name);
    std::FILE* f = files_[t.file];
    if (_fseeki64(f, (int64_t)(t.offset + start), SEEK_SET) != 0)
        throw std::runtime_error("seek failed for " + t.name);
    // Read in 64 MiB pieces so huge tensors never need one giant syscall.
    char* out = static_cast<char*>(dst);
    const uint64_t chunk = 64ull << 20;
    while (bytes) {
        size_t n = (size_t)std::min(bytes, chunk);
        if (std::fread(out, 1, n, f) != n) throw std::runtime_error("read failed for " + t.name);
        out += n;
        bytes -= n;
    }
}

}  // namespace gguf
