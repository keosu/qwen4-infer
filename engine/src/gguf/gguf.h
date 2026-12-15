// Minimal GGUF reader: header, metadata and tensor directory.
//
// Tensor data is not memory-mapped: `read()` copies a tensor (or a byte range
// of it) into caller memory with plain buffered file reads. This keeps large
// file mappings out of the picture while weights are uploaded to the GPU.
#pragma once

#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <variant>
#include <vector>

namespace gguf {

// ggml tensor types used by this model (values match ggml's enum ggml_type).
enum class Type : uint32_t {
    F32 = 0, F16 = 1, Q4_0 = 2, Q8_0 = 8, Q4_K = 12, Q5_K = 13, Q6_K = 14,
    IQ2_XXS = 16, IQ2_XS = 17, IQ3_XXS = 18, IQ1_S = 19, IQ4_NL = 20, IQ3_S = 21,
    IQ2_S = 22, IQ4_XS = 23, IQ1_M = 29, BF16 = 30,
};

struct TypeInfo {
    const char* name;
    uint32_t block_elems;  // elements per block
    uint32_t block_bytes;  // bytes per block
};
const TypeInfo& type_info(Type t);

// Bytes of one row of `n` elements.
uint64_t row_bytes(Type t, uint64_t n);

struct Tensor {
    std::string name;
    Type type;
    std::vector<uint64_t> dims;  // ggml order: dims[0] is the contiguous (input) dimension
    uint64_t offset = 0;         // absolute file offset of the data
    uint64_t bytes = 0;
    int file = 0;                // which opened file (shard) holds the data

    uint64_t elements() const;
    uint64_t rows() const { return elements() / dims[0]; }
};

using Value = std::variant<int64_t, uint64_t, double, bool, std::string, std::vector<int64_t>,
                           std::vector<double>, std::vector<std::string>, std::vector<bool>>;

class File {
public:
    // Opens one or more shards (metadata is taken from the first).
    explicit File(const std::vector<std::string>& paths);
    ~File();
    File(const File&) = delete;
    File& operator=(const File&) = delete;

    bool has(const std::string& key) const { return meta_.count(key) != 0; }
    const Value& value(const std::string& key) const;
    int64_t i64(const std::string& key) const;
    double f64(const std::string& key) const;
    std::string str(const std::string& key) const;
    std::vector<int64_t> i64s(const std::string& key) const;
    std::vector<bool> bools(const std::string& key) const;
    const std::vector<std::string>& strs(const std::string& key) const;

    bool has_tensor(const std::string& name) const { return tensors_.count(name) != 0; }
    const Tensor& tensor(const std::string& name) const;
    const std::map<std::string, Tensor>& tensors() const { return tensors_; }

    // Copies `bytes` bytes starting `start` bytes into the tensor's data.
    void read(const Tensor& t, void* dst, uint64_t start = 0, uint64_t bytes = UINT64_MAX) const;

private:
    void parse(int file_index, bool keep_meta);
    std::vector<std::FILE*> files_;
    std::map<std::string, Value> meta_;
    std::map<std::string, Tensor> tensors_;
};

}  // namespace gguf
