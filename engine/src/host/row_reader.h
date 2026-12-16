// Parallel random reads of small rows from a large file (Windows overlapped
// I/O): all requests of a batch are in flight at once, so reading the 16 PLE
// n-gram rows per token costs about one SSD/file-cache latency instead of 16.
#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace qwen4 {

class RowReader {
public:
    explicit RowReader(const std::string& path);
    ~RowReader();
    RowReader(const RowReader&) = delete;
    RowReader& operator=(const RowReader&) = delete;

    struct Request {
        uint64_t offset;  // absolute file offset
        uint32_t bytes;
        void* dst;
    };
    // Issues every request, then waits for all of them.
    void read(const std::vector<Request>& reqs);

private:
    void* file_ = nullptr;             // HANDLE
    std::vector<void*> events_;        // one event per in-flight request
};

}  // namespace qwen4
