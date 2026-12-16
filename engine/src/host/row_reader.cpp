#include "host/row_reader.h"

#include <windows.h>

#include <stdexcept>

namespace qwen4 {

RowReader::RowReader(const std::string& path) {
    const int n = MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, nullptr, 0);
    std::wstring w(n, L'\0');
    MultiByteToWideChar(CP_UTF8, 0, path.c_str(), -1, w.data(), n);
    HANDLE h = CreateFileW(w.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_FLAG_OVERLAPPED | FILE_FLAG_RANDOM_ACCESS, nullptr);
    if (h == INVALID_HANDLE_VALUE) throw std::runtime_error("RowReader: cannot open " + path);
    file_ = h;
}

RowReader::~RowReader() {
    for (void* e : events_) CloseHandle(e);
    if (file_) CloseHandle(file_);
}

void RowReader::read(const std::vector<Request>& reqs) {
    while (events_.size() < reqs.size()) events_.push_back(CreateEventW(nullptr, TRUE, FALSE, nullptr));
    std::vector<OVERLAPPED> ov(reqs.size());
    for (size_t i = 0; i < reqs.size(); ++i) {
        ov[i] = {};
        ov[i].Offset = (DWORD)(reqs[i].offset & 0xFFFFFFFFu);
        ov[i].OffsetHigh = (DWORD)(reqs[i].offset >> 32);
        ov[i].hEvent = events_[i];
        ResetEvent(events_[i]);
        if (!ReadFile(file_, reqs[i].dst, reqs[i].bytes, nullptr, &ov[i]) && GetLastError() != ERROR_IO_PENDING)
            throw std::runtime_error("RowReader: ReadFile failed");
    }
    for (size_t i = 0; i < reqs.size(); ++i) {
        DWORD got = 0;
        if (!GetOverlappedResult(file_, &ov[i], &got, TRUE) || got != reqs[i].bytes)
            throw std::runtime_error("RowReader: short read");
    }
}

}  // namespace qwen4
