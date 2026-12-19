// SPDX-License-Identifier: Apache-2.0
#include "mpds/utils/io.hpp"
#include <algorithm>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace mpds::utils {

std::uint64_t MemoryFile::size() const {
    return bytes_.size();
}

std::size_t MemoryFile::read_at(std::uint64_t offset, std::span<std::uint8_t> out) {
    if (offset >= bytes_.size())
        return 0;
    const auto n = std::min(out.size(), bytes_.size() - static_cast<std::size_t>(offset));
    std::memcpy(out.data(), bytes_.data() + offset, n);
    return n;
}

void MemoryFile::write_at(std::uint64_t offset, std::span<const std::uint8_t> in) {
    if (offset > SIZE_MAX - in.size())
        throw std::overflow_error("file offset overflow: offset=" + std::to_string(offset) +
                                  ", size=" + std::to_string(in.size()));
    if (offset + in.size() > bytes_.size())
        bytes_.resize(static_cast<std::size_t>(offset) + in.size());
    std::memcpy(bytes_.data() + offset, in.data(), in.size());
}

void MemoryFile::truncate(std::uint64_t size) {
    if (size > SIZE_MAX)
        throw std::overflow_error("file size overflow: " + std::to_string(size));
    bytes_.resize(static_cast<std::size_t>(size));
}

void MemoryFile::flush() {}

const std::vector<std::uint8_t>& MemoryFile::bytes() const {
    return bytes_;
}

#if defined(_WIN32)

DiskFile::DiskFile(std::filesystem::path path, Mode mode)
    : path_(std::move(path)), writable_(mode == Mode::Create) {
    auto flags = std::ios::binary | std::ios::in;
    if (writable_)
        flags |= std::ios::out | std::ios::trunc;

    stream_.open(path_, flags);
    if (!stream_)
        throw std::runtime_error("cannot open MPDS file: " + path_.string());
}

DiskFile::~DiskFile() = default;

std::uint64_t DiskFile::size() const {
    std::lock_guard lock(mutex_);
    if (writable_) {
        stream_.flush();
        if (!stream_)
            throw std::runtime_error("cannot flush MPDS file: " + path_.string());
    }

    return std::filesystem::file_size(path_);
}

std::size_t DiskFile::read_at(std::uint64_t offset, std::span<std::uint8_t> out) {
    std::lock_guard lock(mutex_);
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        out.size() > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::out_of_range("MPDS file offset exceeds stream limits: " + path_.string() +
                                " (offset=" + std::to_string(offset) +
                                ", size=" + std::to_string(out.size()) + ")");
    if (out.empty())
        return 0;

    if (writable_) {
        stream_.flush();
        if (!stream_)
            throw std::runtime_error("cannot flush MPDS file: " + path_.string());
    }

    stream_.clear();
    stream_.seekg(static_cast<std::streamoff>(offset));
    if (!stream_)
        throw std::runtime_error("cannot seek MPDS file: " + path_.string() +
                                 " (offset=" + std::to_string(offset) + ")");

    stream_.read(reinterpret_cast<char*>(out.data()), static_cast<std::streamsize>(out.size()));
    if (stream_.bad())
        throw std::runtime_error("cannot read MPDS file: " + path_.string() +
                                 " (offset=" + std::to_string(offset) +
                                 ", size=" + std::to_string(out.size()) + ")");

    return static_cast<std::size_t>(stream_.gcount());
}

void DiskFile::write_at(std::uint64_t offset, std::span<const std::uint8_t> in) {
    std::lock_guard lock(mutex_);
    if (!writable_)
        throw std::logic_error("MPDS file is read-only: " + path_.string());
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()) ||
        in.size() > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
        in.size() > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()) - offset)
        throw std::out_of_range("MPDS file write exceeds stream limits: " + path_.string() +
                                " (offset=" + std::to_string(offset) +
                                ", size=" + std::to_string(in.size()) + ")");
    if (in.empty())
        return;

    stream_.clear();
    stream_.seekp(static_cast<std::streamoff>(offset));
    stream_.write(reinterpret_cast<const char*>(in.data()),
                  static_cast<std::streamsize>(in.size()));
    if (!stream_)
        throw std::runtime_error("cannot write MPDS file: " + path_.string() +
                                 " (offset=" + std::to_string(offset) +
                                 ", size=" + std::to_string(in.size()) + ")");
}

void DiskFile::truncate(std::uint64_t size) {
    std::lock_guard lock(mutex_);
    if (!writable_)
        throw std::logic_error("MPDS file is read-only: " + path_.string());
    if (size > static_cast<std::uint64_t>(std::numeric_limits<std::streamoff>::max()))
        throw std::out_of_range("MPDS file size exceeds stream limits: " + path_.string() +
                                " (size=" + std::to_string(size) + ")");

    stream_.flush();
    if (!stream_)
        throw std::runtime_error("cannot flush MPDS file: " + path_.string());

    std::filesystem::resize_file(path_, size);
    stream_.clear();
}

void DiskFile::flush() {
    std::lock_guard lock(mutex_);
    if (!writable_)
        return;

    stream_.flush();
    if (!stream_)
        throw std::runtime_error("cannot flush MPDS file: " + path_.string());
}

#else

DiskFile::DiskFile(std::filesystem::path path, Mode mode)
    : path_(std::move(path)), writable_(mode == Mode::Create) {
    int flags = writable_ ? (O_RDWR | O_CREAT | O_TRUNC) : O_RDONLY;
#ifdef O_CLOEXEC
    flags |= O_CLOEXEC;
#endif
    fd_ = ::open(path_.c_str(), flags, 0666);
    if (fd_ < 0)
        throw std::runtime_error("cannot open MPDS file: " + path_.string() + " (" +
                                 std::strerror(errno) + ")");
}

DiskFile::~DiskFile() {
    if (fd_ >= 0)
        ::close(fd_);
}

std::uint64_t DiskFile::size() const {
    struct stat st{};
    if (::fstat(fd_, &st) != 0)
        throw std::runtime_error("cannot stat MPDS file: " + path_.string() + " (" +
                                 std::strerror(errno) + ")");
    return static_cast<std::uint64_t>(st.st_size);
}

std::size_t DiskFile::read_at(std::uint64_t offset, std::span<std::uint8_t> out) {
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) ||
        out.size() > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()))
        throw std::out_of_range("MPDS file offset exceeds stream limits: " + path_.string() +
                                " (offset=" + std::to_string(offset) +
                                ", size=" + std::to_string(out.size()) + ")");
    std::size_t total = 0;
    while (total < out.size()) {
        const auto pos = static_cast<off_t>(offset + total);
        const ssize_t n = ::pread(fd_, out.data() + total, out.size() - total, pos);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error("cannot read MPDS file: " + path_.string() +
                                     " (offset=" + std::to_string(offset + total) +
                                     ", size=" + std::to_string(out.size() - total) + "): " +
                                     std::strerror(errno));
        }
        if (n == 0)
            break;
        total += static_cast<std::size_t>(n);
    }
    return total;
}

void DiskFile::write_at(std::uint64_t offset, std::span<const std::uint8_t> in) {
    if (!writable_)
        throw std::logic_error("MPDS file is read-only: " + path_.string());
    if (offset > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) ||
        in.size() > static_cast<std::uint64_t>(std::numeric_limits<std::streamsize>::max()) ||
        in.size() > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()) - offset)
        throw std::out_of_range("MPDS file write exceeds stream limits: " + path_.string() +
                                " (offset=" + std::to_string(offset) +
                                ", size=" + std::to_string(in.size()) + ")");
    std::size_t total = 0;
    while (total < in.size()) {
        const auto pos = static_cast<off_t>(offset + total);
        const ssize_t n = ::pwrite(fd_, in.data() + total, in.size() - total, pos);
        if (n < 0) {
            if (errno == EINTR)
                continue;
            throw std::runtime_error("cannot write MPDS file: " + path_.string() +
                                     " (offset=" + std::to_string(offset + total) +
                                     ", size=" + std::to_string(in.size() - total) + "): " +
                                     std::strerror(errno));
        }
        total += static_cast<std::size_t>(n);
    }
}

void DiskFile::truncate(std::uint64_t size) {
    if (!writable_)
        throw std::logic_error("MPDS file is read-only: " + path_.string());
    if (size > static_cast<std::uint64_t>(std::numeric_limits<off_t>::max()))
        throw std::out_of_range("MPDS file size exceeds stream limits: " + path_.string() +
                                " (size=" + std::to_string(size) + ")");
    while (::ftruncate(fd_, static_cast<off_t>(size)) != 0) {
        if (errno == EINTR)
            continue;
        throw std::runtime_error("cannot truncate MPDS file: " + path_.string() +
                                 " (size=" + std::to_string(size) + "): " + std::strerror(errno));
    }
}

void DiskFile::flush() {
    // pwrite() writes directly to the OS page cache without a userspace buffer.
}

#endif

} // namespace mpds::utils
