// SPDX-License-Identifier: Apache-2.0
#include "mpds/utils/io.hpp"
#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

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

DiskFile::DiskFile(std::filesystem::path path, Mode mode)
    : path_(std::move(path)), writable_(mode == Mode::Create) {
    auto flags = std::ios::binary | std::ios::in;
    if (writable_)
        flags |= std::ios::out | std::ios::trunc;

    stream_.open(path_, flags);
    if (!stream_)
        throw std::runtime_error("cannot open MPDS file: " + path_.string());
}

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

} // namespace mpds::utils
