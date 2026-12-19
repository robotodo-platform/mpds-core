// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <span>
#include <vector>

namespace mpds::utils {

class FileIO {
  public:
    virtual ~FileIO() = default;
    virtual std::uint64_t size() const = 0;
    virtual std::size_t read_at(std::uint64_t offset, std::span<std::uint8_t> out) = 0;
    virtual void write_at(std::uint64_t offset, std::span<const std::uint8_t> in) = 0;
    virtual void truncate(std::uint64_t size) = 0;
    virtual void flush() = 0;
};

class MemoryFile final : public FileIO {
  public:
    std::uint64_t size() const override;
    std::size_t read_at(std::uint64_t offset, std::span<std::uint8_t> out) override;
    void write_at(std::uint64_t offset, std::span<const std::uint8_t> in) override;
    void truncate(std::uint64_t size) override;
    void flush() override;
    const std::vector<std::uint8_t>& bytes() const;

  private:
    std::vector<std::uint8_t> bytes_;
};

// Offset-based access to an ordinary filesystem file.
// Multiple readers may call read_at concurrently on the same DiskFile.
class DiskFile final : public FileIO {
  public:
    enum class Mode { Read, Create };

    explicit DiskFile(std::filesystem::path path, Mode mode = Mode::Read);
    ~DiskFile() override;
    DiskFile(const DiskFile&) = delete;
    DiskFile& operator=(const DiskFile&) = delete;

    std::uint64_t size() const override;
    std::size_t read_at(std::uint64_t offset, std::span<std::uint8_t> out) override;
    void write_at(std::uint64_t offset, std::span<const std::uint8_t> in) override;
    void truncate(std::uint64_t size) override;
    void flush() override;

  private:
    std::filesystem::path path_;
    bool writable_;
#if defined(_WIN32)
    mutable std::mutex mutex_;
    mutable std::fstream stream_;
#else
    int fd_ = -1;
#endif
};

} // namespace mpds::utils
