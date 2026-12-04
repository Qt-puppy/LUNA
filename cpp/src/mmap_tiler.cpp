#include "mmap_tiler.hpp"
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <stdexcept>
#include <iostream>

MMapEngine::MMapEngine(const std::string &filepath, size_t height, size_t width, size_t bytes_per_pixel)
    : filepath_(filepath), height_(height), width_(width),
      bytes_per_pixel_(bytes_per_pixel), fd_(-1), file_size_(0), mapped_ptr_(MAP_FAILED) {}

MMapEngine::~MMapEngine()
{
    close_file();
}

bool MMapEngine::open_file()
{
    fd_ = open(filepath_.c_str(), O_RDONLY);
    if (fd_ == -1)
    {
        throw std::runtime_error("Failed to open file: " + filepath_);
    }

    struct stat sb;
    if (fstat(fd_, &sb) == -1)
    {
        close(fd_);
        throw std::runtime_error("Failed to get file size.");
    }
    file_size_ = sb.st_size;

    mapped_ptr_ = mmap(NULL, file_size_, PROT_READ, MAP_SHARED, fd_, 0);
    if (mapped_ptr_ == MAP_FAILED)
    {
        close(fd_);
        throw std::runtime_error("mmap failed for memory ingestion backend.");
    }

#if defined(MADV_WILLNEED) && defined(MADV_SEQUENTIAL)
    madvise(mapped_ptr_, file_size_, MADV_WILLNEED | MADV_SEQUENTIAL);
#endif

    return true;
}

void MMapEngine::close_file()
{
    if (mapped_ptr_ != MAP_FAILED)
    {
        munmap(mapped_ptr_, file_size_);
        mapped_ptr_ = MAP_FAILED;
    }
    if (fd_ != -1)
    {
        close(fd_);
        fd_ = -1;
    }
}

const uint16_t *MMapEngine::get_tile_ptr(size_t start_row, size_t start_col) const
{
    size_t offset_bytes = (start_row * width_ + start_col) * bytes_per_pixel_;
    if (offset_bytes >= file_size_)
    {
        throw std::out_of_range("Tile request exceeds memory mapped payload bounds.");
    }
    return reinterpret_cast<const uint16_t *>(static_cast<const char *>(mapped_ptr_) + offset_bytes);
}