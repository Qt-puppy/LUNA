#ifndef MMAP_TILER_HPP
#define MMAP_TILER_HPP

#include <string>
#include <vector>
#include <cstdint>
#include <cstddef>

class MMapEngine
{
public:
    MMapEngine(const std::string &filepath, size_t height, size_t width, size_t bytes_per_pixel = 2);
    ~MMapEngine();

    bool open_file();
    void close_file();

    const uint16_t *get_tile_ptr(size_t start_row, size_t start_col) const;

    size_t get_height() const { return height_; }
    size_t get_width() const { return width_; }
    size_t get_stride() const { return width_ * bytes_per_pixel_; }

private:
    std::string filepath_;
    size_t height_;
    size_t width_;
    size_t bytes_per_pixel_;
    int fd_;
    size_t file_size_;
    void *mapped_ptr_;
};

#endif