#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include "mmap_tiler.hpp"

namespace py = pybind11;

py::array_t<uint16_t> get_zero_copy_tile(const MMapEngine &engine, size_t row, size_t col, size_t tile_size)
{
    const uint16_t *ptr = engine.get_tile_ptr(row, col);

    return py::array_t<uint16_t>(
        {tile_size, tile_size},
        {engine.get_width() * sizeof(uint16_t), sizeof(uint16_t)},
        ptr,
        py::cast(&engine));
}

PYBIND11_MODULE(luna_backend, m)
{
    m.doc() = "LUNA Scalable Zero-Copy Memory Ingestion Backend";

    py::class_<MMapEngine>(m, "MMapEngine")
        .def(py::init<const std::string &, size_t, size_t, size_t>(),
             py::arg("filepath"), py::arg("height"), py::arg("width"), py::arg("bytes_per_pixel") = 2)
        .def("open_file", &MMapEngine::open_file)
        .def("close_file", &MMapEngine::close_file)
        .def("get_height", &MMapEngine::get_height)
        .def("get_width", &MMapEngine::get_width);

    m.def("get_zero_copy_tile", &get_zero_copy_tile,
          "Extract tile directly from virtual memory via zero-copy strided pointer",
          py::arg("engine"), py::arg("row"), py::arg("col"), py::arg("tile_size") = 512);
}