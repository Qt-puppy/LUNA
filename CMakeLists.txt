cmake_minimum_required(VERSION 3.14)
project(luna_ingest LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# macOS Homebrew OpenMP path hint
if(APPLE)
    if(EXISTS "/opt/homebrew/opt/libomp")
        set(OpenMP_ROOT "/opt/homebrew/opt/libomp")
    elseif(EXISTS "/usr/local/opt/libomp")
        set(OpenMP_ROOT "/usr/local/opt/libomp")
    endif()
endif()

find_package(OpenMP)

# Automatically find pybind11 inside active virtualenv
execute_process(
    COMMAND python3 -c "import pybind11; print(pybind11.get_cmake_dir())"
    OUTPUT_VARIABLE pybind11_DIR
    OUTPUT_STRIP_TRAILING_WHITESPACE
)
find_package(pybind11 CONFIG REQUIRED)

include_directories(cpp/include)

pybind11_add_module(luna_backend
    cpp/src/mmap_tiler.cpp
    cpp/src/bindings.cpp
)

if(OpenMP_FOUND)
    target_link_libraries(luna_backend PRIVATE OpenMP::OpenMP_CXX)
endif()