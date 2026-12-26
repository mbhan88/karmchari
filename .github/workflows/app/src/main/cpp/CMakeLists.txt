cmake_minimum_required(VERSION 3.22.1)
project(karmchari_llama LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Step A: Isolation test ke liye OFF rakhein.
# Linker pass hone ke baad ON karke llama.cpp link karein.
option(USE_LLAMA_CPP "Link llama.cpp static library" OFF)

add_library(
    karmchari_llama
    SHARED
    llama-bridge.cpp
)

find_library(log-lib log)

if(USE_LLAMA_CPP)
    set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp")
    if(NOT EXISTS "${LLAMA_DIR}/CMakeLists.txt" AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp-master/CMakeLists.txt")
        set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp-master")
    endif()

    set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
    set(LLAMA_BUILD_TOOLS OFF CACHE BOOL "" FORCE)
    set(BUILD_SHARED_LIBS OFF CACHE BOOL "" FORCE)

    add_subdirectory("${LLAMA_DIR}" llama_build)

    target_compile_definitions(karmchari_llama PRIVATE KARMCHARI_USE_LLAMA=1)
    target_link_libraries(
        karmchari_llama
        PRIVATE
        llama
        ${log-lib}
    )
else()
    target_link_libraries(
        karmchari_llama
        PRIVATE
        ${log-lib}
    )
endif()
