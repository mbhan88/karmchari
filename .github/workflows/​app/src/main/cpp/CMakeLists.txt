cmake_minimum_required(VERSION 3.22.1)
project(karmchari_llama LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

option(USE_LLAMA_CPP "Build with llama.cpp if present" OFF)

add_library(karmchari_llama SHARED
    llama-bridge.cpp
)

find_library(log-lib log)
target_link_libraries(karmchari_llama PRIVATE ${log-lib})

if(USE_LLAMA_CPP)
    set(LLAMA_DIR "")
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp/CMakeLists.txt")
        set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp")
    elseif(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp-master/CMakeLists.txt")
        set(LLAMA_DIR "${CMAKE_CURRENT_SOURCE_DIR}/llama.cpp-master")
    endif()

    if(LLAMA_DIR)
        set(LLAMA_BUILD_TESTS OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
        set(LLAMA_BUILD_SERVER OFF CACHE BOOL "" FORCE)
        add_subdirectory("${LLAMA_DIR}" llama_build)
        target_link_libraries(karmchari_llama PRIVATE llama)
        target_include_directories(karmchari_llama PRIVATE "${LLAMA_DIR}/include")
    endif()
endif()
