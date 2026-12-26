cmake_minimum_required(VERSION 3.22)
project(rapidtt LANGUAGES C CXX ASM)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

enable_testing()
add_subdirectory(csrc)
add_subdirectory(cpp)
