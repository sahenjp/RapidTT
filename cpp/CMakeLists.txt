cmake_minimum_required(VERSION 3.22)
project(rapidtt_cpp LANGUAGES CXX)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(RAPIDTT_WITH_TT_METAL "Build TT-Metal interposition hooks in rapidtt_fabric" OFF)
set(RAPIDTT_TT_METAL_INCLUDE_DIR "" CACHE PATH "Include directory containing TT-Metal's distributed_context.hpp")
set(RAPIDTT_C_INCLUDE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../csrc/include" CACHE PATH "Include directory containing rapidtt_c.h")
set(RAPIDTT_PARITY_REF_LIB "" CACHE FILEPATH "Reference librapidtt.so path for ctest")
set(RAPIDTT_PARITY_CANDIDATE_LIB "" CACHE FILEPATH "Candidate librapidtt_c.so path for ctest")

set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# Match root and csrc TLS dialect for glibc portability on GCC 16+.
add_compile_options(-mtls-dialect=gnu)

add_library(rapidtt_places SHARED src/places_bridge.cpp)
target_compile_features(rapidtt_places PUBLIC cxx_std_20)
target_compile_options(rapidtt_places PRIVATE -Wall -Wextra)
target_include_directories(rapidtt_places PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rapidtt_places PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

add_library(rapidtt_fabric SHARED src/fabric_bridge.cpp)
target_compile_features(rapidtt_fabric PUBLIC cxx_std_20)
target_compile_options(rapidtt_fabric PRIVATE -Wall -Wextra)
target_include_directories(rapidtt_fabric PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_link_libraries(rapidtt_fabric PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

if(RAPIDTT_WITH_TT_METAL)
  target_compile_definitions(rapidtt_fabric PUBLIC RAPIDTT_WITH_TT_METAL)
  if(RAPIDTT_TT_METAL_INCLUDE_DIR)
    target_include_directories(rapidtt_fabric PRIVATE ${RAPIDTT_TT_METAL_INCLUDE_DIR})
  endif()
endif()

# Suppress C exports in embedded bridge units so dlopen targets do not collide.
add_executable(rapidtt_parity_test
  tests/parity_test.cpp
  src/places_bridge.cpp
  src/fabric_bridge.cpp
)
target_compile_features(rapidtt_parity_test PRIVATE cxx_std_20)
target_compile_options(rapidtt_parity_test PRIVATE -Wall -Wextra)
target_compile_definitions(rapidtt_parity_test PRIVATE RAPIDTT_NO_C_EXPORTS)
target_include_directories(rapidtt_parity_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${RAPIDTT_C_INCLUDE_DIR}
)
target_link_libraries(rapidtt_parity_test PRIVATE Threads::Threads ${CMAKE_DL_LIBS})

enable_testing()
if(RAPIDTT_PARITY_REF_LIB AND RAPIDTT_PARITY_CANDIDATE_LIB)
  add_test(
    NAME rapidtt_parity_test
    COMMAND rapidtt_parity_test "${RAPIDTT_PARITY_REF_LIB}" "${RAPIDTT_PARITY_CANDIDATE_LIB}"
  )
elseif(TARGET rapidtt_c)
  add_test(
    NAME rapidtt_parity_test
    COMMAND rapidtt_parity_test $<TARGET_FILE:rapidtt_c>
  )
endif()
