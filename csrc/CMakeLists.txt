cmake_minimum_required(VERSION 3.22)
project(rapidtt_c LANGUAGES C ASM)

# The host library in C11 and assembly, with the ABI of include/rapidtt_c.h.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()
find_package(OpenMP REQUIRED COMPONENTS C)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# It is built on one machine and used on others. GCC 16 reaches the variables of a thread in a way that no C library before 2.42 can be trusted with.
add_compile_options($<$<COMPILE_LANGUAGE:C>:-mtls-dialect=gnu>)

set(RAPIDTT_C_INCLUDES ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/../asm)

# The last bits of the sampler decide which tokens a seed draws: it has flags of its own.
add_library(rapidtt_c_sampler OBJECT sampler.c)
target_include_directories(rapidtt_c_sampler PRIVATE ${RAPIDTT_C_INCLUDES})
target_compile_options(rapidtt_c_sampler PRIVATE -std=c11 -O3 -march=x86-64-v3 -fPIC -Wall -Wextra)

add_library(rapidtt_c_rest OBJECT
  drafts.c engram.c fabric.c hyper.c ldlq.c live.c mail.c ngram.c ngrams.c packets.c patches.c places.c rows.c tiles.c vector.c
  ../asm/drafts_avx2.S ../asm/hyper_avx2.S ../asm/packets_avx2.S ../asm/rows_avx2.S ../asm/vector_avx2.S)
set_target_properties(rapidtt_c_rest PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(rapidtt_c_rest PRIVATE ${RAPIDTT_C_INCLUDES})
target_compile_options(rapidtt_c_rest PRIVATE
  $<$<COMPILE_LANGUAGE:C>:-std=c11 -O3 -march=x86-64-v3 -ffp-contract=off -Wall -Wextra>)
target_link_libraries(rapidtt_c_rest PRIVATE OpenMP::OpenMP_C Threads::Threads)

# The vector functions of the sampler: libm.so of glibc names libmvec itself, so -lmvec is only for where it is found.
find_library(RAPIDTT_MVEC mvec)
set(RAPIDTT_C_LIBS OpenMP::OpenMP_C Threads::Threads)
if(RAPIDTT_MVEC)
  list(APPEND RAPIDTT_C_LIBS mvec)
endif()
list(APPEND RAPIDTT_C_LIBS m)

set(RAPIDTT_C_OBJECTS $<TARGET_OBJECTS:rapidtt_c_rest> $<TARGET_OBJECTS:rapidtt_c_sampler>)
add_library(rapidtt_c SHARED ${RAPIDTT_C_OBJECTS})
add_library(rapidtt_c_static STATIC ${RAPIDTT_C_OBJECTS})
foreach(target rapidtt_c rapidtt_c_static)
  set_target_properties(${target} PROPERTIES LINKER_LANGUAGE C)
  target_include_directories(${target} PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
endforeach()
target_link_libraries(rapidtt_c PRIVATE ${RAPIDTT_C_LIBS})
target_link_libraries(rapidtt_c_static PUBLIC ${RAPIDTT_C_LIBS})

if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tests/parity_test.c")
  add_executable(rapidtt_parity_test tests/parity_test.c)
  target_include_directories(rapidtt_parity_test PRIVATE ${RAPIDTT_C_INCLUDES})
  target_compile_options(rapidtt_parity_test PRIVATE -std=c11 -O2 -Wall -Wextra)
  target_link_libraries(rapidtt_parity_test PRIVATE Threads::Threads ${CMAKE_DL_LIBS} m)
  add_dependencies(rapidtt_parity_test rapidtt_c)
  # No effect unless enable_testing() is active.
  add_test(NAME rapidtt_parity_test
    COMMAND rapidtt_parity_test $<TARGET_FILE:rapidtt_c>)
endif()
