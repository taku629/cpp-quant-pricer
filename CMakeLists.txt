cmake_minimum_required(VERSION 3.20)
project(cpp_quant_pricer VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(QP_ENABLE_SANITIZERS "Enable ASan + UBSan" OFF)
option(QP_MARCH_NATIVE "Enable -march=native for Release builds" ON)

find_package(OpenMP)

add_library(quant_pricer INTERFACE)
target_include_directories(quant_pricer INTERFACE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_features(quant_pricer INTERFACE cxx_std_20)
if(OpenMP_CXX_FOUND)
  target_link_libraries(quant_pricer INTERFACE OpenMP::OpenMP_CXX)
endif()

function(qp_apply_flags target_name)
  target_compile_options(${target_name} PRIVATE
    -Wall -Wextra -Wpedantic -Wshadow -Werror
  )
  if(CMAKE_BUILD_TYPE STREQUAL "Release")
    target_compile_options(${target_name} PRIVATE -O3)
    if(QP_MARCH_NATIVE)
      target_compile_options(${target_name} PRIVATE -march=native)
    endif()
  endif()
  if(QP_ENABLE_SANITIZERS)
    target_compile_options(${target_name} PRIVATE -fsanitize=address,undefined -fno-omit-frame-pointer -g)
    target_link_options(${target_name} PRIVATE -fsanitize=address,undefined)
  endif()
endfunction()

add_executable(qp_bench benchmarks/bench_main.cpp)
target_link_libraries(qp_bench PRIVATE quant_pricer)
qp_apply_flags(qp_bench)

enable_testing()

add_executable(test_aad tests/test_aad.cpp)
target_link_libraries(test_aad PRIVATE quant_pricer)
qp_apply_flags(test_aad)
add_test(NAME test_aad COMMAND test_aad)

add_executable(test_mc_qmc_simd tests/test_mc_qmc_simd.cpp)
target_link_libraries(test_mc_qmc_simd PRIVATE quant_pricer)
qp_apply_flags(test_mc_qmc_simd)
add_test(NAME test_mc_qmc_simd COMMAND test_mc_qmc_simd)

add_executable(test_pde tests/test_pde.cpp)
target_link_libraries(test_pde PRIVATE quant_pricer)
qp_apply_flags(test_pde)
add_test(NAME test_pde COMMAND test_pde)
