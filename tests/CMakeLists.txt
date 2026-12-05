add_executable(tilecpp_tests
  main.cpp
  test_async_batch.cpp
  test_async_concurrency.cpp
  test_block_scale.cpp
  test_fp8.cpp
  test_matrix.cpp
  test_quantize.cpp
  test_reference.cpp
  test_simd.cpp
  test_swiglu.cpp
)
target_link_libraries(tilecpp_tests PRIVATE tilecpp)
target_compile_definitions(tilecpp_tests PRIVATE
  TILECPP_TEST_DATA_DIR="${CMAKE_CURRENT_SOURCE_DIR}/data"
)
if(TILECPP_SIMD_EXHAUSTIVE)
  target_compile_definitions(tilecpp_tests PRIVATE TILECPP_SIMD_EXHAUSTIVE)
endif()

add_test(NAME tilecpp_tests COMMAND tilecpp_tests)
