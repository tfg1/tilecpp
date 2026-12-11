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

# Automated compile-failure tests (proposal requirement: statically known
# invalid type combinations must be rejected during compilation).
set(TILECPP_COMPILE_FAIL_TESTS
  fail_bad_numerical_policy
  fail_bad_scale_policy
  fail_bad_execution_policy
  fail_const_output_view
  fail_non_scheduler_policy
)
foreach(cf_name IN LISTS TILECPP_COMPILE_FAIL_TESTS)
  add_library(tilecpp_cf_${cf_name} OBJECT EXCLUDE_FROM_ALL
    compile_fail/${cf_name}.cpp
  )
  target_link_libraries(tilecpp_cf_${cf_name} PRIVATE tilecpp)
  add_test(
    NAME compile_fail_${cf_name}
    COMMAND ${CMAKE_COMMAND} --build ${CMAKE_BINARY_DIR}
            --target tilecpp_cf_${cf_name}
  )
  set_tests_properties(compile_fail_${cf_name} PROPERTIES WILL_FAIL TRUE)
endforeach()
