add_executable(tilecpp_bench bench.cpp)
target_link_libraries(tilecpp_bench PRIVATE tilecpp)

# Benchmarks are not part of the test suite: they are run explicitly (and
# should be built in Release for representative timings).
add_custom_target(tilecpp_bench_run
  COMMAND $<TARGET_FILE:tilecpp_bench>
  DEPENDS tilecpp_bench
  COMMENT "Running the TileCpp generic-vs-specialized micro-benchmark"
)

add_executable(tilecpp_async_bench async_bench.cpp)
target_link_libraries(tilecpp_async_bench PRIVATE tilecpp)

add_custom_target(tilecpp_async_bench_run
  COMMAND $<TARGET_FILE:tilecpp_async_bench>
  DEPENDS tilecpp_async_bench
  COMMENT "Running the TileCpp sequential/sender/coroutine comparison"
)

add_executable(tilecpp_streaming_bench streaming_bench.cpp)
target_link_libraries(tilecpp_streaming_bench PRIVATE tilecpp)

add_executable(tilecpp_dispatch_bench dispatch_bench.cpp)
target_link_libraries(tilecpp_dispatch_bench PRIVATE tilecpp)

add_executable(tilecpp_swiglu_bench swiglu_bench.cpp)
target_link_libraries(tilecpp_swiglu_bench PRIVATE tilecpp)
