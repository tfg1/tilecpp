add_executable(tilecpp_bench bench.cpp)
target_link_libraries(tilecpp_bench PRIVATE tilecpp)

# Benchmarks are not part of the test suite: they are run explicitly (and
# should be built in Release for representative timings).
add_custom_target(tilecpp_bench_run
  COMMAND $<TARGET_FILE:tilecpp_bench>
  DEPENDS tilecpp_bench
  COMMENT "Running the TileCpp generic-vs-specialized micro-benchmark"
)
