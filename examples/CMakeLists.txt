add_executable(tilecpp_demo tilecpp_demo.cpp)
target_link_libraries(tilecpp_demo PRIVATE tilecpp)

# The demo is deterministic and self-checking; run it as part of the test
# suite when tests are enabled, and expose an explicit convenience target.
if(TILECPP_BUILD_TESTS)
  add_test(NAME tilecpp_demo COMMAND tilecpp_demo)
endif()

add_custom_target(tilecpp_demo_run
  COMMAND $<TARGET_FILE:tilecpp_demo>
  DEPENDS tilecpp_demo
  COMMENT "Running the TileCpp execution/cancellation demonstration"
)
