cmake_minimum_required(VERSION 3.25)

project(tilecpp VERSION 0.4.0 LANGUAGES CXX)

# ---------------------------------------------------------------------------
# Pinned third-party dependency: NVIDIA stdexec (sender/receiver, C++26 model)
# ---------------------------------------------------------------------------
#
# stdexec is header-only and Apache-2.0 (with the LLVM exception).  It is
# fetched at configure time from an immutable commit archive and verified
# against a SHA-256 digest, so a clean clone configures reproducibly without a
# moving tag.  The commit is recorded here and in third_party/stdexec/README.md.
# Its own CMake project is intentionally not used: stdexec's build downloads
# additional tooling, while TileCpp only needs its public headers.
include(FetchContent)

set(TILECPP_STDEXEC_COMMIT "fc5937a544db908edbde37c9aa67b8d308e6a788")
set(TILECPP_STDEXEC_URL
    "https://github.com/NVIDIA/stdexec/archive/${TILECPP_STDEXEC_COMMIT}.tar.gz")
set(TILECPP_STDEXEC_SHA256
    "bf8d959b291287a33b83bf7b05c98ad2c22096f4f5f05db0d105f0a3012d6b2f")

message(STATUS "TileCpp: fetching pinned stdexec ${TILECPP_STDEXEC_COMMIT}")
FetchContent_Declare(
  stdexec
  URL "${TILECPP_STDEXEC_URL}"
  URL_HASH "SHA256=${TILECPP_STDEXEC_SHA256}"
  # A nonexistent source subdirectory prevents FetchContent from adding
  # stdexec's own CMake project, which downloads extra build tooling.
  SOURCE_SUBDIR cmake/tilecpp-does-not-use-stdexec-cmake)
FetchContent_MakeAvailable(stdexec)

add_library(tilecpp_stdexec INTERFACE)
target_include_directories(tilecpp_stdexec SYSTEM
  INTERFACE "${stdexec_SOURCE_DIR}/include")
target_compile_features(tilecpp_stdexec INTERFACE cxx_std_23)


# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(TILECPP_BUILD_TESTS "Build the unit test suite" ON)
option(TILECPP_WARNINGS "Enable the project's warning flags" ON)
option(TILECPP_WERROR "Treat compiler warnings as errors" OFF)
option(TILECPP_SANITIZE
       "Build with AddressSanitizer and UndefinedBehaviorSanitizer" OFF)
option(TILECPP_SANITIZE_THREAD
       "Build with ThreadSanitizer (for the concurrency tests)" OFF)
option(TILECPP_BUILD_BENCHMARKS "Build the micro-benchmark executable" ON)
option(TILECPP_BUILD_EXAMPLES "Build the demonstration executable" ON)
option(TILECPP_SIMD_EXHAUSTIVE
       "Run the exhaustive NEON encode check over all 2^32 float32 patterns"
       OFF)

if(TILECPP_SANITIZE AND TILECPP_SANITIZE_THREAD)
  message(FATAL_ERROR
          "TILECPP_SANITIZE (ASan+UBSan) and TILECPP_SANITIZE_THREAD (TSan) "
          "are mutually exclusive; use separate build directories.")
endif()

# ---------------------------------------------------------------------------
# Toolchain / language settings
# ---------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Debug CACHE STRING "Build type" FORCE)
endif()

if(TILECPP_WARNINGS)
  add_compile_options(
    -Wall
    -Wextra
    -Wpedantic
    -Wconversion
    -Wsign-conversion
    -Wshadow
    -Wnon-virtual-dtor
    -Wold-style-cast
    -Wcast-align
    -Wunused
    -Woverloaded-virtual
  )
  if(TILECPP_WERROR)
    add_compile_options(-Werror)
  endif()
endif()

if(TILECPP_SANITIZE)
  add_compile_options(
    -fsanitize=address,undefined
    -fno-sanitize-recover=undefined
    -fno-omit-frame-pointer
    -g
  )
  add_link_options(-fsanitize=address,undefined)
endif()

if(TILECPP_SANITIZE_THREAD)
  add_compile_options(
    -fsanitize=thread
    -fno-omit-frame-pointer
    -g
  )
  add_link_options(-fsanitize=thread)
endif()

# ---------------------------------------------------------------------------
# Library
# ---------------------------------------------------------------------------
add_library(tilecpp STATIC
  src/error.cpp
  src/e4m3.cpp
)
add_library(tilecpp::tilecpp ALIAS tilecpp)

target_include_directories(tilecpp PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
)
target_compile_features(tilecpp PUBLIC cxx_std_23)
target_link_libraries(tilecpp PUBLIC tilecpp_stdexec)

# Apple Clang 16 / older libc++ gates <stop_token> behind -fexperimental-library.
include(CheckCXXSourceCompiles)
set(_tilecpp_saved_flags "${CMAKE_REQUIRED_FLAGS}")
set(CMAKE_REQUIRED_FLAGS "-std=c++23")
check_cxx_source_compiles(
  "#include <stop_token>\nint main() { std::stop_source s; return s.stop_requested() ? 1 : 0; }\n"
  TILECPP_HAS_STD_STOP_TOKEN)
if(NOT TILECPP_HAS_STD_STOP_TOKEN)
  set(CMAKE_REQUIRED_FLAGS "-std=c++23 -fexperimental-library")
  check_cxx_source_compiles(
    "#include <stop_token>\nint main() { std::stop_source s; return s.stop_requested() ? 1 : 0; }\n"
    TILECPP_HAS_STD_STOP_TOKEN_EXPERIMENTAL)
  if(TILECPP_HAS_STD_STOP_TOKEN_EXPERIMENTAL)
    message(STATUS "TileCpp: enabling -fexperimental-library for std::stop_token")
    target_compile_options(tilecpp PUBLIC -fexperimental-library)
    target_link_options(tilecpp PUBLIC -fexperimental-library)
  endif()
endif()
set(CMAKE_REQUIRED_FLAGS "${_tilecpp_saved_flags}")

# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------
if(TILECPP_BUILD_TESTS)
  enable_testing()
  add_subdirectory(tests)
endif()

# ---------------------------------------------------------------------------
# Benchmarks
# ---------------------------------------------------------------------------
if(TILECPP_BUILD_BENCHMARKS)
  add_subdirectory(benchmarks)
endif()

# ---------------------------------------------------------------------------
# Examples
# ---------------------------------------------------------------------------
if(TILECPP_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()
