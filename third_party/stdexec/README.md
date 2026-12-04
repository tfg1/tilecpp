# NVIDIA stdexec (pinned)

TileCpp's asynchronous execution layer uses [NVIDIA stdexec][stdexec], the
reference implementation of the C++26 sender/receiver model. It is compiled in
C++23 mode and supplies:

- the sender/receiver vocabulary (`schedule`, `then`, `let_value`, bulk
  algorithms, completion signatures);
- `exec::task<T>`, the sender-aware coroutine task type used by the coroutine
  batch path;
- `exec::static_thread_pool`, the fixed-size CPU thread pool whose size is the
  configured worker count.

## Pin

| field | value |
|-------|-------|
| project | `NVIDIA/stdexec` |
| version line | `v0.11.0` |
| commit | `fc5937a544db908edbde37c9aa67b8d308e6a788` |
| archive | <https://github.com/NVIDIA/stdexec/archive/fc5937a544db908edbde37c9aa67b8d308e6a788.tar.gz> |
| archive SHA-256 | `bf8d959b291287a33b83bf7b05c98ad2c22096f4f5f05db0d105f0a3012d6b2f` |
| license | Apache License 2.0 with LLVM exceptions (`LICENSE.txt`) |

The pin is repeated in the top-level `CMakeLists.txt`. The commit is immutable,
unlike a branch or a release tag, and the archive digest makes a silently
changed download a configure-time error. The archive is fetched by CMake
`FetchContent`; stdexec's own CMake project is deliberately not added, because
it downloads additional RAPIDS tooling at configure time while this project
only needs the headers.

A clean clone needs network access for this one dependency. For an offline
build, point CMake at an extracted copy instead:

```sh
cmake -S . -B build -G Ninja \
  -DFETCHCONTENT_SOURCE_DIR_STDEXEC=/path/to/stdexec-fc5937a
```

The build does not patch stdexec. Its headers are consumed as a `SYSTEM`
include directory so the project's strict warning set (`-Werror`) is not
applied to third-party code.

[stdexec]: https://github.com/NVIDIA/stdexec
