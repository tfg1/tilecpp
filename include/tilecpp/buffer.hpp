#pragma once

/// \file
/// Owning storage with optional C++17/23 `std::pmr::memory_resource` support
/// and C++20 `for_overwrite` construction.
///
/// `owning_buffer<T>` is the only type in TileCpp that owns memory.  It is a
/// move-only RAII wrapper around a contiguous array; all numerical operations
/// work on non-owning `matrix_view<T>` / `std::mdspan` views instead.
///
/// Two modern C++ performance paths are provided alongside the default
/// value-initialized heap constructor:
///  - `owning_buffer<T>::for_overwrite(count, resource)` avoids redundant
///    zero-filling (like C++20 `std::make_unique_for_overwrite`) when the
///    caller immediately overwrites every element (e.g. quantization output
///    and scale buffers).
///  - Passing a `std::pmr::memory_resource*` (such as
///    `std::pmr::synchronized_pool_resource` or
///    `std::pmr::monotonic_buffer_resource`) recycles large batch buffers
///    without OS `mmap`/`munmap` page faults in steady-state streaming.

#include <cstddef>
#include <memory>
#include <memory_resource>
#include <mutex>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace tilecpp {

/// Contiguous owning array of `count` elements, optionally backed by a
/// `std::pmr::memory_resource`.
template <class T>
class owning_buffer {
 public:
  /// Creates an empty buffer.
  owning_buffer() noexcept = default;

  /// Allocates `count` value-initialized elements from the default heap or an
  /// optional `std::pmr::memory_resource`.
  explicit owning_buffer(std::size_t count,
                         std::pmr::memory_resource* resource = nullptr)
      : data_(allocate_elements(count, resource, /*zero_init=*/true),
              deleter{resource, count}) {}

  /// Allocates `count` default-initialized elements (skipping redundant zero
  /// initialization for trivial types like `float` and `std::uint8_t`, like
  /// C++20 `std::make_unique_for_overwrite`).
  [[nodiscard]] static owning_buffer for_overwrite(
      std::size_t count, std::pmr::memory_resource* resource = nullptr) {
    return owning_buffer(
        allocate_elements(count, resource, /*zero_init=*/false), resource,
        count);
  }

  owning_buffer(const owning_buffer&) = delete;
  owning_buffer& operator=(const owning_buffer&) = delete;

  owning_buffer(owning_buffer&& other) noexcept = default;
  owning_buffer& operator=(owning_buffer&& other) noexcept = default;

  ~owning_buffer() = default;

  [[nodiscard]] T* data() noexcept { return data_.get(); }
  [[nodiscard]] const T* data() const noexcept { return data_.get(); }

  [[nodiscard]] std::size_t size() const noexcept {
    return data_ ? data_.get_deleter().count : 0;
  }
  [[nodiscard]] bool empty() const noexcept { return size() == 0; }

  [[nodiscard]] std::pmr::memory_resource* memory_resource() const noexcept {
    return data_.get_deleter().resource;
  }

  [[nodiscard]] std::span<T> span() noexcept { return {data_.get(), size()}; }
  [[nodiscard]] std::span<const T> span() const noexcept {
    return {data_.get(), size()};
  }

  [[nodiscard]] T& operator[](std::size_t index) noexcept {
    return data_[index];
  }
  [[nodiscard]] const T& operator[](std::size_t index) const noexcept {
    return data_[index];
  }

  [[nodiscard]] T* begin() noexcept { return data_.get(); }
  [[nodiscard]] T* end() noexcept { return data_.get() + size(); }
  [[nodiscard]] const T* begin() const noexcept { return data_.get(); }
  [[nodiscard]] const T* end() const noexcept { return data_.get() + size(); }

 private:
  struct deleter {
    std::pmr::memory_resource* resource = nullptr;
    std::size_t count = 0;

    void operator()(T* ptr) const noexcept {
      if (ptr == nullptr) {
        return;
      }
      if (resource == nullptr) {
        delete[] ptr;
        return;
      }
      if constexpr (!std::is_trivially_destructible_v<T>) {
        std::destroy_n(ptr, count);
      }
      resource->deallocate(ptr, count * sizeof(T), alignof(T));
    }
  };

  owning_buffer(T* raw, std::pmr::memory_resource* resource,
                std::size_t count) noexcept
      : data_(raw, deleter{resource, count}) {}

  [[nodiscard]] static T* allocate_elements(
      std::size_t count, std::pmr::memory_resource* resource, bool zero_init) {
    if (count == 0) {
      return nullptr;
    }
    if (resource == nullptr) {
      return zero_init ? new T[count]() : new T[count];
    }
    void* raw = resource->allocate(count * sizeof(T), alignof(T));
    auto* typed = static_cast<T*>(raw);
    if (zero_init) {
      std::uninitialized_value_construct_n(typed, count);
    } else if constexpr (!std::is_trivially_default_constructible_v<T>) {
      std::uninitialized_default_construct_n(typed, count);
    }
    return typed;
  }

  std::unique_ptr<T[], deleter> data_{nullptr, deleter{}};
};

/// Thread-safe `std::pmr::memory_resource` tuned for multi-megabyte tensor
/// slabs (which exceed `std::pmr::synchronized_pool_resource`'s default ~1 MiB
/// pool cap).
///
/// Freed blocks are cached in a small mutex-guarded free-list keyed by
/// `(bytes, alignment)` and returned immediately on subsequent allocations of
/// the same tensor shape, eliminating OS `mmap`/`munmap` page faults in
/// steady-state streaming pipelines.
class tensor_pool_resource final : public std::pmr::memory_resource {
 public:
  explicit tensor_pool_resource(
      std::pmr::memory_resource* upstream =
          std::pmr::get_default_resource()) noexcept
      : upstream_(upstream ? upstream : std::pmr::get_default_resource()) {}

  tensor_pool_resource(const tensor_pool_resource&) = delete;
  tensor_pool_resource& operator=(const tensor_pool_resource&) = delete;

  ~tensor_pool_resource() override { release(); }

  void release() noexcept {
    const std::lock_guard<std::mutex> lock(mutex_);
    for (const block& b : free_blocks_) {
      upstream_->deallocate(b.ptr, b.bytes, b.alignment);
    }
    free_blocks_.clear();
  }

 private:
  struct block {
    void* ptr = nullptr;
    std::size_t bytes = 0;
    std::size_t alignment = 0;
  };

  void* do_allocate(std::size_t bytes, std::size_t alignment) override {
    {
      const std::lock_guard<std::mutex> lock(mutex_);
      for (std::size_t i = 0; i < free_blocks_.size(); ++i) {
        if (free_blocks_[i].bytes == bytes &&
            free_blocks_[i].alignment >= alignment) {
          void* ptr = free_blocks_[i].ptr;
          free_blocks_[i] = free_blocks_.back();
          free_blocks_.pop_back();
          return ptr;
        }
      }
    }
    return upstream_->allocate(bytes, alignment);
  }

  void do_deallocate(void* ptr, std::size_t bytes,
                     std::size_t alignment) noexcept override {
    if (ptr == nullptr) {
      return;
    }
    try {
      const std::lock_guard<std::mutex> lock(mutex_);
      free_blocks_.push_back(block{ptr, bytes, alignment});
    } catch (...) {
      upstream_->deallocate(ptr, bytes, alignment);
    }
  }

  [[nodiscard]] bool do_is_equal(
      const std::pmr::memory_resource& other) const noexcept override {
    return this == &other;
  }

  std::pmr::memory_resource* upstream_;
  std::mutex mutex_{};
  std::vector<block> free_blocks_{};
};

}  // namespace tilecpp
