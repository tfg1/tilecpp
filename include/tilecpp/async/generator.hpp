#pragma once

/// \file
/// Minimal C++20/23 lazy coroutine generator (`co_yield`) for streaming
/// quantization batches without materializing an entire dataset in memory.
///
/// Modeled on C++23 `std::generator<T>` and implemented directly on
/// `<coroutine>` for portability across toolchains where libc++ does not yet
/// ship `<generator>` (such as Apple Clang 16).

#include <coroutine>
#include <exception>
#include <optional>
#include <utility>

namespace tilecpp::async {

/// Move-only lazy coroutine generator yielding values of type `T`.
template <class T>
class generator {
 public:
  struct promise_type {
    std::optional<T> current_value{};
    std::exception_ptr exception{};

    [[nodiscard]] generator get_return_object() noexcept {
      return generator{
          std::coroutine_handle<promise_type>::from_promise(*this)};
    }

    [[nodiscard]] std::suspend_always initial_suspend() const noexcept {
      return {};
    }
    [[nodiscard]] std::suspend_always final_suspend() const noexcept {
      return {};
    }

    [[nodiscard]] std::suspend_always yield_value(T value) noexcept(
        std::is_nothrow_move_constructible_v<T>) {
      current_value.emplace(std::move(value));
      return {};
    }

    void return_void() const noexcept {}

    void unhandled_exception() noexcept {
      exception = std::current_exception();
    }
  };

  using handle_type = std::coroutine_handle<promise_type>;

  generator() noexcept = default;
  explicit generator(handle_type handle) noexcept : handle_(handle) {}

  generator(const generator&) = delete;
  generator& operator=(const generator&) = delete;

  generator(generator&& other) noexcept
      : handle_(std::exchange(other.handle_, nullptr)) {}

  generator& operator=(generator&& other) noexcept {
    if (this != &other) {
      if (handle_) {
        handle_.destroy();
      }
      handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
  }

  ~generator() {
    if (handle_) {
      handle_.destroy();
    }
  }

  /// Resumes the coroutine and returns the next yielded value, or
  /// `std::nullopt` once the generator finishes.
  [[nodiscard]] std::optional<T> next() {
    if (!handle_ || handle_.done()) {
      return std::nullopt;
    }
    handle_.resume();
    if (handle_.promise().exception) {
      std::rethrow_exception(handle_.promise().exception);
    }
    if (handle_.done()) {
      return std::nullopt;
    }
    std::optional<T> out = std::move(handle_.promise().current_value);
    handle_.promise().current_value.reset();
    return out;
  }

  /// Input iterator enabling range-based `for (auto&& item : gen)` loops.
  struct sentinel {};

  class iterator {
   public:
    explicit iterator(generator* owner) : owner_(owner) { advance(); }

    [[nodiscard]] T& operator*() noexcept { return *current_; }
    iterator& operator++() {
      advance();
      return *this;
    }
    [[nodiscard]] bool operator==(sentinel) const noexcept {
      return !current_.has_value();
    }

   private:
    void advance() {
      current_ = owner_ ? owner_->next() : std::nullopt;
    }

    generator* owner_ = nullptr;
    std::optional<T> current_{};
  };

  [[nodiscard]] iterator begin() { return iterator{this}; }
  [[nodiscard]] sentinel end() const noexcept { return {}; }

 private:
  handle_type handle_{};
};

}  // namespace tilecpp::async
