// Compile-failure test: invalid numerical_policy (missing encode/decode/max_finite).
#include "tilecpp/tilecpp.hpp"

struct bad_format {
  using storage_type = std::uint8_t;
};

int main() {
  tilecpp::owning_buffer<float> in(4);
  tilecpp::owning_buffer<std::uint8_t> out(4);
  tilecpp::owning_buffer<float> scales(2);
  auto iv = *tilecpp::contiguous_matrix_view<const float>::create(in.span(), 2, 2);
  auto ov = *tilecpp::contiguous_matrix_view<std::uint8_t>::create(out.span(), 2, 2);
  (void)tilecpp::quantize_rows<bad_format, tilecpp::per_row_scale<tilecpp::e4m3fn>>(
      iv, ov, scales.span());
}
