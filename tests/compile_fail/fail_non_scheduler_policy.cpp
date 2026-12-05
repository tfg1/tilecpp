// Compile-failure test: scheduler_execution rejects types not modeling stdexec::scheduler.
#include "tilecpp/tilecpp.hpp"

struct not_a_scheduler {};

int main() {
  tilecpp::scheduler_execution<not_a_scheduler> exec{};
  (void)exec;
}
