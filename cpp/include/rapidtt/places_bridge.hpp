#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace rapidtt::places {

inline constexpr std::int64_t kNone = -1;

// One program of a trace: kernels with equal ids share the same binaries.
struct ProgramSpec {
    int kernels;
    std::uint32_t rest;  // Bytes of arguments, semaphores and buffers.
    std::uint32_t big;   // Bytes of kernels.
};

struct Placement {
    // Per program: ring offset of the arguments and of the kernels (kNone: kernels stay put).
    std::vector<std::array<std::int64_t, 2>> at;
    // Modeled dispatcher stall of the whole trace, in nanoseconds.
    std::int64_t late_ns;
};

// Anneals one L1 offset per distinct kernel set against a dispatcher cost model.
// Deterministic: the same programs and ring size always give the same placement.
class TracePlanner {
public:
    TracePlanner(std::span<const ProgramSpec> programs, std::uint32_t ring_size);

    // Empty when the largest kernels do not fit below the argument ring.
    std::optional<Placement> plan() const;

private:
    std::vector<ProgramSpec> programs_;
    int different_ = 0;
    std::uint32_t ring_size_;
};

}  // namespace rapidtt::places

extern "C" {
// Toggles the allocator hook; returns how many traces have been re-placed so far.
int rapid_kernel_places(int on);
// Returns modeled stall in ns, or -1 if a program is too large. at: two entries per program.
std::int64_t rapid_kernel_places_try(int count, const int* kernels, const std::uint32_t* rest,
                                     const std::uint32_t* big, std::uint32_t size,
                                     std::int64_t* at);
}
