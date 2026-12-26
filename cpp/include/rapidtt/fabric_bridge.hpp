#pragma once

#include <optional>

namespace rapidtt::fabric {

#ifdef RAPIDTT_WITH_TT_METAL
inline constexpr bool kWithTtMetal = true;
#else
inline constexpr bool kWithTtMetal = false;
#endif

// Cards of this host as one row of the mesh: [row, 0] to [row, cards - 1].
struct MeshRow {
    int row;
    int cards;
};

// Declares which mesh row and how many cards belong to this host; cards == 0 disables it.
void prefetch_here(int rank, int count) noexcept;

// Counts TT-Metal's full_mesh_subset queries seen so far.
int prefetch_asked() noexcept;

// Records one query and returns the row to answer with, or nullopt to defer to TT-Metal.
std::optional<MeshRow> record_prefetch_request() noexcept;

// Installs a two-rank control context over the given pipe fds.
// Returns 0, -1 on failure, or -ENOSYS when built without TT-Metal.
int pair_context(int rank, int rx_fd, int tx_fd) noexcept;

}  // namespace rapidtt::fabric

#ifndef RAPIDTT_NO_C_EXPORTS
extern "C" {
void rapid_prefetch_here(int rank, int count);
int rapid_prefetch_asked();
int rapid_pair_context(int r, int in, int out);
}
#endif
