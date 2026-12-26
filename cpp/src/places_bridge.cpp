#include "rapidtt/places_bridge.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <map>
#include <utility>

namespace rapidtt::places {
namespace {

constexpr int none = -1;
constexpr int queued = 7;  // Programs a core can know of besides the running one.

struct Program {
    int kernels;
    std::uint32_t rest, big;
};

// What the dispatcher is told for one program.
struct Sent {
    bool kernels, first;
    int until;
};

// Mirrors allocate_trace_programs_on_subdevice(): the program the dispatcher waits for.
struct Waits {
    int last = none;
    Sent add(int i, int rest, int big, bool kernels) {
        if (i >= queued) big = std::max(big, i - queued);
        const bool a = rest > last, b = big > last;
        const int until = a || b ? std::max(rest, big) : none;
        last = std::max(last, until);
        return {kernels, a || !i, until};
    }
};

// Dispatcher timings in us, fitted to long gaps between programs of 12 traced steps.
constexpr double tells = 2.4, sends = 1.13, byte = 2.3e-5;
constexpr double knows = .47, goes = .16, next = .11;
// Per-kernel run times are unknown; average over cases spanning 1.5 to 40 us.
constexpr int cases = 8;

double late(const std::vector<Program>& programs, const std::vector<Sent>& sent,
            const std::vector<double>& us, std::vector<double>& ends) {
    double all = 0, told = 0, end = 0;
    for (std::size_t i = 0; i < programs.size(); ++i) {
        const double until = sent[i].until == none ? 0. : ends[sent[i].until] + knows;
        if (sent[i].first) told = std::max(told, until);
        told = std::max(told + tells, until);
        if (sent[i].kernels) told += sends + byte * programs[i].big;
        const double start = i ? std::max(end + next, told + goes) : told + goes;
        if (i) all += start - end - next;
        ends[i] = end = start + us[programs[i].kernels];
    }
    return all;
}

struct Random {
    std::uint32_t state = 1;
    std::uint32_t operator()(std::uint32_t n) {
        state = state * 1664525u + 1013904223u;
        return std::uint32_t(std::uint64_t(state) * n >> 32);
    }
};

struct Steps {
    std::vector<Program> programs;
    std::vector<std::uint32_t> bytes;
    std::array<std::vector<double>, cases> us;
    mutable std::vector<double> ends;

    Steps(std::vector<Program> some, int different)
        : programs(std::move(some)), bytes(different), ends(programs.size()) {
        for (const Program& p : programs) bytes[p.kernels] = p.big;
        Random random;
        for (auto& times : us)
            for (int k = 0; k < different; ++k)
                times.push_back(1.5 * std::exp(random(1 << 20) / double(1 << 20) * std::log(40 / 1.5)));
    }
    double late(const std::vector<Sent>& sent) const {
        double all = 0;
        for (const auto& times : us) all += places::late(programs, sent, times, ends);
        return all / cases;
    }
};

struct Plan {
    std::vector<Sent> sent;
    std::vector<std::array<std::int64_t, 2>> at;
    double late = 1e30;
};

// Evaluates fixed offsets: a kernel set is resent after any overlapping set has run.
Plan place(const Steps& steps, const std::vector<std::uint32_t>& at) {
    const auto& [programs, bytes, us, ends] = steps;
    const int different = int(bytes.size());
    std::vector<std::vector<int>> others(different);
    for (int a = 0; a < different; ++a)
        for (int b = 0; b < different; ++b)
            if (a != b && std::uint64_t(at[a]) < std::uint64_t(at[b]) + bytes[b] &&
                std::uint64_t(at[b]) < std::uint64_t(at[a]) + bytes[a])
                others[a].push_back(b);
    std::vector<int> last(different, none);
    std::vector<char> there(different);
    Plan plan;
    plan.sent.reserve(programs.size());
    Waits waits;
    for (int i = 0; i < int(programs.size()); ++i) {
        const int k = programs[i].kernels;
        const bool send = bytes[k] && !there[k];
        int until = none;
        if (send)
            for (int other : others[k]) {
                until = std::max(until, last[other]);
                there[other] = false;
            }
        there[k] = true, last[k] = i;
        plan.sent.push_back(waits.add(i, none, until, send));
    }
    plan.late = steps.late(plan.sent);
    return plan;
}

// The argument ring sits on top, one slot per queued program, so nobody waits for it.
// Returns an empty plan if the largest kernels do not fit below it.
Plan best(const Steps& steps, std::uint32_t size) {
    const auto& [programs, bytes, us, ends] = steps;
    const int different = int(bytes.size());
    std::vector<std::uint32_t> at(different);
    std::uint32_t most = 0, next_at = 0;
    for (const Program& p : programs) most = std::max(most, p.rest);
    const std::uint64_t ring = std::uint64_t(queued + 1) * most;
    if (ring > size || *std::max_element(bytes.begin(), bytes.end()) > size - ring) return {};
    const std::uint32_t top = std::uint32_t(size - ring);
    // Stall plus a small penalty on bytes sent.
    const auto cost = [&](const Plan& p) {
        double all = 0;
        for (std::size_t i = 0; i < programs.size(); ++i)
            all += p.sent[i].kernels * double(programs[i].big);
        return p.late + 1e-6 * all;
    };
    for (int k = 0; k < different; ++k) {
        at[k] = std::uint64_t(next_at) + bytes[k] > top ? 0 : next_at;
        next_at = at[k] + bytes[k];
    }
    Plan found = place(steps, at);
    std::vector<std::uint32_t> there = at;
    double mine = cost(found), least = mine;
    Random random;
    constexpr int tries = 6000;
    for (int t = 0; t < tries && different > 1; ++t) {
        const std::vector<std::uint32_t> before = at;
        const int k = random(different), other = random(different);
        if (random(4) == 0) std::swap(at[k], at[other]);
        else if (k == other) at[k] = random(2) ? 0 : top - bytes[k];
        else if (random(2)) {
            const std::uint64_t end = std::uint64_t(at[other]) + bytes[other];
            if (end > top) {
                at = before;
                continue;
            }
            at[k] = std::uint32_t(end);
        } else {
            at[k] = at[other] - std::min(at[other], bytes[k]);
        }
        if (std::uint64_t(at[k]) + bytes[k] > top ||
            std::uint64_t(at[other]) + bytes[other] > top) {
            at = before;
            continue;
        }
        Plan p = place(steps, at);
        const double c = cost(p), warm = 4. * (1. - double(t) / tries) * (1. - double(t) / tries) + 1e-3;
        if (c > mine && random(1 << 20) >= (1 << 20) * std::exp((mine - c) / warm)) {
            at = before;
            continue;
        }
        mine = c;
        if (c < least) least = c, found = std::move(p), there = at;
    }
    for (int i = 0; i < int(programs.size()); ++i)
        found.at.push_back({std::int64_t(top) + std::int64_t(i % (queued + 1)) * most,
                            found.sent[i].kernels ? std::int64_t(there[programs[i].kernels]) : none});
    return found;
}

std::vector<Program> to_programs(std::span<const ProgramSpec> specs) {
    std::vector<Program> out;
    out.reserve(specs.size());
    for (const auto& s : specs) out.push_back({s.kernels, s.rest, s.big});
    return out;
}

}  // namespace

TracePlanner::TracePlanner(std::span<const ProgramSpec> programs, std::uint32_t ring_size)
    : programs_(programs.begin(), programs.end()), ring_size_(ring_size) {
    for (const auto& p : programs_) {
        if (p.kernels < 0 || p.kernels == std::numeric_limits<int>::max()) {
            different_ = 0;
            break;
        }
        different_ = std::max(different_, p.kernels + 1);
    }
}

std::optional<Placement> TracePlanner::plan() const {
    if (programs_.empty() || different_ <= 0) return std::nullopt;
    for (const auto& p : programs_)
        if (p.kernels < 0 || p.kernels == std::numeric_limits<int>::max()) return std::nullopt;
    const Plan plan = best(Steps(to_programs(programs_), different_), ring_size_);
    if (plan.at.empty()) return std::nullopt;
    return Placement{plan.at, std::int64_t(1e3 * plan.late)};
}

}  // namespace rapidtt::places

#ifndef RAPIDTT_NO_C_EXPORTS
// TT-Metal 0.84.0 re-sends kernels of a program unless they still sit in the L1 ring. This
// library loads before TT-Metal, so the symbols below pre-empt its allocator. The structs
// mirror tt_metal/impl/dispatch/simple_trace_allocator.hpp; static_asserts pin the layout.
#include <array>
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <link.h>
#include <optional>

#define RAPIDTT_CLASS "_ZN2tt8tt_metal20SimpleTraceAllocator"
#define RAPIDTT_REGION RAPIDTT_CLASS "15RegionAllocator15allocate_regionEjjjmb"
#define RAPIDTT_PROGRAMS \
    RAPIDTT_CLASS "23allocate_trace_programsERKNS0_3HalERSt6vectorIPNS0_9TraceNodeESaIS7_EE"
#define RAPIDTT_SUBDEVICE                                                                    \
    RAPIDTT_CLASS                                                                            \
    "36allocate_trace_programs_on_subdeviceERKNS0_3HalERSt6vectorIPNS0_9TraceNodeESaIS7_" \
    "EEN4ttsl10StrongTypeIhNS0_14SubDeviceIdTagEEE"

namespace rapidtt::places::hook {

// type 0: arguments, semaphores and buffers of a program; type 1: its kernels.
struct Extra {
    std::array<std::optional<std::uint32_t>, 2> next;
    std::uint32_t finished;
};
struct Usage {
    std::uint32_t index, type, size;
    std::uint64_t program;
};
struct Allocator {
    std::uint32_t size;
    std::array<std::map<std::uint64_t, std::uint32_t>, 2> where;
    std::map<std::uint32_t, Usage> regions;
    std::vector<Extra>& extra;
};
static_assert(sizeof(Extra) == 20 && sizeof(Usage) == 24 && sizeof(Allocator) == 160,
              "SimpleTraceAllocator layout differs from TT-Metal 0.84.0");

// The program to wait for, and the offset.
using Found = std::pair<std::optional<std::uint32_t>, std::optional<std::uint32_t>>;

namespace {

struct Call {
    std::uint32_t index, type, size;
    std::uint64_t program;
    int last;
};
struct Trace {
    Allocator* ring = nullptr;  // Compute cores' allocator: the first large one asked.
    std::vector<Call> calls;
    bool odd = false;           // TT-Metal behaved differently than this file assumes.
    const Plan* plan = nullptr;
};

thread_local Trace* trace = nullptr;
bool wanted = false;
int placed = 0;

}  // namespace

}  // namespace rapidtt::places::hook

using rapidtt::places::hook::Allocator;
using rapidtt::places::hook::Found;

extern "C++" {
Found rapidtt_allocate_region(Allocator* self, std::uint32_t size, std::uint32_t index,
                              std::uint32_t type, std::uint64_t program, bool top_down)
    asm(RAPIDTT_REGION);
void rapidtt_allocate_trace_programs(void* self, const void* hal, std::vector<void*>& nodes)
    asm(RAPIDTT_PROGRAMS);
}

namespace rapidtt::places::hook {
namespace {

struct Theirs {
    decltype(&rapidtt_allocate_region) region = nullptr;
    decltype(&rapidtt_allocate_trace_programs) programs = nullptr;
    bool known = false;  // All three symbols have the sizes of TT-Metal 0.84.0.
};

std::size_t length(void* function) {
    Dl_info info;
    void* symbol = nullptr;
    return function && dladdr1(function, &info, &symbol, RTLD_DL_SYMENT) && symbol
               ? static_cast<const ElfW(Sym)*>(symbol)->st_size
               : 0;
}

// TT-Metal is not globally visible, so its functions are found through the caller's library.
const Theirs& theirs(void* caller) {
    static const Theirs found = [caller] {
        Theirs t;
        Dl_info info;
        void* library = dladdr(caller, &info) ? dlopen(info.dli_fname, RTLD_LAZY | RTLD_NOLOAD) : nullptr;
        if (library) {
            t.region = reinterpret_cast<decltype(t.region)>(dlsym(library, RAPIDTT_REGION));
            t.programs = reinterpret_cast<decltype(t.programs)>(dlsym(library, RAPIDTT_PROGRAMS));
        }
        if (!t.region || !t.programs || t.region == &rapidtt_allocate_region) {
            std::fprintf(stderr,
                         "librapidtt: TT-Metal's trace allocator symbols were not found. "
                         "RAPIDTT_KERNEL_PLACES=0 leaves them alone\n");
            std::abort();
        }
        t.known = length(reinterpret_cast<void*>(t.region)) == 1042 &&
                  length(reinterpret_cast<void*>(t.programs)) == 996 &&
                  length(dlsym(library, RAPIDTT_SUBDEVICE)) == 3973;
        return t;
    }();
    return found;
}

// Gives `size` bytes at `at` to this program and evicts whoever overlapped, as TT-Metal does.
std::optional<Found> put(Allocator& ring, std::uint32_t at, std::uint32_t size, std::uint32_t index,
                         std::uint32_t type, std::uint64_t program) {
    const std::uint64_t end = std::uint64_t(at) + size;
    if (end > ring.size) return {};
    auto it = ring.regions.upper_bound(at);
    if (it != ring.regions.begin()) --it;
    std::vector<std::uint32_t> gone;
    std::optional<std::uint32_t> last;
    for (; it != ring.regions.end() && it->first < end; ++it) {
        if (std::uint64_t(it->first) + it->second.size <= at) continue;
        if (it->second.index == index) return {};
        last = std::max(last.value_or(0), it->second.index);
        gone.push_back(it->first);
    }
    for (std::uint32_t from : gone) {
        const auto old = ring.regions.find(from);
        ring.where[old->second.type].erase(old->second.program);
        ring.regions.erase(old);
    }
    ring.regions[at] = {index, type, size, program};
    return Found{last, at};
}

}  // namespace
}  // namespace rapidtt::places::hook

Found rapidtt_allocate_region(Allocator* self, std::uint32_t size, std::uint32_t index,
                              std::uint32_t type, std::uint64_t program, bool top_down) {
    using namespace rapidtt::places;
    using namespace rapidtt::places::hook;
    const Theirs& their = theirs(__builtin_return_address(0));
    if (trace && !trace->ring && self->size >= 1 << 16) trace->ring = self;
    if (!trace || trace->ring != self || !size)
        return their.region(self, size, index, type, program, top_down);
    if (trace->plan && !trace->odd) {
        const auto at = index < trace->plan->at.size() && type < 2 ? trace->plan->at[index][type]
                                                                   : std::int64_t(kNone);
        if (const auto found = at == kNone ? std::nullopt
                                           : put(*self, std::uint32_t(at), size, index, type, program))
            return *found;
        trace->odd = true;  // From here on TT-Metal places everything itself.
    }
    const Found found = their.region(self, size, index, type, program, top_down);
    const auto it = found.second ? self->regions.find(*found.second) : self->regions.end();
    if (it == self->regions.end() || it->second.index != index || it->second.type != type ||
        it->second.size != size || it->second.program != program)
        trace->odd = true;
    trace->calls.push_back({index, type, size, program, found.first ? int(*found.first) : int(kNone)});
    return found;
}

void rapidtt_allocate_trace_programs(void* self, const void* hal, std::vector<void*>& nodes) {
    using namespace rapidtt::places;
    using namespace rapidtt::places::hook;
    const Theirs& their = theirs(__builtin_return_address(0));
    Trace heard;
    if (wanted && their.known && !trace) trace = &heard;
    their.programs(self, hal, nodes);
    if (trace != &heard) return;
    trace = nullptr;

    // Each program asks for one place, and for another if its kernels are not there.
    std::vector<Program> programs;
    std::vector<Sent> sent;
    std::map<std::uint64_t, int> numbers;
    std::map<int, std::uint32_t> bytes;
    Waits waits;
    for (std::size_t i = 0; i < heard.calls.size() && !heard.odd; ++i) {
        const Call& c = heard.calls[i];
        const Call* k = i + 1 < heard.calls.size() && heard.calls[i + 1].type == 1 ? &heard.calls[i + 1] : nullptr;
        heard.odd = c.type || c.index != programs.size() || (k && (k->index != c.index || k->program != c.program));
        const int number = numbers.emplace(c.program, int(numbers.size())).first->second;
        if (k) bytes[number] = k->size, ++i;
        programs.push_back({number, c.size, 0});
        sent.push_back(waits.add(int(sent.size()), c.last, k ? k->last : none, k));
    }
    if (heard.odd || programs.size() != nodes.size() || programs.size() < 2) return;
    for (Program& p : programs) p.big = bytes[p.kernels];
    const Steps steps(std::move(programs), int(numbers.size()));
    const double now = steps.late(sent);
    if (now < 2.) return;  // Stall in us over the whole trace.
    const Plan plan = best(steps, heard.ring->size);
    if (plan.late > std::min(.9 * now, now - 2.)) return;
    Trace again;
    again.plan = &plan;
    trace = &again;
    their.programs(self, hal, nodes);
    trace = nullptr;
    placed += !again.odd;
}

extern "C" {

int rapid_kernel_places(int on) {
    rapidtt::places::hook::wanted = on != 0;
    return rapidtt::places::hook::placed;
}

std::int64_t rapid_kernel_places_try(int count, const int* kernels,
                                     const std::uint32_t* rest,
                                     const std::uint32_t* big, std::uint32_t size,
                                     std::int64_t* at) {
    using namespace rapidtt::places;
    if (count < 1 || !kernels || !rest || !big || !at) return kNone;
    std::vector<ProgramSpec> specs(count);
    for (int i = 0; i < count; ++i) specs[i] = {kernels[i], rest[i], big[i]};
    const auto placement = TracePlanner(specs, size).plan();
    if (!placement) return kNone;
    for (int i = 0; i < count; ++i)
        for (int j = 0; j < 2; ++j) at[2 * i + j] = placement->at[i][j];
    return placement->late_ns;
}

}  // extern "C"
#endif  // RAPIDTT_NO_C_EXPORTS
