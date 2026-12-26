# RapidTT

[日本語](README.ja.md)

Host-side LLM inference runtime and native kernel library written in Rust, C11, C++20, and x86-64 assembly, based on [Drednauts-Engineering/RapidTT](https://github.com/Drednauts-Engineering/RapidTT). No Python is required to build, test, or run this repository.

## Layout

| Directory | Language | What it contains |
|---|---|---|
| `asm/` | x86-64 GAS (AVX2, FMA, F16C) | Hot-path kernels for head rotation, expert combine/residual, 4x4 Sinkhorn, top-6 routing, draft dot products, FP16/BF16 conversion, and TB1920 packet unpacking. Internal symbols are `.hidden`. |
| `csrc/` | C11 + OpenMP | Host library (`librapidtt_c.so` / `librapidtt_c_static.a`) exporting the 49 `rapid_*` C symbols: sampling, Engram cache, n-gram I/O (`io_uring` / `pread`), LDLQ and tile quantization, vision patch packing, and attention scheduling. |
| `cpp/` | C++20 | Preloadable TT-Metal trace-placement hook (`librapidtt_places.so`), fabric bridge (`librapidtt_fabric.so`), and the `rapidtt_parity_test` suite. |
| `rust/` | Rust workspace | `rapidtt-sys` (FFI and CMake build), `rapidtt-core` (NumPy-compatible PCG64 sampler, batch scheduler, model catalog), `rapidtt-formats` (DeepSeek V4.1, Muse Glimmer 1.5, Mistral 5, Qwen4), `rapidtt-server` (OpenAI and Anthropic HTTP/SSE), and `rapidtt-cli`. |
| `kernels/` | C++ (TT-Metal) | Tenstorrent Blackhole p150 device kernels from upstream. |
| `config/` | JSON / textproto | Model, precision, and machine definitions. |

## Requirements

- Linux on x86-64 with AVX2, FMA, and F16C (`x86-64-v3`)
- GCC (C11/C++20, OpenMP), CMake 3.22+, and Rust (`cargo`)

## Build and Test

Build the C11, assembly, and C++20 targets and run `ctest`:

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

To compare `librapidtt_c.so` against another compatible shared library (for example, upstream `librapidtt.so`), pass both paths:

```sh
./build/cpp/rapidtt_parity_test /path/to/reference/librapidtt.so ./build/csrc/librapidtt_c.so
```

Build and test the Rust workspace (`rapidtt-sys` compiles and links `csrc/` and `asm/` automatically):

```sh
cargo test --manifest-path rust/Cargo.toml --workspace
```

## CLI

`bin/rapidtt` builds `rust/target/release/rapidtt` on first run and executes it.

```sh
# Show precision levels that fit the current host (estimates 32 GiB/card when no cards are present)
bin/rapidtt levels qwen4-35b-a3b

# Run host C11 + ASM kernel checks and timing
bin/rapidtt bench --iters 20

# Start the OpenAI / Anthropic HTTP+SSE server (mock engine)
bin/rapidtt serve qwen4-35b-a3b --host 127.0.0.1 --port 8001
```

Supported models in the catalog and chat/tool formatters:

- `deepseek-v4.1-flash`
- `muse-glimmer-1.5`
- `qwen4-35b-a3b`
- `mistral-5-nano`
- `mistral-5-flash`

HTTP endpoints:

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (OpenAI streaming SSE and non-streaming)
- `POST /v1/messages` (Anthropic streaming SSE and non-streaming)

## Current Limits

- **No card execution backend yet:** `bin/rapidtt serve` runs a CPU mock engine for exercising the HTTP/SSE protocol, format parsers, scheduler, and sampler. Tenstorrent Blackhole p150 execution is not wired into Rust yet; for hardware inference, see upstream [Drednauts-Engineering/RapidTT](https://github.com/Drednauts-Engineering/RapidTT).
- **TT-Metal fabric hook:** `cpp/src/fabric_bridge.cpp` builds standalone by default. Passing `-DRAPIDTT_WITH_TT_METAL=ON -DRAPIDTT_TT_METAL_INCLUDE_DIR=...` enables TT-Metal interposition, which has not been built or tested on card hardware here.
- **Unimplemented endpoint:** `/v1/messages/count_tokens` is not implemented and returns an Anthropic-formatted 404.

## License

[Apache License 2.0](LICENSE). Copyright 2026 Drednauts ([NOTICE](NOTICE)). Third-party notices are in [THIRD_PARTY.md](THIRD_PARTY.md). No model weights are included.
