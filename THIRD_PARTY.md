# Third-Party Notices

This repository is based on [RapidTT](https://github.com/Drednauts-Engineering/RapidTT) (Copyright 2026 Drednauts, Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

## Hardware Low-Level Kernel Sequences

- **Tenstorrent `tt-llk` and TT-Metal** (Copyright 2025–2026 Tenstorrent AI ULC / Tenstorrent USA, Inc., Apache License 2.0): Blackhole Tensix unpacker, FPU, SFPU, and packer programming sequences in `device/hal/` and `device/kernels/` follow the Tenstorrent Blackhole ISA and `tt-llk` register contracts, reimplemented in freestanding C11 and RV32IM assembly.

## Format Specifications Followed

The Rust chat, tokenizer, vision, and tool-calling modules in `rust/crates/rapidtt-formats/` implement the public message and tokenization grammars of the following model families without copying upstream source code:

- **DeepSeek V4.1**: DeepSeek-V4.1-Flash-1214 encoding specification (MIT, DeepSeek).
- **Qwen4**: Qwen4 chat/tool template and vision grid specification (Apache-2.0, Alibaba Cloud).
- **Muse Glimmer 1.5**: Muse-Glimmer-1.5 chat template specification (Apache-2.0, Meta).
- **Mistral 5**: `mistral-common` chat/tool/tekken specification (Apache-2.0, Mistral AI).

No model weights or upstream configuration files are included in this repository.
