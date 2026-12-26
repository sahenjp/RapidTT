# Third-Party Notices

This repository is based on [RapidTT](https://github.com/Drednauts-Engineering/RapidTT) (Copyright 2026 Drednauts, Apache License 2.0; see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

## Format Specifications Followed

The Rust chat and tool-calling formatters in `rust/crates/rapidtt-formats/` implement the public message grammars of the following model families without copying upstream source code:

- **DeepSeek V4.1**: DeepSeek-V4.1-Flash-1214 encoding specification (MIT, DeepSeek).
- **Qwen4**: Qwen4 chat/tool template specification (Apache-2.0, Alibaba Cloud).
- **Muse Glimmer 1.5**: Muse-Glimmer-1.5 chat template specification (Apache-2.0, Meta).
- **Mistral 5**: `mistral-common` chat/tool format specification (Apache-2.0, Mistral AI).

No model weights or upstream configuration files are included in this repository.
