# RapidTT

[English](README.md)

[Drednauts-Engineering/RapidTT](https://github.com/Drednauts-Engineering/RapidTT) をベースに、ホスト側ランタイム・演算ライブラリ・Tenstorrent Blackhole P150A 向けデバイスカーネルを **Rust・C11・アセンブリ**（x86-64 AVX2/FMA/F16C + 裸金属 RISC-V RV32IM/Tensix）で組み直したリポジトリ。ビルドもテストも Python・C++ なしで動く。

## 構成

| ディレクトリ | 言語 | 内容 |
|---|---|---|
| `asm/` | x86-64 GAS (AVX2, FMA, F16C) | ホスト側ホットパス 11 関数（ヘッド回転・Expert 結合/残差・top-6・4x4 Sinkhorn・下書き内積・FP16/BF16 変換・TB1920 パケット展開、すべて `.hidden`） |
| `csrc/` | C11 + OpenMP | ホスト演算ライブラリ全体（`librapidtt_c.so` / `librapidtt_c_static.a`、54個の `rapid_*` 公開、TLS 16 B）。サンプラー、Engram キャッシュ、`io_uring`/pread n-gram I/O、LDLQ・タイル量子化、画像パッチ詰め、Attention スケジューリング、トレース配置、純 C11 テストスイート（`csrc/tests/parity_test.c`、24 グループ） |
| `device/` | フリースタンディング C11 + RV32IM/Tensix ASM | TT-Metal C++ ヘッダ非依存の Blackhole P150A HAL（`device/hal/`：Tensix 命令発行・NOC・CB・FPU/SFPU・DRAM・Fabric・Ring・`bh_crt0.S`・`bh_l1.ld`）と 27 個のデバイスカーネル群（`device/kernels/nn_*.c`, `v41_*.c`）。`elf32-littleriscv` へクロスコンパイル |
| `rust/` | Rust ワークスペース（6 クレート） | `rapidtt-sys`（FFI・CMake ビルド）、`rapidtt-core`（ops・NumPy 互換 PCG64 サンプラー・スケジューラ・Paged/Radix KV・Prefix キャッシュ・Host Pool・ThinkGuard）、`rapidtt-formats`（BPE/Tekken/Tiktoken トークナイザ・Vision 前処理・4 モデル入出力パーサー）、`rapidtt-hw`（Spec・`/dev/tenstorrent` DMA・マルチホスト通信・RV32 ELF ローダ・L1 起動 ABI・全5モデルグラフ計画）、`rapidtt-server`（OpenAI / Anthropic HTTP・SSE）、`rapidtt-cli` |

## 必要なもの

- x86-64 の Linux（AVX2 / FMA / F16C、`x86-64-v3`）
- ホスト側 `csrc/` + `asm/` 用：GCC（C11、OpenMP）、CMake 3.22 以降
- デバイス側 `device/` 用：Clang + LLD（`clang`, `lld`, `llvm-ar`）
- Rust 側 `rust/` 用：Rust（`cargo`）

## ビルドとテスト

ホスト側 C11 + x86-64 ASM と純 C11 テストスイート：

```sh
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release
cmake --build build/host -j"$(nproc)"
ctest --test-dir build/host --output-on-failure
```

Blackhole P150A 向け裸金属 RISC-V C11 + Tensix ASM（HAL + 全デバイスカーネル + L1 リンク検証）：

```sh
make -C device check
make -C device -j"$(nproc)"
make -C device link-check
```

Rust ワークスペース（`rapidtt-sys` が `csrc/` と `asm/` を自動でビルドしてリンクする）：

```sh
cargo test --manifest-path rust/Cargo.toml --workspace
```

## CLI の使い方

`bin/rapidtt` は初回に `rust/target/release/rapidtt` をビルドしてそのまま実行する。

```sh
# ホストの RAM / カード枚数に収まる精度段階を確認（カード未検出時は 32 GiB/枚で試算）
bin/rapidtt levels qwen4-35b-a3b

# Blackhole P150A 向けディスパッチグラフ・GDDR/RAM/L1 収容・リング配置を検証
bin/rapidtt plan deepseek-v4.1-flash --cards 4

# ホスト側 C11 + ASM カーネルの検証と時間計測
bin/rapidtt bench --iters 20

# OpenAI / Anthropic 互換 HTTP+SSE サーバー起動（CPU モックエンジン、--thinking-budget / --loop-guard 対応）
bin/rapidtt serve qwen4-35b-a3b --host 127.0.0.1 --port 8001
```

対応モデル：`deepseek-v4.1-flash`, `muse-glimmer-1.5`, `qwen4-35b-a3b`, `mistral-5-nano`, `mistral-5-flash`。

HTTP エンドポイント：`GET /health`, `GET /v1/models`, `POST /v1/chat/completions`, `POST /v1/messages`。

## 現在の状況と制約

- **Blackhole P150A 実機では未検証**：`device/` の全カーネルは `elf32-littleriscv` へのクロスコンパイルおよび `bh_crt0.S` + `bh_l1.ld` によるリンクを確認済み（HAL の計算シーケンスも RV32IM シミュレータで照合済み）だが、実カード上での実行および `/dev/tenstorrent/*` KMD 投入は未検証。
- **サーバーのバックエンド**：`bin/rapidtt serve` は現時点で CPU モックエンジンで動作する。
- **未実装エンドポイント**：`/v1/messages/count_tokens` は未実装で、Anthropic 形式の 404 を返す。

## ライセンス

[Apache License 2.0](LICENSE)。Copyright 2026 Drednauts（[NOTICE](NOTICE)）。サードパーティ表記は [THIRD_PARTY.md](THIRD_PARTY.md)。モデルの重みは含まない。
