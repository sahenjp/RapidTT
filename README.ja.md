# RapidTT

[English](README.md)

Rust・C11・C++20・x86-64 アセンブリで実装したホスト側 LLM 推論ランタイムおよびネイティブ演算ライブラリ（[Drednauts-Engineering/RapidTT](https://github.com/Drednauts-Engineering/RapidTT) ベース）。ビルド・テスト・実行のどれにも Python は要らない。

## 構成

| ディレクトリ | 言語 | 内容 |
|---|---|---|
| `asm/` | x86-64 GAS (AVX2, FMA, F16C) | ヘッド回転・Expert 結合/残差・4x4 Sinkhorn・top-6・下書き内積・FP16/BF16 変換・TB1920 パケット展開のホットパス（内部シンボルは `.hidden`） |
| `csrc/` | C11 + OpenMP | 49個の `rapid_*` シンボルを公開するホストライブラリ（`librapidtt_c.so` / `librapidtt_c_static.a`）。サンプリング、Engram キャッシュ、n-gram I/O（`io_uring` / `pread`）、LDLQ・タイル量子化、画像パッチ詰め、Attention スケジューリング |
| `cpp/` | C++20 | preload 可能な TT-Metal トレース配置フック（`librapidtt_places.so`）、ファブリックブリッジ（`librapidtt_fabric.so`）、テストスイート（`rapidtt_parity_test`） |
| `rust/` | Rust ワークスペース | `rapidtt-sys`（FFI と CMake ビルド）、`rapidtt-core`（NumPy 互換 PCG64 サンプラー・バッチスケジューラ・モデル定義）、`rapidtt-formats`（DeepSeek V4.1 / Muse Glimmer 1.5 / Mistral 5 / Qwen4）、`rapidtt-server`（OpenAI / Anthropic HTTP・SSE）、`rapidtt-cli` |
| `kernels/` | C++ (TT-Metal) | 本家由来の Tenstorrent Blackhole p150 デバイスカーネル |
| `config/` | JSON / textproto | モデル・精度・機械定義 |

## 必要なもの

- x86-64 の Linux（AVX2 / FMA / F16C、`x86-64-v3`）
- GCC（C11/C++20、OpenMP）、CMake 3.22 以降、Rust（`cargo`）

## ビルドとテスト

C11・アセンブリ・C++20 をビルドして `ctest` を流す。

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j"$(nproc)"
ctest --test-dir build --output-on-failure
```

別の互換共有ライブラリ（本家の `librapidtt.so` など）とパリティ比較するときは、2つのパスを渡す。

```sh
./build/cpp/rapidtt_parity_test /path/to/reference/librapidtt.so ./build/csrc/librapidtt_c.so
```

Rust ワークスペースのテスト（`rapidtt-sys` が `csrc/` と `asm/` を自動でビルドしてリンクする）。

```sh
cargo test --manifest-path rust/Cargo.toml --workspace
```

## CLI の使い方

`bin/rapidtt` は初回に `rust/target/release/rapidtt` をビルドしてそのまま実行する。

```sh
# ホストの RAM / カード枚数に収まる精度段階を確認（カード未検出時は 32 GiB/枚で試算）
bin/rapidtt levels qwen4-35b-a3b

# ホスト側 C11 + ASM カーネルの検証と時間計測
bin/rapidtt bench --iters 20

# OpenAI / Anthropic 互換 HTTP+SSE サーバーを起動（モックエンジン）
bin/rapidtt serve qwen4-35b-a3b --host 127.0.0.1 --port 8001
```

カタログとチャット/ツールフォーマットで扱うモデル：

- `deepseek-v4.1-flash`
- `muse-glimmer-1.5`
- `qwen4-35b-a3b`
- `mistral-5-nano`
- `mistral-5-flash`

HTTP エンドポイント：

- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions`（OpenAI ストリーミング SSE / 非ストリーミング）
- `POST /v1/messages`（Anthropic ストリーミング SSE / 非ストリーミング）

## 現在の制約

- **カード実機バックエンドは未接続**：`bin/rapidtt serve` は HTTP/SSE・パーサー・スケジューラ・サンプラー確認用の CPU モックエンジンで動く。Blackhole p150 実機での推論には、本家 [Drednauts-Engineering/RapidTT](https://github.com/Drednauts-Engineering/RapidTT) を使う。
- **TT-Metal ファブリックフック**：`cpp/src/fabric_bridge.cpp` は既定でスタンドアロンビルドになる。`-DRAPIDTT_WITH_TT_METAL=ON -DRAPIDTT_TT_METAL_INCLUDE_DIR=...` で TT-Metal インターポジションを有効化できるが、実機・ヘッダ環境での検証はしていない。
- **未実装エンドポイント**：`/v1/messages/count_tokens` は未実装で、Anthropic 形式の 404 を返す。

## ライセンス

[Apache License 2.0](LICENSE)。Copyright 2026 Drednauts（[NOTICE](NOTICE)）。サードパーティ表記は [THIRD_PARTY.md](THIRD_PARTY.md)。モデルの重みは含まない。
