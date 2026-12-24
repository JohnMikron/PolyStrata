# Qwen4-35B-A3B

Back to [README.md](../../README.md)

**Qwen4-35B-A3B** (Apache 2.0) is a 35B mixture-of-experts model with 3B active parameters (40 trunk layers + 1 embedded
MTP layer, hidden size 2,048, 256 experts top-8, hybrid GDN + sparse full attention, and a PLE n-gram table). PolyStrata
runs it on **`strata-poly`**, reading Unsloth's 2-shard GGUF files directly with mmap (no `iq_pack.py` repack step)
alongside existing models without changing Flash-Next installs.

> **Status:** Setup, tokenizer, chat template, compact thinking, tool calling and server APIs are wired for `strata-poly`
> on **Windows / Linux (NVIDIA CUDA 13 & AMD HIP)** and **macOS Apple Silicon (Metal)**. Real-model benchmarks on four
> platforms (RTX PRO 6000 Blackwell, RTX 4090 D, RTX 5060 Laptop 8 GB, and Apple M5 Ultra) are recorded below; **AMD HIP**
> compiles and links cleanly under ROCm `10.2.0a20260930` (zero inline PTX) and has not yet been measured on physical AMD
> GPU hardware.

## Quick install

Run the installer with `--family qwen4` on Windows, Linux or macOS (Apple Silicon):

```powershell
# Windows (NVIDIA CUDA or AMD HIP)
START-HERE.bat --family qwen4 --model UD-Q4_K_XL --yes --no-start
```

```bash
# Linux (NVIDIA CUDA 13 or AMD HIP) or macOS (Apple Silicon Metal)
./setup.sh --family qwen4 --model UD-Q4_K_XL --yes --no-start
```

Useful options:

- **Smaller PCs (16-24 GB RAM):** pick `--model UD-IQ2_XS`, `--model UD-Q2_K_XL` or `--model UD-Q3_K_XL`.
- **Compile locally:** pass `--build` to compile `strata-poly` from `engine/` instead of downloading a ready-made
  `strata-poly` release archive.
- **Vision (images, NVIDIA CUDA):** pass `--vision yes` (or `--vision gpu` / `--vision cpu`) to fetch Unsloth's pinned
  `mmproj-BF16.gguf` (902.8 MB, `qwen3vl_merger`). Uses the GPU encoder at 15.5 GB+ VRAM and the CPU encoder below that.
- **Speculative decoding:** embedded MTP (`blk.40`) is enabled by default on `strata-poly` (CUDA, HIP and Metal); pass
  `--mtp off` or `--no-draft` to disable it (`--no-draft` in the run config). With `--batch N` (or `"parallel": N`), pass
  `--batch-mtp` (or `STRATA_BATCH_MTP=1`) so concurrent batch slots also draft and verify embedded/standalone MTP
  proposals. Pass `--drafter dflash2` on Windows / Linux (CUDA & HIP) or macOS (Apple Silicon Metal) to fetch the optional
  DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`, 790 MB, passed via `--draft-model`; solo decoding only; add
  `--dflash2-drafter dblaze-ft` for nxtlvltech's DBlaze-FT retrain, see below). On Metal,
  DFlash2 defaults to `Q8_0` weights (542 MiB VRAM); set `STRATA_POLY_DF2_QUANT=q4_0` for `Q4_0` (414 MiB VRAM). By
  default both drafters guess among the first 131,072 tokens; three opt-in draft LM head modes are available (all off by
  default, target `output.weight` stays untouched so greedy verification has zero quality loss):
  - **Curated EN+CJK draft vocabulary (`--draft-vocab-file PATH` or `STRATA_QWEN4_DRAFT_VOCAB_FILE`):** loads a raw
    little-endian `int32` token-ID list such as `terminal/data/draft_vocab.bin` (106,299 frequency-ranked EN+CJK tokens
    covering all 55,328 Han tokens in Qwen4's 99K–151K+ range plus control tokens `>= 248000`) and remaps draft hits
    back to full token IDs. Works on CUDA and HIP for both embedded/standalone MTP (solo and `--batch-mtp`) and DFlash2,
    and on Metal for DFlash2 and MTP (solo and `--batch-mtp`). With the native MTP head, CUDA reads selected Q6_K,
    Q8_0, Q4_K, Q5_K and floating-point rows directly from the resident output head (the supplied file uses 425,196 bytes
    for the index and zero extra bytes for weights; other supported quantizations gather the rows at load), and Metal
    reads the listed rows of quantized `output.weight` in place (no copy). Cannot be combined with `--draft-vocab`,
    `STRATA_POLY_DF2_VOCAB`, or `STRATA_QWEN4_DRAFT_HEAD2=1`.
  - **4-bit (`Q4_0`) draft LM head (`--draft-head-q4` or `STRATA_QWEN4_DRAFT_HEAD_Q4=1`, CUDA and HIP):** packs the
    selected draft rows (curated file or prefix) directly into planar `Q4_0` (`116.8 MiB` for 106,299 rows vs `170.3 MiB`
    gathered `Q6_K` or `220.6 MiB` gathered `Q8_0`; `144.0 MiB` for the 131,072 prefix) without touching target
    `output.weight`. Orthogonal to `--draft-vocab-file` and compatible with `--batch-mtp`; cannot be combined with
    `STRATA_QWEN4_DRAFT_HEAD2=1`. Measured on RTX 4090 D (`UD-IQ2_XS`, 256 tokens, `T=0`, 256/256 bit-exact with `--no-draft`):
    combining `draft_vocab.bin` + `--draft-head-q4` cuts DFlash2 round GPU time by 17–19% (`0.94 → 0.77 ms/round`),
    raises English DFlash2 from `225.0 → 238.4 tok/s` (`+6.0%`), raises Chinese MTP from `249.1 → 259.2 tok/s`
    (`+4.0%`, avoiding the `--draft-vocab 65536` collapse to `183.4 tok/s` / `25.9%` acceptance), and raises Code MTP
    from `284.4 → 296.3 tok/s` (`+4.2%`).
  - **2-bit full-vocab MTP head (`STRATA_QWEN4_DRAFT_HEAD2=1`, CUDA and HIP, `Q6_K` `output.weight`):** keeps a 2-bit
    copy of all 248,320 rows (152 MiB VRAM) and re-scores top candidates from `output.weight`. The answer is always the
    verify step's, as with any guesses; greedy answers can turn where two tokens are close, as with `--window`.
- **Long-context sparse KV offload (`--basinkv`):** opt-in BasinKV sparse KV offload (`--basinkv`, off by default) keeps
  a fixed `2,048`-token FP16 hot slab in VRAM (`62–122 MiB` total GPU KV at 128K, `84–204 MiB` at 256K) and streams
  top-scoring cold blocks from pinned RAM, passing 100% of NIAH checks through 256K on RTX 4090 D (`UD-IQ2_XS`) and on
  an 8 GB RTX 5060 Laptop (`UD-IQ2_XS` and `UD-Q4_K_XL`, 10/10 PASS at `6,112–6,118 MiB` peak VRAM). See
  [docs/BASINKV.md](../BASINKV.md) for flags and full 8K–256K measurements.
- **Bring your own GGUF:** pass `--custom-gguf <path>` or inspect headers without downloading via
  `START-HERE.bat --inspect <file-or-folder>`. A single-file GGUF without the MTP block (converted with llama.cpp's
  `--no-mtp`) drafts from its MTP file: put `mtp-<name>-<quant>.gguf` in the same folder and setup passes it via
  `--draft-model`. Without that file the model runs without drafting, and setup says so.

## Quantization choices

All downloads come from [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) pinned to commit
`3260a77d6f04ad2a5b227b1915b6a1d148140fad` and checked by SHA-256. Each tier is a 2-shard GGUF: shard 1 holds the trunk
and embedded MTP weights, and shard 2 holds the PLE n-gram table (shared by hardlink across tiers that use the same PLE
table). `strata-poly` opens shard 1 via `--model` and maps shard 2 automatically.

`--ple-direct` (opt-in on CUDA, HIP, and Metal) reads the table's rows straight from disk instead of the map: the same
Direct n-gram row reader the Flash Next engine uses for its own PLE (unbuffered reads / `F_NOCACHE` on macOS, a bounded
row cache sized by `STRATA_PLE_CACHE_ROWS`, default `1048576` / ~100 MB, `0` disables, and an SSD keep-alive), so the
table's bytes stay out of RAM and the VRAM reserve no longer counts them as files that need page cache. A prompt's rows
then come from the SSD while it is read: on a Windows PC with a PCIe 3.0 SSD prompts were read about 3.4 times slower
than with the map (PR #440's report), so it is not the default. Without `--ple-direct`, Apple Silicon keeps the map
(small gathers write straight into unified memory with no copy at all).

With `--ple-direct` the reader also reads ahead on Linux and macOS, and automatically on Windows when all routed experts are
cached in VRAM (`STRATA_QWEN4_PLE_AHEAD=0` forces it off; `STRATA_QWEN4_PLE_AHEAD=1` forces it on even with partial expert
caching): a verify window's rows are asked for while its guesses are
drafted, and a prompt's rows in chunks of 1,024 tokens up to 4,096 tokens ahead of the call being read. On an RTX 4060
Laptop 8 GB with an RS1D0TSSD710 SSD and UD-IQ4_XS, `--kv q8_0`, decode went from 82.88 ± 2.86 to 86.05 ± 1.00
tokens/s (6 interleaved runs, 500 tokens) and a 6,000-token prompt from 1,088.7 to 1,138.7 tokens/s (frozen experts),
the same tokens. The reader's reads run on `STRATA_IO_THREADS` threads (16 by default on Linux); 64 read a long prompt
at 1,012.8 tokens/s against 977.8 with 16 on that SSD.

| Size | Download (GB) | Routed experts (GB) | Dense weights (GB) | PLE table (GB) | Estimated RAM floor (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **UD-IQ2_XS** | 24.5 | 10.18 | 2.27 | 11.52 (IQ4_NL) | 16 |
| **UD-Q2_K_XL** | 27.7 | 13.27 | 2.39 | 11.52 (IQ4_NL) | 20 |
| **UD-Q3_K_XL** | 30.9 | 16.14 | 2.72 | 11.52 (IQ4_NL) | 24 |
| **UD-IQ4_XS** | 32.0 | 17.45 | 2.46 | 11.52 (IQ4_NL) | 24 |
| **UD-Q4_K_XL** (recommended for 32+ GB RAM) | 36.2 | 21.39 | 2.72 | 11.52 (IQ4_NL) | 32 |
| **UD-Q6_K_XL** | 52.2 | 26.42 | 3.10 | 21.76 (Q8_0) | 40 |
| **UD-Q8_K_XL** | 62.3 | 34.23 | 4.58 | 21.76 (Q8_0) | 48 |

Sizes above are read directly from the pinned GGUF file headers. The estimated RAM floor is a sizing guide, not a
measured peak RAM number.

Optional helper files (all pinned and SHA-256 verified):

- **Vision projector:** `mmproj-BF16.gguf` (902,822,144 bytes, `unsloth/Qwen4-35B-A3B-GGUF`).
- **Standalone MTP file:** `MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf` (2,006,805,984 bytes, `unsloth/Qwen4-35B-A3B-GGUF`).
- **DFlash2 drafter:** `model.safetensors` (790,326,352 bytes) + `config.json` (2,072 bytes) from
  [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) commit
  `cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7`. Note: DFlash2 taps the target model's intermediate hidden states and
  remains lossless under greedy verification across both pre- and post-2026-12-07 Unsloth shards, though acceptance
  rate and net speedup can vary across shard revisions and small-VRAM cards compared to the updated embedded MTP
  head; if DFlash2 acceptance drops on a given shard, switching back to embedded MTP (omitting `--draft-model`) is
  recommended.
- **DBlaze-FT drafter (opt-in):** `--drafter dflash2 --dflash2-drafter dblaze-ft` fetches
  [nxtlvltech/DBlaze-FT-Qwen4-35B-A3B](https://huggingface.co/nxtlvltech/DBlaze-FT-Qwen4-35B-A3B) commit
  `e51eddfdceab82247fa024e14487ce8f47d159cf` instead: `model.safetensors` (790,326,352 bytes), `config.json`
  (2,109 bytes), `LICENSE` and `NOTICE` (Apache-2.0), into `drafters/qwen4-dblaze-ft`. It is nxtlvltech's retrain of
  RadixArk's drafter on Qwen4 answers to agent and tool-calling prompts: the same format and settings (its
  `config.json` adds only `"quantization_config": null`), trained on the block-input taps strata-poly gives a Qwen4
  DFlash2 drafter by default (`STRATA_POLY_DF2_TAP=output` is the old tap, not what it was trained on). The drafter
  only proposes tokens, so answers are the model's own either way. Give `--dflash2-drafter` on every setup run that
  should keep it, as with `--drafter`; without it setup goes back to RadixArk's drafter.

## GSQ-RCO builds (--family qwen4-gsq)

[ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) publishes the
same model in 2-3 bit builds (commit `5ad37d0645bfce69cab202c1077fad1243e25bed`, every file pinned by size and
SHA-256). Each size is **one file** plus a Q8_0 n-gram table that every size uses. The table is in the repository's
`ngram/` folder and is the same file as Unsloth's `UD-Q6_K_XL` / `UD-Q8_K_XL` shard 2 (one SHA-256), so setup keeps it
on the disk once, as `<build>-00002-of-00002.gguf` -- the second file `strata-poly` looks for beside shard 1 -- and
links it into each size's folder from whichever Qwen4 tier already has it. A first download of it (21,760,487,616
bytes) comes from `ngram/`. The BF16 table (40,960,917,696 bytes) is pinned but never downloaded.

| Size | File (GB) | Download with the table (GB) | Routed experts (GB) | Dense + embed (GB) | Estimated RAM floor (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **IQ2_S** | 13.39 | 35.1 | 10.08 | 3.30 | 16 |
| **Q2_K_XL** | 14.46 | 36.2 | 11.08 | 3.37 | 20 |
| **IQ3_XXS** (recommended) | 15.54 | 37.3 | 12.11 | 3.42 | 24 |
| **IQ3_S** | 16.61 | 38.4 | 13.12 | 3.48 | 32 |

The GPU holds the routed experts it has room for (10.1-13.1 GB at the four sizes) and the rest comes from RAM, so the
sizes fit 8 GB cards with partial offloading and get faster as VRAM grows. The table stays in RAM beside the OS, as with
every Qwen4 size. Each build carries its MTP layer inside shard 1 (`blk.40`, `nextn_predict_layers = 1`), so drafting is
on by default with no extra download; `--drafter dflash2` still works. `IQ2_S`, `Q2_K_XL`, `IQ3_XXS` and `IQ3_S` are
the IQ2_S / IQ3_XXS / IQ3_S types `strata-poly` dequantizes natively, so no engine change was needed. The model card's
measured task averages: IQ2_S 95.3%, Q2_K_XL 96.0%, IQ3_XXS 100.2%, IQ3_S 98.4% of the BF16 model.

    python terminal/setup.py --family qwen4-gsq --model IQ3_XXS --yes --no-start

## Swift GSQ-RCO builds (--family qwen4-gsq-swift)

[ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF](https://huggingface.co/ukisai/Swift-Qwen4-35B-A3B-GSQ-RCO-GGUF) is UkisAI's
Swift fine-tune of the same model, in the same 2-3 bit builds (commit `e7d39139c8de44ba535ae9b10c56bfa34870f160`, every
file pinned by size and SHA-256). The sizes and the n-gram table are the same as the ISTA-DASLab builds above: each size
is one model file (13.4 to 16.6 GB) plus the Q8_0 n-gram table, which setup links from any Qwen4 folder that already has
it or downloads once from the repository's `ngram/` folder (21,760,487,616 bytes).

| Size | File (GB) | Download with the table (GB) | Routed experts (GB) | Dense + embed (GB) | Estimated RAM floor (GB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **IQ2_S** | 13.39 | 35.1 | 10.08 | 3.30 | 16 |
| **Q2_K_XL** | 14.46 | 36.2 | 11.08 | 3.37 | 20 |
| **IQ3_XXS** (recommended) | 15.54 | 37.3 | 12.11 | 3.42 | 24 |
| **IQ3_S** | 16.61 | 38.4 | 13.12 | 3.48 | 32 |

The GPU holds the routed experts it has room for (10.1-13.1 GB at the four sizes) and the rest comes from RAM, so the
sizes fit 8 GB cards with partial offloading. Each build carries its MTP layer inside shard 1 (`nextn_predict_layers =
1`, read from the pinned header), so drafting is on by default with no extra download. The quantization types are the
same IQ2_S / Q2_K_XL / IQ3_XXS / IQ3_S types `strata-poly` dequantizes natively, so no engine change was needed.

    python terminal/setup.py --family qwen4-gsq-swift --model IQ3_XXS --yes --no-start

## Tokenizer, thinking and API behavior

- **Tokenizer (`tokenizer.ggml.pre = "qwen4"`):** 248,320-token tiktoken vocabulary (`ignore_merges = true`). Setup
  extracts the tokenizer straight from shard 1 with `tools/strata_tokenizer.py`. PolyStrata encodes plain spans by
  direct token-table longest match matching `Qwen/Qwen4-35B-A3B` (`tiktoken.model` / `tokenizer-compat/tokenizer.json`),
  while keeping control and special tokens (`<|im_start|>`, `<|im_end|>`, `<think>`, `</think>`, `<tool_call>`,
  `</tool_call>`, `<tool_response>`, `</tool_response>`, `<|MASK|>`) protected against plain-text injection.
- **Compact thinking:** Qwen4 emits `<think>...</think>` without newline padding (and `<think></think>` when thinking is
  off). Even at non-`off` effort levels, the model may judge a task simple enough to answer directly with an empty
  `<think></think>` block before the final answer; PolyStrata parses that cleanly into `content` with no stray reasoning
  text. Tool results use the `<|im_start|>tool\n` role block.
- **Reasoning effort (`xhigh` / `high` / `low` / `off`):** supported across OpenAI Chat Completions
  (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`) and Anthropic Messages (`/v1/messages`):
  - `"high"` is the default.
  - `"xhigh"` and `"low"` pass Qwen4's native reasoning effort levels (`"medium"` maps to `"high"`).
  - `"off"` / `"none"` (or `enable_thinking: false`) disables thinking (`<think></think>`).
- **`preserve_thinking`:** enabled by default in Qwen4's chat template (`preserve_thinking=true`), so multi-turn
  conversations keep prior reasoning blocks passed by the client. Pass `chat_template_kwargs: {"preserve_thinking": false}`
  to strip reasoning from turns before the last user message.
- **Official recommended sampling parameters (`Qwen/Qwen4-35B-A3B` model card):**

| Mode | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Thinking Mode** (`low` / `high` / `xhigh`) | `1.0` | `0.95` | `20` | `0.0` | `0.0` | `1.0` |
| **Non-thinking Mode** (`off` / `enable_thinking: false`) | `0.7` | `0.80` | `20` | `0.0` | `1.5` | `1.0` |

  PolyStrata's `MODEL_CARD_SAMPLING["qwen4exp"]` matches both sets (the engine's own defaults are `min_p=0.0`,
  `presence_penalty=0.0`, and `repetition_penalty=1.0`). **Note on MTP (`#3354`):** when MTP speculative decoding is
  active and a request omits all sampling parameters, the server keeps greedy decoding by default so MTP drafts stay
  active; pass explicit sampling parameters in the request (or in the run config's `sampling` block) to use them.
- **Tool calls:** XML `<tool_call><function=name><parameter=k>v</parameter></function></tool_call>` blocks parse cleanly
  both in streaming and non-streaming responses across all three APIs.

## Engine (`strata-poly`)

Qwen4-35B-A3B shares PolyStrata's standard `strata-poly` engine folder (`engine-poly/` on Windows/Linux, built from
source in `engine/metal/` on macOS Apple Silicon) and release archives (`strata-poly-windows-x64-{src}.zip`,
`strata-poly-linux-x64-cuda13-{src}.tar.gz`, and the AMD HIP family archives `strata-poly-*-hip-{family}-{src}.*`). On
Apple Silicon Metal, native MSL kernels implement Qwen4's gated residual (including fused up-projection + gate +
mean + Q8_1 quantization), PLE dilated convolution, QSA indexer and top-512 sparse attention (FP16 and Q8_0 KV),
sigmoid-gated GDN recurrence, embedded MTP, 64-K tiled `simdgroup_matrix` MMA for `Q5_K` multi-row decode, and the
native DFlash2 drafter (graph-captured with zero-copy target LM-head reuse). See
[docs/BACKENDS.md](../BACKENDS.md) and [docs/MAC.md](../MAC.md) for `strata-poly` details.

### Expert promotions on Windows CUDA

With batch decoding, `--expert-swaps N` caps the number of experts being uploaded into the VRAM cache at once.
An explicit cap skips the startup transfer-speed probe. Two optional environment settings control how the cache
follows recent token choices. `STRATA_POLY_WARM_SWAP_HALF` sets the half-life in written tokens (1–4096,
default 128). `STRATA_POLY_WARM_SWAP_TRADES` caps new trades per step (1–64, default 64). The number of
free upload slots also limits new trades. With `--swap-adaptive`, available host RAM can lower the limit further.

For a single GPU using a mapped RAM budget, `STRATA_POLY_WARM_PIN_MIB` sets aside part of
`--ram-experts-mib` for packed copies of the highest-ranked experts outside VRAM (0–65536 MiB, default 0).
This needs expert swaps enabled and a partial VRAM cache.
A promotion can upload those bytes directly. Startup reports the bytes reserved, and decode traces count
these promotions in `warm_pin_swaps`. The engine reserves required CUDA host buffers first and limits
packed copies to the RAM budget left after the cold pool and any cold LUT reservation.

## Measured speeds

All numbers below were measured directly on `strata-poly` with greedy decoding unless noted otherwise:

- **RTX PRO 6000 Blackwell (96 GB VRAM, Linux CUDA 13, `UD-Q4_K_XL`, RAM-hot PLE):** all four modes (`--no-draft`,
  embedded MTP, DFlash2 `Q8_0`, and QSA sparse prefill) matched 100% bit-for-bit; embedded MTP (`301.1 tok/s`) ran
  **2.05×** and DFlash2 `Q8_0` (`294.3–305.0 tok/s`) ran **2.08×** a same-machine `llama-server` MTP run (`146.8 tok/s`).
- **RTX 4090 D (24 GB VRAM, Linux CUDA 13, `UD-IQ2_XS` & `UD-Q4_K_XL`):** `UD-IQ2_XS` verified end-to-end across
  OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), and Anthropic Messages
  (`/v1/messages`). With fused CUDA/HIP GR, SwiGLU+Q8_1, MoE combine+GR write, attention gate+Q8_1, and full-snapshot
  DFlash2 optimizations (`316008cc7`), `UD-IQ2_XS` reaches `210.5–211.2 tok/s` (`--no-draft`), `306.4–319.1 tok/s`
  (embedded MTP), and `314.0–399.1 tok/s` (DFlash2 `Q8_0`), matching 12/12 greedy outputs bit-for-bit across `short`,
  `code`, `math`, and `long_qsa`. `UD-Q4_K_XL` on local NVMe holds 9,859/10,240 (96.3%) routed experts in VRAM
  (99.7%–100% hit rate), reaching `161.3–166.1 tok/s` (`--no-draft`; `long_qsa` `179.8 tok/s`), `207.2–224.6 tok/s`
  (embedded MTP), and `245.4 tok/s` (DFlash2 `Q8_0`; `long_qsa` `218.0 tok/s`) on `v0.2.20-poly.10` (`df2c3ff30`),
  matching 256/256 (`code`), 128/128 (`short`), and 8/8 (`long_qsa`) tokens bit-for-bit, and passing 8K–256K NIAH 100%
  (`--kv q8_0`, peak `23.7 GiB` VRAM / `8.1 GiB` RSS, 0 OOM). See [docs/BASINKV.md](../BASINKV.md) for opt-in
  `--basinkv` 8K–256K NIAH & 8 GB cap numbers (`+56.6%` to `+72.1%` at 128K under a 7.5 GiB cap).
- **RTX 5060 Laptop (8 GB VRAM / 32 GB RAM, Windows Blackwell `sm_120`, `UD-IQ2_XS` & `UD-Q4_K_XL`):** on
  `v0.2.20-poly.10` (`df2c3ff30`), `UD-IQ2_XS` default embedded MTP jumps **+34%** (`48.9 → 65.7–68.2 tok/s`, matching
  8/8 greedy outputs bit-for-bit against the RTX 4090 D), and tuning with
  `--vram-pool --kv q8_0 --expert-profile --tail-skip 4 --defer-rank 4` reaches `84.9 tok/s` with `0.0 MiB` inference
  disk IO. `UD-Q4_K_XL` with `--cold-q2-lut --tail-skip 4 --defer-rank 4` (compressing cold experts 53.1%,
  `18.0 → 8.46 GiB`) reaches `60.3–68.2 tok/s` in `6,132 MiB` peak VRAM. With `--basinkv --vram-pool`, both sizes pass
  10/10 NIAH checks across 8K–256K with zero OOM and flat ~6.1 GiB peak VRAM (`UD-IQ2_XS`: 8K `977` / `50.0` → 256K
  `405` / `33.6 tok/s` at `6,112 MiB` VRAM; `UD-Q4_K_XL`: 8K `491` / `11.1` → 256K `403` / `9.5 tok/s` at `6,118 MiB`
  VRAM). On 32 GB RAM PCs with the 11.52 GiB PLE shard, leave `--cold-lut` and `--lock-experts` off so the PLE shard
  stays resident in the OS file cache.
- **Apple M5 Ultra (256 GB unified memory, macOS 27.2.1 Metal, `UD-IQ2_XS` & `UD-Q4_K_XL`):** `--metal-optimize
  --metal-memory balanced` with 100% routed experts resident in unified GPU memory (~12.5–13.6 GiB for `UD-IQ2_XS`,
  20.0–20.5 GiB for `UD-Q4_K_XL`; DFlash2 adds 542 MiB for `Q8_0` or 414 MiB for `Q4_0`). Matched 40/40 golden tokens
  and 48/48 QSA tokens on `UD-IQ2_XS`, and passed 8K–256K NIAH 100% on `UD-Q4_K_XL` (FP16 KV, ~5.5 GiB KV growth from
  8K to 256K).
- **AMD HIP:** compiled and linked cleanly under ROCm `10.2.0a20260930` (zero inline PTX); community-verified on
  physical AMD Radeon RX 9070 XT 16 GB (`gfx1201`, Windows 11, `UD-IQ4_XS` `--basinkv`: `85.6 tok/s` short chat /
  `110.8 tok/s` agent / `83.2 tok/s` decode at `505K`, `70.0%` embedded MTP acceptance, `8/8` exact NIAH `8K–505K`
  at flat `13.69–14.28 GB` VRAM — see
  [community RX 9070 XT report](../bench-results/2026-12-04-community-rx-9070-xt-qwen4-35b-a3b-ud-iq4-xs/README.md)).

| Hardware | Backend | Size | Prompt / Max Context | Mode | Prefill (tokens/s) | Decode (tokens/s) | Peak Memory / Notes |
| --- | --- | --- | --- | --- | ---: | ---: | --- |
| RTX PRO 6000 Blackwell (96 GB, Linux) | CUDA 13 | UD-Q4_K_XL | Short / RAM-hot PLE | `--no-draft` | — | 186.9–206.7 | 4-mode 100% bit-exact |
| RTX PRO 6000 Blackwell (96 GB, Linux) | CUDA 13 | UD-Q4_K_XL | Short / RAM-hot PLE | Embedded MTP (`blk.40`) | — | 301.1 | 2.05× same-machine `llama-server` MTP (146.8 tok/s) |
| RTX PRO 6000 Blackwell (96 GB, Linux) | CUDA 13 | UD-Q4_K_XL | Short / RAM-hot PLE | DFlash2 `Q8_0` | — | 294.3–305.0 | 2.08× same-machine `llama-server` |
| RTX PRO 6000 Blackwell (96 GB, Linux) | CUDA 13 | UD-Q4_K_XL | 2,943 (QSA) | QSA sparse prefill | 10,345 | — | RAM-hot PLE, 4-mode bit-exact |
| RTX 4090 D (24 GB, Linux) | CUDA 13 | UD-IQ2_XS | Short / Code / Math (`316008cc7`) | `--no-draft` | — | 210.5–211.2 | +20.6–20.8%, 12/12 bit-exact (`long_qsa`: 197.1) |
| RTX 4090 D (24 GB, Linux) | CUDA 13 | UD-IQ2_XS | Short / Code / Math (`316008cc7`) | Embedded MTP (`blk.40`) | — | 306.4–319.1 | +15.4–21.7%, 12/12 bit-exact (`long_qsa`: 273.3) |
| RTX 4090 D (24 GB, Linux) | CUDA 13 | UD-IQ2_XS | Short / Code / Math (`316008cc7`) | DFlash2 `Q8_0` | — | 314.0–399.1 | `code` 370.0 / `math` 399.1 / `long_qsa` 281.8 (+21.8–33.5%) |
| RTX 4090 D (24 GB, Linux) | CUDA 13 | UD-IQ2_XS | 7,075 (QSA) | QSA sparse prefill | 4,988.5 | — | Long-context QSA verified |
| RTX 4090 D (24 GB, Linux) | CUDA 13 | UD-Q4_K_XL | Short / 8K (`df2c3ff30`) | `--no-draft` | — | 161.3–166.1 | `long_qsa`: 179.8 tok/s; 96.3% experts in VRAM, bit-exact |
| RTX 4090 D (24 GB, Linux) | CUDA 13 | UD-Q4_K_XL | Short / 8K (`df2c3ff30`) | Embedded MTP (`blk.40`) | — | 207.2–224.6 | 96.3% experts in VRAM, bit-exact |
| RTX 4090 D (24 GB, Linux) | CUDA 13 | UD-Q4_K_XL | Short / 8K (`df2c3ff30`) | DFlash2 `Q8_0` | — | 245.4 | `long_qsa`: 218.0 tok/s (+15–40% vs pre-RC build) |
| RTX 4090 D (24 GB, Linux) | CUDA 13 | UD-Q4_K_XL | 8K → 256K NIAH | `--no-draft --kv q8_0` | 3,433.3 → 2,894.3 | 111.0 → 90.8 | 100% PASS (8K/32K/64K/128K/256K), 23.7 GiB VRAM |
| RTX 5060 Laptop (8 GB VRAM / 32 GB RAM, Windows `sm_120`) | CUDA 13 | UD-IQ2_XS | Short / 8K | `--no-draft` | — | 54.8 | Peak 6.6 GiB VRAM / 8.8 GiB RAM, 0 OOM |
| RTX 5060 Laptop (8 GB VRAM / 32 GB RAM, Windows `sm_120`) | CUDA 13 | UD-IQ2_XS | Short / 8K (`df2c3ff30`) | Embedded MTP (default) | — | 65.7–68.2 | +34% vs pre-RC (48.9 tok/s), 8/8 bit-exact vs 4090 D |
| RTX 5060 Laptop (8 GB VRAM / 32 GB RAM, Windows `sm_120`) | CUDA 13 | UD-IQ2_XS | 8K (`df2c3ff30`) | MTP + `--vram-pool --kv q8_0 --expert-profile --tail-skip 4 --defer-rank 4` | — | 84.9 | Tuned peak, 0.0 MiB inference disk IO |
| RTX 5060 Laptop (8 GB VRAM / 32 GB RAM, Windows `sm_120`) | CUDA 13 | UD-IQ2_XS | Short / 8K | DFlash2 `Q8_0` + `--kv q8_0` | — | 69.4 | Peak 6.6 GiB VRAM / 8.8 GiB RAM, 0 OOM |
| RTX 5060 Laptop (8 GB VRAM / 32 GB RAM, Windows `sm_120`) | CUDA 13 | UD-IQ2_XS | 2,943 / 8K (QSA) | QSA sparse prefill | 1,152–1,300 | — | 8/8 bit-exact vs 4090 D |
| RTX 5060 Laptop (8 GB VRAM / 32 GB RAM, Windows `sm_120`) | CUDA 13 | UD-IQ2_XS | 8K → 256K NIAH (`df2c3ff30`) | `--basinkv --vram-pool` | 977 → 405 | 50.0 → 33.6 | 5/5 PASS (8K/32K/64K/128K/256K), 6,112 MiB VRAM, 0 OOM |
| RTX 5060 Laptop (8 GB VRAM / 32 GB RAM, Windows `sm_120`) | CUDA 13 | UD-Q4_K_XL | Short / 8K (`df2c3ff30`) | `--cold-q2-lut --tail-skip 4 --defer-rank 4` | — | 60.3–68.2 | 6,132 MiB VRAM, cold experts 53.1% smaller (18.0 → 8.46 GiB) |
| RTX 5060 Laptop (8 GB VRAM / 32 GB RAM, Windows `sm_120`) | CUDA 13 | UD-Q4_K_XL | 8K → 256K NIAH (`df2c3ff30`) | `--basinkv --vram-pool` | 491 → 403 | 11.1 → 9.5 | 5/5 PASS (8K/32K/64K/128K/256K; 10/10 with `UD-IQ2_XS`), 6,118 MiB VRAM, 0 OOM |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 22 / 8K | `--no-draft --lookup 0` (FP16 KV, 64 tok) | 79.1–83.3 | 107.3–107.8 | 2 runs, 40/40 golden |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 22 / 8K | Embedded MTP (FP16 KV, 64 tok) | 81.6–85.2 | 153.4–153.6 | 2 runs, 36/45 acc., 40/40 golden |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 22 / 8K | Embedded MTP (`--kv q8_0`, 64 tok) | 81.1–82.0 | 157.0–157.6 | 2 runs, 36/44 acc., 40/40 golden |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 22 / 8K | Native DFlash2 `Q8_0` (FP16 KV, 64 tok) | 81.9–87.3 | 144.4–146.7 | 2 runs, 40/66 acc., 542 MiB VRAM |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 22 / 8K | Native DFlash2 `Q4_0` (FP16 KV, 64 tok) | 83.7–83.8 | 154.2–154.3 | 2 runs, 43/66 acc., 414 MiB VRAM |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 22 / 8K | `--no-draft --lookup 0` (FP16 KV, 256 tok) | 80.6 | 105.8 | 40/40 golden |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 22 / 8K | Embedded MTP (FP16 KV, 256 tok) | 80.2 | 138.3 | 128/169 acc., 40/40 golden |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 22 / 8K | Native DFlash2 `Q8_0` (FP16 KV, 256 tok) | 88.9 | 119.0 | 122/253 acc., 542 MiB VRAM |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 22 / 8K | Native DFlash2 `Q4_0` (FP16 KV, 256 tok) | 80.8 | 121.5 | 125/257 acc., 414 MiB VRAM |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 2,914 / 8K (QSA) | `--no-draft --lookup 0` (FP16 KV, 48 tok) | 2,634.8 | 99.8 | 48/48 parity |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 2,914 / 8K (QSA) | Embedded MTP (FP16 KV, 48 tok) | 2,599.8 | 205.4 | 42/42 acc. (repetitive prompt), 48/48 parity |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-IQ2_XS | 2,914 / 8K (QSA) | Native DFlash2 `Q8_0` (FP16 KV, 48 tok) | 2,240.3 | 295.7 | 42/42 acc. (repetitive prompt), 48/48 parity |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-Q4_K_XL | 8K (`code` / `short` / 2,943 QSA) | `--no-draft` (FP16 KV) | 3,020.6 | 101.3–109.1 | 20.0–20.5 GiB unified memory, 256/256 bit-exact |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-Q4_K_XL | 8K (`code` / `short` / 2,943 QSA) | Embedded MTP (FP16 KV) | — | 124.0–148.3 | Up to 148.3 (`code`) / 137.4 (`short`) tok/s |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-Q4_K_XL | 8K (`code` / `short` / 2,943 QSA) | Native DFlash2 `Q8_0` (FP16 KV) | — | 97.0–143.2 | Up to 143.2 (`code`) tok/s, 256/256 bit-exact |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-Q4_K_XL | 8K → 256K NIAH | Embedded MTP (FP16 KV) | 2,206.5 → 1,228.8 | 120.8 → 105.0 | 100% PASS (8K/32K/64K/128K/256K), ~5.5 GiB KV growth |
| Apple M5 Ultra (256 GB, macOS 27.2.1) | Metal | UD-Q4_K_XL | 8K → 256K NIAH | `--no-draft` (FP16 KV) | 1,235.0 (256K) | 63.8 / 77.7 / 92.0 / 87.1 / 75.3 | 100% PASS (8K/32K/64K/128K/256K; 256K `AMBER-4921`) |
| AMD HIP (not yet measured on hardware) | HIP | — | — | ROCm `10.2.0a20260930` build verified | — | — | Compiled and linked cleanly; not yet run on physical AMD GPU |

## GDN prompt scan on AMD

On HIP a prompt's GDN state scan runs token by token (the chunked `STRATA_GDN_MMA` path is CUDA's). Each wave walks two
columns of a head's state, 8 to a block, where it walked one, 32 to a block: the two walks interleave and share the
token's query and key reads, and each column's arithmetic is the same, so the result is the same bits. On an RX 5700 XT
(Windows 11, ROCm 7.2, UD-IQ4_XS, a 6,000-token prompt) the scans of the 30 GDN layers took 386 to 405 ms, against 769.
`STRATA_GDN_PAIR=0` keeps the one-column kernel.

## RX 5700 / 5700 XT (gfx1010)

Measured on an RX 5700 XT 8 GB (Windows 11, ROCm 7.2, Ryzen 5 3600X, 32 GB) with UD-IQ4_XS and
`--max-context 262144 --kv q8_0 --threads 8 --vram-pool --vram-reserve-mib 384 --ram-experts-mib -1 --expert-profile …`,
a 6,000-token prompt.

- A prompt's quantized products (the experts and projections of 32 rows or more) run on the int8 kernel's RDNA2 body,
  its dot products the SDWA sequence of `STRATA_AMD_COMMUNITY_TUNING`'s change 1, where gfx1010 dequantized each matrix
  to halves for a rocBLAS product: 206 -> 451 tokens/s (the experts' share of the read 28.7 -> 6.1 s). The activations
  are int8 a 32 values, as on every other card with the kernel. `STRATA_PF_I8MMA=0` or
  `STRATA_AMD_COMMUNITY_TUNING=0` keeps the halves.

## Prompt reads on a card that holds few of the experts

On an 8 GB card a prompt of 2,048 tokens copies almost every routed expert the card does not hold to the card once a
layer (13.6 GB with UD-IQ4_XS on an RTX 4060 Laptop), and the copies, not the multiplications, set the pace. Two
opt-in settings keep the card's one upload copy engine busy: `--stage-ring 1` splits the staging buffer into two halves
so a round's copy runs while the round before it is multiplied, and `--stage-next 1` (with the ring, CUDA, a read of
one or two `--prompt-batch` calls) widens the buffer to two layers while the read lasts and copies the next layer's
experts into the half the current layer does not use. Measured on that laptop (UD-IQ4_XS, `--kv q8_0`, 2,048 tokens,
three runs each, the same tokens in every run): 1,040 tokens/s with `--stage-ring 1` and 1,225 with
`--stage-ring 1 --stage-next 1`, where the row tables of a prompt call go to the card by a kernel
(`STRATA_QWEN4_KERNEL_TABLES`, on by default); without that, the tables' own copy waits behind the next layer's
experts and `--stage-next` stays off. A 6,000-token prompt (six calls) reads as with the ring alone.

Without the ring, `--stage-next 1` copies a read's next layer's experts (the ones that go ahead of the routing) into
the staging buffer on the upload stream behind each layer's last call, so the next layer's first call finds them and
the copy runs while that layer's attention or recurrent part is computed. Where the experts have no pinned copy (HIP,
and Windows without `STRATA_POLY_MIRROR=1`), a thread gathers them into one of two pinned buffers the size of the
staging buffer while the layer before is multiplied; without it the engine's thread made that copy itself, about 45 ms
a layer on an RX 5700 XT, with the card idle. On that card (Windows 11, ROCm 7.2, Ryzen 5 3600X, 32 GB; UD-IQ4_XS,
`--kv q8_0 --vram-pool --vram-reserve-mib 384 --ram-experts-mib -1`, 262K context, a 6,000-token prompt, three
interleaved runs each) the prompt read at 493.3 to 493.8 tokens/s without it and 551.8 to 552.6 with it, the same
tokens out. On an RTX 4060 (Linux, a pinned copy of the experts) the same prompt read as fast either way.

## Exact long-context attention cache in RAM: `--kv-block-cache` and `--kv-block-stage-above`

Opt-in and off by default. `strata-poly`, Qwen4, one sequence, CUDA and HIP, with `--kv fp16` (the default), `q8_0`, `q4_0` or
`nvfp4` (other KV formats are refused at start-up; `nvfp4` is available where `--kv nvfp4` is). The default path is unchanged:
with the experts frozen (`STRATA_GPU_EXPERTS=256 STRATA_FREEZE_EXPERTS=1`) and these settings off, the tokens are the same, bit
for bit, as on the commit before them.

**The problem.** The attention cache grows with the context and sits in VRAM, so it takes VRAM from the experts, and every
expert the card loses is read from the CPU instead. On an RTX 4060 8 GB with plain `--kv q8_0` the card holds 2,867 experts
at the end of a 6K-token run and 940 after a 252K prompt, and decode falls from 87 to 62 tokens/s.

**What the settings do.** The whole attention cache lives in pinned RAM; VRAM keeps a ring of the newest cells and a cache of
4-cell blocks. QSA reads the best 512 blocks of each layer for every token, and a token selects mostly the blocks the one
before it did, so the block cache serves most of them; the rest (about 165 of 512 at 252K) are copied from RAM by a kernel in
the decode step, with no host gather and no stream sync. The attention kernels then run on those rows with the arithmetic they
use on a cache in VRAM: **nothing is approximated, and the output is the same bits as the same `--kv` format without the cache** (shown with the default-on fused kernels rolled back: with them on, the plain path's fused attention epilogue and the cut path's separate gate round differently in the last bit; see Limits).

A prompt is read at the normal speed with the whole cache in VRAM (`--kv-block-stage-above`). When it ends at N tokens or more the
rows are copied to RAM in one go (12 to 250 ms, 6K to 252K), the cache is cut to the ring and the block cache, and the VRAM
it held goes to the expert cache (at 252K the expert cache goes from 922 to 2,019 or 2,370 experts at the cut). Decoding then runs in the same CUDA graphs as
without the cache. A new conversation, or a request that reads more than 256 new tokens on a cut cache, maps the cache
whole again from RAM. Below N nothing differs from the default path.

| Setting | Meaning |
|---|---|
| `--kv-block-cache [M]` | Turns the feature on. M is the size of the block cache: 4-cell blocks a layer (a multiple of 32, at least 1,024), default 4,096. Works with `--kv fp16` (the default), `q8_0`, `q4_0` and `nvfp4`. It has its own ring of 4,096 cells (45 MB), so it is **not combined with `--kv-resident`** (which keeps its meaning) **or with `--basinkv`**: either is refused at start-up. |
| `--kv-block-stage-above N` | Read prompts with the whole cache in VRAM and cut it when a prompt ends at N tokens or more (default 1,024). `0`: never stage; the block cache is used from the start and every prompt past the ring is read by the gather on the card, 1,240 to 1,425 tokens/s at 6K and 16K. With experts frozen and the default-on switches rolled back it gave the same output hash as plain in all four formats at 6K and 16K (1,000 tokens); the default (staged) mode is also checked at 6K and 3K. |

`--kv-block-cache` is the setting to start from (add `--kv q8_0` for the format the tables below were measured with). After the cut VRAM holds the ring (45 MB), the block cache and
its bypass (512 slots, fixed: about 200 MB with 4,096 blocks), and the indexer pool (1.3 KB a token). RAM: the pinned rows are
allocated for the whole `--max-context` at load: per token 20.5 KB for `fp16`, 10.9 KB for `q8_0`, 5.8 KB for `q4_0` and `nvfp4` (5.4, 2.85, 1.5 and 1.5 GB at 262,144).

**Where the defaults come from.** One card: an RTX 4060 8 GB, UD-IQ4_XS, draft on, `--kv q8_0`, 1,024 generated tokens, two
runs per row, decode in tokens/s (runs of the same row differ by 3 to 8, so small gaps are noise). Block-cache size, with the
cut at 128K:

| Blocks | 160K | 252K | Experts from VRAM at 160K / 252K |
|---:|---:|---:|---:|
| 2,048 | 74.8 / 75.1 | 71.6 / 70.7 | 76% / 76% |
| **4,096** | **80.1 / 79.1** | **73.3** | 79% / 80% |
| 8,192 | 75.3 / 74.4 | 72.3 / 73.5 | 74% / 78% |
| 16,384 | 74.9 / 76.1 | 68.7 / 70.7 | 74% / 74% |

(The second 252K run with 4,096 blocks stopped at 896 tokens because the model ended its answer, so it is left out.) 4,096
blocks are first at 160K and first or tied at 252K; the order is not monotonic in size, so the default is a measurement, not a rule.
The cut at the end of the prompt against the whole cache in VRAM, 4,096 blocks, mean of two runs:

| Context | Whole cache | Cut | Experts from VRAM, whole / cut |
|---:|---:|---:|---:|
| 30K | 81.4 | 81.9 | 79% / 77% |
| 48K | 76.6 | 77.6 | 76% / 78% |
| 64K | 76.5 | 79.1 | 67% / 70% |
| 96K | 73.1 | 73.3 | 70% / 76% |
| 128K | 72.8 | 77.7 | 70% / 80% |

Only the 128K gap is clearly above the noise; the cut is not slower than the whole cache from 30K up on this card. Other cards
(more VRAM, another PCIe link) may put the best point elsewhere: both settings stay overridable.

### Measured

![Decode and prompt-read speed against context: the default, this change and BasinKV](../images/hostkv-vs-context.svg)

![Experts in VRAM against context](../images/hostkv-experts.svg)

RTX 4060 8 GB (Linux, 8 CPU threads), UD-IQ4_XS, `--kv q8_0 --vram-pool --vram-reserve-mib 384 --ram-experts-mib -1
--stage-next 1 --ple-direct`, draft on, 1,024 generated tokens (shorter runs understate every mode: the expert cache keeps
filling while a run decodes; 512 at 512K), one run per cell, about 7% run to run on this box. "Default" is plain `--kv q8_0`; "this change"
is `--kv-block-cache 4096 --kv-block-stage-above 128000` but 16,384 blocks where two numbers are given; BasinKV is `--basinkv` with its default flags.
Decode, tokens/s (experts in VRAM at the end of the run, read from the engine's expert count by a one-line log that is not part of
this change):

| Context | Default | This change, 16K blocks | This change, 4K blocks | BasinKV |
|---|---|---|---|---|
| 6K | 87.0 (2,867) | 82.6 (2,828) | 87.2 (2,828) | 81.3 (2,810) |
| 16K | 86.7 (2,768) | 89.0 (2,734) | 92.0 (2,734) | 81.1 (2,810) |
| 30K | 83.9 (2,682) | 81.3 (2,652) | 84.0 (2,652) | 81.8 (2,810) |
| 160K | 70.4 (1,683) | 75.2 (2,096) | 74.0 (2,447) | 80.3 (2,810) |
| 252K | 62.3 (940) | 69.6 (2,015) | 74.2 (2,366) | 72.8 (2,810) |
| 512K | stops: out of VRAM | 52.0 (1,805) | 61.6 (not recorded) | 61.0 (2,696) |

Prompt read, tokens/s:

| Context | Default | This change | BasinKV |
|---|---|---|---|
| 6K | 1,521 | 1,512 | 1,414 |
| 16K | 1,840 | 1,834 | 1,491 |
| 30K | 1,958 | 1,866 | 1,424 |
| 160K | 1,961 | 1,955 | 676 |
| 252K | 1,925 | 1,925 | 486 |
| 512K | stops: out of VRAM | 407 to 418 (cut at 262K, the rest read slowly) | 272 |

- **Below the swapover** (128K here) the run is the default path, until the prompt ends past N: decode is within 3 to 5% of the
  default with 16K blocks (above it once, below it twice) and between 0.1% and 6% above it with 4K blocks, inside the
  run-to-run spread both ways and the card holds 30 to 39 fewer experts, because the
  cut layout keeps separate arrays for K and V of each layer and each is mapped in whole 2 MiB pieces. The prompt is read at
  the same speed.
- **Past it** decode is 7% (160K) and 12 to 19% (252K) faster than the default, and the experts the card holds are 1.2 to 2.5
  times as many. From 6K to 252K decode falls 16% with 16K blocks (82.6 to 69.6) and 28% by default (87.0 to 62.3).
  It falls with context in every mode: the indexer scores every block of the context for every token (0.03 ms a token at 6K,
  about 0.8 ms at 252K), and the blocks a token selects that the cache lacks grow from a handful to about 165.
- **A bigger cache does not help**: with 4,096 and with 16,384 blocks a step misses about the same number of blocks (the
  misses are blocks that are new, not blocks that were evicted), so the 735 MB of the larger cache only takes VRAM from experts.
- **With `--kv-block-stage-above 0`** every prompt past the ring is read through the block cache's gather on the card (below): 1,240 to 1,425 tokens/s at 6K and 16K in the four formats (one run each; the per-token gather it replaced read 190 to 640). The output hashes equal plain's in the checks below.

### Other KV formats

The same RTX 4060 8 GB, UD-IQ4_XS, draft on, 1,024 generated tokens, one run per cell, with the default setting (`--kv <format> --kv-block-cache`, a cut when the prompt ends) against plain `--kv <format>`. Decode, tokens/s (experts from VRAM at the end of the run):

| Format | Context | Plain | With the block cache |
|---|---:|---:|---:|
| `q8_0` (the tables above) | 160K | 70.4 (1,683 experts) | 74.0 |
| | 252K | 62.3 (940) | 74.2 |
| `fp16` | 160K | 56.2 (43%) | 71.2 (69%) |
| | 252K | stops: not enough VRAM at 200,704 rows | 66.1 (75%), cut mid-prompt at 131,072 tokens |
| `q4_0` | 160K | 64.0 (55%) | 79.4 (63%) |
| | 252K | stops: not enough VRAM at 253,952 rows | 73.1 (78%), cut mid-prompt at 196,608 tokens |
| `nvfp4` | 160K | 79.1 (72%) | 77.2 (81%) |
| | 252K | 71.0 (69%) | 76.2 (80%) |

Prompt read is the same with and without the cache wherever the cache is whole while the prompt is read (1,895 to 1,954 tokens/s at 160K). Where a prompt does not fit, the cache is cut mid-prompt and the rest is read by the gather on the card (below): at 252K `fp16` reads at 1,613 tokens/s overall and `q4_0` at 1,848 (the per-token gather this replaced: 277 and 817). `fp16` is what the cache makes possible on this card at long contexts: plain `fp16` reads 160K at 56.2 tokens/s with 43% of the experts and stops at 252K, with the cache it runs both (71.2 and 66.1 tokens/s), at the price of about 5% (160K) to 11% (252K) of `q8_0`'s decode speed (74.0 and 74.2) and twice the pinned RAM (20.5 KB a token against 10.9). `fp16` gains the most (27% at 160K), `nvfp4` the least (its cache is small enough that plain keeps most experts at 160K; the 2% difference there is inside the run-to-run spread). The two 252K cells with the cache were cut mid-prompt (the card could not map more of the whole cache) and the cut gave 2.4 GiB (`fp16`) and 3.0 GiB (`q4_0`) back to the expert cache (0 to 1,943 and 0 to 1,844 experts). A first `q4_0` run at 252K gave 52.4 tokens/s and 39% of experts: its cut took 41 ms, inside the 120 ms window of the VRAM poll limiter, so the poll that hands the freed VRAM to the experts was skipped and the cache stayed at 0 experts; `demote_kv()` now resets the limiter when it frees memory (found by reproducing the cut at 160K with a larger `--vram-reserve-mib`).

### On HIP

![HIP: decode and prompt-read speed against context](../images/hostkv-vs-context-hip.svg)

An RX 5700 XT 8 GB (Windows, ROCm 7, gfx1010), run with the arguments of the desktop's own serve configuration for this model
(`--max-context 262144 --expert-profile ... --kv q8_0 --threads 8 --vram-reserve-mib 384 --vram-pool --ram-experts-mib -1
--stage-next 1`, no other settings), draft on, 1,024 generated tokens, one run per cell. "This change" is `--kv-block-cache 4096
--kv-block-stage-above 128000`. The card loads 1,696 to 1,776 experts here (it had about 3.3 GiB free
under the OS's budget for the process). Decode, tokens/s, and prompt read, tokens/s:

| Context | Default | This change | BasinKV | Prompt read: default | this change | BasinKV |
|---|---|---|---|---|---|---|
| 6K | 41.6 | 42.5 | 40.0 | 534 | 530 | 511 |
| 16K | 41.2 | 39.5 | 40.3 | 544 | 538 | 472 |
| 30K | 40.1 | 35.8 | 36.1 | 545 | 542 | 403 |
| 160K | 27.9 | 33.2 | 34.9 | 475 | 493 | 162 |

- At 160K the cut gives decode 19% above the default (BasinKV 25% above), and the prompt is read as fast as by default
  (BasinKV: a third of it).
- The prompt read at 6K with this change is shown as the median of 18 runs (530 tokens/s). It measured 257 tokens/s in the table, and 233, 411 and 315 in a repeat batch (plain:
  467 to 534). Those were the first runs of a batch after the machine had been idle (one plain run, the first of its batch,
  was also slow at 467). Of the 17 staged runs since, in serve mode and one-shot mode and with 1, 64 and 1,024 generated tokens,
  16 read at 528 to 533 tokens/s, the same as plain, and one at 403 (a first run again); the logs of the slow runs show no
  other difference. A warm-up of the machine (a cold file cache or clocks) is the most likely cause; it was not proven.
- Decode at 30K measured 35.8 with this change and 36.1 with BasinKV against 40.1 by default; it was not repeated.
- **The other formats on HIP** (same card and arguments, 1,024 tokens, one run each; `nvfp4` is refused on HIP). At 16K: `fp16` plain 27.6 decode, 324 prompt read and with the cache 28.1 and 466; `q4_0` plain 32.9 and 563, with the cache 24.3 and 370 (more than the run-to-run spread: not explained; at 16K the cache is cut at the end of the prompt and the card holds the same experts). At 160K: plain `fp16` stops ("not enough VRAM to grow the attention cache to 159,744 rows"), with the cache it runs at 32.6 tokens/s decode and 271 prompt read with 63% of the experts from VRAM; `q4_0` plain 29.9 and 468 (9.7% of the experts), with the cache 40.1 and 467 (50%). Past the cut at 160K, `fp16` read the prompt at 273 tokens/s through the per-token gather and at 378 with the gather on the card (below); `q4_0` is cut when the prompt ends at 160K, so the gather is not used there.
- **Where the cut's VRAM goes on HIP.** A cut gives its rows back to the pool, and the engine's pressure check (`mind_card_vram()`) then answered with a shrink at this reserve: the card's free memory after the load (144 to 156 MiB) is under the check's shrink floor, so it released the pool 36 to 54 MiB a poll, which HIP does not return to the card (the free figure never rose), and the expert cache stayed at 0 (fp16 and `q4_0` at 160K: 0 to 0 experts, 0% and 3% of the experts at the end of the run; plain `q4_0` shows the same drain, 9.7%). A larger reserve did not help (`--vram-reserve-mib 1024`: fp16 19%, `q4_0` 0%, and `q4_0` 29.3 tokens/s). After a cut on HIP with a claimed pool the engine now maps the pool's VRAM into the expert cache itself (`Engine::grow_from_pool()`, the growth the check makes when it decides to grow; it adds no VRAM that is not counted already): at 160K, 0 to 1,431 experts (`fp16`) and 0 to 1,342 (`q4_0`), 63% and 50% of the experts at the end, decode 32.6 and 40.1 tokens/s (`fp16` 25.3 and `q4_0` 40.9 before). At `--vram-reserve-mib 256` the same runs gave 63.7% (`fp16`, 32.6 tokens/s) and 57.1% (`q4_0`, 36.5); decode of `q4_0` differs by 3.6 tokens/s between 256 and 384, inside the run-to-run spread. It acts only after a cut and only where the check did not grow the cache; not run on Linux HIP.
- Plain `--kv q8_0` cannot read a 252K prompt on this card ("not enough VRAM to grow the attention cache"). The 252K point
  with this change was not measured on HIP.
- HIP does not give the same tokens from run to run, even for plain `--kv q8_0`, so there is no output-hash check here. The
  cache's kernels are bit-identical to a full cache on this card (`hk_translate_bits`); over 1,500 teacher-forced steps (a 6K
  prompt, experts frozen) a plain run differs from another plain run by a mean probability of 0.0105 (largest 0.314), a run with
  the cache by 0.0105 (largest 0.314) with 2,048 blocks and by 0.0209 (largest 0.310) with 1,024 blocks, and a run with the cache
  but `--kv-block-stage-above 0` by 0.0286 (largest 0.358).

### What was checked

- `poly_qwen4_test` `hk_translate_bits`: the cache's translate and the attend kernels give the bits of a full VRAM cache over
  drifting selections, ring-edge cells, a partial last block and the bypass, every other step replayed from a captured
  graph (524,288 outputs): RTX 4060 and RX 5700 XT.
- Experts frozen, 19 default-on switches rolled back, 2,500 tokens past the ring: the same tokens as plain `--kv q8_0` with
  `--kv-block-stage-above` at a 6K and a 3K prompt, with a 4,096-block and a 1,024-block cache; and a two-request `--serve` run
  (a 6,000-token prompt cut, the conversation extended to 16K tokens, which maps the cache whole again, reads 10K tokens, and
  cuts again) matches plain `--kv q8_0` for all 56 tokens.
- The same for the other formats (`fp16`, `q4_0`, `nvfp4`): plain and staged hashes equal at a 6K prompt and a 3K prompt (1,024-block cache),
  experts frozen, switches rolled back, 2,500 tokens, on the RTX 4060.
- `poly_qwen4_test`: `hk_translate_bits` for each format (one and four query rows, a stream and a replayed graph, the fused v3 kernel on and
  off), `hk_q4_store` (the recorded Q4_0 step against `dequant_q4_to_q8`), and a measurement of the v3 gate epilogue against a separate gate on a plain
  cache (about 19% of outputs differ in the last bit, which is why the engine-level checks roll the switch back).
- `poly_qwen4_test` `qsa_gather`: the prompt read's gather puts each selected cell's bytes in the row of its own number, from the ring or from pinned RAM, for the Q8_0, Q4_0-in-RAM (against `dequant_q4_to_q8`) and K-and-V-alone layouts, and writes no other row (100 random calls each).
- The gather against plain, experts frozen, switches rolled back, `--kv-block-stage-above 0`, 1,000 tokens: the same output hash as plain `--kv <format>` for `fp16`, `q8_0`, `q4_0` and `nvfp4` at a 6K and a 16K prompt (RTX 4060; on HIP the gather has the kernel test and the run described in "On HIP", not a hash check).
- On an RX 5700 XT (HIP, gfx1010): the same `poly_qwen4_test` kernel checks pass for the `q8_0`, `fp16`, `nvfp4` and `q4_0` layouts and for `hk_q4_store`
  (the test's one failure there, `q4_moe_combine_gr_write` at 1.19e-07, is not from this change). Engine-level HIP runs of `fp16` and `q4_0` are in "On HIP" (16K and 160K, one run each; no hash check, HIP is not deterministic run to run); the gather on the card also runs on HIP, on a card with 32-lane warps (the RX 5700 XT's): at 160K `fp16` read its prompt at 378 tokens/s with it against 273 without, the generated text agreeing for the first 480 characters (HIP is not deterministic: two runs of the path without the gather part after 93 characters), and the kernel test passes on HIP.
- The default path with the new settings off: the same tokens as the previous commit (1,500 tokens, experts frozen).

### Against BasinKV

[BasinKV](../BASINKV.md) is the other way to keep a long context's VRAM small. It is **approximate** by design: attention
reads a fixed working set of blocks that a block index of its own picks, and older rows are stored as `int8` or `wht_int4`;
its page lists where that loses quality (tasks that need every occurrence in a document). This change reads the blocks the
model's own indexer picks, from the same q8_0 rows the default uses. What it costs against BasinKV on this card: decode
6% lower at 160K (75.2 against 80.3); at 252K 4% lower with 16K blocks (69.6) and 2% higher with 4K blocks (74.2), against 72.8; and it keeps the prompt read at the
default's speed where BasinKV's falls to 676 tokens/s at 160K and 486 at 252K. BasinKV's footprint does not depend on the
context, so its card holds 2,810 experts at every length. Use BasinKV where its approximation is acceptable and decode speed
matters most; use this where every selected block must be exact. The quality loss of BasinKV was not measured here.

### Limits

- **KV formats.** `fp16`, `q8_0`, `q4_0`, `k8v4` (keys at `q8_0`, values at `q4_0`; CUDA/HIP) and `nvfp4`. The tables in this section were measured with `q8_0`; the other formats
  are in "Other KV formats" below. The pinned rows cost RAM and PCIe traffic in
  proportion to the format's row size, so `fp16` moves about twice the bytes of `q8_0` for a block that misses the cache.
  Bit identity with plain `--kv` is shown with the default-on fused kernels rolled back (see "What was checked"); with them
  on, the plain path's fused attention epilogue and the cut path's separate gate round differently in the last bit.
  Other KV formats (`int8`, `fp8`) are refused.
- **A prompt that does not fit VRAM whole.** A prompt is read with the whole cache in VRAM; where the card cannot map more of it
  the cache is cut there and the rest of the prompt is read from the cut cache by the gather on the card (about 1,600
  tokens/s overall at 252K and 510K). Plain `--kv q8_0` stops with "not enough VRAM to grow the attention cache" at that point. Measured on the RTX 4060
  with a 510,375-token prompt (`--max-context 524288`, 512 tokens generated): the cut at 262,144 tokens (the first prompt read
  that needs the next ~65K rows asks for 836 MiB with 804 MiB free), then the prompt read at 1,618 tokens/s overall with 4,096
  blocks (before the gather on the card: 418, and 407 with 16,384) and decode at 60.9 tokens/s (61.6 before; 52.0 with 16,384 blocks); BasinKV on the same prompt: 272
  tokens/s and 61.0 tokens/s. The gather's staging rows are VRAM the expert cache lends the read and gives back when it ends (CUDA, and HIP on a card with 32-lane warps; SYCL and wave64 cards keep the per-token gather).

- The cut is made once, when a prompt ends: a long decode keeps the ring and cache it started with, and a conversation that
  continues with a large new prompt maps the cache whole again first (a context that does not fit VRAM is the case above). If the
  whole cache plus the prompt buffers would not fit in VRAM, it stays cut and reads on through the ring.
- The pinned RAM rows are allocated for the whole `--max-context` at load.
- The attention layers of the cut cache run in the CUDA graph only for steps of up to 32 rows.
- One card: with a layer split over several cards the cut acts on the first card only.
- **`--max-context` must be larger than the rows the cache keeps in VRAM** (the 4,096-row ring plus 4 rows for each block of the cache and of its 512 bypass slots: 22,528 at the default 4,096 blocks). Below that the whole cache would fit, so the engine prints a message and runs with `--kv-block-cache` off.
- The cache's age clock is 32 bits and ticks once for every layer of every step: after about 50 days of continuous
  decoding it wraps and the kernel stops with an error (every new conversation starts it again).
- Not run: SYCL and Metal builds (they refuse `--kv-block-cache` at start-up), batched serving (`--batch` turns this
  setting off), cards other than an RTX 4060 and an RX 5700 XT, contexts above 252K (see above), the `--serve` rewind and promote run for formats other than `q8_0`, `fp16`, `q4_0` and `nvfp4` at engine level on HIP (`poly_qwen4_test` passes for the four layouts on an RX 5700 XT; `nvfp4` is refused on HIP).

## Long prompts: the sparse-attention indexer

Past 2,048 tokens every attention layer scores each prompt token against every pooled 4-token block before it (the
QSA indexer) and keeps the best 512 blocks. That work grows with the square of the prompt: at 158K tokens it was the
largest single cost of a prompt. Two kernels, on by default, give the same scores and the same selection, bit for bit
(`poly_qwen4_test`: `qsa_score_bits`, `qsa_topk_bits`): the scoring kernel takes 32 tokens against 64 blocks from
shared memory at a time instead of reading every block once a token, and the top-k reads its scores coalesced.
`STRATA_QSA_TILED=0` keeps the kernels before them. Measured with a 157,755-token prompt (UD-IQ4_XS, `--kv q8_0`,
`--vram-pool`, 16 tokens generated, the same tokens either way):

| Card | Indexer score + top-k before | after | Prompt before | after |
|---|---|---|---|---|
| RTX 4060 (8 GB, Linux, CUDA) | 42.7 s | 18.1 s | 1,085.7 tok/s | 1,309.2 tok/s (+20.6%) |
| RX 5700 XT (8 GB, Windows, HIP) | 104.3 s | 30.4 s | 462.6 tok/s | 589.5 tok/s (+27.4%) |

The times are by the host's clock after a synchronize at each step (`STRATA_Q4_KTIME=3`, a test build), so the prompt
speeds are a little below a normal run's. Prompts under 2,048 tokens do not use the indexer and are unchanged.
