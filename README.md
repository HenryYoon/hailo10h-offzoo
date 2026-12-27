# hailo10h-offzoo

A compiler front end for running LLMs that are **not in Hailo's model zoo** on the Hailo-10H
(Raspberry Pi 5 + AI HAT+ 2).

hailo10h-offzoo (offzoo for short) writes the Hailo graph for a model directly from its Hugging Face weights, block by block, and
hands that graph to Hailo's compiler. It does not go through ONNX and does not use Hailo's GenAI runtime.

> [!IMPORTANT]
> **offzoo does not work without the Hailo Dataflow Compiler (DFC). Install it first.**
>
> offzoo is only the front end. Quantization and compilation to a `.hef` are done by the DFC, which is
> Hailo's proprietary software and is **not included here and cannot be installed with `pip` from PyPI**.
>
> - You need a Hailo Developer Zone account to download it: <https://hailo.ai/developer-zone/>.
>   Creating the account and accepting Hailo's license are yours to do.
> - The DFC runs on **x86-64 Linux only** (WSL2 works). It does not run on the Raspberry Pi.
> - The DFC version must match the HailoRT and firmware version on the device.
>   Everything here was built and measured with **5.5.0** on all three.
> - Without the DFC you can still generate and inspect a graph (`.hn.json` + params), but you cannot
>   quantize it, compile it, or run anything on the chip.

Status: early. Five models run on the chip end to end (see [What works](#what-works)). The graph builders and the
device runtime are in this repository; the quantize / split / compile steps are still driven by scripts outside it.

## Why

Hailo's GenAI runtime only runs the model families Hailo ships (Qwen2, Qwen2.5, DeepSeek R1, Llama 3.2).
Anything else has to be built by hand: write the graph, find a quantization recipe that survives 4-bit
weights, split the model into pieces the allocator accepts, and write a runtime that chains them.

Two existing projects do this for one target each: `l-nmch/hailo-10h-llm-compiler` (an ONNX pipeline,
DFC 5.3) and `wishlist369/gemma4-hailo10h` (Gemma 4, hand-written graph, DFC 5.4). offzoo takes the
hand-written-graph approach and turns it into a **block dictionary**, so that a new model is a list of
blocks plus whatever block is missing.

## How it is organised

| Piece | What it does |
|---|---|
| `hailo10h_offzoo/hn.py` | `Graph`: builds a Hailo HN dict and its params. Layer templates and names come from a reference graph (see [Requirements](#requirements)). |
| `hailo10h_offzoo/blocks.py` | The block dictionary: RoPE, the attention core with the softmax decomposition the DFC expects, GQA, gated MLP (SwiGLU / GELU), norm with a separate gain, LFM2's gated causal conv. |
| `hailo10h_offzoo/models/gemma4.py` | Gemma 4 E2B: sandwich norms, QK/V-norm, PLE branch, sliding and full attention, shared K/V. |
| `hailo10h_offzoo/models/lfm2.py` | LFM2: conv blocks and GQA attention blocks. |
| `hailo10h_offzoo/models/lfm2_ref.py` | Plain-torch LFM2 forward used as ground truth and to produce calibration data. |
| `hailo10h_offzoo/models/llama.py` | Llama-family decoders (TinyStories, SmolLM2, Qwen2.5): GQA unrolled, first-token gate fix, q/k balancing, per-block taps for diagnosis. |
| `hailo10h_offzoo/models/microgpt.py` | A 4k-parameter GPT, the smallest end-to-end case. |
| `hailo10h_offzoo/calib.py`, `emulate.py`, `har.py` | Calibration and reference data, checks in the DFC emulator, reading input rotations out of a HAR. |
| `hailo10h_offzoo/runtime.py`, `run.py` | Device side: chains chunks on the chip with the KV cache, and the `check` / `score` / `chat` commands. |
| `tools/hef_zero_copy.py` | Patches a HEF so HailoRT 5.5.0 loads large models (see [Loading large models on 5.5.0](#loading-large-models-on-550)). |
| `tools/ple_server.py`, `tools/remote_ple.py` | Serve Gemma 4's 4.5 GB per-layer-embedding table from another machine, so it never touches the Pi's microSD. |

### State that does not fit on the chip

The token-by-token graph on the chip sees one token per step. Everything a block needs from earlier tokens
has to live somewhere, and offzoo treats that placement as part of the model description:

| State | Where it lives |
|---|---|
| Attention K/V | On the chip (HailoRT KV cache) |
| LFM2 conv state (B·x of the previous two tokens) | Host: the graph emits it as an output and takes it back as two inputs |
| Gemma 4 PLE table (4.5 GB) | Host, or another machine over TCP |
| Embedding table, final norm, lm_head | Host |

## What works

Measured on a Raspberry Pi 5 (8 GB) + Hailo-10H, with DFC, HailoRT and firmware all 5.5.0.
"top-1" is next-token agreement with the original model under teacher forcing.

| Model | Params | Chunks on the chip | Top-1 vs. original | Chip time per token |
|---|---|---|---|---|
| microGPT | 4k | 1 | 75.1% (751/1000) | 4.4 ms (228 tok/s) |
| TinyStories-LLaMA2-25M | 25M | 2 x 2 blocks | 80.9% (621/768) | 22.4 ms (44.7 tok/s) |
| SmolLM2-135M | 135M | 10 x 3 blocks | 70.1% (538/768) | 178.9 ms (5.6 tok/s) |
| Qwen2.5-0.5B-Instruct | 494M | 12 x 2 blocks | 78.0% (599/768) | 211.4 ms (4.7 tok/s) |
| Gemma 4 E2B | - | 12; one built here, 11 are the original project's 5.4 HEFs | 86.7% (490/565) | 421 ms |
| LFM2-350M | 350M | not yet: first chunk compiles, accuracy too low | - | - |

Notes on these numbers:

- Chip time excludes the host's embedding lookup and lm_head. Free-running generation including lm_head on the
  Pi's CPU: TinyStories 16.8 tok/s, SmolLM2 3.2 tok/s, Qwen2.5-0.5B 1.2 tok/s, Gemma 4 about 1.25 tok/s.
- Every chunk matches the original model in the DFC's float emulation (cos 1.000000); the top-1 gap is quantization.
- Weights are 8-bit for SmolLM2 and Qwen2.5. Compiling one Qwen2.5-0.5B chunk takes 26-62 minutes on a desktop PC.
- Chaining many chunks costs more than the sum of the parts: the per-token KV-cache offset update grows faster
  than linearly with the number of chunks loaded (0.6 ms for one SmolLM2 chunk, 53 ms for ten).
- The Gemma 4 converter here produces a graph, params and metadata **identical** to the original
  `g4conv.py` on five chunks (blocks 0-2, 3-5, 12-14, 15-17, 33-34). `tests/compare_legacy.py` is that check.
- LFM2-350M: the first chunk (blocks 0-2) reaches cos 0.955-0.974 in the bit-exact emulator depending on precision;
  the loss is in the MLP of the second conv block and is not solved.
- What went wrong on the way and how it was found is written up in Korean in
  [docs/measurements-ko.md](docs/measurements-ko.md).

Not done yet: a single `compile` command (quantization, chunk splitting and compilation currently run from copies of
the gemma4-hailo10h scripts driven by shell scripts that are not in this repository), LFM2 accuracy, Qwen2.5-1.5B,
all 12 Gemma 4 chunks rebuilt on 5.5.0, and prompt prefill (prompts are processed one token at a time).

## Requirements

1. **Hailo Dataflow Compiler 5.5.0**, installed in a Python 3.10 virtualenv on x86-64 Linux. See the note at the top.
2. HailoRT 5.5.0 and matching firmware on the device.
3. The reference graph: `Qwen2-1_5B-Instruct.fp.hn` from Hailo's public `qwen2_1.5b_instruct.q.har`
   (`dev-public.hailo.ai`). The HAR is about 40 GB; only this 0.7 MB member is needed, and since the HAR is an
   uncompressed tar it can be fetched with HTTP range requests. It is Hailo's file and is not included here.
4. The model weights from Hugging Face, under their own licenses.
5. `torch`, `safetensors`, `numpy`. Gemma 4 needs a `transformers` version that has the `gemma4` module,
   which is newer than the one the DFC pins. Keep it in a separate directory on `PYTHONPATH` for the
   conversion step rather than upgrading inside the DFC environment.

## Usage today

Build the graph for one chunk:

```bash
python -m hailo10h_offzoo.models.llama  --model <Qwen2.5-0.5B dir> --ref-hn Qwen2-1_5B-Instruct.fp.hn --layers 0-1 --ctx 512 --out chunk/k00 --first-token-fix --balance-qk
python -m hailo10h_offzoo.models.lfm2   --model <LFM2-350M dir>    --ref-hn Qwen2-1_5B-Instruct.fp.hn --layers 0-2 --ctx 512 --out chunk/c00
python -m hailo10h_offzoo.models.gemma4 --model <gemma-4-E2B-it dir> --ref-hn Qwen2-1_5B-Instruct.fp.hn --layers 3-5 --ctx 512 --out chunk/kv03
```

Each writes `<out>.hn.json`, `<out>_params.npz` and `<out>_meta.json`. Load them in the DFC with
`ClientRunner(hn=..., hw_arch="hailo10h")` and `load_params(...)`.

On the device, with the compiled chunks, `host.npz` and `bench.npz` (from `run host` / `run bench` on the PC) in one directory:

```bash
python -m hailo10h_offzoo.run check --dir qw05 --chunk k00 --ref qw05/k00_ref.npz
python -m hailo10h_offzoo.run score --dir qw05 --chunks k00,k02,...,k22 --host qw05/host.npz --bench qw05/bench.npz
python -m hailo10h_offzoo.run chat  --dir qw05 --chunks k00,k02,...,k22 --host qw05/host.npz --tokenizer qw05/tokenizer.json --prompt "The capital of France is"
```

Check the LFM2 reference against Hugging Face:

```bash
python -m hailo10h_offzoo.models.lfm2_ref <LFM2-350M dir>
```

## Loading large models on 5.5.0

On HailoRT 5.5.0 the normal load path copies each chunk's weights into the chip's CMA pool. In our setup
that pool ran out between 346 MB and 466 MB of total weights (`HAILO_RESOURCE_EXHAUSTED`, with
`Out of CMA memory for continous buffer` in the chip log), so Gemma 4's 12 chunks would not all load.

HailoRT skips the copy when a HEF carries the `SHARED_CONFIG` extension. `tools/hef_zero_copy.py` appends
that extension and fixes the header sizes and hashes:

```bash
python tools/hef_zero_copy.py g03_tbt.hef g03_tbt.z.hef
```

With it, all 12 chunks load in about 15 seconds. This relies on undocumented behaviour and may break in
another HailoRT version.

## Caveats

- Hand-written HN graphs and patched HEF headers are not paths Hailo documents or supports.
- Nothing here has been tried on a DFC version other than 5.5.0.
- No compiled HEFs, HARs, DFC wheels or model weights are distributed with this project.

## Credits and licenses

- The graph builder and the Gemma 4 conversion are derived from
  [wishlist369/gemma4-hailo10h](https://github.com/wishlist369/gemma4-hailo10h) (MIT).
- Earlier TinyStories experiments (see the Korean notes) used
  [l-nmch/hailo-10h-llm-compiler](https://github.com/l-nmch/hailo-10h-llm-compiler) (MIT).
- Code in this repository: MIT. See [LICENSE](LICENSE) and [NOTICE](NOTICE).

This is a personal project. It is not affiliated with or endorsed by Hailo, Google, Alibaba, Hugging Face or Liquid AI.
