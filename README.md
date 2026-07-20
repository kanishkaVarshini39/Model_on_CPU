# Model_on_CPU — Running Qwen2.5-1.5B-Instruct entirely on CPU

Run the **Qwen2.5-1.5B-Instruct** LLM fully on CPU (no GPU) using **ONNX
Runtime**, and drive its inference latency down through graph optimisation and
INT4/INT8 quantization.

This repository contains a three-step pipeline **and** a documented latency
investigation that took steady-state decoding from **~18 tok/s to ~86 tok/s
(≈4.8×)** on an Apple M3 Pro, with the analysis and measurements that led there.

- **Model:** `Qwen/Qwen2.5-1.5B-Instruct` (28 layers, hidden 1536, GQA with 2 KV heads, 151,936 vocab)
- **Hardware:** Apple M3 Pro, 11 CPU cores, 18 GB unified memory, macOS
- **Runtime:** ONNX Runtime `CPUExecutionProvider` (CPU only)

---

## Pipeline

| Step | Script | What it does | Input → Output |
|------|--------|--------------|----------------|
| 1 | `Step-1_ONNX.py` | Export the HuggingFace model to ONNX (FP32) with a stateful KV-cache | `Qwen/Qwen2.5-1.5B-Instruct` → `qwen-onnx-export/` |
| 2 | `Step-2_ONNX.py` | Fuse the graph + quantize weights to INT4 with `accuracy_level=4` (INT8 GEMM) | `qwen-onnx-export/` → `qwen-onnx-int8/` |
| 3 | `Step-3_ONNX.py` | Interactive CPU inference (greedy decoding) | `qwen-onnx-int8/` → chat |

### Step 1 — Export to ONNX
Traces the PyTorch model into a static ONNX computation graph via `optimum`.
`use_cache=True` bakes the **KV-cache** into the graph so each new token only
processes itself instead of re-reading the whole context. Output is
full-precision **FP32** (~6.6 GB of weights in `model.onnx_data`).

### Step 2 — Optimize + Quantize
1. **Operator fusion** (`ORTOptimizer`, level 2) — collapses the thousands of
   tiny attention / LayerNorm / shape ops in the raw export into a few fused
   ops, cutting the memory round-trips that cause cache misses. Falls back
   gracefully to the raw graph if fusion is unavailable.
2. **INT4 weight quantization** (`MatMulNBitsQuantizer`) with `bits=4`,
   `block_size=128`, `is_symmetric=False`, and crucially **`accuracy_level=4`**.
   Level 4 runs the matmuls as a genuine **INT8 GEMM** rather than dequantizing
   the INT4 weights back to FP32 — the dominant speedup in this project.

### Step 3 — Inference
Loads the INT4 model on `CPUExecutionProvider`, applies Qwen's chat template,
and generates with `do_sample=False` (greedy) to avoid vocab-wide sampling
overhead across the 151k-token vocabulary. Enables thread spinning
(`session.intra_op.allow_spinning=1`) and reports per-response latency.

---

## The latency investigation
**Final Latency:** 2.64s

**Symptom:** end-to-end responses took ~15 s.

**Method:** the model was loaded directly in `onnxruntime` and instrumented —
prefill and per-token decode were timed, the ONNX graph was parsed with the
`onnx` library to inspect operators and quantization attributes, and thread
counts were swept. Findings were then confirmed by patching the graph and
re-measuring.

### Baseline (measured, M3 Pro)

| Stage | Measurement |
|-------|-------------|
| Session load (one-time) | ~1.3 s |
| Prefill (24 tokens) | ~210 ms |
| **Decode (steady state)** | **~56 ms/token → ~18 tok/s** |
| A ~250–300 token answer | **~15 s** (matches the symptom) |
| `max_new_tokens=512` cap | ~28 s |

**Key insight:** the 15 s is *decode throughput × answer length*, not a fixed
stall. The fix must raise **tokens/second**, not just lower the token cap.

### Root cause #1 (dominant) — INT4 quantization gave zero compute speedup

The original `MatMulNBitsQuantizer` used `accuracy_level=0`. Parsing the graph
showed all **197 `MatMulNBits` nodes had no `accuracy_level` attribute**, so
ONNX Runtime took the default path: **dequantize INT4 → FP32, then run an FP32
GEMM**. Quantization shrank the file (7.1 GB → 1.76 GB) but the math still ran
in float — no compute benefit.

Patching the same weights to the INT8 compute path proved it:

| Compute path | Decode | Throughput | 512-token time |
|--------------|--------|-----------|----------------|
| `accuracy_level=0` (original) | 56 ms/token | 18 tok/s | ~28.7 s |
| **`accuracy_level=4` (INT8)** | **12 ms/token** | **86 tok/s** | **~6.0 s** |

→ **≈4.8× faster decode** for identical weights. A ~15 s answer drops to ~2.64 s.

### Root cause #2 — the graph was never optimised, only quantized

The on-disk graph had **7,023 nodes and no fused attention op** (no
`Attention` / `GroupQueryAttention`). Instead it was raw decomposed attention:
2,535 `Constant`, 884 `Unsqueeze`, 429 `Shape`, 372 `Gather`, plus
`Concat` / `Slice` / `Transpose` / `Where` — hundreds of tiny dynamic-shape ops
re-running every token. These are memory-bound, don't parallelise, and thrash
the CPU cache (the "cache miss" symptom). Fix: run graph optimisation / operator
fusion before quantizing (now in Step-2).

### Root cause #3 — the export is FP32, not "16-bit"

`model.onnx_data` is 7.1 GB = 1.5 B params × 4 bytes ⇒ **FP32**, despite the
"16-bit" label in the export logs. Quantization only touched MatMul weights, so
the embedding (`Gather` over 151,936×1,536) and the entire **KV-cache stayed
FP32**, adding per-step memory bandwidth. Secondary to #1 and #2.

### Ruled out (verified non-issues)

- **KV-cache works.** `past_key_values.0..27` inputs are present and fed
  correctly — generation is *not* reprocessing the full context each step.
- **Not thread-starved.** Default (all 11 cores) ≈ 56 ms, 8 threads ≈ 52 ms,
  4 threads ≈ 67 ms — already saturated. `allow_spinning` is fine.
- **`do_sample=False` is correct** — greedy decoding avoids sampling overhead.

---

## Why `accuracy_level=4` matters (the headline result)

Quantizing to INT4 only shrinks the **file**. Whether it also speeds up
**compute** depends on `accuracy_level`:

- `accuracy_level=0` → weights are dequantized back to FP32 and multiplied in
  FP32. Smaller file, **same speed**.
- `accuracy_level=4` → activations are quantized to INT8 and the matmul runs as
  a true **INT8 GEMM** on the CPU's integer units. Smaller file **and** ~5×
  faster decode.

One line in Step-2 (`accuracy_level=4`) is the single biggest latency win here.

---

## Tools used for the analysis

| Tool | Role |
|------|------|
| `onnx` (Python) | Parse the graph — op-type census, KV-cache inputs, `MatMulNBits` attributes |
| `onnxruntime` (Python) | Run the model to measure prefill / decode latency and confirm fixes |
| [Netron](https://netron.app) | Visual graph inspection (optional) |
| ONNX Runtime profiler (`enable_profiling`) | Per-operator latency traces (Perfetto / chrome tracing) |

---

## Requirements

```bash
pip install torch transformers optimum[onnxruntime] onnxruntime onnx
```

Python 3.10+. CPU only — no CUDA required.

## Usage

```bash
python Step-1_ONNX.py     # export   -> qwen-onnx-export/
python Step-2_ONNX.py     # quantize -> qwen-onnx-int8/
python Step-3_ONNX.py     # chat
```

Type prompts at the `User:` prompt; type `exit` to quit.

---

## Scaling to 7B (Qwen2.5-7B-Instruct)

The FP32 intermediate for a 7B model is **~30 GB on disk** and peaks around
**40–45 GB RAM** during conversion — it overflows an 18 GB machine. The limiter
is *conversion*, not inference (the final INT4 7B model is ~4.5 GB and runs
fine). Practical ceiling for this FP32 pipeline on 18 GB RAM is **~1.5–2 B
params**.

For 7B, build INT4 directly from HuggingFace with the
[`onnxruntime-genai`](https://github.com/microsoft/onnxruntime-genai) model
builder — it streams weights straight to INT4 (no FP32 intermediate, peak RAM
≈ the quantized size), fuses attention into **GroupQueryAttention**, and sets
the INT8 compute path automatically:

```bash
python -m onnxruntime_genai.models.builder \
    -m Qwen/Qwen2.5-7B-Instruct -o qwen7b-onnx-int4 -p int4 -e cpu \
    --extra_options int4_block_size=128 int4_accuracy_level=4
```

---

## Notes

- Generated model folders (`qwen-onnx-export/`, `qwen-onnx-int8/`, etc.) are
  large and are **not** committed — see `.gitignore`. Regenerate them by running
  Steps 1–2.
- All latency figures above were measured on an Apple M3 Pro (11 cores, 18 GB);
  absolute numbers will vary by CPU, but the relative speedups hold.
