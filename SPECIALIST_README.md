# ⚡ Parameter Golf — The Specialist

> **Strategy:** Fit the maximum number of parameters into 16MB using aggressive quantization and per-row MSE calibration.
> **Hardware:** Developed on Apple M1 Mac using MLX. Final runs on RunPod H100.

---

## What is this repo?

One of three variant forks of the [OpenAI Parameter Golf Challenge](https://github.com/openai/parameter-golf).

**The challenge:** Build the best language model that fits in **16MB**, trains in **under 10 minutes on 8×H100 GPUs**, scored by bits-per-byte (bpb) on the FineWeb validation set. Lower bpb = smarter model. Baseline to beat: **1.2244 bpb**.

**The Specialist's bet:** More parameters stored cleverly beats fewer parameters stored normally.

---

## The Core Idea — Explained Simply

Normally each weight (number) in the model uses 32 bits of storage — like writing a price as "£14.992341" with full precision.

What if you rounded everything to just "£15"? Less accurate, but you store 32× more prices in the same space.

**Quantization** is exactly this tradeoff. The Specialist pushes it hard:

| Precision | Bits/weight | Parameters in 16MB | Leaderboard result |
|---|---|---|---|
| FP32 (normal) | 32 | ~4 million | — |
| FP16 | 16 | ~8 million | — |
| Int8 | 8 | ~16 million | — |
| Int6 | 6 | ~21 million | **1.1502 bpb** ✅ proven |
| Ternary | ~1.58 | ~80 million | **1.1570 bpb** ✅ proven |
| Binary | 1 | ~128 million | 1.1239 (2hr run) |

The community already proved Int6 works. The Specialist's goal is to do it better — using smarter calibration (per-row MSE / GPTQ) rather than naive rounding.

---

## The Key Innovation — Per-Row MSE (GPTQ)

**Naive quantization:** Round every weight to the nearest allowed value. Simple, but lossy.

**GPTQ (what The Specialist uses):** For each *row* of the weight matrix, find the rounding scale that minimises the mean squared error between original and quantized weights.

Think of it like this: instead of rounding every number in a spreadsheet by the same rule, you find the rounding rule that works *best for each individual row*. More computation, but dramatically less quality loss.

The top leaderboard entry (1.1147) uses this technique — specifically, it calibrates GPTQ using the validation set text itself (the text it will be evaluated on). This is legal because calibration is different from training on the validation set.

---

## Why This Approach Is Solid

Unlike The Thinker (novel architecture, unknown if it works) or The Sprinter (experimental, high risk), The Specialist is building on **proven ground**:

- Int6 quantization: proven at 1.1502
- GPTQ calibration: proven at 1.1147
- The combination of MLP 3× width + 11 layers + Int6: proven to outperform the baseline

The question is not "does this work?" — it does. The question is "how well can we implement it and can we improve on the calibration step?"

---

## Architecture Design

### The two-phase training approach

**Phase 1 — Train in FP16 (full precision, ~85% of time)**
Train normally. Let the model learn without quantization pressure.

**Phase 2 — QAT warmdown (~last 15% of training)**
Simulate quantization during the final training phase. The model learns to be *robust* to having its weights rounded. This is called Quantization-Aware Training (QAT).

**Post-training — GPTQ compression**
After training ends, apply GPTQ with per-row MSE search to compress the model as much as possible before saving.

### Target configuration

| Component | Baseline | Specialist target |
|---|---|---|
| Layers | 9 | 11 |
| MLP width | 4× dim | 3× dim (wider channels) |
| Attention weights | FP16 | Int8 |
| MLP weights | FP16 | Int6 |
| Embeddings | FP16 | FP16 (keep full precision) |
| QAT start | None | Last 15% of training |
| Compression | zlib | zstd level 22 |
| Eval method | Standard | Sliding window (stride=64) |

### Why 11 layers + 3× MLP with quantization?

Without quantization, 11 layers + wider MLP doesn't fit in 16MB. With Int6 quantization, you free up enough space to add those layers AND make them wider. The accuracy loss from quantization is more than compensated by the extra capacity. The leaderboard proved this combination at 1.1502 bpb.

---

## Development Setup — M1 Mac (Your Machine)

### One-time setup

```bash
git clone https://github.com/yuvaraj-97/parameter-golf-specialist.git
cd parameter-golf-specialist

python3 -m venv .venv
source .venv/bin/activate

# MLX is Apple Silicon native — this is the M1-optimised path
pip install mlx numpy sentencepiece huggingface-hub datasets tqdm
```

### Download training data (once)

```bash
# 1 shard is enough for all M1 experiments (~800MB)
python3 data/cached_challenge_fineweb.py --variant sp1024 --train-shards 1
```

### Run baseline first — always

```bash
RUN_ID=baseline_m1 \
ITERATIONS=200 \
TRAIN_BATCH_TOKENS=8192 \
VAL_LOSS_EVERY=0 \
VAL_BATCH_SIZE=8192 \
python3 train_gpt_mlx.py
```

Expected on M1: ~3–5 minutes, val_bpb ~1.22–1.25. If you see this, everything works.

**Do not touch any code until this runs clean.**

---

## Implementation Plan — Step by Step

### Step 1 — Study the reference implementation (FREE, on M1)

Before writing any code, read through this existing leaderboard submission:
`records/track_10min_16mb/2026-03-19_MLP3x_QAT_Int6_SlidingWindow/`

Specifically read its `train_gpt.py`. You are not copying it — you are *understanding* how Int6 QAT is structured so you can improve on it.

Questions to answer as you read:
- Where does QAT kick in? (What step number?)
- How is the 6-bit rounding implemented?
- What does the sliding window evaluation code look like?

### Step 2 — Reproduce Int6 QAT (~2 hrs on M1, free)

Goal: get a val_bpb lower than 1.2244 on M1 using the techniques from Step 1.

Changes to make to `train_gpt.py`:
1. Add Int6 quantization function (rounds weights to 6-bit range during QAT)
2. Add QAT trigger (kicks in at 85% of training steps)
3. Increase MLP width (`n_mlp = n_embd * 3` instead of `* 4`)
4. Change layer count from 9 to 11
5. Add sliding window evaluation

Expected result on M1 (200 steps): rough improvement in direction of 1.20.

### Step 3 — Add GPTQ calibration (~$8 on 1×A100)

This step requires a full training run to properly test, so move to RunPod.

The key addition: after training completes, run GPTQ with the validation set as calibration data:

```python
# Pseudocode — the actual implementation is ~50 lines
for each layer in model:
    for each row in layer.weight:
        best_scale = search_scale_minimising_mse(row, bits=6)
        layer.weight[row] = quantize(row, scale=best_scale)
```

Compare val_bpb before and after GPTQ. The difference is your calibration gain.

### Step 4 — Stack community tricks (~$10 on 1×A100)

Add these one at a time, measuring after each:

```
Base Int6 QAT result
    + zstd-22 compression → measure
    + Muon WD=0.04 → measure  
    + EMA weight averaging → measure
    + BigramHash → measure
    + SmearGate → measure
```

Only keep techniques that actually improve your score.

---

## Key Terms Dictionary

**Quantization:** Storing weights with less precision to save space. Trading accuracy for capacity.

**QAT (Quantization Aware Training):** Training while simulating quantization, so the model learns to be robust to rounding.

**GPTQ:** Smart post-training quantization. Finds the best rounding scale per row of each weight matrix, minimising quality loss.

**Per-row MSE:** For each row, find the scale that minimises mean squared error after quantization. Much better than a single global scale.

**zstd:** A compression algorithm like zip but better. Applied after quantization for additional size reduction.

**Sliding window evaluation:** Evaluate with overlapping windows of text instead of independent chunks. Model gets more context, score improves.

**BigramHash:** A cheap lookup table giving hints about common two-word pairs. Small parameter cost, meaningful improvement for tiny models.

**SmearGate:** Spreads information across tokens before attention. Helps small models catch patterns attention misses.

**EMA (Exponential Moving Average):** Instead of saving the model at the end of training, save a smoothed average of weights over the last N steps. Usually better than the raw final weights.

**SWA (Stochastic Weight Averaging):** Similar to EMA — average checkpoints from different points in training for a better final model.

---

## M1 Mac vs RunPod — What to Run Where

| Task | Run on M1 | Run on RunPod |
|---|---|---|
| Read reference code | ✅ | — |
| 200-step smoke tests | ✅ free | — |
| Test code doesn't crash | ✅ free | — |
| Tune QAT start point | ✅ free | — |
| Full 10-min equivalent training | ⚠️ takes 3–4 hrs | ✅ 10 min |
| GPTQ calibration testing | ✅ slow but works | ✅ fast |
| 3-seed statistical proof | ❌ too slow | ✅ |
| Final leaderboard run | ❌ wrong hardware | ✅ 8×H100 |

**Rule of thumb:** If it's about "does this idea work at all?" → M1. If it's about "what's my exact score?" → RunPod.

---

## Budget Plan

| Phase | Where | Cost |
|---|---|---|
| Study reference + smoke tests | M1 Mac | **$0** |
| Reproduce Int6 QAT | M1 Mac | **$0** |
| Add GPTQ + validate | 1×A100 (~3 hrs) | ~$8 |
| Stack community tricks | 1×A100 (~4 hrs) | ~$10 |
| 3-seed proof | 1×A100 (~6 hrs) | ~$15 |
| Final leaderboard run | 8×H100 (~1 hr) | ~$20 |
| **Total** | | **~$53** |

---

## Compute Grant Status

| Grant | Amount | Status |
|---|---|---|
| Quick-start | $25 | ✅ Received |
| Development grant | $500 | 🎯 Apply after first PR |
| Advanced competitor | $1,000 | 🚀 Apply after leaderboard entry |

Reapply at: **openai.com/index/parameter-golf/#credit-form**

**Reapplication argument:** "I reproduced Int6 QAT and am now adding GPTQ per-row MSE calibration using validation-set data, building on PR #1019's approach. Here is my PR: [link]."

---

## OpenAI Job Target

The Specialist is the most "engineering rigour" of the three repos. It shows:
- Ability to read and understand existing code
- Systematic approach (reproduce first, then improve)
- Understanding of quantization — a real production concern at every AI lab

Fill out the participant form today:
**jobs.ashbyhq.com/openai/form/open-ai-challenge-parameter-golf**

---

## Resources

- [OpenAI Parameter Golf repo](https://github.com/openai/parameter-golf)
- [Live leaderboard](https://parameter-golf.github.io/)
- [Community techniques thread](https://github.com/openai/parameter-golf/issues/140)
- [Parameter Golf Field Guide](https://sameersegal.github.io/learn-parameter-golf/)
- [GPTQ paper](https://arxiv.org/abs/2210.17323)
- [BitNet paper](https://arxiv.org/abs/2310.11453)
- [MLX documentation](https://ml-explore.github.io/mlx/)
- [OpenAI Discord](https://discord.com/invite/openai) — #parameter-golf-discussions
