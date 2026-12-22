# 04 · IRIS on CoinRun — a vector, or a vocabulary

[`modal_coinrun.py`](modal_coinrun.py) trains two world models on the same CoinRun footage and measures the difference. One carries a **continuous** latent, a point in space updated by a GRU. The other turns each frame into **16 words** from a 512-word codebook and predicts the next words with a causal transformer. That second design is a miniature of [IRIS](https://arxiv.org/abs/2209.00588) (Micheli et al., 2022).

[`text_demos.py`](text_demos.py) is the CPU prelude: the same two questions on news articles. How does a model read a sequence — a running summary, or a window it can look back through? And what can a latent be — a point on a map, or a word from a list?

```mermaid
flowchart LR
    frame["64×64 frame"] --> tok["VQ tokenizer"]
    tok --> words["16 tokens"]
    words --> gpt["causal transformer"]
    action["action"] --> gpt
    gpt --> next["next 16 tokens"]
    next --> dec["decoder"]
    dec --> dream["imagined frame"]
```

## Why the latent’s shape matters

A continuous latent interpolates. Halfway between two states is a real state. When the model is unsure between two futures, it still has to answer with one point, and the average of two sharp frames is a soft frame.

A discrete latent is a symbol from a finite list. There is nothing between two entries, but the model can put probability on both and sample one. The imagined frame stays sharp.

The comparison changes both choices at once: continuous versus discrete, and a recurrent summary versus attention over a window. The head-to-head measures the pair. It does not assign the result to either choice alone.

## The data

600 CoinRun episodes from Procgen, rolled out under a random policy.

| | |
|---|---|
| Frames | 256,151 images, 64×64 RGB |
| Episode length | min / mean / max = 72 / 427 / 512 |
| Actions | 15 |
| Held out | last 40 episodes |

`gen_data()` writes `coinrun.npz`.

## The two models

| | RSSM | IRIS-mini |
|---|---|---|
| State | 32 continuous numbers, Gaussian | 16 tokens from a 512-word codebook |
| Dynamics | GRU, hidden size 256 | causal transformer, width 256, 6 layers, 8 heads |
| Context | one vector | 8 steps × 17 positions (16 picture tokens + 1 action) |
| Parameters | 5,364,035 | 6,882,499 (1,842,115 tokenizer + 5,040,384 transformer) |

The RSSM is the project 03 design, moved onto CoinRun: encoder, prior, posterior, and the same KL objective with free nats.

IRIS is trained in two stages. First a VQ-VAE learns the vocabulary. Each 16×16 patch of the frame becomes one code. The codebook is updated by exponential moving average, and unused codes are revived so the vocabulary does not collapse. Then the frames are tokenised once, and the transformer is trained by next-token prediction on the stream `[16 tokens, action, 16 tokens, action, …]`. The position that matters for a world model is the action token: its output is the prediction of the first token of the **next** frame.

The positional table starts at zeros. After training, the strongest similarity beyond offset 10 sits at **exactly 17** — sixteen picture words plus one action. The model recovered the structure of its own input from next-token prediction.

## What you should see

**The vocabulary.** Held-out reconstruction from 16 integers per frame: MSE **0.00081**. Codebook perplexity **472 of 512**, and all 512 codes stay alive.

**Dream sharpness**, mean gradient magnitude. Real footage is **0.0678**.

| Model | Sharpness |
|---|---|
| RSSM | 0.0513 |
| IRIS-mini | **0.0674 ± 0.0015** over 5 seeded rollouts |

The RSSM lands below the real game: too smooth, which is what averaging futures looks like. IRIS lands level with it. Sharpness is sampled, so one rollout is not the measurement.

**Throughput** on one A10G, batch size 1: about **5,600** imagined frames per second for the RSSM, about **27** for IRIS. At context lengths of 2, 4, and 8 frames the IRIS rate stays flat at 28.2 / 28.3 / 28.2 fps. The sequence is 136 positions, too short for attention’s quadratic cost to show up. The gap is the **sixteen sequential token decodes** needed for one imagined frame. One GRU step versus sixteen forward passes. A KV cache would narrow it; this implementation recomputes the window for every token.

**Inside the transformer**, traced on one forward pass:

- At the sampling position the residual stream stays 256 numbers wide. Its magnitude grows **16.2 → 52.8**, and its cosine similarity to its own input embedding falls **1.00 → 0.20**.
- Share of attention landing inside the newest frame, layer 1 to 6: **25% · 52% · 64% · 61% · 99% · 74%**. Early layers reach back across history. Later layers settle onto the frame being finished.
- The output can be multimodal: **79% / 13% / 7%** on three different real patches.

**The CPU text demos.** On a synthetic long-range task, chance is 0.125. An RNN stays perfect out to a 12-word gap and falls to chance by 24. Attention stays perfect out to 160.

| Gap in words | 4 | 12 | 24 | 48 | 96 | 160 |
|---|---|---|---|---|---|---|
| RNN | 1.00 | 1.00 | 0.11 | 0.14 | 0.13 | 0.12 |
| Attention | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

## Run it

The text demos run on a laptop CPU in a couple of minutes. They use 20 Newsgroups, which ships with scikit-learn.

```bash
pip install -r requirements.txt
cd implementations/04-iris-coinrun
python text_demos.py
```

Figures are written to `figures/`.

The CoinRun models are set up for [Modal](https://modal.com/), one A10G. Procgen’s data generation needs the Linux wheels and GL libraries declared in the script.

```bash
pip install modal
modal run --detach modal_coinrun.py::gen_data
modal run --detach modal_coinrun.py::train_rssm --steps 12000
modal run --detach modal_coinrun.py::train_iris --tok-steps 20000 --gpt-steps 60000
modal run --detach modal_coinrun.py::compare
modal run --detach modal_coinrun.py::internals
```

`compare` writes the dream, sharpness, and throughput figures. `internals` traces the transformer layer by layer.

## Source

The CoinRun comparison and the text demos follow the lecture code in [build-a-world-model-from-scratch, lecture 05](https://github.com/RajatDandekar/build-a-world-model-from-scratch/tree/main/lecture-05-a-vector-or-a-vocabulary/code). The paper is Micheli, Alonso, and Fleuret, *Transformers are Sample-Efficient World Models*, 2022.
