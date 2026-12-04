# World Models

A learning repo for **world models**: agents that compress what they see, learn how the world changes, and practice inside that model before they ever act for real.

The idea comes from [Ha & Schmidhuber, *World Models* (2018)](https://worldmodels.github.io/). An agent does not have to learn a policy by crashing into the environment thousands of times. It can first build an internal model from a pile of experience, then train a controller entirely inside that model — inside a dream — and drop the resulting policy back onto the real environment.

This repo starts with one implementation. Further projects will land here as I keep working through the field.

## Projects

| Project | What it is | Status |
|---|---|---|
| [Mini World Models](#mini-world-models) | V · M · C on a 24×24 racing track, written in a few hundred lines of PyTorch | Done |

## Mini World Models

[`mini_world_models_implementation.ipynb`](mini_world_models_implementation.ipynb) rebuilds the 2018 pipeline end to end on **MiniRacer**, a ring-road game defined in the notebook. Nothing is pulled from a world-model library. Vision, memory, and the controller are small PyTorch modules you can read in one sitting.

The notebook is written as a walkthrough: each section introduces one piece, trains it, and shows the plot that checks whether that piece actually works.

```mermaid
flowchart LR
    obs["frame 24×24×3"] --> V["V · ConvVAE"]
    V --> z["code z ∈ ℝ¹⁶"]
    z --> C["C · 51-parameter policy"]
    C --> a["steer left / straight / right"]
    z --> M["M · GRU + mixture head"]
    a --> M
    M --> zhat["next code"]
    M --> rhat["imagined reward"]
    zhat -.->|"fed back in a dream"| M
```

### The environment

MiniRacer is a stand-in for the paper’s CarRacing-v0. The car moves at constant speed around a circular road. The agent only steers.

| | |
|---|---|
| Observation | 24×24×3 RGB image |
| Actions | `0` left, `1` straight, `2` right |
| Episode | 150 steps |
| Reward | `1 − \|distance from centre-line\| / half-width` — 1.0 dead centre, 0 at the kerb |
| Dataset | 150 episodes of a **random** driver → 22,500 frames |

One detail is the whole point of the later models. At every `reset()`, a hidden coin flip chooses **clockwise or counter-clockwise** for the episode. A single frame shows where the car is, never which way it is going. That gap is what forces M to keep memory, and to predict a menu of futures instead of one averaged guess.

### V — Vision

A convolutional variational autoencoder squeezes each frame (1,728 numbers) into a 16-dimensional code `z`, then redraws the frame from that code.

- Encoder: two stride-2 convolutions → `μ` and `log σ²`
- Decoder: a linear layer and two transposed convolutions
- Loss: pixel-weighted binary cross-entropy + KL, so the tiny red car is not drowned by the static track
- Extra noise on `z` during training, so the decoder still works on the near-miss codes M will later invent

Two checks live in the notebook: reconstructions from 16 numbers, and a latent walk between two frames of the same lap. In a smooth code space the car should slide along the ring through codes no training frame ever produced. M depends on that smoothness — its predictions land *near* real codes, never exactly on them.

### M — Memory

A GRU with a mixture-density head predicts the next code from `(z, action, hidden state)`, and a small reward head predicts the score for that step.

| Piece | Why it is there |
|---|---|
| GRU, hidden size 160 | One frame cannot reveal direction. The hidden state carries it across the episode. |
| Mixture of K = 5 Gaussians | Early on, clockwise and counter-clockwise are both real. A single Gaussian averages them into a future that never happens. |
| Reward head | Dreams have no game engine. If C trains inside M, M has to grade the driving. |
| Codes sampled from V, not V’s means | M is trained on the same noisy codes it will later feed itself. |

The notebook then closes the loop: warm M on 4 real frames, unplug the environment, and roll 30 steps by feeding each sampled prediction back in. Pixel error against reality climbs for about 10 steps and then plateaus — the dream leaves the true lap and settles into a plausible one of its own. That curve is compounding error, and every world model fights it.

### C — Controller

C is one linear layer: `z → 3` steering scores. That is 16×3 weights + 3 biases = **51 parameters**. V and M together hold about **188,000**. The bet, same as the paper’s, is that once the situation is summarized well, acting on it is small.

C never touches MiniRacer during training. Each generation:

1. Sample 12 perturbation directions and evaluate each one both ways (mirrored sampling: `θ+ε` and `θ−ε`).
2. Score all 24 candidates on the **same** dream seeds, so the comparison is the policy and not the luck of the rollout.
3. Update `θ` from the **rank** of those scores, using only M’s imagined reward.

The real track is measured after each generation and never used as a training signal.

### What you should see

With seed `0`, 100-step return on the real track:

| Controller | Return (out of 100) |
|---|---|
| Untrained (`θ = 0`, steers hard left) | 2.4 |
| Random 51-parameter policies | 27.9 |
| Trained only inside the dream | **47.7 ± 6.4** |

The gold curve in the verdict plot is dream score (the only thing C trained on). The teal curve is real-track score. The teal curve rises anyway: skill picked up in imagination shows up on the track.

The notebook also records the failure mode that showed up while building it. Scoring dreams by decoding frames and measuring the red pixels lets C exploit flaws in V. Dream scores hold steady while real driving gets worse. Training against M’s learned reward head is what makes transfer work. Exercise 5 recreates that collapse on purpose.

### Run it

PyTorch, NumPy, and Matplotlib. No GPU, and nothing else to install.

```bash
pip install torch numpy matplotlib
jupyter notebook mini_world_models_implementation.ipynb
```

Then **Run all**. On a free Colab CPU the notebook takes about 15 minutes, most of it in V’s 30 epochs. A fixed seed is set at the top so the printed numbers match the table above.

The notebook writes its figures next to itself as it runs:

- `plot_env_frames.png` — raw MiniRacer observations
- `plot_v_recon.png` — original frames vs V’s reconstructions
- `plot_v_walk.png` — latent interpolation between two codes
- `plot_m_dream.png` — a dreamed lap against the real one
- `plot_m_drift.png` — compounding error over 30 dreams
- `plot_c_verdict.png` — dream score vs real-track transfer

### Exercises in the notebook

Each one breaks something specific:

1. **Temperature.** Raise dream temperature to 1.5, then drop it to 0.3. A calmer dream is an easier dream, and an easier dream can hide quirks the real track will punish.
2. **Horizon.** Stretch the drift experiment from 30 steps to 100 and see when the dreamed car leaves the road.
3. **Code size.** Set `Z = 4` and watch what V gives up first.
4. **No mixture.** Set `K = 1` and dream from a single warm-up frame while direction is still hidden.
5. **Reward hacking.** Replace M’s reward head with pixel arithmetic on decoded frames and watch real driving collapse.

## References

- Ha, D. & Schmidhuber, J. (2018). [World Models](https://worldmodels.github.io/). *arXiv:1803.10122*. Interactive article, CarRacing and Doom results, and the original V–M–C split this notebook follows.
- The mixture-density next-step model is the same idea as Graves’ MDN-RNN handwriting model, used in the paper as M.
- Later world-model agents (Dreamer and after) keep the same split — a learned model of observations and reward, then a policy trained inside it — with a learned reward head playing the role M’s reward head plays here.
