# 03 · RSSM on an SO-101 arm

[`rssm_so101.ipynb`](rssm_so101.ipynb) trains a **recurrent state-space model** on real teleoperated pick-and-place video from an [SO-101](https://github.com/TheRobotStudio/SO-ARM100) arm. After five frames of context, the camera is switched off and the model is given only the joint commands. It imagines the next **60 steps — two seconds of motion** — and the dreamed arm stays aligned with the real one.

The state is not one vector. At every step the model carries two halves: a deterministic memory `h` that keeps facts, and a sampled latent `s` that can express doubt. A doubt that gets resolved is written back into the memory, so the dream stays self-consistent.

```mermaid
flowchart LR
    frame["64×64 frame"] --> enc["encoder"]
    enc --> post["posterior"]
    h["h · GRU, 256"] --> post
    h --> prior["prior · no camera"]
    action["6 joint commands"] --> h
    post --> s["s · 32 numbers"]
    prior -.->|"camera off"| s
    s --> h
    h --> dec["decoder"]
    s --> dec
    dec --> dream["imagined frame"]
```

## The data

A 12-episode subset of [`lerobot/svla_so101_pickplace`](https://huggingface.co/datasets/lerobot/svla_so101_pickplace). The full set is 50 teleoperated episodes; this notebook uses 12, and the last 4 are held out of training.

| | |
|---|---|
| Frames | 2,960 images, 64×64×3 |
| `observation.state` | 6 joint angles: shoulder pan, shoulder lift, elbow flex, wrist flex, wrist roll, gripper |
| `action` | 6 joint commands |
| Training split | first 8 episodes |
| Held out | last 4 episodes |

The camera sees twelve thousand numbers. The arm’s true configuration is six. When the gripper closes on the cube, the cube can sit behind the hand for about half a second — its position is in neither the frame nor the joint angles. The model has to carry a **belief**: a centre and a width, not a single guessed point.

On first run the notebook downloads `so101_mini.npz`, `so101_norm.npz`, and a trained checkpoint, `rssm_so101.pt`.

## The model

| Piece | Role |
|---|---|
| Encoder | 64×64×3 → 1,024 |
| `h`, size 256 | GRU memory. Updated from the previous sample and the action. Never sampled. |
| `s`, size 32 | Sampled every step from a diagonal Gaussian, standard deviation at least 0.1 |
| Prior | Guesses `s` from `h` alone. This is the dream. |
| Posterior | Guesses the same `s` from `h` and the encoded frame. |
| Decoder | Repaints the frame from `[h, s]` |
| Joint head | Reads the six joint angles back out of `[h, s]`, so the latent can be checked against the robot |

**7,665,993** parameters. The decoder always sees both halves. The sample flows into the next memory update, so a resolved doubt becomes a remembered fact.

Two other designs are the reason for this split:

- **Deterministic only.** One vector, never sampled. At a real fork the safest single answer is the average of the futures, a pose that never happens. 60-step joint error **0.409**.
- **Stochastic only.** The state is redrawn every step, so a fact has to survive a fresh sample at every frame. 60-step joint error **2.598**.

## How it is trained

The dataset has no labels for the 288-number state. The training signal is built from the camera and the joints.

1. **Repaint the frame.** Decode `[h, s]` and match the image. A joint-readout term (weight 10) asks the same state for the six angles.
2. **Ask the question twice.** KL between the posterior (sees the frame) and the prior (does not). The prior has to catch up, which is prediction. The posterior is also penalised for encoding things the prior could never have anticipated.

KL balancing sends 0.8 of that gradient to the prior and 0.2 to the posterior. Free nats stop the push once the two distributions are already within 1 nat. Sequences are length 24, batch size 8, Adam at `3e-4`, gradient clip 100.

A GPU run of 600 steps is there so both losses can be watched falling. The figures in the notebook come from a **21,000-step** checkpoint (about 50 minutes on one GPU). On CPU the notebook skips the short run and loads that checkpoint.

## What you should see

**The memory is the arm.** A linear probe from `h` alone recovers the six joint angles. The same probe on shuffled labels sits near zero. Nothing in the loss asked `h` to store joint angles; predicting the frames required it.

**Sixty steps, camera off.** On a held-out episode, five real frames, then only the recorded joint commands. The dreamed frames and the six joint curves stay with the real robot across the horizon. Joint error stays flat; on some episodes step 60 is closer than step 30.

**Either path is load-bearing.** The same weights, the same episode, three wirings:

| Wiring | What happens |
|---|---|
| `s` frozen after warm-up | the sample never updates |
| `s` kept out of the GRU | doubt never becomes memory |
| both, as designed | the dream holds |

An ablation that retrains three models for 16,000 steps at matched size:

| Design | Parameters | Pixel error at step 60 | Joint error at step 60 |
|---|---|---|---|
| Deterministic only | 7,718,313 | 0.0106 | 0.409 |
| Stochastic only | 7,543,881 | 0.0155 | 2.598 |
| Both — the RSSM | 7,665,993 | **0.0050** | **0.009** |

Joint error separates the designs far more than pixel error. The table and the background dominate the pixels; the robot is where the designs differ.

**Uncertainty.** With no history, the posterior width is at its maximum, and one frame collapses it. Averaged over all 32 dimensions, the width does not spike at the grasp. That spike may live in a few dimensions, or 50 successful grasps may simply leave little to be unsure about.

## Run it

From the repo root, after `pip install -r requirements.txt`:

```bash
cd implementations/03-rssm-so101
jupyter notebook rssm_so101.ipynb
```

Then **Run all**. The first cells download the subset and the checkpoint. With a GPU, the 600-step training cell runs (about 10 minutes on a free Colab GPU). Without one, that cell is skipped and the loaded checkpoint is what the tests use.

## Exercises in the notebook

1. **Let the prior see the frame.** The KL falls to nothing, and the dream falls apart.
2. **Shrink the memory** to `H = 32` and see which test degrades first.
3. **Remove the stochastic path** (`S = 0`) and check the deterministic-only joint error, about 0.4.
4. **Plot per-dimension width** around the grasp, instead of the average over all 32.
5. **Dream to 200 steps** and see whether the arm or the cube breaks first.
