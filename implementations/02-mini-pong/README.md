# 02 · MiniPong — a world model that paints the next frame

[`Mini_pong_World_Model.ipynb`](Mini_pong_World_Model.ipynb) builds a **simulator** for a small Pong game. Two networks watch recorded play, compress each frame, and learn to predict what the screen will show next. By the end, the model paints the next frame before the game shows it, then runs as a closed loop with the game engine switched off.

There is no controller, no planner, and no reward in this project. The question is how a network learns a world.

```mermaid
flowchart LR
    frame["frame 32×32×3"] --> V["V · encoder"]
    V --> z["code z ∈ ℝ¹²"]
    z --> M["M · GRU + prediction head"]
    action["left / stay / right"] --> M
    M --> zhat["next code"]
    zhat --> D["V · decoder"]
    D --> painted["painted next frame"]
    zhat -.->|"fed back with the game off"| M
```

## The environment

MiniPong is a 32×32 RGB paddle game: a teal paddle at the bottom, a glowing yellow ball, dark background. The model sees only pixels — never positions or velocities as numbers.

| | |
|---|---|
| Observation | 32×32×3 RGB image (3,072 numbers) |
| Actions | `0` paddle left, `1` stay, `2` paddle right |
| Episode | 120 steps |
| Reward | none — this project builds only the world model |
| Dataset | 200 episodes of a random player → 24,000 frames and actions |

A single frame shows where the ball is, never where it is going. Velocity lives in the difference between frames, which is why M needs a memory.

Two design choices make the world learnable for a first model:

- **Deterministic physics.** After `reset()`, nothing random happens, so a predictor can in principle be exact.
- **Continuous motion with anti-aliased rendering.** The ball’s sub-pixel position shows up in pixel intensities, so nearby states get nearby codes.

The random player **holds** each key, switching only with probability 0.25. A human holds keys too; training data has to visit the situations deployment will visit, including a paddle pinned to a wall.

The paddle also bends the ball: left contact sets `vx = -0.9`, right contact sets `vx = 0.9`. The bottom wall bounces the ball back up, so the episode stays deterministic for all 120 steps.

## V — compress the frame

A convolutional encoder-decoder squeezes each frame into a **12-number** code and redraws the frame from that code. Predicting 12 numbers is a kinder task than predicting 3,072 pixels.

V has **93,787** parameters and trains for 20 epochs. Four choices in the training loop carry most of the result:

1. **Weight the ball’s pixels up** (`w = 1 + 40 · redness`). The ball is a handful of pixels. A plain reconstruction loss can drop it and still look almost perfect.
2. **The code is deterministic** (`z` is `μ`). The same frame always gets the same code, so M has a fixed target to predict.
3. **The decoder trains on fuzzed codes** (`+ 0.1 · noise`). M’s predictions land near real codes, so the decoder is trained in that neighbourhood.
4. **Consecutive frames get nearby codes.** A smoothness term pulls `μ(t)` toward `μ(t+1)`, because the world moves a pixel at a time and M has to move through that space.

The report card is reconstruction: held-out frames squeezed through the 12-number bottleneck and redrawn. The ball has to be present, in the right place.

## M — remember and predict

A GRU with hidden size **128** reads `(z, action)` and updates its memory. A small two-layer head then predicts the **change** in the code: `ẑ(t+1) = z(t) + head(h)`. M has **73,740** parameters and trains in seconds, because it works on codes rather than pixels.

Three training choices:

1. **Normalise every code dimension** to unit scale. The paddle’s dimensions are busy; the ball’s are quiet. An unnormalised loss obsesses over the paddle.
2. **Predict the change, not the code.** Under uncertainty, “nothing moves” keeps the ball painted where it was. Predicting the raw code drifts toward a smeared average frame.
3. **Add a little noise to the input codes** (`+ 0.05 · noise`), so M practises correcting a slightly wrong code — the kind it will feed itself in a closed loop.

After open-loop training, M is fine-tuned on short closed-loop rollouts: first 5 steps, then 15. At each imagined step the predicted code is also decoded, and the painted frame is asked to match the real one. V stays frozen. The trained pair is saved to `pong_wm.pt`.

## What you should see

**Memory.** One-step prediction error on 100 held-out episodes, seed `0`:

| Timestep being predicted | Error |
|---|---|
| t = 1 | ≈ 0.094 |
| t = 3 | ≈ 0.041 |
| t = 10 | ≈ 0.021 |

At t = 1 the memory has seen one frame, so velocity is unknowable and the error is large. From t = 2–3 onward it has seen two positions and can hold their difference. That cliff, then a flat floor, is the memory doing its job. Nobody labelled velocity.

**One-step painting.** On a fresh episode the model is given the frames so far and the key being pressed, and asked to paint the next frame before the game shows it. Ball position, direction, wall bounces, and the paddle should all match.

**Closed loop.** Warm the model on 3 real frames, switch the engine off, and feed each prediction back in as the next input. The paddle obeys the keys for as long as you play. The ball is painted correctly for the first steps, then fades and re-forms as the dream drifts. One-step prediction can be near-perfect and the loop can still degrade: tiny errors compound every time the model eats its own output.

V and M are trained separately. V never knew its codes would be used for prediction. Models that train the representation for prediction from the start are the next step after this notebook.

Together the two networks hold **167,527** parameters.

## Run it

From the repo root, after `pip install -r requirements.txt`:

```bash
cd implementations/02-mini-pong
jupyter notebook Mini_pong_World_Model.ipynb
```

Then **Run all**. About 10 minutes on a free Colab CPU, most of it in V’s training.

The notebook writes these files into this folder:

- `plot_env_frames.png` — raw MiniPong observations
- `plot_v_recon.png` — original frames vs V’s reconstructions
- `plot_memory_snap.png` — prediction error vs timestep
- `plot_pred_next.png` — the model painting the next frame before it happens
- `plot_dream_play.png` — the same keys in the real game and in the dream
- `pong_wm.pt` — trained V, M, and the code mean / std

## Exercises in the notebook

Each is a small change, then a rerun:

1. **Shrink the code to `Z = 3`.** What breaks first — the paddle or the ball?
2. **Delete the memory.** Reset the GRU state every step. Prediction error at t = 3 should stay as bad as at t = 1.
3. **Remove the redness weighting** (`w = 1.0`) and look at V’s report card.
4. **Remove the smoothness term.** Reconstructions can still look fine while M’s predictions and the dream get worse.
5. **Lengthen the dream** to 50+ steps. Then make the world stochastic by respawning the ball after it passes the paddle, retrain, and watch the dreamed ball turn into a smear. A deterministic head facing true randomness predicts the average of all futures.
