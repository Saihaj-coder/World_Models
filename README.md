# World Models

A learning repo for **world models**: networks that compress what they see, remember how the world changes, and — once the model is good enough — let an agent practice inside that model before acting for real.

The starting point is [Ha & Schmidhuber, *World Models* (2018)](https://worldmodels.github.io/). An agent can first build an internal model from recorded experience, then train a controller inside that model and drop the resulting policy back onto the real environment.

## Projects

| # | Project | World | What it builds |
|---|---|---|---|
| 01 | [MiniRacer](implementations/01-mini-racer/) | 24×24 ring road | Full V · M · C: vision, memory, and a controller trained only inside the dream |
| 02 | [MiniPong](implementations/02-mini-pong/) | 32×32 paddle game | A simulator: compress frames, remember velocity, paint the next frame, then run with the game switched off |

**01** is the 2018 pipeline end to end, including transfer from imagination to the real track. **02** stops at the world model itself — no controller, no reward — and spends its time on prediction, memory, and the closed-loop dream.

## Layout

```text
World Models/
├── README.md
├── requirements.txt
└── implementations/
    ├── 01-mini-racer/
    │   ├── README.md
    │   └── mini_world_models_implementation.ipynb
    └── 02-mini-pong/
        ├── README.md
        └── Mini_pong_World_Model.ipynb
```

Each notebook is self-contained: the game, the dataset, the networks, and the plots all live in that one file.

## Setup

PyTorch, NumPy, Matplotlib, and Jupyter. No GPU is required.

```bash
pip install -r requirements.txt
```

Then open the notebook for the project you want:

```bash
cd implementations/01-mini-racer
jupyter notebook mini_world_models_implementation.ipynb
```

```bash
cd implementations/02-mini-pong
jupyter notebook Mini_pong_World_Model.ipynb
```

**Run all** in either notebook. MiniRacer takes about 15 minutes on a free Colab CPU; MiniPong about 10. Both fix the random seed at `0`.

## References

- Ha, D. & Schmidhuber, J. (2018). [World Models](https://worldmodels.github.io/). *arXiv:1803.10122*. The V–M–C split that project 01 follows.
- Later agents such as Dreamer keep the same idea — a learned model of observations and reward, then a policy trained inside it — and train the representation for prediction from the start, which is the gap project 02 leaves open.
