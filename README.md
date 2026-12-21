# World Models

A learning repo for **world models**: networks that compress what they see, remember how the world changes, and — once the model is good enough — let an agent practice inside that model before acting for real.

The starting point is [Ha & Schmidhuber, *World Models* (2018)](https://worldmodels.github.io/). An agent can first build an internal model from recorded experience, then train a controller inside that model and drop the resulting policy back onto the real environment.

## Projects

| # | Project | World | What it builds |
|---|---|---|---|
| 01 | [MiniRacer](implementations/01-mini-racer/) | 24×24 ring road | Full V · M · C: vision, memory, and a controller trained only inside the dream |
| 02 | [MiniPong](implementations/02-mini-pong/) | 32×32 paddle game | A simulator: compress frames, remember velocity, paint the next frame, then run with the game switched off |
| 03 | [RSSM on SO-101](implementations/03-rssm-so101/) | Real pick-and-place video | A recurrent state-space model that imagines two seconds of arm motion from joint commands alone |

**01** is the 2018 pipeline end to end, including transfer from imagination to the real track. **02** learns a small game from pixels and shows where a dream falls apart once it has to feed on its own predictions. **03** is the fix on a real robot: a deterministic memory and a sampled latent, trained together, so a 60-step dream stays locked to the arm.

## Layout

```text
World Models/
├── README.md
├── requirements.txt
└── implementations/
    ├── 01-mini-racer/
    │   ├── README.md
    │   └── mini_world_models_implementation.ipynb
    ├── 02-mini-pong/
    │   ├── README.md
    │   └── Mini_pong_World_Model.ipynb
    └── 03-rssm-so101/
        ├── README.md
        └── rssm_so101.ipynb
```

MiniRacer and MiniPong are self-contained: the game, the dataset, and the networks all live in the notebook. The RSSM notebook downloads a 12-episode subset and a trained checkpoint the first time it runs.

## Setup

PyTorch, NumPy, Matplotlib, and Jupyter.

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

```bash
cd implementations/03-rssm-so101
jupyter notebook rssm_so101.ipynb
```

**Run all.** MiniRacer takes about 15 minutes on CPU; MiniPong about 10. Both fix the random seed at `0`. The RSSM notebook loads a trained checkpoint on CPU. Its short training run needs a GPU and takes about 10 minutes on a free Colab GPU.

## References

- Ha, D. & Schmidhuber, J. (2018). [World Models](https://worldmodels.github.io/). *arXiv:1803.10122*. The V–M–C split that project 01 follows.
- Hafner, D. et al. (2019). [Learning Latent Dynamics for Planning from Pixels](https://planetrl.github.io/). The recurrent state-space model that project 03 implements: a deterministic recurrent state plus a stochastic latent.
- Hafner, D. et al. (2020). [Dream to Control: Learning Behaviors by Latent Imagination](https://dreamrl.github.io/). Dreamer, which trains a policy inside an RSSM. Project 03 stops at the model.
- [lerobot/svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace). The SO-101 teleoperated pick-and-place episodes behind project 03.
