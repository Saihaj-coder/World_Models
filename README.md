# World Models

A learning repo for **world models**: networks that compress what they see, remember how the world changes, and — once the model is good enough — let an agent practice inside that model before acting for real.

The starting point is [Ha & Schmidhuber, *World Models* (2018)](https://worldmodels.github.io/). An agent can first build an internal model from recorded experience, then train a controller inside that model and drop the resulting policy back onto the real environment.

## Projects

| # | Project | World | What it builds |
|---|---|---|---|
| 01 | [MiniRacer](implementations/01-mini-racer/) | 24×24 ring road | Full V · M · C: vision, memory, and a controller trained only inside the dream |
| 02 | [MiniPong](implementations/02-mini-pong/) | 32×32 paddle game | A simulator: compress frames, remember velocity, paint the next frame, then run with the game switched off |
| 03 | [RSSM on SO-101](implementations/03-rssm-so101/) | Real pick-and-place video | A recurrent state-space model that imagines two seconds of arm motion from joint commands alone |
| 04 | [IRIS on CoinRun](implementations/04-iris-coinrun/) | Procgen CoinRun | Two world models on the same footage: a continuous RSSM, and a discrete tokenizer plus a transformer |
| 05 | [I-JEPA](implementations/05-ijepa/) | STL-10 and ImageNet-100 | Predict the representation of a hidden image region, and compare that loss with pixel reconstruction |

**01** is the 2018 pipeline end to end, including transfer from imagination to the real track. **02** learns a small game from pixels and shows where a dream falls apart once it has to feed on its own predictions. **03** is the fix on a real robot: a deterministic memory and a sampled latent, trained together, so a 60-step dream stays locked to the arm. **04** asks what the latent itself should be. A continuous state averages uncertain futures and the dream goes soft. A vocabulary of visual words can sample one sharp future, at the cost of sixteen sequential decodes per imagined frame. **05** changes the loss. I-JEPA hides part of an image and predicts the representation of that part. Without a stop-gradient and an EMA target encoder, the representation collapses and the loss still looks perfect.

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
    ├── 03-rssm-so101/
    │   ├── README.md
    │   └── rssm_so101.ipynb
    ├── 04-iris-coinrun/
    │   ├── README.md
    │   ├── modal_coinrun.py
    │   └── text_demos.py
    └── 05-ijepa/
        ├── README.md
        ├── code/
        └── results/
```

MiniRacer and MiniPong are self-contained: the game, the dataset, and the networks all live in the notebook. The RSSM notebook downloads a 12-episode subset and a trained checkpoint the first time it runs. The CoinRun models generate their own dataset and train on a Modal GPU. The text demos in that folder run on CPU. The I-JEPA folder keeps the training code and the raw logs the probes were scored from.

## Setup

PyTorch, NumPy, Matplotlib, Jupyter, and scikit-learn.

```bash
pip install -r requirements.txt
```

Then open the project you want:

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

```bash
cd implementations/04-iris-coinrun
python text_demos.py
```

```bash
cd implementations/05-ijepa/code
python tests/test_core.py
```

**Run all.** MiniRacer takes about 15 minutes on CPU; MiniPong about 10. Both fix the random seed at `0`. The RSSM notebook loads a trained checkpoint on CPU. Its short training run needs a GPU and takes about 10 minutes on a free Colab GPU. The CoinRun text demos take a couple of minutes on CPU. Training the two CoinRun world models uses Modal and one A10G; the commands are in that project’s README. The I-JEPA CPU checks run locally. Its five STL-10 runs and the ImageNet probes use Modal; the logs from those runs are already in the project folder.

## References

- Ha, D. & Schmidhuber, J. (2018). [World Models](https://worldmodels.github.io/). *arXiv:1803.10122*. The V–M–C split that project 01 follows.
- Hafner, D. et al. (2019). [Learning Latent Dynamics for Planning from Pixels](https://planetrl.github.io/). The recurrent state-space model that project 03 implements: a deterministic recurrent state plus a stochastic latent.
- Hafner, D. et al. (2020). [Dream to Control: Learning Behaviors by Latent Imagination](https://dreamrl.github.io/). Dreamer, which trains a policy inside an RSSM. Project 03 stops at the model.
- [lerobot/svla_so101_pickplace](https://huggingface.co/datasets/lerobot/svla_so101_pickplace). The SO-101 teleoperated pick-and-place episodes behind project 03.
- Micheli, V., Alonso, E. & Fleuret, F. (2022). [Transformers are Sample-Efficient World Models](https://arxiv.org/abs/2209.00588). IRIS: a discrete visual vocabulary and a transformer over those tokens. Project 04 compares that design with an RSSM on CoinRun.
- Assran, M. et al. (2023). [Self-Supervised Learning from Images with a Joint-Embedding Predictive Architecture](https://arxiv.org/abs/2301.08243). I-JEPA: predict in representation space. Project 05 builds that objective and the collapse ablations around it.
