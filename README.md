<div align="center">

<img src="assets/banner.svg" alt="MP-PINN — Multi-Phase Physics-Informed Neural Network" width="100%" />

<br/>

**A hybrid of epidemiology and deep learning that forecasts COVID-19 waves — and recalibrates the disease mechanics phase by phase.**

<br/>

[![Python](https://img.shields.io/badge/Python-3.9+-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-Autograd-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Jupyter](https://img.shields.io/badge/Jupyter-Notebooks-F37626?logo=jupyter&logoColor=white)](https://jupyter.org/)
[![SciPy](https://img.shields.io/badge/SciPy-ODE%20%2B%20interp-8CAAE6?logo=scipy&logoColor=white)](https://scipy.org/)
[![Paper](https://img.shields.io/badge/Paper-arXiv%3A2411.06781-B31B1B?logo=arxiv&logoColor=white)](https://arxiv.org/abs/2411.06781)

[Overview](#-overview) · [Idea](#-the-idea-in-one-picture) · [Architecture](#-architecture) · [Math](#-the-math) · [SP-vs-MP](#-single-phase-vs-multi-phase) · [Run it](#-getting-started) · [Data](#-data) · [Cite](#-citation)

</div>

---

## 🧭 Overview

Forecasting an epidemic wave is hard for opposite reasons depending on which tool you pick. Classic **compartmental models** (the SIR family) encode real disease dynamics in a handful of differential equations, so they extrapolate well over the long run — but their parameters are fixed, so they miss the sharp day-to-day reality. **Neural networks** fit that reality beautifully, but with limited early-wave data they drift over long horizons.

This repository implements **MP-PINN** — a *Physics-Informed Neural Network* that gets the best of both. It bakes the SIR differential equations directly into the training loss, so the network is never allowed to forget the underlying mechanism, while still being flexible enough to track the observed curve. The **multi-phase** twist lets the epidemiological parameters $\beta, \gamma, N$ shift across time segments — mirroring how lockdowns, variants, and policy changes reshape transmission mid-wave.

The repo ships two escalating variants, applied to real COVID-19 data from the Italian regions of **Abruzzo** and **Toscana**:

| Notebook | Model | What's special |
|---|---|---|
| `SP_PINN.ipynb` | **Single-Phase PINN** | One global set of SIR parameters, learned as functions of the infection curve |
| `MP_PINN (1).ipynb` | **Multi-Phase PINN** | Parameters $\beta_p, \gamma_p, N_p$ are re-estimated **per phase**, capturing regime changes |

> This is a from-scratch PyTorch reproduction of the AusDM 2024 paper *"MP-PINN: A Multi-Phase Physics-Informed Neural Network for Epidemic Forecasting"* (Nguyen et al., Deakin University).

---

## 🎯 The idea in one picture

Three approaches, one trade-off. MP-PINN is engineered to land in the last row.

| Approach | Short-term fit | Long-term forecast |
|---|:---:|:---:|
| **Model-driven** (mechanistic SIR) | ✗ | ✓ |
| **Data-driven** (deep nets / LSTM) | ✓ | ✗ |
| **MP-PINN** (hybrid, this repo) | ✓ | ✓ |

The mechanism keeps long-term forecasts physically plausible; the neural fit keeps short-term predictions sharp; the phases let the mechanism *evolve* as the real world does.

---

## 🏗 Architecture

Two families of networks are trained jointly. **State networks** turn time into epidemic curves; **parameter networks** read the infection history and emit the SIR coefficients. A single loss ties them to both the data *and* the physics.

```mermaid
flowchart LR
    T["t (time)"] --> SN["S-net<br/>4×32, CELU"]
    T --> IN["I-net<br/>4×32, CELU"]
    SN --> SP["Ŝ(t)"]
    IN --> IP["Î(t)"]

    IH["I[1:T₀]<br/>infection history"] --> BN["β-net"]
    IH --> GN["γ-net"]
    IH --> NN["N-net"]
    BN --> BP["β / βₚ"]
    GN --> GP["γ / γₚ"]
    NN --> NP["N / Nₚ"]

    SP --> L
    IP --> L
    BP --> L
    GP --> L
    NP --> L

    L["Loss = Data MSE  +  ½·Physics residual (SIR ODE)"]
    L -.->|Adam · autograd| SN
    L -.-> IN
    L -.-> BN
    L -.-> GN
    L -.-> NN

    classDef net fill:#1e293b,stroke:#38bdf8,color:#e2e8f0;
    classDef par fill:#1e293b,stroke:#f0abfc,color:#e2e8f0;
    classDef loss fill:#3f1d2e,stroke:#fb7185,color:#fecdd3;
    class SN,IN net;
    class BN,GN,NN par;
    class L loss;
```

**Network shapes (as implemented):**

- **State nets** `S-net`, `I-net` — MLP with 4 hidden layers × 32 units, **CELU** activations, mapping $t \mapsto \hat S(t), \hat I(t)$.
- **Parameter nets** `β-net`, `γ-net`, `N-net` — 2 hidden layers × 64 units, **Tanh**, reading a 1000-point infection vector and emitting bounded coefficients.
- **Physics** is injected through `torch.autograd.grad`, which computes $d\hat S/dt$ and $d\hat I/dt$ so the residual can be evaluated against the SIR equations directly.

---

## 🧮 The math

**The SIR system** the network is required to obey:

$$
\frac{dS}{dt} = -\frac{\beta}{N}\,S\,I,
\qquad
\frac{dI}{dt} = \frac{\beta}{N}\,S\,I - \gamma\,I,
\qquad
\frac{dR}{dt} = \gamma\,I
$$

**The loss** combines a data-fitting term $L$ with a physics-residual term $\Omega$, so the model is penalized both for missing the observations and for violating the dynamics:

$$
L = \frac{1}{T_0}\sum_{t=1}^{T_0}\Big[\big(\hat S(t) - S(t)\big)^2 + \big(\hat I(t) - I(t)\big)^2\Big]
$$

$$
\Omega = \tfrac{1}{2}\big(\Omega^S + \Omega^I\big),
\qquad
\min\;(L + \Omega)
$$

where the residuals are the squared violation of each ODE:

$$
\Omega^S = \frac{1}{T}\sum_t\Big(\frac{d\hat S}{dt} + \frac{\beta}{N}\,\hat S\,\hat I\Big)^2,
\qquad
\Omega^I = \frac{1}{T}\sum_t\Big(\frac{d\hat I}{dt} - \frac{\beta}{N}\,\hat S\,\hat I + \gamma\,\hat I\Big)^2
$$

**Bounded parameter reparameterization** — instead of predicting raw coefficients, the parameter nets nudge physically sensible base values $\beta_0,\gamma_0,N_0$ within a learned range:

$$
\beta = \beta_0\big(a^\beta + b^\beta \tanh f^\beta_\theta(I)\big),
\quad
\gamma = \gamma_0\big(a^\gamma + b^\gamma \tanh f^\gamma_\theta(I)\big),
\quad
N = N_0\big(a^N + b^N \tanh f^N_\theta(I)\big)
$$

**The multi-phase upgrade** — in `MP_PINN`, the residual sum is split across $M$ phases $[\tau_p, \tau_{p+1}]$, each with its own $\beta_p, \gamma_p, N_p$:

$$
\Omega^S_{\text{multi}} = \frac{1}{T}\sum_{p=1}^{M}\sum_{t=\tau_p}^{\tau_{p+1}}\Big(\frac{d\hat S}{dt} + \frac{\beta_p}{N}\,\hat S\,\hat I\Big)^2
$$

That single change — letting the mechanism *update in phases* — is what lets MP-PINN follow a wave through lockdowns and variant shifts.

---

## ⚖️ Single-phase vs multi-phase

<table>
<tr><th></th><th>SP-PINN</th><th>MP-PINN</th></tr>
<tr><td><b>Parameters over time</b></td><td>One global β, γ, N</td><td>Piecewise βₚ, γₚ, Nₚ per phase</td></tr>
<tr><td><b>Captures regime change</b></td><td>Limited</td><td>Yes — that's the point</td></tr>
<tr><td><b>Residual</b></td><td>Single sum over t</td><td>Nested sum over phases × t</td></tr>
<tr><td><b>Best when</b></td><td>Dynamics roughly stationary</td><td>Policy / variant shifts mid-wave</td></tr>
</table>

---

## 🚀 Getting started

```bash
# 1. Clone
git clone https://github.com/shilarez/PINNs.git
cd PINNs

# 2. Environment
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install torch numpy pandas scipy scikit-learn matplotlib openpyxl jupyter

# 3. Launch
jupyter notebook
```

Then open a notebook and run top to bottom:

- **`SP_PINN.ipynb`** — single-phase baseline. Sections **Abruzzo** (`Book1.xlsx`) and **Toscana** (`Book2.xlsx`).
- **`MP_PINN (1).ipynb`** — multi-phase model, same two regions.

Each notebook loads the region's data, cubic-interpolates it to 1000 dense time points, scales it, then trains with **Adam** (`lr = 3e-4`, up to `30000` epochs) before plotting predicted vs. observed infections.

> [!TIP]
> A CUDA GPU is used automatically when available (`torch.device("cuda" ...)`), but the models are small enough to train comfortably on CPU.

---

## 📊 Data

Two spreadsheets hold the observed epidemic time series — one per Italian region.

| File | Region | Columns |
|---|---|---|
| `Book1.xlsx` | Abruzzo | `data` (date), `S` (susceptible), `I` (infected) |
| `Book2.xlsx` | Toscana | `data` (date), `S` (susceptible), `I` (infected) |

Preprocessing pipeline inside each notebook: dates → integer day index → `MinMaxScaler` on `S`, `I` → cubic `interp1d` densified to 1000 points → PyTorch tensors with `requires_grad=True` on time (so autograd can differentiate through the ODE residual).

---

## 🗂 Repository layout

```
PINNs/
├── SP_PINN.ipynb        # Single-Phase PINN — Abruzzo & Toscana
├── MP_PINN (1).ipynb    # Multi-Phase  PINN — Abruzzo & Toscana
├── Book1.xlsx           # Abruzzo epidemic series (S, I over time)
├── Book2.xlsx           # Toscana epidemic series (S, I over time)
├── pro.pdf              # Reference paper
└── README.md
```

---

## 📈 Results

Each notebook ends by overlaying the network's predicted infection curve on the ground truth:

<div align="center">
<i>True Infected (I)</i> &nbsp;vs&nbsp; <i>Predicted Infected (Î)</i> — per region, per model.
</div>

<br/>

> Drop your exported plots into `assets/` and embed them here to make the comparison speak for itself, e.g.
> `![Abruzzo — MP-PINN](assets/abruzzo_mp.png)`

---

## 📚 Citation

If you build on this work, please cite the original paper:

```bibtex
@inproceedings{nguyen2024mppinn,
  title     = {MP-PINN: A Multi-Phase Physics-Informed Neural Network for Epidemic Forecasting},
  author    = {Nguyen, Thang and Nguyen, Dung and Pham, Kha and Tran, Truyen},
  booktitle = {Data Science and Machine Learning (AusDM 2024)},
  series    = {Communications in Computer and Information Science},
  volume    = {2325},
  publisher = {Springer, Singapore},
  year      = {2024},
  doi       = {10.1007/978-981-95-6888-8_9},
  note      = {arXiv:2411.06781}
}
```

---

## 🙏 Acknowledgements

- Method and formulation from **Thang Nguyen, Dung Nguyen, Kha Pham, and Truyen Tran** (Applied AI Institute A²I², Deakin University; Ho Chi Minh City University of Education). Paper: [arXiv:2411.06781](https://arxiv.org/abs/2411.06781).
- Built on **PyTorch**, **SciPy**, **scikit-learn**, and **Matplotlib**.

<div align="center">
<br/>
<sub>Physics keeps it honest. Data keeps it sharp. Phases keep it current.</sub>
</div>
