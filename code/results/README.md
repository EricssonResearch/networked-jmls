# Reproducing the results of the paper Handling Stochastic Delays through Multi-Hypothesis Control

This folder contains the scripts to reproduce Figure 2 and Figure 3 of the paper **"Handling Stochastic Delays through Multi-Hypothesis Control"** by Daniel Arnström and David Umsonst, which is currently under review.


## Folder Structure

```
results/                
├── simulation_parameters.py       # Shared parameters (LIPM model, LQR weights, etc.)
├── jms_utils.py                   # Discretization (Van Loan) and augmented system construction
├── md1_distribution.py            # M/D/1 delay distribution model
├── delay_candidates.py            # Optimal delay candidate selection
├── generate_heatmap_of_control_cost.py    # Heatmap: cost vs (n, coverage)
├── generate_violin_plot_of_control_cost.py # Violin plot: cost comparison
└── stability_analysis.py          # Spectral radius analysis over loss probability
```

## Scripts

| Script | Description |
|--------|-------------|
| `generate_heatmap_of_control_cost.py` | Generates a 2D heatmap of the control cost as a function of the number of delay candidates and coverage level (Figure 3 in the paper). |
| `generate_violin_plot_of_control_cost.py` | Generates violin plots comparing the control cost across different controller configurations via Monte Carlo simulation (Figure 2 in the paper). |

## Utilities

| File | Description |
|------|-------------|
| `simulation_parameters.py` | Shared parameters: linear inverted pendulum plant model, LQR weights, initial conditions, and Monte Carlo settings. |
| `jms_utils.py` | Discretization of continuous-time dynamics and cost matrices and construction of the augmented JMS model used in the paper. |
| `md1_distribution.py` | M/D/1 queueing-based delay distribution model. |
| `delay_candidates.py` | Computes optimal delay candidates that minimize the expected wait time for a given delay distribution. |

## Running

From this directory:

**Using uv (recommended):**
```bash
uv run generate_heatmap_of_control_cost.py
uv run generate_violin_plot_of_control_cost.py
```

**Using pip:**

Make sure to have the virtual environment activated before running the command below:

```bash
python generate_heatmap_of_control_cost.py
python generate_violin_plot_of_control_cost.py
```

Generated figures are saved to the same folder.
