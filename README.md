# Control of Linear Jump Markov Systems

This repository implements the package ```JumpMarkovSystem```, which contains a class for Jump Markov Linear Systems (JMLS), control-related algorithms for JLMS and a simulator class to simulate a JMLS.
The package ```JumpMarkovSystem``` is then used in a networked control application, which represents the method developed in the paper **"Handling Stochastic Delays through Multi-Hypothesis Control"** by Daniel Arnström and David Umsonst, which is currently under review.

## The ```JumpMarkovSystem``` package

This package contains the classes ```LinearJumpMarkovSystem``` and ```Simulator```. 
Furthermore, an algorithm to determine the LQR-based controller gains for an JMLS is provided as well as a method to determine an upper bound on the $\mathcal{H}_\infty$ norm of a ```LinearJumpMarkovSystem``` object. Finally, a method to test the mean-square stability of a JMLS has been implemented as well.


## Repository Structure

```
├── src/                        # Core library
│   └── jms.py                  # LinearJumpMarkovSystem class, LQR design (dlqr_jms),
│                               # H-infinity norm, stability analysis, and Simulator
├── code/
│   ├── examples/
│   │   └── example_of_basic_jms_functionalities.py  # Tutorial: define a JMS, compute controllers, simulate trajectories
│   └── results/                # Scripts to reproduce the paper's figures
└── pyproject.toml              # Project metadata and dependencies
```

## Setup

### Prerequisites

- Python >= 3.12
- [uv](https://docs.astral.sh/uv/) (recommended) or pip

### Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/EricssonResearch/networked-jmls.git
   cd networked-jmls
   ```

2. Create a virtual environment and install dependencies:

   **Using uv (recommended):**
   ```bash
   uv sync
   ```

   **Using pip:**
   ```bash
   python -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```

### Dependencies

- `numpy` — linear algebra and array operations
- `scipy` — matrix exponentials, block diagonals, M/D/1 queueing computations
- `cvxpy` — semidefinite programming for LQR and H-infinity norm computation (uses CLARABEL solver)
- `matplotlib` — plotting (heatmaps, violin plots, trajectories)
- `control` — used for baseline controller design comparisons

## Usage

### Basic Example

Run the example script to see core JMS functionality (system definition, controller design, simulation):

 **Using uv (recommended):**

```bash
cd code/examples
uv run example_of_basic_jms_functionalities.py
```

**Using pip:**
Make sure to have the virtual environment activated before running the command below:
```bash
cd code/examples
python example_of_basic_jms_functionalities.py
```

### Reproducing Paper Results

The scripts in `code/results/` generate the figures from the paper. For example:

**Using uv (recommended):**
```bash
cd code/results
uv run generate_heatmap_of_control_cost.py
uv run generate_violin_plot_of_control_cost.py
```

**Using pip:**
Make sure to have the virtual environment activated before running the commands below:
```bash
cd code/results
python generate_heatmap_of_control_cost.py
python generate_violin_plot_of_control_cost.py
```

# AI Disclosure
Claude Opus 4.6 was used to review and suggest improvements for the code, draft comments and README files. 
Everything was double-checked by the authors of the paper to make sure the changes represent the paper correctly.