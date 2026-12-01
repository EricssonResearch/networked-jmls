"""

This script reproduces Figure 3 of [1], which is a 2D heatmap of controller cost vs the number of delay candidates and the pacet loss probability
for balancing a humanoid robot with different delay distributions

References:
[1] D. Arnström, D. Umsonst, "Handling Stochastic Delays through Multi-Hypothesis Control", currently under review
."""


import matplotlib
matplotlib.use('Agg')

import numpy as np
from delay_candidates import compute_delay_candidates
import JumpMarkovSystem as jms
import jms_utils
from md1_distribution import MD1DelayDist
import matplotlib.pyplot as plt
from pathlib import Path
plt.rcParams.update({
    'font.size': 14,
    'axes.labelsize': 16,
    'axes.titlesize': 16,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14,
    'pdf.fonttype': 42,
    'ps.fonttype' : 42
})

from simulation_parameters import (
    TMAX, NRUNS, Qx, Ru, A, B,
    z0_x, z0_y, seed_sim, init_Markov_chain,
)

import warnings
warnings.filterwarnings('ignore')

# Grid
n_delays = [1, 2, 3, 5, 7, 10]
# coverages represents the 1-ploss quantiles we are interested in
coverages = [0.85, 0.90, 0.95, 0.99]

# network utilizations considered
utilizations = [0.8]
# minimum delay considered
D_MINs = [0.005]


def run_balancing_heatmap(n: int, coverage: float, dist) -> tuple[float, float] | tuple[None, None]:
    """Run Monte Carlo simulations of the balancing controller for one grid cell of the heatmap.

    Designs a Jump Markov controller for the given number of delay
    candidates and coverage level, then evaluates it over NRUNS
    simulations to obtain cost statistics.

    Parameters
    ----------
    n : int
        Number of delay candidates (modes excluding the loss mode).
    coverage : float
        Probability mass covered by the delay candidates (1 - packet
        loss probability).
    dist : MD1DelayDist
        Delay distribution used to compute delay candidates and
        probabilities.

    Returns
    -------
    median_cost : float or None
        Median total cost over NRUNS simulations, or None if the
        controller design failed.
    p95_cost : float or None
        95th percentile total cost, or None on failure.
    """
    try:
        # compute delay candidates
        delays, ps = compute_delay_candidates(dist, n, coverage)
        
        # compute Markov chain
        P_Markov = jms_utils.determine_iid_Markov_transition_matrix(ps)
        # set up system matrices
        A_list, B_list, Q_list, R_list =  jms_utils.determine_system_and_cost_matrices(A, B, Qx, Ru, delays)
        # determine open-loop Jump Markov System
        open_loop_systems = jms.JumpMarkovLinearSystem(A_list, B_list, P_Markov)

        # try to solve the controller design problem
        try:
            K, G = jms.dlqr_jms(open_loop_systems, Q_list, R_list)
        except RuntimeError:
            return None, None
        # determine sampling times of the different modes
        sampling_times = list(delays)
        sampling_times.append(delays[-1])
        # set up simulator
        sim = jms.Simulator(jump_systems=open_loop_systems, controllers=K, Q_list=Q_list, R_list=R_list, sampling_times=sampling_times)
        rng = np.random.default_rng(seed_sim)
        costs = []
        # run NRUNS simulations and record cost values
        for _ in range(NRUNS):
            seed_i = rng.integers(low=0, high=100000)
            sim.run_simulation(z0_x, i0=init_Markov_chain, T_max=TMAX, seed=seed_i)
            J_x = sim.get_total_cost()
            sim.run_simulation(z0_y, i0=init_Markov_chain, T_max=TMAX, seed=seed_i)
            J_y = sim.get_total_cost()
            costs.append(J_x + J_y)

        c = np.array(costs)
        return np.median(c), np.percentile(c, 95)
    except (ValueError, np.linalg.LinAlgError) as e:
        print(f"    Error for n={n}, coverage={coverage}: {e}")
        return None, None


for D_MIN in D_MINs:
    for utilization in utilizations:
        print(f"\n{'='*60}")
        print(f"Running heatmap for MD1, utilization = {utilization}")
        print(f"{'='*60}")

        dist = MD1DelayDist(utilisation=utilization, d_min=D_MIN)

        # Compute heatmap data
        median_grid = np.full((len(coverages), len(n_delays)), np.nan)
        p95_grid = np.full((len(coverages), len(n_delays)), np.nan)

        print("\nComputing heatmap...")
        for j, n in enumerate(n_delays):
            for i, cov in enumerate(coverages):
                med, p95 = run_balancing_heatmap(n, cov, dist)
                if med is not None:
                    median_grid[i, j] = med
                    p95_grid[i, j] = p95
                print(f'  n={n:2d}, coverage={cov:.2f} (loss={1-cov:.0%}): '
                      f'{"median=" + f"{med:.2f}" if med is not None else "FAILED"}', flush=True)

        # Plot

        loss_probs = [1 - c for c in coverages]

        plot_filename = Path(__file__).resolve().parent / f'balancing_md1_u={utilization}_nd_vs_loss_median_heatmap.png'


        # Median heatmap
        fig_med, ax_med = plt.subplots(figsize=(7, 5.5))
        valid_med2 = median_grid[np.isfinite(median_grid)]
        if len(valid_med2) > 0:
            im_med2 = ax_med.pcolormesh(range(len(n_delays)), range(len(coverages)), median_grid,
                                         shading='nearest', cmap='RdYlGn_r',
                                         vmin=np.nanmin(valid_med2) * 0.95,
                                         vmax=np.nanmax(valid_med2) * 1.05)
            for i in range(len(coverages)):
                for j in range(len(n_delays)):
                    val = median_grid[i, j]
                    if np.isfinite(val):
                        ax_med.text(j, i, f'{val:.3f}', ha='center', va='center',
                                    fontsize=10, fontweight='bold')
            plt.colorbar(im_med2, ax=ax_med)

        ax_med.set_xticks(range(len(n_delays)))
        ax_med.set_xticklabels(n_delays)
        ax_med.set_yticks(range(len(coverages)))
        ax_med.set_yticklabels([f'{p:.0%}' for p in loss_probs])
        ax_med.set_xlabel('$n_d$ (delay candidates)')
        ax_med.set_ylabel('Loss probability')
        ax_med.set_title(f'Median controller cost ($\\rho$={utilization}, $d_{{\\min}}$={D_MIN*1000:.0f} ms)')
        plt.tight_layout()

        plt.savefig(plot_filename, dpi=150)
        plt.close()
        print(f"Saved: {plot_filename}")


print("\nAll plots saved.")
