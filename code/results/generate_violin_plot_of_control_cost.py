'''
This script reproduces Figure 2 of [1], which is a violin plot comparing the control cost for different delay candidates with the costs from an average controller.

References:
[1] D. Arnström, D. Umsonst, "Handling Stochastic Delays through Multi-Hypothesis Control", currently under review
'''
import numpy as np
from delay_candidates import compute_delay_candidates
import matplotlib.pyplot as plt
import control
from matplotlib.patches import Patch
import md1_distribution
import jms_utils
import JumpMarkovSystem as jms
from pathlib import Path
from simulation_parameters import (
    TMAX, NRUNS, PLOSS, Qx, Ru, A, B, nx, nu,
    z0_x, z0_y, seed_sim, init_Markov_chain,
    use_forward_pred_avg_ctrl,
)

def print_cost_summary(costs: np.ndarray, i: int = 0) -> None:
    '''
    Function to print summary of the costs
    '''
    print(f"    LQ Cost: min={np.min(costs[:, i]):.3f} | mean={np.mean(costs[:, i]):.3f} | "
                  f"median={np.median(costs[:, i]):.3f} | max={np.max(costs[:, i]):.3f}")

def compute_total_cost(sim: jms.Simulator, z0_x: np.ndarray, z0_y: np.ndarray, i0: int, T_max: float, seed: int) -> float:
    '''
    Function to print the total cost by adding the two costs of the simulations.
    '''
    sim.run_simulation(z0_x, i0=i0, T_max=T_max, seed=seed)
    J_x = sim.get_total_cost()
    sim.run_simulation(z0_y, i0=i0, T_max=T_max, seed=seed)
    J_y = sim.get_total_cost()
    return J_x + J_y

# variable for printouts
verbose = True

# number of delay candidates to investigate
Ndelays = [1, 2, 3, 4, 5]

# network utilizations considered
utilizations = [0.66, 0.8]
# minimum delay considered
D_MINs = [0.005]

for D_MIN in D_MINs:
    all_cost_values = {}
    all_cost_values_avg = {}
    all_expected_costs = {}

    for utilization in utilizations:
        print(f"\n{'='*60}")
        print(f"Running simulations for MD1, utilization = {utilization}")
        print(f"{'='*60}")
        # determine MD1 distribution given the current utilization and minimum delay
        delay_dist = md1_distribution.MD1DelayDist(utilisation=utilization, d_min=D_MIN)
        # initialize cost values
        cost_values = np.zeros((NRUNS, len(Ndelays)))
        expected_costs = []

        for i_n, ndelay in enumerate(Ndelays):
            # compute delay candidates
            delays, ps = compute_delay_candidates(delay_dist, ndelay, 1-PLOSS)
            # compute Markov chain
            P_Markov = jms_utils.determine_iid_Markov_transition_matrix(ps)
            # set up system matrices
            A_list, B_list, Q_list, R_list = jms_utils.determine_system_and_cost_matrices(A,B,Qx,Ru,delays)
            # determine open-loop Jump Markov System
            open_loop_systems = jms.JumpMarkovLinearSystem(A_list,B_list, P_Markov)
            # try to solve the controller design problem
            try:
                K, G = jms.dlqr_jms(open_loop_systems, Q_list, R_list)
                cost_i_x = z0_x.T@G[init_Markov_chain]@z0_x
                cost_i_y = z0_y.T@G[init_Markov_chain]@z0_y
                cost_i = cost_i_x + cost_i_y
                print(f"Expected cost for ndelay={ndelay}: {cost_i_x}; y: {cost_i_y}; total: {cost_i}")
                expected_costs.append(cost_i.item())

            except RuntimeError as e:
                print(f"At ploss = {PLOSS}: {e}")
                print("Setting controller gain to zero")
                K = [np.zeros((nu, nx+nu)) for _ in range(ndelay+1)]
                G = None

            # determine sampling times of the different modes
            sampling_times = list(delays)
            sampling_times.append(delays[-1])
            # set up simulator
            sim = jms.Simulator(jump_systems=open_loop_systems, controllers=K, Q_list=Q_list, R_list=R_list, sampling_times = sampling_times)
            rng_sim = np.random.default_rng(seed_sim)

            # run NRUNS simulations and record cost values
            for i_run in range(NRUNS):
                seed_sim_i = rng_sim.integers(low=0, high=100000)
                cost_values[i_run, i_n] = compute_total_cost(sim = sim, z0_x=z0_x, z0_y = z0_y, i0 = init_Markov_chain, T_max = TMAX, seed = seed_sim_i)

            print_cost_summary(costs=cost_values, i = i_n)

        ### Average delay controller ###
        # Use average delay controller as baseline to compare with the approach developed in [1]

        # compute average delay
        avg_delay = delay_dist.mean()
        # compute probability of average delay
        p_avg = delay_dist.cdf(avg_delay)
        # compute Markov chain from 
        P_Markov_avg = jms_utils.determine_iid_Markov_transition_matrix([p_avg])
        print(f"  Mean delay: {avg_delay*1000:.2f} ms")
        # compute open-loop Jump Markov system treating the average delay as the only delay candidate
        A_list_avg, B_list_avg, Q_list_avg, R_list_avg = jms_utils.determine_system_and_cost_matrices(A, B, Qx, Ru, [avg_delay])
        open_loop_systems_avg = jms.JumpMarkovLinearSystem(A_list_avg, B_list_avg, P_Markov_avg)
        # compute matrices for determining the controller gains
        Ad_avg, Bd_avg, Qx_avg, Ru_avg, Sxu_avg = jms_utils.compute_discrete_time_matrices(A, B, Qx, Ru, avg_delay)
        # compute LQR-based controller as if sampling time was the average delay
        Kd_avg, _, _ = control.dlqr(Ad_avg, Bd_avg, Qx_avg, Ru_avg, Sxu_avg)
        # compute gain for augmented system state
        Kd_avg_use = np.zeros((nu, nx+nu))
        if use_forward_pred_avg_ctrl:
            Kd_avg_use[:,:nx] = Kd_avg@Ad_avg
            Kd_avg_use[:,nx:] = Kd_avg@Bd_avg
        else:
            Kd_avg_use[:,:nx] = Kd_avg

        cost_values_avg_ctrl = np.zeros((NRUNS, 1))
        sim_avg = jms.Simulator(jump_systems = open_loop_systems_avg, controllers = [Kd_avg_use, np.zeros(Kd_avg_use.shape)], Q_list = Q_list_avg, R_list = R_list_avg, sampling_times = [avg_delay, avg_delay])
        rng_sim = np.random.default_rng(seed_sim)

        # run NRUNS simulations and record cost values
        for i_run in range(NRUNS):
            seed_sim_i = rng_sim.integers(low=0, high=100000)
            cost_values_avg_ctrl[i_run, 0] = compute_total_cost(sim = sim_avg, z0_x = z0_x, z0_y = z0_y, i0 = init_Markov_chain, T_max = TMAX, seed = seed_sim_i)

        
        print_cost_summary(costs=cost_values_avg_ctrl)

        print("Expected costs:")
        print(expected_costs)
        print("Empirical average of costs:")
        print(np.mean(cost_values, axis=0))
        print("Empirical average of cost of avg delay ctrl")
        print(np.mean(cost_values_avg_ctrl, axis=0))

        all_cost_values[utilization] = cost_values
        all_cost_values_avg[utilization] = cost_values_avg_ctrl
        all_expected_costs[utilization] = expected_costs

    # --- Plotting ---
    if not all_cost_values:
        print("  No data, skipping plots.")
        continue

    n_multi = len(Ndelays)
    n_total = n_multi + 1  # +1 for the average delay controller

    fig, ax = plt.subplots(figsize=(11, 5))
    width = 0.7
    pos = np.arange(1, n_total + 1)
    colors = ['tab:blue', 'tab:orange', 'tab:green', 'tab:red']
    n_groups = len(all_cost_values)
    offsets = np.linspace(-width/2, width/2, n_groups) if n_groups > 1 else [0.0]
    violin_width = width / n_groups * 0.85

    for i, utilization in enumerate(all_cost_values.keys()):
        cost_values = all_cost_values[utilization]
        cost_values_avg_ctrl = all_cost_values_avg[utilization]
        stacked = [cost_values[:, j] for j in range(n_multi)] + [cost_values_avg_ctrl[:, 0]]
        vp = ax.violinplot(stacked, showmeans=True, showextrema=False,
                           positions=pos + offsets[i], widths=violin_width)
        for body in vp['bodies']:
            body.set_facecolor(colors[i % len(colors)])
            body.set_alpha(0.6)
        vp['cmeans'].set_color(colors[i % len(colors)])

    ax.set_xlabel("Controller")
    ax.set_ylabel("Controller Cost")
    labels = [f'$n_d$={n}' for n in Ndelays] + ["Avg\nDelay"]
    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    util_keys = list(all_cost_values.keys())
    ax.set_ylim(.82,1.02)
    legend_labels = [f'$\\rho$ = {u}' for u in util_keys]
    ax.legend([Patch(color=colors[i % len(colors)], alpha=0.6) for i in range(len(util_keys))],
              legend_labels)
    ax.grid(True, alpha=0.3, axis='y')
    plt.tight_layout()

    plot_filename = Path(__file__).resolve().parent / 'violin_plot_of_control_costs.png'

    plt.savefig(plot_filename, dpi=150)
    plt.close() 