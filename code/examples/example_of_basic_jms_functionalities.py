'''
This script shows the basic functionalities of our Jump Markov system implementation.
We show how to define a JumpMarkovLinearSystem object, compute the H-infinity norm, compute an 
LQR-based controller, determine the closed-loop system, compare the theoretical average and 
empirical average cost, and simulate the system trajectories. 
'''


import numpy as np
import matplotlib.pyplot as plt
import JumpMarkovSystem as jms
from pathlib import Path

# determine the system matrices for the first Markov chain state
A1 = np.array([[0, 1],
              [1, 0]])
B1 = np.array([[0],
              [1]])

# determine the system matrices for the second Markov chain state
# the dynamics are the same but the system becomes uncontrollable
A2 = A1
B2 = 0*B1

# define transition probability matrix
P_Markov = np.array([[0.8, 0.2],
                     [0.6, 0.4]])

# define open loop system
sys_open = jms.JumpMarkovLinearSystem(A_list=[A1, A2], B_list=[B1, B2], P_Markov=P_Markov)

# get dimensions
n_x = sys_open.get_state_dimension()
n_u = sys_open.get_input_dimension()

# cost matrices
Qx = np.eye(n_x)
Ru = np.eye(n_u)

# list of cost matrices for the system dynamics in the different Markov states
Q_list = [Qx, 2*Qx]
R_list = [Ru, Ru]

#### System analysis ####

print("Is the open-loop Jump Markov Linear System stable?")
print(jms.is_stable(sys_open))

print('What is the H-infinity norm of the open-loop system?')
print(jms.hinfnorm(sys_open, Q_list = Q_list, R_list = R_list))

print("Designing an LQR-based controller")

# determine LQR gains
controller_gains, G = jms.dlqr_jms(jms_sys=sys_open, Q_list=Q_list, R_list=R_list)
print("LQR-based controller designed")
# determine closed-loop system
sys_closed = jms.determine_closed_loop_system(open_loop_system=sys_open, controllers=controller_gains)

print("Is the closed-loop Jump Markov Linear System stable?")
print(jms.is_stable(sys_closed))

print('What is the H-infinity norm of the closed-loop system?')
print(jms.hinfnorm(sys_closed, Q_list = Q_list, R_list = R_list))

#### Simulation of the system ####

# setup simulator to simulate evolution of the system and the Markov chain states
sim = jms.Simulator(jump_systems = sys_open, controllers = controller_gains, Q_list= Q_list, R_list=R_list)
# fix number of runs
Nruns = 5000

# fix seed for re-producibility
seed_sim = 123
rng_sim = np.random.default_rng(seed_sim)
# initialize list for saving cost values
cost_list = []

# set initial system state
x0 = np.array([[1],
              [0]])
# set initial Markov chain state
i0 = 0

for _ in range(Nruns):
    # choose seed for simulation run
    seed_i = rng_sim.integers(low=0, high=100000)
    # simulate system for 30 time steps
    i_traj, x_traj = sim.run_simulation(x0=x0, i0=i0, T_max = 30, seed = seed_i)
    # obtain total cost \sum_k x_k.TQ_ix_k+u_k.TR_iu_k
    cost_i = sim.get_total_cost()
    cost_list.append(cost_i)

# NOTE: More simulations runs might be necessary for the empirical and theoretical averages to match closely
print("Average cost (theoretical):")
print(x0.T@G[i0]@x0)
print("Average cost (empirical)")
print(np.mean(cost_list))

time_steps = np.arange(x_traj.shape[1])

fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)

for dim in range(x_traj.shape[0]):
    ax1.plot(time_steps, x_traj[dim, :], label=f'$x_{{{dim+1}}}$')
ax1.set_ylabel('State $x_k$')
ax1.legend()
ax1.grid(True)

ax2.step(time_steps, i_traj, where='post')
ax2.set_xlabel('Time step $k$')
ax2.set_ylabel('Markov state $i_k$')
ax2.set_yticks(range(sys_open.get_number_of_systems()))
ax2.grid(True)

file_name = Path(__file__).resolve().parent / 'example_state_and_markov_chain_trajectories.png'

fig.tight_layout()
plt.savefig(file_name, dpi=150)
plt.close()