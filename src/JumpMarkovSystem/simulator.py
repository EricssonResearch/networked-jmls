'''
This file contains the Simulator class for simulating a Jump Markov Linear System
'''

import numpy as np
from JumpMarkovSystem.jmls import JumpMarkovLinearSystem


class Simulator:
    def __init__(self, jump_systems: JumpMarkovLinearSystem, controllers: list[np.ndarray], Q_list: list[np.ndarray] | None = None, R_list: list[np.ndarray] | None = None, S_list: list[np.ndarray] | None = None, sampling_times: list[float] | None  = None):
        """Initialize the simulator for a controlled Jump Markov System.

        Parameters
        ----------
        jump_systems : JumpMarkovLinearSystem
            The open-loop Jump Markov system to simulate.
        controllers : list of np.ndarray, each (n_u, n_x)
            State-feedback gain matrices, one per Markov mode.
        Q_list : list of np.ndarray, each (n_x, n_x), optional
            State cost matrices for cost computation. If provided together
            with R_list, the cumulative cost is tracked during simulation.
        R_list : list of np.ndarray, each (n_u, n_u), optional
            Input cost matrices for cost computation.
        S_list : list of np.ndarray, each (n_u, n_x), optional
            Cross-term cost matrices. Defaults to zero if Q_list and R_list
            are given.
        sampling_times : list of float, optional
            Mode-dependent sampling periods. If provided, simulation time
            advances by the sampling period of the active mode at each step;
            otherwise each step increments time by 1.
        """
        self.jump_systems = jump_systems
        self.P_Markov = jump_systems.get_transition_probability_matrix()
        self.n_x = jump_systems.get_state_dimension()
        self.n_u = jump_systems.get_input_dimension()
        self.n_systems = jump_systems.get_number_of_systems()
        self.system_indices = np.arange(self.n_systems)
        self.controllers = controllers
        self.Q_list = Q_list
        self.R_list = R_list
        self.S_list = S_list
        if Q_list is not None and R_list is not None:
            self.calculate_cost = True
            self.cost = 0.0
        else:
            self.calculate_cost = False

        self.sampling_times = sampling_times
        if self.sampling_times is not None:
            self.sampling_times_given = True
        else:
            self.sampling_times_given = False

    def compute_control(self, x_k: np.ndarray, i_m: int) -> np.ndarray:
        """Compute the control input u_k = -K_{i_m} x_k.

        Parameters
        ----------
        x_k : np.ndarray, shape (n_x,)
            Current state vector.
        i_m : int
            Current Markov mode index.

        Returns
        -------
        u_k : np.ndarray, shape (n_u,)
            Control input vector.
        """
        # calculate new input
        K_i = self.controllers[i_m]
        u_k  = -K_i@x_k
        return u_k

    def update_system_state(self, x_k: np.ndarray, u_k: np.ndarray, i_m: int) -> np.ndarray:
        """Compute the next state x_{k+1} = A_{i_m} x_k + B_{i_m} u_k.

        Parameters
        ----------
        x_k : np.ndarray, shape (n_x,)
            Current state vector.
        u_k : np.ndarray, shape (n_u,)
            Current control input vector.
        i_m : int
            Current Markov mode index.

        Returns
        -------
        x_next : np.ndarray, shape (n_x,)
            Next state vector.
        """
        # update model
        Ai, Bi = self.jump_systems.get_state_and_input_matrix_of_one_system(i_m)
        # update state
        x_next = Ai @ x_k + Bi @ u_k

        return x_next

    def update_Markov_chain_state(self, i_m: int, rng_jump_systems) -> int:
        """Draw the next Markov mode from the transition probabilities.

        Parameters
        ----------
        i_m : int
            Current Markov mode index.
        rng_jump_systems : np.random.Generator
            Random number generator for sampling transitions.

        Returns
        -------
        i_next : int
            Next Markov mode index.
        """
        return rng_jump_systems.choice(self.system_indices, p=self.P_Markov[i_m,:])

    def compute_current_cost(self, x_k: np.ndarray, u_k: np.ndarray, i_m: int) -> float:
        """Compute the stage cost x_k^T Q_{i_m} x_k + u_k^T R_{i_m} u_k + 2 u_k^T S_{i_m} x_k.

        Parameters
        ----------
        x_k : np.ndarray, shape (n_x,)
            Current state vector.
        u_k : np.ndarray, shape (n_u,)
            Current control input vector.
        i_m : int
            Current Markov mode index.

        Returns
        -------
        cost_k : float
            Stage cost at the current time step.
        """
        # extract cost matrix
        Qi = self.Q_list[i_m]
        Ri = self.R_list[i_m]
        if self.S_list is not None:
            Si = self.S_list[i_m]
        else:
            Si = np.zeros((self.n_u, self.n_x))

        # compute current cost
        cost_k = (x_k.T@Qi@x_k+u_k.T@Ri@u_k+2*u_k.T@Si@x_k).item()

        return cost_k
    
    def get_total_cost(self) -> float:
        """Return the accumulated cost from the last simulation run.

        Returns
        -------
        cost : float
            Total cumulative cost. Zero if no simulation has been run or
            cost tracking is disabled.
        """
        return self.cost
    
    def compute_time_trajectory(self, i_traj: list) -> list:
        """Compute the time trajectory from the Markov mode trajectory.

        Accumulates the mode-dependent sampling periods to produce
        the time instants at which each state was recorded.

        Parameters
        ----------
        i_traj : list of int
            Sequence of Markov mode indices from a simulation run.

        Returns
        -------
        t_traj : list of float
            Time instants corresponding to each entry in i_traj.

        Raises
        ------
        ValueError
            If no sampling times were provided at construction.
        """
        if self.sampling_times_given:
            t_traj = [0.0]
            for i_m in i_traj[:-1]:
                # update delay
                d_i = self.sampling_times[i_m]
                t_next = t_traj[-1]+d_i
                t_traj.append(t_next)
        else:
            raise ValueError("No sampling times provided; cannot compute time trajectory")

        return t_traj

    def run_simulation(self, x0: np.ndarray, i0: int, T_max: float = 50.0, seed: int = 123):
        """Run a closed-loop simulation of the Jump Markov System.

        Parameters
        ----------
        x0 : np.ndarray, shape (n_x, 1) or (n_x,)
            Initial state vector.
        i0 : int
            Initial Markov mode index.
        T_max : float, optional
            Maximum simulation time (or number of steps if no sampling
            times are given). Default is 50.0.
        seed : int, optional
            Seed for the random number generator used to sample Markov
            transitions. Default is 123.

        Returns
        -------
        i_traj : list of int
            Markov mode trajectory of length T+1 (including the initial mode).
        x_traj : np.ndarray, shape (n_x, T+1)
            State trajectory where each column is a state vector.
        """
        # initialize random generator
        rng_jump_systems = np.random.default_rng(seed=seed)
        
        # initialize time and state trajectories
        x_columns = [x0.copy()]
        i_traj = [i0]

        # initialize/reset cost
        self.cost = 0.0

        # initialize Markov chain state
        i_m = i_traj[-1]
        # initialize step variable
        t_sim = 0
        while t_sim<T_max:
            # update simulation time
            if self.sampling_times_given:
                # if the Markov states correspond to different sampling times
                # use the sampling times as a progression of time
                d_i = self.sampling_times[i_m]
                t_sim += d_i
            else:
                # otherwise execute the simulation for a fixed amount of steps
                t_sim += 1

            # extract current state
            x_k = x_columns[-1].ravel()
            # compute control action
            u_k = self.compute_control(x_k, i_m)
            if self.calculate_cost:
                # compute current cost
                cost_k = self.compute_current_cost(x_k, u_k, i_m)
                # update total cost
                self.cost += cost_k

            # compute next state
            x_next = self.update_system_state(x_k, u_k, i_m)
            # draw next Markov chain state
            i_m = self.update_Markov_chain_state(i_m, rng_jump_systems)
            
            # save trajectory
            x_columns.append(x_next.reshape(-1, 1))
            i_traj.append(i_m)

        x_traj = np.hstack(x_columns)
        return i_traj, x_traj
    