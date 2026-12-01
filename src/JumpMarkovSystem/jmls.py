'''
This file contains the Jump Markov Linear System class, and functions for calculating the linear quadratic regulator of a Jump Markov system,
an upper bound on the H-infinity norm, determining the stability of the system and for determining the closed-loop system.

References:
[1] O. Costa and R. Marques, Maximal and Stabilizing Hermitian Solutions for Discrete-Time Coupled Algebraic Riccati Equations. Math. Control Signals Systems 12, pp 167-195 (1999).
[2] E.-K. Boukas and P. Shi, "H/sub /spl infin// control for discrete-time linear systems with Markovian jumping parameters," Proceedings of the 36th IEEE Conference on Decision and Control, San Diego, CA, USA, 1997, pp. 4134-4139 vol.4
[3] O. Costa and M. Fragoso, “Stability results for discrete-time linear systems with Markovian jumping parameters,” Journal of Mathematical Analysis and Applications, vol. 179, no. 1, pp. 154-178, 1993.
'''

import numpy as np
import scipy as sp
import cvxpy as cp

class JumpMarkovLinearSystem:

    def __init__(self, A_list: list[np.ndarray], B_list: list[np.ndarray], P_Markov: np.ndarray):
        """Initialize a Jump Markov Linear System.

        Parameters
        ----------
        A_list : list of np.ndarray, each (n_x, n_x)
            State transition matrices, one per Markov mode.
        B_list : list of np.ndarray, each (n_x, n_u)
            Input matrices, one per Markov mode.
        P_Markov : np.ndarray, shape (n_systems, n_systems)
            Markov chain transition probability matrix, where entry (i, j)
            is the probability of transitioning from mode i to mode j.

        Raises
        ------
        ValueError
            If P_Markov is not square, or if the lengths / shapes of A_list
            and B_list are inconsistent with P_Markov.
        """

        if P_Markov.ndim != 2 or P_Markov.shape[0] != P_Markov.shape[1]:
            raise ValueError("P_Markov must be a square matrix")
        n_systems = P_Markov.shape[0]
        if len(A_list) != n_systems or len(B_list) != n_systems:
            raise ValueError(f"A_list and B_list must have length {n_systems} (matching P_Markov), "
                             f"got {len(A_list)} and {len(B_list)}")
        n_x = B_list[0].shape[0]
        n_u = B_list[0].shape[1]
        for i in range(n_systems):
            if A_list[i].shape != (n_x, n_x):
                raise ValueError(f"A_list[{i}] has shape {A_list[i].shape}, expected ({n_x}, {n_x})")
            if B_list[i].shape != (n_x, n_u):
                raise ValueError(f"B_list[{i}] has shape {B_list[i].shape}, expected ({n_x}, {n_u})")

        self.P_Markov = P_Markov
        self.n_systems = n_systems
        self.n_x = n_x
        self.n_u = n_u

        self.A_list = list(A_list)
        self.B_list = list(B_list)

    def get_state_and_input_matrix_of_one_system(self, i: int) -> tuple[np.ndarray, np.ndarray]:
        """Return the state and input matrices for Markov mode i.

        Parameters
        ----------
        i : int
            Index of the Markov mode.

        Returns
        -------
        Ai : np.ndarray, shape (n_x, n_x)
            State transition matrix for mode i.
        Bi : np.ndarray, shape (n_x, n_u)
            Input matrix for mode i.
        """
        return self.A_list[i], self.B_list[i]

    def get_transition_probability_matrix(self) -> np.ndarray:
        """Return the Markov chain transition probability matrix.

        Returns
        -------
        P_Markov : np.ndarray, shape (n_systems, n_systems)
            Transition probability matrix.
        """
        return self.P_Markov

    def get_number_of_systems(self) -> int:
        """Return the number of Markov modes.

        Returns
        -------
        n_systems : int
            Number of modes in the Markov chain.
        """
        return self.n_systems

    def get_state_dimension(self) -> int:
        """Return the state dimension.

        Returns
        -------
        n_x : int
            Dimension of the state vector.
        """
        return self.n_x

    def get_input_dimension(self) -> int:
        """Return the input dimension.

        Returns
        -------
        n_u : int
            Dimension of the input vector.
        """
        return self.n_u


def dlqr_jms(jms_sys: JumpMarkovLinearSystem, Q_list: list[np.ndarray], R_list: list[np.ndarray], S_list: list[np.ndarray] | None = None) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Compute the LQR gains for a Jump Markov System via coupled Riccati inequalities according to [1].

    Solves a semidefinite program (SDP) (see equation (10) in [1]) to find the solutions to the coupled
    Riccati inequalities, then recovers the mode-dependent state-feedback gains.

    Parameters
    ----------
    jms_sys : JumpMarkovLinearSystem
        The open-loop Jump Markov system.
    Q_list : list of np.ndarray, each (n_x, n_x)
        State cost matrices, one per Markov mode.
    R_list : list of np.ndarray, each (n_u, n_u)
        Input cost matrices, one per Markov mode.
    S_list : list of np.ndarray, each (n_u, n_x), optional
        Cross-term cost matrices, one per Markov mode. Defaults to zero.

    Returns
    -------
    Ks : list of np.ndarray, each (n_u, n_x)
        State-feedback gain matrices, one per Markov mode.
    Gs : list of np.ndarray, each (n_x, n_x)
        Solutions to the coupled Riccati inequalities.

    Raises
    ------
    RuntimeError
        If the SDP solver fails or the problem is infeasible.
    """
    # get transition probability matrix
    P_Markov = jms_sys.get_transition_probability_matrix()
    # get dimension of open-loop system
    n_x = jms_sys.get_state_dimension()
    # get dimension of inputs
    n_u = jms_sys.get_input_dimension()
    # get number of delays (i.e., number of Markov chain states)
    n_systems = jms_sys.get_number_of_systems()
    # initialize optimization variables and constraints
    P = []
    # initialize S_list as zeros if it is None
    if S_list is None:
        S_list = [np.zeros((n_u,n_x)) for _ in range(n_systems)]
    
    for i in range(n_systems):
        Pi = cp.Variable((n_x, n_x), PSD=True)
        P.append(Pi)
    
    # calculate constraints for stability
    constraints = []
    for i in range(n_systems):
        Ai, Bi = jms_sys.get_state_and_input_matrix_of_one_system(i)
        Qi = Q_list[i]
        Ri = R_list[i]
        Si = S_list[i]
        # NOTE: We only use the first inequality constraint in equation (10.b) in [1] 
        # because we assume that either each Ri is positive definite or the matrix inversion
        # in the controller design below is invertible.
        C_LMI = get_coupled_Riccati_inequality_constraint(P, system_index = i, Ai = Ai, Bi = Bi, P_Markov = P_Markov, Qi = Qi, Ri = Ri, Si = Si)
        constraints.append(C_LMI>>0)

    # formulate the objective according to equation (10.a) in [1]
    objective = cp.Maximize(cp.sum([cp.trace(Pi) for Pi in P]))

    # formulate optimization problem to find the matrices fulfilling the coupled Riccati equations
    prob = cp.Problem(objective, constraints)
    # try to solve the problem
    try:
        prob.solve(verbose = False, solver = cp.CLARABEL)
    except cp.SolverError as e:
        raise RuntimeError(f"Solver failed: {e}") from e

    if prob.status not in ['optimal', 'optimal_inaccurate']:
        raise RuntimeError(f"Optimization problem status: {prob.status}")
    # extract solutions of the optimiation problem
    Gs = [Pi.value for Pi in P]
    # determine controller gains
    Ks = []
    for i in range(n_systems):
        Ai, Bi = jms_sys.get_state_and_input_matrix_of_one_system(i)
        Ri = R_list[i]
        Si = S_list[i]
        P_weighted_sum = compute_weighted_sum_of_matrices(Gs, P_Markov[i,:])
        if np.allclose(Bi, 0):
            Ks.append(np.zeros((n_u, n_x)))
        else:
            # computing controller gain of mode i according to formula in Definition 5 in [1]
            Ks.append(np.linalg.solve(Bi.T@P_weighted_sum@Bi+Ri, Bi.T@P_weighted_sum@Ai+Si))

    return Ks, Gs


def get_coupled_Riccati_inequality_constraint(P_opt: cp.Variable, system_index: int, Ai: np.ndarray, Bi: np.ndarray, P_Markov: np.ndarray, Qi: np.ndarray, Ri: np.ndarray, Si: np.ndarray | None = None):
    """Construct the LMI constraint for the coupled Riccati inequality of one mode
    given by the first inequality in equation (10.b) in [1].

    Builds a block matrix whose positive semidefiniteness encodes the coupled
    Riccati inequality for the given Markov mode.

    Parameters
    ----------
    P_opt : list of cp.Variable, each (n_x, n_x)
        Optimization variables for the Riccati solution matrices.
    system_index : int
        Index of the Markov mode for which to build the constraint.
    Ai : np.ndarray, shape (n_x, n_x)
        State transition matrix for this mode.
    Bi : np.ndarray, shape (n_x, n_u)
        Input matrix for this mode.
    P_Markov : np.ndarray, shape (n_systems, n_systems)
        Markov chain transition probability matrix.
    Qi : np.ndarray, shape (n_x, n_x)
        State cost matrix for this mode.
    Ri : np.ndarray, shape (n_u, n_u)
        Input cost matrix for this mode.
    Si : np.ndarray, shape (n_u, n_x), optional
        Cross-term cost matrix. Defaults to zero.

    Returns
    -------
    riccati_lmi : cp.Expression
        Block matrix expression for the Riccati inequality LMI.
    """
    # set cross cost terms to zero if they are not used as an input
    if Si is None:
        Si = np.zeros((Ri.shape[1], Qi.shape[0]))
    # extract matrix optimization variable for the considered system
    Pi = P_opt[system_index]

    # calculate weighted sum of P matrices based on the Markov chain
    P_weighted_sum = compute_weighted_sum_of_matrices(P_opt, P_Markov[system_index,:])
    
    # create blocks for Riccati inequality LMI
    block11 = -Pi + Ai.T@P_weighted_sum@Ai + Qi
    block21 = Bi.T@P_weighted_sum@Ai + Si
    block22 = Bi.T@P_weighted_sum@Bi + Ri
    # create LMI for Riccati inequality
    Riccati_inequality_LMI = [[block11, block21.T], 
                              [block21, block22]]   
    
    return cp.bmat(Riccati_inequality_LMI)

def hinfnorm(jump_markov_systems: JumpMarkovLinearSystem, Q_list: list[np.ndarray] | None = None, R_list: list[np.ndarray] | None = None) -> float:
    """Compute the H-infinity norm of a Jump Markov System.

    Solves an SDP based on the bounded real lemma given by Theorem 3.1 in [2] 
    to find the smallest upper bound gamma on the H-infinity norm of the system.

    Parameters
    ----------
    jump_markov_systems : JumpMarkovLinearSystem
        The Jump Markov system to analyze.
    Q_list : list of np.ndarray, each (n_x, n_x), optional
        Output weighting matrices, one per mode. Defaults to identity.
    R_list : list of np.ndarray, each (n_u, n_u), optional
        Input weighting matrices, one per mode. Defaults to identity.

    Returns
    -------
    gamma : float
        Upper bound on the H-infinity norm. Returns np.inf if the
        optimization fails or the system is unstable.
    """
    P_Markov = jump_markov_systems.get_transition_probability_matrix()
    # get dimension of open-loop system
    n_x = jump_markov_systems.get_state_dimension()
    # get number of systems (i.e., number of Markov chain states)
    n_systems = jump_markov_systems.get_number_of_systems()
    # create cost matrices if they are not given
    if Q_list is None:
        Q_list = [np.eye(n_x) for _ in range(n_systems)]
    if R_list is None:
        n_u = jump_markov_systems.get_input_dimension()
        R_list = [np.eye(n_u) for _ in range(n_systems)]
    # initialize optimization variables and constraints
    # initialize variable that represents the upper bound on the Hinfty norm
    gamma_var = cp.Variable()
    constraints = [gamma_var>=0]
    # initialize list of matrices for coupled Riccati constraint
    P = []
        
    for i in range(n_systems):
        Pi = cp.Variable((n_x, n_x), PSD=True)
        P.append(Pi)
    
    # calculate constraints for stability
    for i in range(n_systems):
        # extract system matrices
        Ai, Bi = jump_markov_systems.get_state_and_input_matrix_of_one_system(i)

        # set Qi
        Qi = Q_list[i]
        # set Ri
        Ri = R_list[i]

        C_LMI = get_bounded_real_lemma_constraint(P, gamma_var, i, Ai, Bi, P_Markov, Qi, Ri)
        constraints.append(C_LMI<<0)
    
    # formulate optimization problem to find smallest bound on Hinfty norm
    objective = cp.Minimize(gamma_var)
    
    prob = cp.Problem(objective, constraints)
    try:
        prob.solve(verbose = False, solver = cp.CLARABEL)
    except cp.SolverError:
        return np.inf

    if gamma_var.value is not None and gamma_var.value >= 0:
        return np.sqrt(gamma_var.value)
    return np.inf

def get_bounded_real_lemma_constraint(P_opt: cp.Variable, gamma_opt: cp.Variable, system_index: int, Ai: np.ndarray, Bi: np.ndarray, P_Markov: np.ndarray, Qi: np.ndarray, Ri: np.ndarray):
    """Construct the LMI constraint for the bounded real lemma of one mode 
    based a reformulation of equations (3.1) and (3.2) in [2].

    Builds a block matrix whose negative semidefiniteness certifies that
    the H-infinity norm is bounded by sqrt(gamma_opt).

    Parameters
    ----------
    P_opt : list of cp.Variable, each (n_x, n_x)
        Optimization variables for the Lyapunov certificate matrices.
    gamma_opt : cp.Variable
        Scalar optimization variable representing gamma^2 (the squared
        H-infinity norm bound).
    system_index : int
        Index of the Markov mode for which to build the constraint.
    Ai : np.ndarray, shape (n_x, n_x)
        State transition matrix for this mode.
    Bi : np.ndarray, shape (n_x, n_u)
        Input matrix for this mode.
    P_Markov : np.ndarray, shape (n_systems, n_systems)
        Markov chain transition probability matrix.
    Qi : np.ndarray, shape (n_x, n_x)
        Output weighting matrix for this mode.
    Ri : np.ndarray, shape (n_u, n_u)
        Input weighting matrix for this mode.

    Returns
    -------
    brl_lmi : cp.Expression
        Block matrix expression for the bounded real lemma LMI.
    """
    # dimension of the input
    nu = Bi.shape[1]
    # NOTE: In [2] the cost is x.TQix+u.Tu, which means Ri is an identity matrix.
    # Therefore, we modify the input matrix such that we obtain the cost of [2]
    # determine square-root of Ri
    Ri_sqrt = sp.linalg.sqrtm(Ri)
    # Modify Bi
    Bi_mod = Bi@np.linalg.pinv(Ri_sqrt)
    # extract matrix optimization variable for the considered system
    Pi = P_opt[system_index]
    # calculate weighted sum of P matrices based on the Markov chain
    P_weighted_sum = compute_weighted_sum_of_matrices(P_opt, P_Markov[system_index,:])
    # create blocks for Riccati inequality LMI
    block11 = -Pi + Ai.T@P_weighted_sum@Ai + Qi
    block21 = Bi_mod.T@P_weighted_sum@Ai
    block22 = Bi_mod.T@P_weighted_sum@Bi_mod - gamma_opt*np.eye(nu)
    # create LMI for Riccati inequality
    Riccati_inequality_LMI = [[block11, block21.T], 
                              [block21, block22]] 

    return cp.bmat(Riccati_inequality_LMI)  

def determine_closed_loop_system(open_loop_system: JumpMarkovLinearSystem, controllers: list[np.ndarray]) -> JumpMarkovLinearSystem:
    """Compute the closed-loop Jump Markov System under state feedback.

    Forms A_cl_i = A_i - B_i K_i for each mode, keeping the same input
    matrices and transition probabilities.

    Parameters
    ----------
    open_loop_system : JumpMarkovLinearSystem
        The open-loop system.
    controllers : list of np.ndarray, each (n_u, n_x)
        State-feedback gain matrices, one per Markov mode.

    Returns
    -------
    cl_sys : JumpMarkovLinearSystem
        The closed-loop Jump Markov system.
    """
    A_list = []
    B_list = []
    n_sys = open_loop_system.get_number_of_systems()
    P_Markov = open_loop_system.get_transition_probability_matrix()
    for i in range(n_sys):
        Ai, Bi = open_loop_system.get_state_and_input_matrix_of_one_system(i)
        Ki = controllers[i]
        Ai_cl = Ai-Bi@Ki
        A_list.append(Ai_cl)
        B_list.append(Bi)

    cl_sys = JumpMarkovLinearSystem(A_list, B_list, P_Markov)

    return cl_sys

def determine_spectral_radius(jump_markov_system: JumpMarkovLinearSystem) -> float:
    """Compute the spectral radius of the first matrix listed in item (ii) 
    in Definition 2 in [3], which can be used to determine the mean-square
    stability of a Jump Markov system.

    Constructs the augmented matrix Psi = (P^T kron I) * blkdiag(A_i kron A_i)
    and returns the magnitude of its largest eigenvalue.

    Parameters
    ----------
    jump_markov_system : JumpMarkovLinearSystem
        The Jump Markov system to analyze.

    Returns
    -------
    rho : float
        Spectral radius of the augmented matrix. The system is
        mean-square stable if and only if rho < 1.
    """
    n_x = jump_markov_system.get_state_dimension()

    P_Markov = jump_markov_system.get_transition_probability_matrix()
    n_sys = jump_markov_system.get_number_of_systems()
    kron_matrices = []
    for i in range(n_sys):
        Ai, _ = jump_markov_system.get_state_and_input_matrix_of_one_system(i)
        kron_matrices.append(np.kron(Ai, Ai))

    # Compute Psi
    m1 = np.kron(P_Markov.T,np.identity((n_x)**2)) 
    m2 = sp.linalg.block_diag(*kron_matrices)
    Psi = m1@m2
    # Compute spectral radius
    lams = np.linalg.eigvals(Psi)
    rho = np.max(np.abs(lams))
    return rho

def is_stable(jump_markov_system: JumpMarkovLinearSystem) -> bool:
    """Check whether a Jump Markov System is mean-square stable
    based on Theorem 1 in [3].

    Parameters
    ----------
    jump_markov_system : JumpMarkovLinearSystem
        The Jump Markov system to check.

    Returns
    -------
    stable : bool
        True if the spectral radius is strictly less than 1.
    """
    rho = determine_spectral_radius(jump_markov_system)
    return rho<1

def compute_weighted_sum_of_matrices(matrix_list: list, weights: np.ndarray):
    """Compute a weighted sum of matrices: sum_j weights[j] * matrix_list[j].

    Parameters
    ----------
    matrix_list : list of np.ndarray or cp.Variable
        Matrices to be summed.
    weights : np.ndarray, shape (n,)
        Scalar weights for each matrix.

    Returns
    -------
    result : np.ndarray or cp.Expression
        The weighted sum of the matrices.
    """
    result = 0
    for j in range(len(matrix_list)):
        result = result + weights[j]*matrix_list[j]
    return result