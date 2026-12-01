'''
This script is used to determine open-loop matrices and cost matrices for the Jump Markov system considered in [1].

References:
[1] D. Arnström, D. Umsonst, "Handling Stochastic Delays through Multi-Hypothesis Control", currently under review
[2] C. Van Loan, "Computing integrals involving the matrix exponential," in IEEE Transactions on Automatic Control, vol. 23, no. 3, pp. 395-404, June 1978, doi: 10.1109/TAC.1978.1101743.
'''

import numpy as np
import scipy as sp

def compute_discrete_time_matrices(A: np.ndarray, B: np.ndarray, Q: np.ndarray, R: np.ndarray, sampling_time: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Discretize continuous-time system and cost matrices via Van Loan's method [2].

    Constructs the block matrix
        C = [[-A^T,  I,  0,  0],
             [ 0,  -A^T, Q,  0],
             [ 0,   0,   A,  B],
             [ 0,   0,   0,  0]]
    and extracts the discrete-time dynamics and cost matrices from expm(C * dt).

    Parameters
    ----------
    A : np.ndarray, shape (n_x, n_x)
        Continuous-time state matrix.
    B : np.ndarray, shape (n_x, n_u)
        Continuous-time input matrix.
    Q : np.ndarray, shape (n_x, n_x)
        Continuous-time state cost matrix.
    R : np.ndarray, shape (n_u, n_u)
        Continuous-time input cost matrix.
    sampling_time : float
        Discretization time step dt > 0.

    Returns
    -------
    Ad : np.ndarray, shape (n_x, n_x)
        Discrete-time state transition matrix.
    Bd : np.ndarray, shape (n_x, n_u)
        Discrete-time input matrix.
    Qd : np.ndarray, shape (n_x, n_x)
        Discrete-time state cost matrix.
    Rd : np.ndarray, shape (n_u, n_u)
        Discrete-time input cost matrix.
    Sd : np.ndarray, shape (n_x, n_u)
        Discrete-time cross-term cost matrix.

    Raises
    ------
    ValueError
        If A is not square, B has incompatible rows, Q or R have wrong
        shape or are not symmetric, or sampling_time is not positive.
    """
    if A.ndim != 2 or A.shape[0] != A.shape[1]:
        raise ValueError("A must be a square 2D matrix")
    if B.ndim != 2:
        raise ValueError("B must be a 2D matrix")
    if A.shape[0] != B.shape[0]:
        raise ValueError("A and B must have the same number of rows")
    if Q.shape != A.shape:
        raise ValueError("Q must have the same shape as A")
    if not np.allclose(Q, Q.T):
        raise ValueError("Q must be symmetric")
    nx, nu = B.shape
    if R.shape != (nu, nu):
        raise ValueError("R must be a square matrix of size (n_u, n_u)")
    if not np.allclose(R, R.T):
        raise ValueError("R must be symmetric")
    if not isinstance(sampling_time, (int, float)) or sampling_time <= 0:
        raise ValueError("sampling_time must be a positive number")
    # initialize C matrix
    C = np.zeros((3*nx+nu, 3*nx+nu))
    # fill C matrix
    C[0:nx,0:nx] = -A.T
    C[0:nx, nx:2*nx] = np.eye(nx)
    
    C[nx:2*nx,nx:2*nx] = -A.T
    C[nx:2*nx, 2*nx:3*nx] = Q

    C[2*nx:3*nx, 2*nx:3*nx] = A
    C[2*nx:3*nx, 3*nx:] = B

    # calculate matrix exponential of C
    expC = sp.linalg.expm(C*sampling_time)
    # extract relevant matrices from expC
    F3 = expC[2*nx:3*nx,2*nx:3*nx]
    G2 = expC[nx:2*nx,2*nx:3*nx]
    H2 = expC[1*nx:2*nx,3*nx:] 
    K1 = expC[0:nx, 3*nx:]
    
    Qd = F3.T@G2
    Sd = F3.T@H2

    W_temp = B.T@F3.T@K1
    W = W_temp + W_temp.T
    Rd = sampling_time*R + W

    # discrete-time system matrices
    Ad = F3
    Bd = expC[2*nx:3*nx,3*nx:]
    return Ad, Bd, Qd, Rd, Sd

def determine_system_and_cost_matrices(Acont: np.ndarray, Bcont: np.ndarray, Qx_cont: np.ndarray, Ru_cont: np.ndarray, delays: list[float], hold_input_when_loss: bool = True) -> tuple[list[np.ndarray], list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    """Build augmented discrete-time system and cost matrices for the Jump Markov System formulation according to [1].

    For each delay value, the continuous-time plant is discretized and the state 
    and input matrices for an augmented state state [x; u_prev] model is constructed. 
    The last mode represents packet loss, where no new control input is applied 
    (optionally holding the previous one).
    The equation (6) and (7) in [1] represent the augmented state model, while 
    the equations (10-12) represent the cost matrices.

    Parameters
    ----------
    Acont : np.ndarray, shape (n_x, n_x)
        Continuous-time state matrix.
    Bcont : np.ndarray, shape (n_x, n_u)
        Continuous-time input matrix.
    Qx_cont : np.ndarray, shape (n_x, n_x)
        Continuous-time state cost matrix.
    Ru_cont : np.ndarray, shape (n_u, n_u)
        Continuous-time input cost matrix.
    delays : list of float
        Positive sampling periods / delay values, one per non-loss mode.
        The number of Markov modes is len(delays) + 1 (the extra mode
        represents packet loss).
    hold_input_when_loss : bool, optional
        If True (default), the previous input is held during packet loss;
        if False, the input is set to zero.

    Returns
    -------
    A_list : list of np.ndarray, each (n_x + n_u, n_x + n_u)
        Augmented state transition matrices, one per Markov mode.
    B_list : list of np.ndarray, each (n_x + n_u, n_u)
        Augmented input matrices, one per Markov mode.
    Q_list : list of np.ndarray, each (n_x + n_u, n_x + n_u)
        Augmented state cost matrices, one per Markov mode.
    R_list : list of np.ndarray, each (n_u, n_u)
        Input cost matrices (zero, since the input cost is absorbed
        into the augmented state cost), one per Markov mode.

    Raises
    ------
    ValueError
        If input dimensions are inconsistent, delays is empty, or any
        delay is non-positive.
    """
    if len(delays) == 0:
        raise ValueError("delays must be non-empty")
    if Acont.shape[0] != Acont.shape[1]:
        raise ValueError("Acont must be square")
    if Acont.shape[0] != Bcont.shape[0]:
        raise ValueError("Acont and Bcont must have the same number of rows")
    if Qx_cont.shape != Acont.shape:
        raise ValueError("Qx_cont must have the same shape as Acont")
    if Ru_cont.shape != (Bcont.shape[1], Bcont.shape[1]):
        raise ValueError("Ru_cont must be nu x nu")
    if any(d <= 0 for d in delays):
        raise ValueError("All delays must be positive")

    # intialize list for system, input, state cost, and input cost matrices
    A_list = []
    B_list = []
    Q_list = []
    R_list = []

    # get system and input dimensions 
    nx, nu = Bcont.shape
    n_sys = len(delays)+1
    # Create Markov jump linear systems
    # define B matrix of open loop system
    B_open_i = np.vstack((np.zeros((nx,nu)), np.eye(nu))) 
    # Create open-loop linear Jump Markov system
    # iterate over all but the last system because the last system indicates packet loss
    for i in range(n_sys-1):
        Ai, Bi, Qx, Ru, Sxu = compute_discrete_time_matrices(Acont, Bcont, Qx_cont, Ru_cont, delays[i])
        A_open_i = np.vstack((np.hstack((Ai,Bi)), np.zeros((nu,nx+nu)))) 
        # append system and input matrices
        A_list.append(A_open_i)
        B_list.append(B_open_i)
        # determine cost matrices
        Qi = np.block([[Qx, Sxu], [Sxu.T, Ru]])
        # set input cost matrix to zero because the input cost is absorbed 
        # in Qi due to the augmented state formulation
        Ri = np.zeros((nu,nu))
        # append cost matrices
        Q_list.append(Qi)
        R_list.append(Ri)

    # decide if input will be hold in the packet loss case
    if hold_input_when_loss:
        hold_factor = 1
    else:
        hold_factor = 0
    # The last system represents the loss case where the sampling time is the same as the last delay
    Ai, Bi, Qx, Ru, Sxu = compute_discrete_time_matrices(Acont, Bcont, Qx_cont, Ru_cont, delays[-1])
    A_open_nd = np.vstack((np.hstack((Ai,Bi)), 
                   np.hstack((np.zeros((nu,nx)),hold_factor*np.identity(nu))))) 
    B_open_nd = np.zeros((nx+nu,nu))
    A_list.append(A_open_nd)
    B_list.append(B_open_nd)
    # determine cost matrices
    Qi = np.block([[Qx, Sxu], [Sxu.T, Ru]])
    Ri = np.zeros((nu,nu))
    Q_list.append(Qi)
    R_list.append(Ri)

    return A_list, B_list, Q_list, R_list

def determine_iid_Markov_transition_matrix(ps: np.ndarray) -> np.ndarray:
    """Construct a Markov transition matrix for i.i.d. mode switching.

    Since the mode at each step is drawn independently, every row of the
    transition matrix is identical: [ps[0], ps[1], ..., 1 - sum(ps)].
    The last entry is the packet-loss probability.

    Parameters
    ----------
    ps : np.ndarray, shape (n_delay,)
        Probabilities of each delay mode. Must satisfy sum(ps) <= 1;
        the remaining probability 1 - sum(ps) is assigned to the
        packet-loss mode.

    Returns
    -------
    P_Markov : np.ndarray, shape (n_delay + 1, n_delay + 1)
        Markov chain transition probability matrix with identical rows.
    """
    ndelay = len(ps)
    # determine Markov chain transition matrix
    probabilities = np.append(ps,1-np.sum(ps))
    P_Markov = np.kron(probabilities, np.ones((ndelay+1,1)))

    return P_Markov