'''
This script contains the parameters for the balancing humanoid robot model of [1] and the function to produce its inverted pendulum dynamics 

Reference:
[1] S. Kajita, F. Kanehiro, K. Kaneko, K. Fujiwara, K. Harada, K. Yokoi, and H. Hirukawa, “Biped walking pattern generation
by using preview control of zero-moment point,” in 2003 IEEE international conference on robotics and automation (Cat. No.
03CH37422), vol. 2. IEEE, 2003, pp. 1620–1626.
'''
import numpy as np

def lipm_continuous_dynamics(g: float = 9.81, z_c: float = 0.8) -> tuple[np.ndarray, np.ndarray]:
    """
    Linear Inverted Pendulum Model (LIPM) for humanoid balancing according to [1].
    2-state LIPM: state = [x, x_dot], input = p_x (zero moment point location on the floor).

    Returns:
        A: np.ndarray, shape (2, 2) 
            state matrix
        B: np.ndarray, shape (2, 1) 
            input matrix
    """
    omega_sq = g / z_c
    A = np.array([
        [0.0, 1.0],
        [omega_sq, 0.0]
    ])
    B = np.array([
        [0.0],
        [-omega_sq]
    ])
    return A, B

# Parameters
TMAX = 4.0            # Simulation duration [s]
G_GRAVITY = 9.81
Z_C = 0.5            # Center of Mass height [m]
X0_DIST = 0.2        # Initial x disturbance [m]
Y0_DIST = 0.1        # Initial y disturbance [m]
PLOSS = 0.05          # Loss probability
NRUNS = 1000    # Number of Monte Carlo Simulation
use_forward_pred_avg_ctrl = True  # use forward prediction for avg delay controller

# LQR weights
Qx = np.diag([50.0, 5.0])   # Penalize position error, velocity error
Ru = np.array([[0.1]])       # Input cost

# LIPM model
A, B = lipm_continuous_dynamics(G_GRAVITY, Z_C)
nx, nu = B.shape

# Initial conditions
x0 = np.array([[X0_DIST],[0]])
y0 = np.array([[Y0_DIST],[0]])
u0 = np.array([[0]])
z0_x = np.r_[x0, u0]
z0_y = np.r_[y0, u0]

# Simulation settings
seed_sim = 45208
init_Markov_chain = 0
