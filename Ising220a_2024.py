import numpy as np
from numba import njit
import matplotlib.pyplot as plt


@njit(parallel=True)
def energy(spins, h_field):
    en = 0

    for i in range(Nx):
        for j in range(Nx):
            up = spins[i, (j + 1) % Nx]
            down = spins[i, (j - 1) % Nx]
            left = spins[(i - 1) % Nx, j]
            right = spins[(i + 1) % Nx, j]
            neighs = up + down + left + right
            en -= J * spins[i, j] * neighs / 2 + h_field * spins[i, j]

    return en


@njit(parallel=True)
def monte_carlo(spins, kBT, h_field):

    for n in range(N):
        i = np.random.randint(Nx)
        j = np.random.randint(Nx)
        spins = flip(i, j, spins, kBT, h_field)
    return spins


# Try to flip spin
@njit(parallel=True)
def flip(i, j, spins, kBT, h_field):
    spinx = spins[i][j]
    up = spins[i][(j + 1) % Nx]
    down = spins[i][(j - 1) % Nx]
    left = spins[(i - 1) % Nx][j]
    right = spins[(i + 1) % Nx][j]
    neighs = up + down + left + right

    deltaE = 2 * spinx * (J * neighs + h_field)
    if (np.random.random() < np.exp(-deltaE / kBT)): 
        spins[i][j] = -spinx
    return spins

@njit
def compute_correlation_function(spins, max_r=None):
    """
    Compute correlation function c(r) = ⟨s_i s_j⟩ - ⟨s_i⟩⟨s_j⟩ as a function of distance r.
    
    Uses efficient algorithm: for each reference spin, compute correlations with all other spins
    at different distances, accounting for periodic boundary conditions.
    
    Note: Finite-size effects cause deviations from Onsager's exact solution:
    - Transition temperature shifts from kBTc = 2.269J due to finite system size
    - Transition appears smooth rather than sharp due to finite-size rounding
    
    Parameters:
    - spins: Nx×Nx array of spin values
    - max_r: maximum distance to compute (default: Nx//2 to avoid wrap-around issues)
    
    Returns:
    - r_values: array of distance values
    - c_r: array of correlation function values at each distance
    """
    if max_r is None:
        max_r = Nx // 2  # Use half the system size to avoid periodic boundary wrap-around
    
    # Compute average magnetization
    avg_m = np.mean(spins)
    
    # Initialize bins for each distance (use integer bins)
    max_bin = int(max_r) + 1
    sum_products = np.zeros(max_bin)
    count_pairs = np.zeros(max_bin, dtype=np.int64)
    
    # Compute correlations: for each reference spin, compute correlation with all other spins
    # This is O(N^2) per configuration
    for i1 in range(Nx):
        for j1 in range(Nx):
            s1 = spins[i1, j1]
            # Iterate over all other spins
            for i2 in range(Nx):
                for j2 in range(Nx):
                    # Compute distance with periodic boundary conditions (minimum image)
                    di = i2 - i1
                    dj = j2 - j1
                    # Apply periodic boundary conditions
                    if di > Nx // 2:
                        di = di - Nx
                    elif di < -Nx // 2:
                        di = di + Nx
                    if dj > Nx // 2:
                        dj = dj - Nx
                    elif dj < -Nx // 2:
                        dj = dj + Nx
                    
                    r = np.sqrt(di * di + dj * dj)
                    r_bin = int(r)
                    
                    if r_bin < max_bin and r_bin > 0:  # r_bin > 0 excludes self-correlation
                        s2 = spins[i2, j2]
                        sum_products[r_bin] += s1 * s2
                        count_pairs[r_bin] += 1
    
    # Compute c(r) = ⟨s_i s_j⟩ - ⟨s_i⟩⟨s_j⟩ for each distance bin
    r_values = np.arange(max_bin)
    c_r = np.zeros(max_bin)
    
    for r in range(max_bin):
        if count_pairs[r] > 0:
            avg_product = sum_products[r] / count_pairs[r]
            c_r[r] = avg_product - avg_m * avg_m
        else:
            c_r[r] = 0.0
    
    return r_values, c_r


def compute_susceptibility_from_finite_difference(h_values, avg_magnetizations, h_used=None):
    """
    Compute magnetic susceptibility using finite difference method.
    
    Uses central difference approximation:
    χ = d⟨m⟩/dh|_{h=0} ≈ (⟨m(h)⟩ - ⟨m(-h)⟩) / (2h)
    
    Parameters:
    - h_values: array of magnetic field values (should include symmetric pairs around 0)
    - avg_magnetizations: array of average magnetization values corresponding to h_values
    - h_used: specific h value(s) to use for finite difference (default: None, uses all positive h values)
    
    Returns:
    - chi: magnetic susceptibility (if h_used is None, returns average of all estimates)
    - If h_used is a single value, returns that estimate
    - If h_used is a list/array, returns array of estimates
    """
    h_values = np.array(h_values)
    avg_magnetizations = np.array(avg_magnetizations)
    
    if h_used is None:
        # Use all positive h values that have corresponding negative values
        positive_h = h_values[h_values > 0]
        chi_estimates = []
        
        for h_pos in positive_h:
            h_neg = -h_pos
            if h_neg in h_values:
                idx_pos = np.where(h_values == h_pos)[0][0]
                idx_neg = np.where(h_values == h_neg)[0][0]
                chi = (avg_magnetizations[idx_pos] - avg_magnetizations[idx_neg]) / (2 * h_pos)
                chi_estimates.append(chi)
        
        if len(chi_estimates) > 0:
            return np.mean(chi_estimates)
        else:
            raise ValueError("No symmetric h pairs found for finite difference calculation")
    
    else:
        # Use specified h value(s)
        h_used = np.array(h_used) if not isinstance(h_used, (int, float)) else np.array([h_used])
        chi_estimates = []
        
        for h_val in h_used:
            if h_val <= 0:
                raise ValueError("h_used must be positive")
            h_neg = -h_val
            if h_val not in h_values or h_neg not in h_values:
                raise ValueError(f"h = {h_val} or h = {h_neg} not found in h_values")
            
            idx_pos = np.where(h_values == h_val)[0][0]
            idx_neg = np.where(h_values == h_neg)[0][0]
            chi = (avg_magnetizations[idx_pos] - avg_magnetizations[idx_neg]) / (2 * h_val)
            chi_estimates.append(chi)
        
        if len(chi_estimates) == 1:
            return chi_estimates[0]
        else:
            return np.array(chi_estimates)


def compute_susceptibility_from_fluctuations(mag_trajectory, kBT):
    """
    Compute magnetic susceptibility from magnetization fluctuations.
    
    Uses the fluctuation-dissipation theorem:
    χ = Nβ⟨δm²⟩ = Nβ(⟨m²⟩ - ⟨m⟩²)
    
    where:
    - N is the number of spins
    - β = 1/(kBT) is the inverse temperature
    - ⟨m²⟩ is the average of squared magnetization
    - ⟨m⟩² is the square of average magnetization
    - ⟨δm²⟩ = ⟨m²⟩ - ⟨m⟩² is the variance of magnetization
    
    Parameters:
    - mag_trajectory: array of magnetization values per spin from simulation
    - kBT: temperature (in units of J/kB)
    
    Returns:
    - chi: magnetic susceptibility
    """
    # Compute averages
    avg_m = np.mean(mag_trajectory)
    avg_m_squared = np.mean(mag_trajectory ** 2)
    
    # Compute variance (fluctuations)
    delta_m_squared = avg_m_squared - avg_m ** 2
    
    # Compute susceptibility: χ = Nβ⟨δm²⟩
    beta = 1.0 / kBT
    chi = N * beta * delta_m_squared
    
    return chi


# @njit
def run_simulation(kBT, steps, orderedt0, return_configs=False, sample_interval=None, h_field=None):
    """
    Run a single Monte Carlo simulation and return magnetization trajectory.
    
    Note on finite-size effects: Results will differ from Onsager's exact solution
    (kBTc = 2.269J) due to:
    - Finite system size causing shift in apparent critical temperature
    - Finite-size rounding making transition appear smooth rather than sharp
    - Correlation length limited by system size L, preventing true critical behavior
    
    Parameters:
    - kBT: temperature (in units of J/kB)
    - steps: number of MC steps in production run
    - orderedt0: initial condition (True = ordered/all up, False = random)
    - return_configs: if True, also return sampled spin configurations
    - sample_interval: if return_configs=True, sample every N steps (default: 5)
    - h_field: external magnetic field (default: None, uses global h)
    
    Returns:
    - if return_configs=False: mag_trajectory (array of magnetization values)
    - if return_configs=True: (mag_trajectory, configs) where configs is list of spin arrays
    """
    # Use provided h_field or global h
    if h_field is None:
        h_field = h
    
    # Initialize spins
    if orderedt0:  ## ordered
        spins = np.zeros((Nx, Nx)) + 1
    else:  ## random
        spins = np.reshape(np.random.randint(0, 2, N) * 2 - 1, (Nx, Nx))

    # Production run - pre-allocate array instead of list
    mag_trajectory = np.zeros(steps)
    configs = []
    
    if return_configs and sample_interval is None:
        sample_interval = 5  # Default sampling interval
    
    for step in range(steps):
        spins = monte_carlo(spins, kBT, h_field)
        mag = np.sum(spins) / N  # magnetization per spin
        mag_trajectory[step] = mag
        
        # Sample configurations if requested
        if return_configs and (step % sample_interval == 0):
            configs.append(spins.copy())  # Store a copy of the configuration
    
    if return_configs:
        return mag_trajectory, configs
    else:
        return mag_trajectory


Nx = 100  ## number of xgrid, equals to ygrid
N = Nx * Nx  ## total number of spins
J = 1.0  ## exchange coupling
h = 0.0  ## external field
kBT = 2.1

# Flag for initial condition
# 1- ordered (all up) 0-random
# orderedt0 = 0

# # Initial condition
# if orderedt0:  ## ordered
#     spins = np.zeros((Nx, Nx)) + 1
# else:  ## random
#     spins = np.reshape(np.random.randint(0, 2, N) * 2 - 1, (Nx, Nx))

# steps = 1000
# stat = 10

# imflag = 1

# if imflag:
#     fig, ax = plt.subplots(1, 1, figsize=(5, 5))
#     ax.set_aspect("equal")
#     ax.set_xlim(-0.5, Nx - 0.5)
#     ax.set_ylim(-0.5, Nx - 0.5)
#     plt.setp(ax, xticks=[], yticks=[])
#     img = ax.imshow(spins, cmap="winter", interpolation="None")
#     plt.draw()

# avmag = []
# aven = []

# print("Step m <m> E <E>")


# with open("result.dat", "w") as f:
#     for step in range(steps):
#         spins = monte_carlo(spins, kBT)
#         if step % stat == 0:
#             mag = np.sum(spins)
#             avmag.append(mag)
#             en = energy(spins)
#             aven.append(en)
#             print(
#                 step,
#                 mag / N,
#                 np.mean(avmag) / N,
#                 en / N,
#                 np.mean(aven) / N,
#                 np.var(aven) / N,
#             )
#             f.write(
#                 "%d\t%5.5f\t%5.5f\t%5.5f\t%5.5f\t%5.5f\n"
#                 % (
#                     step,
#                     mag / N,
#                     np.mean(avmag) / N,
#                     en / N,
#                     np.mean(aven) / N,
#                     np.var(aven) / N,
#                 )
#             )
#             if imflag:
#                 img.set_data(spins)
#                 fig.canvas.draw()
#                 plt.pause(0.05)
#         if step == steps - 1:
#             plt.pause(10)
