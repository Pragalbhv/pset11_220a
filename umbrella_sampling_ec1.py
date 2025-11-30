"""
Umbrella Sampling for EC1: 20×20 Ising Model with h/J = 0.1

This module implements umbrella sampling to compute the Helmholtz free energy
A(M) = -kBT ln P(M) for a 20×20 Ising magnet, where M is the net magnetization.

The method uses a bias potential of the form:
    U_B(M) = (k/2)(M - M0)^2

Multiple windows with different M0 values are used to sample the full range
of M values. The biased probability distributions are then reweighted to
reconstruct the unbiased free energy A(M).

Reference: Chapter 5.5 of "Statistical Mechanics and Stochastic Thermodynamics"
"""

import numpy as np
from numba import njit
import warnings
warnings.filterwarnings('ignore')

# System size for EC1: 20×20
EC1_Nx = 20
EC1_N = EC1_Nx * EC1_Nx
J = 1.0  # Exchange coupling


@njit
def compute_magnetization_20x20(spins):
    """Compute net magnetization M = sum of all spins"""
    return np.sum(spins)


@njit
def energy_umbrella_20x20(spins, h_field):
    """Energy function for umbrella sampling (20×20 system)"""
    en = 0
    for i in range(EC1_Nx):
        for j in range(EC1_Nx):
            up = spins[i, (j + 1) % EC1_Nx]
            down = spins[i, (j - 1) % EC1_Nx]
            left = spins[(i - 1) % EC1_Nx, j]
            right = spins[(i + 1) % EC1_Nx, j]
            neighs = up + down + left + right
            en -= J * spins[i, j] * neighs / 2 + h_field * spins[i, j]
    return en


@njit
def bias_potential(M, M0, k):
    """Bias potential: U_B(M) = (k/2)(M - M0)^2"""
    return 0.5 * k * (M - M0) ** 2


@njit
def flip_with_bias_20x20(i, j, spins, kBT, h_field, M0, k):
    """Try to flip spin with bias potential included"""
    spinx = spins[i][j]
    up = spins[i][(j + 1) % EC1_Nx]
    down = spins[i][(j - 1) % EC1_Nx]
    left = spins[(i - 1) % EC1_Nx][j]
    right = spins[(i + 1) % EC1_Nx][j]
    neighs = up + down + left + right

    # Energy change from spin flip
    deltaE_spin = 2 * spinx * (J * neighs + h_field)
    
    # Magnetization change: M_new = M_old - 2*spinx
    M_old = compute_magnetization_20x20(spins)
    deltaM = -2 * spinx
    
    # Bias potential change
    U_B_old = bias_potential(M_old, M0, k)
    U_B_new = bias_potential(M_old + deltaM, M0, k)
    deltaU_B = U_B_new - U_B_old
    
    # Total energy change
    deltaE = deltaE_spin + deltaU_B
    
    if np.random.random() < np.exp(-deltaE / kBT):
        spins[i][j] = -spinx
    return spins


@njit
def monte_carlo_umbrella_20x20(spins, kBT, h_field, M0, k):
    """Monte Carlo sweep with umbrella sampling bias"""
    for n in range(EC1_N):
        i = np.random.randint(EC1_Nx)
        j = np.random.randint(EC1_Nx)
        spins = flip_with_bias_20x20(i, j, spins, kBT, h_field, M0, k)
    return spins


def run_umbrella_window_20x20(kBT, h_field, M0, k, n_equil, n_prod, initial_spins=None):
    """
    Run umbrella sampling in a single window
    
    Parameters:
    - kBT: temperature
    - h_field: external magnetic field
    - M0: center of bias potential
    - k: stiffness of bias potential
    - n_equil: equilibration steps
    - n_prod: production steps
    - initial_spins: initial configuration (None for random)
    
    Returns:
    - M_trajectory: array of magnetization values
    - histogram: histogram of M values
    - bins: bin edges for histogram
    - final_spins: final spin configuration
    """
    # Initialize spins
    if initial_spins is None:
        # Try to initialize near M0
        target_m = int(np.clip(M0, -EC1_N, EC1_N))
        n_up = (EC1_N + target_m) // 2
        n_up = max(0, min(EC1_N, n_up))
        spins = np.ones((EC1_Nx, EC1_Nx), dtype=np.int64)
        # Randomly flip spins to get closer to target
        n_flips = (EC1_N - n_up)
        if n_flips > 0:
            all_indices = np.arange(EC1_N)
            np.random.shuffle(all_indices)
            for idx in all_indices[:n_flips]:
                i, j = idx // EC1_Nx, idx % EC1_Nx
                spins[i, j] = -1
    else:
        spins = initial_spins.copy()
    
    # Equilibration
    for step in range(n_equil):
        spins = monte_carlo_umbrella_20x20(spins, kBT, h_field, M0, k)
    
    # Production run
    M_trajectory = np.zeros(n_prod)
    for step in range(n_prod):
        spins = monte_carlo_umbrella_20x20(spins, kBT, h_field, M0, k)
        M_trajectory[step] = compute_magnetization_20x20(spins)
    
    # Create histogram
    bins = np.arange(-EC1_N - 0.5, EC1_N + 1.5, 1.0)
    histogram, _ = np.histogram(M_trajectory, bins=bins)
    
    # Normalize to get probability
    histogram = histogram.astype(float) / n_prod
    
    return M_trajectory, histogram, bins, spins


def reconstruct_free_energy(histograms, bins_list, M0_values, k, kBT):
    """
    Reconstruct free energy A(M) from multiple umbrella sampling windows
    
    Uses naive method: reweight each window and combine by averaging in overlap regions
    
    Parameters:
    - histograms: list of histograms for each window
    - bins_list: list of bin arrays for each window
    - M0_values: array of M0 values for each window
    - k: bias stiffness parameter
    - kBT: temperature
    
    Returns:
    - M_values: combined M values
    - A_M: reconstructed free energy A(M)
    """
    n_windows = len(histograms)
    all_M_centers = []
    all_A_reweighted = []
    
    # Process each window
    for i, (histogram, bins) in enumerate(zip(histograms, bins_list)):
        M_centers = 0.5 * (bins[:-1] + bins[1:])
        M0 = M0_values[i]
        
        # Compute biased free energy: A_B(M) = -kBT ln P_B(M)
        nonzero_mask = histogram > 0
        A_B = np.full_like(M_centers, np.inf)
        A_B[nonzero_mask] = -kBT * np.log(histogram[nonzero_mask])
        
        # Reweight: A(M) = A_B(M) + U_B(M) - constant
        U_B = 0.5 * k * (M_centers - M0) ** 2
        A_reweighted = A_B + U_B
        
        # Remove infinite values
        finite_mask = np.isfinite(A_reweighted)
        if np.sum(finite_mask) > 0:
            # Normalize by setting minimum to 0
            A_min = np.min(A_reweighted[finite_mask])
            A_reweighted[finite_mask] -= A_min
            
            all_M_centers.append(M_centers[finite_mask])
            all_A_reweighted.append(A_reweighted[finite_mask])
    
    # Combine windows by averaging in overlap regions
    if len(all_M_centers) == 0:
        return np.array([]), np.array([])
    
    # Find range of M values
    all_M = np.concatenate(all_M_centers)
    M_min, M_max = int(np.min(all_M)), int(np.max(all_M))
    
    # Create fine grid
    M_grid = np.arange(M_min, M_max + 1)
    A_combined = np.full_like(M_grid, np.nan, dtype=float)
    weights = np.zeros_like(M_grid, dtype=float)
    
    # For each M in grid, average over all windows that have data there
    for M_val in M_grid:
        A_values = []
        for M_centers, A_reweighted in zip(all_M_centers, all_A_reweighted):
            # Find closest M value in this window
            close_mask = np.abs(M_centers - M_val) < 1.0
            if np.sum(close_mask) > 0:
                idx_closest = np.argmin(np.abs(M_centers - M_val))
                if np.abs(M_centers[idx_closest] - M_val) < 1.0:
                    A_values.append(A_reweighted[idx_closest])
        
        if len(A_values) > 0:
            # Average over windows
            A_combined[M_val - M_min] = np.mean(A_values)
            weights[M_val - M_min] = len(A_values)
    
    # Remove NaN values
    valid_mask = ~np.isnan(A_combined)
    M_final = M_grid[valid_mask]
    A_final = A_combined[valid_mask]
    
    # Shift so minimum is at 0
    if len(A_final) > 0:
        A_final -= np.min(A_final)
    
    return M_final, A_final


def run_umbrella_sampling_ec1(kBT, h_field, M0_values, k, n_equil=5000, n_prod=50000):
    """
    Run full umbrella sampling calculation for EC1
    
    Parameters:
    - kBT: temperature
    - h_field: external magnetic field
    - M0_values: array of M0 values for different windows
    - k: stiffness parameter
    - n_equil: equilibration steps per window
    - n_prod: production steps per window
    
    Returns:
    - all_histograms: list of histograms for each window
    - all_bins: list of bin arrays
    - all_M_centers: list of M center arrays (for plotting individual windows)
    - M_combined: combined M values
    - A_combined: combined free energy
    """
    n_windows = len(M0_values)
    all_histograms = []
    all_bins = []
    
    print(f"Running umbrella sampling with {n_windows} windows...")
    print(f"Temperature: {kBT:.3f}, h/J: {h_field:.3f}")
    print(f"Equilibration: {n_equil} steps, Production: {n_prod} steps")
    
    initial_spins = None
    for i, M0 in enumerate(M0_values):
        print(f"  Window {i+1}/{n_windows}: M0 = {M0:.1f}", end=" ... ")
        
        M_traj, histogram, bins, final_spins = run_umbrella_window_20x20(
            kBT, h_field, M0, k, n_equil, n_prod, initial_spins
        )
        
        # Use final configuration as initial for next window if close enough
        if i < n_windows - 1:
            M_final = compute_magnetization_20x20(final_spins)
            M_next = M0_values[i+1]
            if abs(M_final - M_next) < abs(M_final - M0):
                initial_spins = final_spins
            else:
                initial_spins = None
        else:
            initial_spins = None
        
        all_histograms.append(histogram)
        all_bins.append(bins)
        
        M_mean = np.mean(M_traj)
        M_std = np.std(M_traj)
        print(f"M_mean = {M_mean:.1f}, M_std = {M_std:.1f}")
    
    # Reconstruct free energy
    print("  Reconstructing free energy...")
    M_combined, A_combined = reconstruct_free_energy(
        all_histograms, all_bins, M0_values, k, kBT
    )
    
    # Also compute M_centers for each window for plotting
    all_M_centers = []
    for histogram, bins in zip(all_histograms, all_bins):
        M_centers = 0.5 * (bins[:-1] + bins[1:])
        all_M_centers.append(M_centers)
    
    print(f"  Done! Reconstructed A(M) with {len(M_combined)} points")
    
    return all_histograms, all_bins, all_M_centers, M_combined, A_combined

