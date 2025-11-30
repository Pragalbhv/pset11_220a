"""
Umbrella Sampling for Ising Model - EC 1

This module implements umbrella sampling to compute the Helmholtz free energy
A(M) = -kBT ln P(M) for a 20×20 Ising magnet, where M is the net magnetization.

The method uses a bias potential of the form:
    U_B(M) = (k/2)(M - M0)^2

Multiple windows with different M0 values are used to sample the full range
of M values. The biased probability distributions are then reweighted to
reconstruct the unbiased free energy A(M).

Reference: Chapter 5.5 of "Statistical Mechanics and Stochastic Thermodynamics"

Usage:
    python umbrella_sampling.py
    
    This will run umbrella sampling at two temperatures (one above and one below Tc)
    with h/J = 0.1, and generate plots of the probability distributions and
    reconstructed free energy.
"""

import numpy as np
from numba import njit
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
import warnings
warnings.filterwarnings('ignore')

# For EC 1, we need 20×20 system
UMBRELLA_Nx = 20
UMBRELLA_N = UMBRELLA_Nx * UMBRELLA_Nx
J = 1.0  # Exchange coupling


@njit
def compute_magnetization(spins):
    """Compute net magnetization M = sum of all spins"""
    return np.sum(spins)


@njit
def energy_umbrella(spins, h_field):
    """Energy function for umbrella sampling (20×20 system)"""
    en = 0
    for i in range(UMBRELLA_Nx):
        for j in range(UMBRELLA_Nx):
            up = spins[i, (j + 1) % UMBRELLA_Nx]
            down = spins[i, (j - 1) % UMBRELLA_Nx]
            left = spins[(i - 1) % UMBRELLA_Nx, j]
            right = spins[(i + 1) % UMBRELLA_Nx, j]
            neighs = up + down + left + right
            en -= J * spins[i, j] * neighs / 2 + h_field * spins[i, j]
    return en


@njit
def bias_potential(M, M0, k):
    """Bias potential: U_B(M) = (k/2)(M - M0)^2"""
    return 0.5 * k * (M - M0) ** 2


@njit
def energy_with_bias(spins, h_field, M0, k):
    """Total energy including bias potential"""
    E = energy_umbrella(spins, h_field)
    M = compute_magnetization(spins)
    U_B = bias_potential(M, M0, k)
    return E + U_B


@njit
def flip_with_bias(i, j, spins, kBT, h_field, M0, k):
    """Try to flip spin with bias potential included"""
    spinx = spins[i][j]
    up = spins[i][(j + 1) % UMBRELLA_Nx]
    down = spins[i][(j - 1) % UMBRELLA_Nx]
    left = spins[(i - 1) % UMBRELLA_Nx][j]
    right = spins[(i + 1) % UMBRELLA_Nx][j]
    neighs = up + down + left + right

    # Energy change from spin flip
    deltaE_spin = 2 * spinx * (J * neighs + h_field)
    
    # Magnetization change: M_new = M_old - 2*spinx
    M_old = compute_magnetization(spins)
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
def monte_carlo_umbrella(spins, kBT, h_field, M0, k):
    """Monte Carlo step with umbrella sampling bias"""
    for n in range(UMBRELLA_N):
        i = np.random.randint(UMBRELLA_Nx)
        j = np.random.randint(UMBRELLA_Nx)
        spins = flip_with_bias(i, j, spins, kBT, h_field, M0, k)
    return spins


def run_umbrella_window(kBT, h_field, M0, k, n_prod, initial_spins=None):
    """
    Run umbrella sampling in a single window
    
    Parameters:
    - kBT: temperature
    - h_field: external magnetic field
    - M0: center of bias potential
    - k: stiffness of bias potential
    - n_prod: production steps
    - initial_spins: initial configuration (None for random)
    
    Returns:
    - M_trajectory: array of magnetization values
    - histogram: histogram of M values
    - bins: bin edges for histogram
    - final_spins: final spin configuration (for use as initial in next window)
    """
    # Initialize spins (outside numba function for flexibility)
    if initial_spins is None:
        # Start near M0 if possible, otherwise random
        if abs(M0) > UMBRELLA_N * 0.5:
            # Random initialization
            spins = np.reshape(np.random.randint(0, 2, UMBRELLA_N) * 2 - 1, 
                             (UMBRELLA_Nx, UMBRELLA_Nx))
        else:
            # Try to initialize near M0
            target_m = int(np.clip(M0, -UMBRELLA_N, UMBRELLA_N))
            n_up = (UMBRELLA_N + target_m) // 2
            n_up = max(0, min(UMBRELLA_N, n_up))
            spins = np.ones((UMBRELLA_Nx, UMBRELLA_Nx), dtype=np.int64)
            # Randomly flip spins to get closer to target
            n_flips = (UMBRELLA_N - n_up)
            if n_flips > 0:
                # Create list of all indices and shuffle
                all_indices = np.arange(UMBRELLA_N)
                np.random.shuffle(all_indices)
                for idx in all_indices[:n_flips]:
                    i, j = idx // UMBRELLA_Nx, idx % UMBRELLA_Nx
                    spins[i, j] = -1
    else:
        spins = initial_spins.copy()
    
    # Production run (no equilibration)
    M_trajectory = np.zeros(n_prod)
    for step in range(n_prod):
        spins = monte_carlo_umbrella(spins, kBT, h_field, M0, k)
        M_trajectory[step] = compute_magnetization(spins)
    
    # Create histogram
    # M ranges from -N to +N, so we use bins covering this range
    bins = np.arange(-UMBRELLA_N - 0.5, UMBRELLA_N + 1.5, 1.0)
    histogram, _ = np.histogram(M_trajectory, bins=bins)
    
    # Normalize to get probability
    histogram = histogram.astype(float) / n_prod
    
    return M_trajectory, histogram, bins, spins


def compute_free_energy_from_histogram(histogram, bins, kBT, M0, k):
    """
    Compute biased free energy A_B(M) from histogram
    
    A_B(M) = -kBT ln P_B(M)
    where P_B(M) is the biased probability distribution
    """
    # Find non-zero bins
    nonzero_mask = histogram > 0
    M_centers = 0.5 * (bins[:-1] + bins[1:])
    
    # Compute biased free energy
    A_B = np.full_like(M_centers, np.inf)
    A_B[nonzero_mask] = -kBT * np.log(histogram[nonzero_mask])
    
    return M_centers, A_B


def reweight_free_energy(M_centers, A_B, M0, k, kBT):
    """
    Reweight biased free energy to get unbiased free energy
    
    A(M) = A_B(M) + U_B(M) - ΔA
    where ΔA is a normalization constant
    """
    # Compute bias potential
    U_B = 0.5 * k * (M_centers - M0) ** 2
    
    # Reweighted free energy (without normalization constant)
    A_reweighted = A_B + U_B
    
    # Remove infinite values
    finite_mask = np.isfinite(A_reweighted)
    if np.sum(finite_mask) == 0:
        return M_centers, A_reweighted, np.nan
    
    # Find minimum for normalization (set minimum to 0)
    A_min = np.min(A_reweighted[finite_mask])
    A_reweighted[finite_mask] -= A_min
    
    return M_centers, A_reweighted, A_min


def combine_windows(all_M_centers, all_A_reweighted, overlap_threshold=0.1):
    """
    Combine free energy profiles from multiple windows
    
    Uses simple averaging in overlap regions
    """
    # Find the range of M values covered
    all_M = []
    for M, A in zip(all_M_centers, all_A_reweighted):
        finite_mask = np.isfinite(A)
        all_M.extend(M[finite_mask])
    all_M = np.array(all_M)
    if len(all_M) == 0:
        return np.array([]), np.array([])
    
    M_min, M_max = np.min(all_M), np.max(all_M)
    
    # Create fine grid
    M_grid = np.arange(int(M_min), int(M_max) + 1)
    A_combined = np.full_like(M_grid, np.nan, dtype=float)
    weights = np.zeros_like(M_grid, dtype=float)
    
    # For each M in grid, average over all windows that have data there
    for M_val in M_grid:
        A_values = []
        for M_centers, A_reweighted in zip(all_M_centers, all_A_reweighted):
            # Find closest M value in this window
            finite_mask = np.isfinite(A_reweighted)
            if np.sum(finite_mask) == 0:
                continue
            
            M_finite = M_centers[finite_mask]
            A_finite = A_reweighted[finite_mask]
            
            # Find M values within 1 unit
            close_mask = np.abs(M_finite - M_val) < 1.0
            if np.sum(close_mask) > 0:
                # Use closest value
                idx_closest = np.argmin(np.abs(M_finite - M_val))
                if np.abs(M_finite[idx_closest] - M_val) < 1.0:
                    A_values.append(A_finite[idx_closest])
        
        if len(A_values) > 0:
            # Average over windows
            A_combined[M_val - int(M_min)] = np.mean(A_values)
            weights[M_val - int(M_min)] = len(A_values)
    
    # Remove NaN values
    valid_mask = ~np.isnan(A_combined)
    M_final = M_grid[valid_mask]
    A_final = A_combined[valid_mask]
    
    # Shift so minimum is at 0
    if len(A_final) > 0:
        A_final -= np.min(A_final)
    
    return M_final, A_final


def run_umbrella_sampling(kBT, h_field, M0_values, k, n_equil=5000, n_prod=50000):
    """
    Run full umbrella sampling calculation
    
    Parameters:
    - kBT: temperature
    - h_field: external magnetic field (h/J)
    - M0_values: array of M0 values for different windows
    - k: stiffness parameter
    - n_equil: equilibration steps per window
    - n_prod: production steps per window
    
    Returns:
    - all_histograms: list of histograms for each window
    - all_bins: list of bin arrays
    - all_M_centers: list of M center arrays
    - all_A_reweighted: list of reweighted free energy arrays
    - M_combined: combined M values
    - A_combined: combined free energy
    """
    n_windows = len(M0_values)
    all_histograms = []
    all_bins = []
    all_M_centers = []
    all_A_reweighted = []
    
    print(f"Running umbrella sampling with {n_windows} windows...")
    print(f"Temperature: {kBT:.3f}, h/J: {h_field:.3f}")
    print(f"Equilibration: {n_equil} steps, Production: {n_prod} steps")
    
    initial_spins = None
    for i, M0 in enumerate(M0_values):
        print(f"  Window {i+1}/{n_windows}: M0 = {M0:.1f}")
        M_traj, histogram, bins, final_spins = run_umbrella_window(
            kBT, h_field, M0, k, n_equil, n_prod, initial_spins
        )
        
        # Use final configuration as initial for next window (if close enough)
        if i < n_windows - 1:
            M_final = compute_magnetization(final_spins)
            M_next = M0_values[i+1]
            # Use previous config if it's closer to next M0 than a fresh start would be
            if abs(M_final - M_next) < abs(M_final - M0):
                initial_spins = final_spins
            else:
                initial_spins = None
        else:
            initial_spins = None
        
        all_histograms.append(histogram)
        all_bins.append(bins)
        
        # Compute free energy
        M_centers, A_B = compute_free_energy_from_histogram(histogram, bins, kBT, M0, k)
        M_centers, A_reweighted, _ = reweight_free_energy(M_centers, A_B, M0, k, kBT)
        
        all_M_centers.append(M_centers)
        all_A_reweighted.append(A_reweighted)
    
    # Combine windows
    print("  Combining windows...")
    M_combined, A_combined = combine_windows(all_M_centers, all_A_reweighted)
    
    return (all_histograms, all_bins, all_M_centers, all_A_reweighted, 
            M_combined, A_combined)


def plot_umbrella_results(all_histograms, all_bins, all_M_centers, all_A_reweighted,
                         M_combined, A_combined, M0_values, kBT, h_field, save_prefix=""):
    """
    Plot umbrella sampling results
    """
    n_windows = len(all_histograms)
    
    # Create figure with subplots
    fig = plt.figure(figsize=(16, 10))
    
    # Plot 1: Probability distributions in each window
    ax1 = plt.subplot(2, 2, 1)
    colors = plt.cm.viridis(np.linspace(0, 1, n_windows))
    for i, (histogram, bins) in enumerate(zip(all_histograms, all_bins)):
        M_centers = 0.5 * (bins[:-1] + bins[1:])
        nonzero_mask = histogram > 0
        ax1.plot(M_centers[nonzero_mask], histogram[nonzero_mask], 
                'o-', label=f'Window {i+1} (M₀={M0_values[i]:.0f})', 
                color=colors[i], markersize=3, linewidth=1.5)
    ax1.set_xlabel('Magnetization M', fontsize=12)
    ax1.set_ylabel('Probability P(M)', fontsize=12)
    ax1.set_title(f'Probability Distributions in Each Window\nT = {kBT:.3f}, h/J = {h_field:.3f}', 
                  fontsize=13)
    ax1.set_yscale('log')
    ax1.legend(fontsize=9, ncol=2)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Reweighted free energy from each window
    ax2 = plt.subplot(2, 2, 2)
    for i, (M_centers, A_reweighted) in enumerate(zip(all_M_centers, all_A_reweighted)):
        finite_mask = np.isfinite(A_reweighted)
        if np.sum(finite_mask) > 0:
            ax2.plot(M_centers[finite_mask], A_reweighted[finite_mask], 
                    'o-', label=f'Window {i+1}', color=colors[i], 
                    markersize=3, linewidth=1.5, alpha=0.7)
    ax2.set_xlabel('Magnetization M', fontsize=12)
    ax2.set_ylabel('A(M) / (kBT)', fontsize=12)
    ax2.set_title('Reweighted Free Energy from Each Window', fontsize=13)
    ax2.legend(fontsize=9, ncol=2)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Combined free energy
    ax3 = plt.subplot(2, 2, 3)
    if len(M_combined) > 0:
        ax3.plot(M_combined, A_combined, 'o-', color='darkblue', 
                markersize=4, linewidth=2, label='Combined A(M)')
        ax3.set_xlabel('Magnetization M', fontsize=12)
        ax3.set_ylabel('A(M) / (kBT)', fontsize=12)
        ax3.set_title('Reconstructed Helmholtz Free Energy A(M)', fontsize=13)
        ax3.legend(fontsize=11)
        ax3.grid(True, alpha=0.3)
    else:
        ax3.text(0.5, 0.5, 'No valid data', ha='center', va='center', 
                transform=ax3.transAxes, fontsize=14)
    
    # Plot 4: All windows overlaid with combined result
    ax4 = plt.subplot(2, 2, 4)
    for i, (M_centers, A_reweighted) in enumerate(zip(all_M_centers, all_A_reweighted)):
        finite_mask = np.isfinite(A_reweighted)
        if np.sum(finite_mask) > 0:
            ax4.plot(M_centers[finite_mask], A_reweighted[finite_mask], 
                    'o-', color=colors[i], markersize=2, linewidth=1, 
                    alpha=0.4, label=f'Window {i+1}' if i < 3 else '')
    if len(M_combined) > 0:
        ax4.plot(M_combined, A_combined, 'o-', color='red', 
                markersize=5, linewidth=2.5, label='Combined A(M)')
    ax4.set_xlabel('Magnetization M', fontsize=12)
    ax4.set_ylabel('A(M) / (kBT)', fontsize=12)
    ax4.set_title('All Windows + Combined Result', fontsize=13)
    ax4.legend(fontsize=10)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_prefix:
        filename = f'{save_prefix}_umbrella_T{kBT:.2f}_h{h_field:.2f}.png'
        plt.savefig(filename, dpi=300, bbox_inches='tight')
        print(f"Saved plot to {filename}")
    
    plt.show()


if __name__ == "__main__":
    # Parameters for EC 1
    # 20×20 system
    # h/J = 0.1
    # Two temperatures: one above Tc, one below Tc
    # Tc ≈ 2.269 J/kB
    
    h_field = 0.1  # h/J = 0.1
    
    # Temperature below Tc
    T_below = 1.8
    # Temperature above Tc  
    T_above = 3.0
    
    # Umbrella sampling parameters
    # M ranges from -400 to +400 for 20×20 system
    # We'll use windows covering this range with good overlap
    # For below Tc with h>0, we expect peaks shifted toward positive M
    # For above Tc, we expect peak near small positive M (due to h>0)
    # Use overlapping windows to ensure good coverage
    M_range_below = np.arange(-350, 401, 50)  # Windows every 50 units, covering full range
    M_range_above = np.arange(-150, 251, 40)  # Smaller range for above Tc (peak near small positive M)
    k = 0.02  # Stiffness parameter (larger = tighter constraint around M0)
    
    n_equil = 5000   # Equilibration steps
    n_prod = 50000   # Production steps
    
    # Run for temperature below Tc
    print("=" * 60)
    print("TEMPERATURE BELOW Tc")
    print("=" * 60)
    results_below = run_umbrella_sampling(
        T_below, h_field, M_range_below, k, n_equil, n_prod
    )
    plot_umbrella_results(*results_below, M_range_below, T_below, h_field, 
                         save_prefix="EC1_below_Tc")
    
    # Run for temperature above Tc
    print("\n" + "=" * 60)
    print("TEMPERATURE ABOVE Tc")
    print("=" * 60)
    results_above = run_umbrella_sampling(
        T_above, h_field, M_range_above, k, n_equil, n_prod
    )
    plot_umbrella_results(*results_above, M_range_above, T_above, h_field, 
                         save_prefix="EC1_above_Tc")

