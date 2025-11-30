"""
Run umbrella sampling calculations for EC1 problem.

Computes Helmholtz free energy A(M) for 20×20 Ising magnet with h/J = 0.1
at two temperatures: one above Tc and one below Tc.
"""

import numpy as np
import matplotlib.pyplot as plt
from umbrella_sampling import run_umbrella_window, reconstruct_free_energy
from Ising220a_2024 import Nx, N, J

# Set system size to 20×20 for this problem
# Note: We'll need to temporarily modify Nx in Ising220a_2024 or work around it
# For now, we'll import and use the functions, but set Nx=20 locally

# Critical temperature
Tc = 2.269

# Parameters for EC1
Nx_local = 20
N_local = Nx_local * Nx_local
h_over_J = 0.1
h_field = h_over_J * J

# Temperatures: one below Tc, one above Tc
T_below = 1.8  # Below Tc
T_above = 2.5  # Above Tc

# Umbrella sampling parameters
k_bias = 0.01  # Bias stiffness (adjust to ensure good overlap)
n_windows = 15  # Number of windows
steps_per_window = 10000  # MC steps per window
equilibration_steps = 5000  # Equilibration steps

# Window centers: cover range from -N to +N
M0_values = np.linspace(-N_local * 0.7, N_local * 0.7, n_windows)

print(f"Running umbrella sampling for 20×20 Ising model")
print(f"h/J = {h_over_J}")
print(f"Number of windows: {n_windows}")
print(f"Window centers: {M0_values}")
print(f"Bias stiffness k = {k_bias}")
print()


def run_umbrella_for_temperature(kBT, temperature_name):
    """
    Run umbrella sampling for a given temperature.
    
    Parameters:
    - kBT: temperature
    - temperature_name: string for labeling
    
    Returns:
    - A_M: reconstructed free energy
    - M_values: M values
    - histograms: list of histograms for each window
    - M_centers_list: list of M_centers for each window
    """
    print(f"Running {temperature_name} (T = {kBT:.3f})...")
    
    histograms = []
    M_centers_list = []
    
    # Run simulations for each window
    for i, M0 in enumerate(M0_values):
        print(f"  Window {i+1}/{n_windows}: M0 = {M0:.1f}", end=" ... ")
        
        # Determine initial condition based on M0
        if M0 > 0:
            initial_condition = 'ordered'  # Start with all up
        else:
            initial_condition = 'random'
        
        hist, M_centers, M_traj = run_umbrella_window(
            kBT, h_field, k_bias, M0, steps_per_window, 
            equilibration_steps, initial_condition=initial_condition
        )
        
        histograms.append(hist)
        M_centers_list.append(M_centers)
        
        # Print some statistics
        M_mean = np.mean(M_traj)
        M_std = np.std(M_traj)
        print(f"M_mean = {M_mean:.1f}, M_std = {M_std:.1f}")
    
    # Reconstruct free energy
    print(f"  Reconstructing free energy...")
    A_M, M_values, window_A, delta_A = reconstruct_free_energy(
        histograms, M_centers_list, M0_values, k_bias, kBT, method='naive'
    )
    
    print(f"  Done! Reconstructed A(M) with {len(M_values)} points")
    print()
    
    return A_M, M_values, histograms, M_centers_list, window_A, delta_A


# Run for both temperatures
print("=" * 60)
A_M_below, M_values_below, hist_below, M_centers_below, window_A_below, delta_A_below = \
    run_umbrella_for_temperature(T_below, "Below Tc")

print("=" * 60)
A_M_above, M_values_above, hist_above, M_centers_above, window_A_above, delta_A_above = \
    run_umbrella_for_temperature(T_above, "Above Tc")

# Create plots
print("Generating plots...")

# Plot 1: Probability distributions for each window (Below Tc)
fig1, ax1 = plt.subplots(figsize=(12, 8))
for i, (hist, M_centers) in enumerate(zip(hist_below, M_centers_below)):
    # Only plot where histogram is non-zero
    mask = hist > 1e-6
    ax1.plot(M_centers[mask], hist[mask], 'o-', markersize=3, 
             label=f'Window {i+1} (M₀={M0_values[i]:.0f})', alpha=0.7)
ax1.set_xlabel('Magnetization M', fontsize=12)
ax1.set_ylabel('Probability P_B(M)', fontsize=12)
ax1.set_title(f'Umbrella Sampling: Probability Distributions (T = {T_below:.2f} < T_c)', 
              fontsize=14)
ax1.set_yscale('log')
ax1.legend(ncol=3, fontsize=8, loc='upper right')
ax1.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('umbrella_probabilities_below_Tc.png', dpi=300)
print("  Saved: umbrella_probabilities_below_Tc.png")

# Plot 2: Probability distributions for each window (Above Tc)
fig2, ax2 = plt.subplots(figsize=(12, 8))
for i, (hist, M_centers) in enumerate(zip(hist_above, M_centers_above)):
    mask = hist > 1e-6
    ax2.plot(M_centers[mask], hist[mask], 'o-', markersize=3, 
             label=f'Window {i+1} (M₀={M0_values[i]:.0f})', alpha=0.7)
ax2.set_xlabel('Magnetization M', fontsize=12)
ax2.set_ylabel('Probability P_B(M)', fontsize=12)
ax2.set_title(f'Umbrella Sampling: Probability Distributions (T = {T_above:.2f} > T_c)', 
              fontsize=14)
ax2.set_yscale('log')
ax2.legend(ncol=3, fontsize=8, loc='upper right')
ax2.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('umbrella_probabilities_above_Tc.png', dpi=300)
print("  Saved: umbrella_probabilities_above_Tc.png")

# Plot 3: Reconstructed free energy (Below Tc)
fig3, ax3 = plt.subplots(figsize=(10, 6))
ax3.plot(M_values_below, A_M_below, 'b-', linewidth=2, label='Reconstructed A(M)')
ax3.set_xlabel('Magnetization M', fontsize=12)
ax3.set_ylabel('Free Energy A(M) / J', fontsize=12)
ax3.set_title(f'Helmholtz Free Energy A(M) (T = {T_below:.2f} < T_c, h/J = {h_over_J})', 
              fontsize=14)
ax3.grid(True, alpha=0.3)
ax3.legend()
plt.tight_layout()
plt.savefig('free_energy_below_Tc.png', dpi=300)
print("  Saved: free_energy_below_Tc.png")

# Plot 4: Reconstructed free energy (Above Tc)
fig4, ax4 = plt.subplots(figsize=(10, 6))
ax4.plot(M_values_above, A_M_above, 'r-', linewidth=2, label='Reconstructed A(M)')
ax4.set_xlabel('Magnetization M', fontsize=12)
ax4.set_ylabel('Free Energy A(M) / J', fontsize=12)
ax4.set_title(f'Helmholtz Free Energy A(M) (T = {T_above:.2f} > T_c, h/J = {h_over_J})', 
              fontsize=14)
ax4.grid(True, alpha=0.3)
ax4.legend()
plt.tight_layout()
plt.savefig('free_energy_above_Tc.png', dpi=300)
print("  Saved: free_energy_above_Tc.png")

# Combined plot showing both temperatures
fig5, ax5 = plt.subplots(figsize=(10, 6))
ax5.plot(M_values_below, A_M_below, 'b-', linewidth=2, label=f'T = {T_below:.2f} < T_c')
ax5.plot(M_values_above, A_M_above, 'r-', linewidth=2, label=f'T = {T_above:.2f} > T_c')
ax5.axvline(Tc, color='gray', linestyle='--', alpha=0.5, label=f'T_c = {Tc:.2f}')
ax5.set_xlabel('Magnetization M', fontsize=12)
ax5.set_ylabel('Free Energy A(M) / J', fontsize=12)
ax5.set_title(f'Helmholtz Free Energy A(M) (h/J = {h_over_J})', fontsize=14)
ax5.grid(True, alpha=0.3)
ax5.legend()
plt.tight_layout()
plt.savefig('free_energy_comparison.png', dpi=300)
print("  Saved: free_energy_comparison.png")

print("\nAll plots saved!")
print("=" * 60)

