"""
Run umbrella sampling calculations for EC1 problem.

Computes Helmholtz free energy A(M) for 20×20 Ising magnet with h/J = 0.1
at two temperatures: one above Tc and one below Tc.
"""

import numpy as np
import matplotlib.pyplot as plt
from umbrella_sampling_ec1 import run_umbrella_sampling_ec1, EC1_N

# Critical temperature
Tc = 2.269

# Parameters for EC1
J = 1.0  # Exchange coupling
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
M0_values = np.linspace(-EC1_N * 0.7, EC1_N * 0.7, n_windows)

print("=" * 60)
print("EC1: Umbrella Sampling for 20×20 Ising Model")
print(f"h/J = {h_over_J}")
print(f"Number of windows: {n_windows}")
print(f"Window centers: {M0_values}")
print(f"Bias stiffness k = {k_bias}")
print("=" * 60)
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
    
    histograms, bins_list, M_centers_list, M_values, A_M = \
        run_umbrella_sampling_ec1(
            kBT, h_field, M0_values, k_bias, 
            equilibration_steps, steps_per_window
        )
    
    print()
    
    return A_M, M_values, histograms, bins_list, M_centers_list


# Run for both temperatures
print("TEMPERATURE BELOW Tc")
print("-" * 60)
A_M_below, M_values_below, hist_below, bins_below, M_centers_below = \
    run_umbrella_for_temperature(T_below, "Below Tc")

print("TEMPERATURE ABOVE Tc")
print("-" * 60)
A_M_above, M_values_above, hist_above, bins_above, M_centers_above = \
    run_umbrella_for_temperature(T_above, "Above Tc")

# Create plots
print("Generating plots...")

# Plot 1: Probability distributions for each window (Below Tc)
fig1, ax1 = plt.subplots(figsize=(12, 8))
for i, (hist, bins) in enumerate(zip(hist_below, bins_below)):
    M_centers = 0.5 * (bins[:-1] + bins[1:])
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
plt.savefig('umbrella_probabilities_below_Tc_ec1.png', dpi=300)
print("  Saved: umbrella_probabilities_below_Tc_ec1.png")

# Plot 2: Probability distributions for each window (Above Tc)
fig2, ax2 = plt.subplots(figsize=(12, 8))
for i, (hist, bins) in enumerate(zip(hist_above, bins_above)):
    M_centers = 0.5 * (bins[:-1] + bins[1:])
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
plt.savefig('umbrella_probabilities_above_Tc_ec1.png', dpi=300)
print("  Saved: umbrella_probabilities_above_Tc_ec1.png")

# Plot 3: Reconstructed free energy (Below Tc)
fig3, ax3 = plt.subplots(figsize=(10, 6))
if len(M_values_below) > 0:
    ax3.plot(M_values_below, A_M_below, 'b-', linewidth=2, label='Reconstructed A(M)')
    ax3.set_xlabel('Magnetization M', fontsize=12)
    ax3.set_ylabel('Free Energy A(M) / J', fontsize=12)
    ax3.set_title(f'Helmholtz Free Energy A(M) (T = {T_below:.2f} < T_c, h/J = {h_over_J})', 
                  fontsize=14)
    ax3.grid(True, alpha=0.3)
    ax3.legend()
    plt.tight_layout()
    plt.savefig('free_energy_below_Tc_ec1.png', dpi=300)
    print("  Saved: free_energy_below_Tc_ec1.png")

# Plot 4: Reconstructed free energy (Above Tc)
fig4, ax4 = plt.subplots(figsize=(10, 6))
if len(M_values_above) > 0:
    ax4.plot(M_values_above, A_M_above, 'r-', linewidth=2, label='Reconstructed A(M)')
    ax4.set_xlabel('Magnetization M', fontsize=12)
    ax4.set_ylabel('Free Energy A(M) / J', fontsize=12)
    ax4.set_title(f'Helmholtz Free Energy A(M) (T = {T_above:.2f} > T_c, h/J = {h_over_J})', 
                  fontsize=14)
    ax4.grid(True, alpha=0.3)
    ax4.legend()
    plt.tight_layout()
    plt.savefig('free_energy_above_Tc_ec1.png', dpi=300)
    print("  Saved: free_energy_above_Tc_ec1.png")

# Combined plot showing both temperatures
fig5, ax5 = plt.subplots(figsize=(10, 6))
if len(M_values_below) > 0:
    ax5.plot(M_values_below, A_M_below, 'b-', linewidth=2, label=f'T = {T_below:.2f} < T_c')
if len(M_values_above) > 0:
    ax5.plot(M_values_above, A_M_above, 'r-', linewidth=2, label=f'T = {T_above:.2f} > T_c')
ax5.axvline(0, color='gray', linestyle='--', alpha=0.5)
ax5.set_xlabel('Magnetization M', fontsize=12)
ax5.set_ylabel('Free Energy A(M) / J', fontsize=12)
ax5.set_title(f'Helmholtz Free Energy A(M) (h/J = {h_over_J})', fontsize=14)
ax5.grid(True, alpha=0.3)
ax5.legend()
plt.tight_layout()
plt.savefig('free_energy_comparison_ec1.png', dpi=300)
print("  Saved: free_energy_comparison_ec1.png")

print("\nAll plots saved!")
print("=" * 60)

