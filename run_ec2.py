"""
Run umbrella sampling calculations for EC2 problem.

Computes Helmholtz free energy A(M) for 10×10 and 20×20 Ising magnets with h = 0
at two temperatures: one above Tc and one below Tc.

EC2 Part (a): Extract reversible work (barrier height) for T < Tc
EC2 Part (b): Compute susceptibility from curvature of A(M) for T > Tc
"""

import numpy as np
import matplotlib.pyplot as plt
from umbrella_sampling_ec2_10x10 import (
    run_umbrella_sampling_10x10, 
    EC2_10x10_N, 
    EC2_10x10_Nx,
    run_umbrella_window_10x10,
    compute_magnetization_10x10
)
from umbrella_sampling_ec2_20x20 import (
    run_umbrella_sampling_20x20,
    EC2_20x20_N,
    EC2_20x20_Nx,
    run_umbrella_window_20x20,
    compute_magnetization_20x20
)

# Critical temperature
Tc = 2.269

# Temperatures: one below Tc, one above Tc
T_below = 1.8  # Below Tc
T_above = 2.5  # Above Tc

# Umbrella sampling parameters
k_bias = 0.005  # Bias stiffness
n_windows_10x10 = 20 # Number of windows for 10×10
n_windows_20x20 = 40  # Number of windows for 20×20
steps_per_window = 10000  # MC steps per window
equilibration_steps = 5000  # Equilibration steps

# Window centers for each system size
M0_values_10x10 = np.linspace(-EC2_10x10_N * 0.8, EC2_10x10_N * 0.8, n_windows_10x10)
M0_values_20x20 = np.linspace(-EC2_20x20_N * 0.8, EC2_20x20_N * 0.8, n_windows_20x20)

print("=" * 60)
print("EC2: Umbrella Sampling for Ising Model (h = 0)")
print(f"System sizes: 10×10 and 20×20")
print(f"Temperatures: T = {T_below:.2f} < T_c and T = {T_above:.2f} > T_c")
print("=" * 60)
print()


def sample_snapshot_from_trajectory(M_traj, spins_traj, target_M, tolerance=10):
    """
    Sample a representative configuration from trajectory near target M
    
    Parameters:
    - M_traj: magnetization trajectory
    - spins_traj: list of spin configurations
    - target_M: target magnetization value
    - tolerance: acceptable deviation from target_M
    
    Returns:
    - spins: spin configuration closest to target_M
    - actual_M: actual magnetization of returned configuration
    """
    if len(spins_traj) == 0:
        return None, None
    
    # Find configuration closest to target_M
    distances = np.abs(M_traj - target_M)
    idx_closest = np.argmin(distances)
    
    if distances[idx_closest] <= tolerance:
        return spins_traj[idx_closest], M_traj[idx_closest]
    else:
        return None, None


def visualize_snapshot(spins, filename, title):
    """
    Save snapshot as PNG file
    
    Parameters:
    - spins: spin configuration (2D array)
    - filename: output filename
    - title: plot title
    """
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, spins.shape[0] - 0.5)
    ax.set_ylim(-0.5, spins.shape[1] - 0.5)
    plt.setp(ax, xticks=[], yticks=[])
    img = ax.imshow(spins, cmap="winter", interpolation="None", vmin=-1, vmax=1)
    ax.set_title(title, fontsize=14)
    plt.colorbar(img, ax=ax, label='Spin')
    plt.tight_layout()
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  Saved: {filename}")


def extract_reversible_work(A_M, M_values, N):
    """
    Extract reversible work (barrier height) for T < Tc
    
    For T < Tc, A(M) has two minima at M = ±Nm (where m is equilibrium magnetization)
    and a maximum at M = 0. The reversible work to go from M = Nm to M = 0 is
    ΔA = A(M=0) - A(M=Nm).
    
    Parameters:
    - A_M: free energy values
    - M_values: corresponding M values
    - N: total number of spins
    
    Returns:
    - barrier_height: ΔA = A(0) - A(Nm)
    - m_eq: equilibrium magnetization per spin (estimated from minimum)
    """
    if len(M_values) == 0 or len(A_M) == 0:
        return None, None
    
    # Find minimum of A(M) for positive M (equilibrium state)
    positive_mask = M_values > 0
    if np.sum(positive_mask) == 0:
        return None, None
    
    M_positive = M_values[positive_mask]
    A_positive = A_M[positive_mask]
    
    # Find minimum
    idx_min = np.argmin(A_positive)
    M_eq = M_positive[idx_min]
    A_min = A_positive[idx_min]
    
    # Equilibrium magnetization per spin
    m_eq = M_eq / N
    
    # Find A(M=0) - interpolate if needed
    idx_zero = np.argmin(np.abs(M_values))
    M_zero = M_values[idx_zero]
    
    if abs(M_zero) < 1.0:  # Close enough to zero
        A_at_zero = A_M[idx_zero]
    else:
        # Interpolate
        if M_zero > 0:
            # Need to extrapolate or use closest negative value
            negative_mask = M_values < 0
            if np.sum(negative_mask) > 0:
                M_neg = M_values[negative_mask]
                A_neg = A_M[negative_mask]
                idx_closest_neg = np.argmax(M_neg)  # Closest to zero from negative side
                A_at_zero = A_neg[idx_closest_neg]
            else:
                A_at_zero = A_M[0]  # Fallback
        else:
            # Interpolate between negative and positive
            if idx_zero > 0 and idx_zero < len(M_values) - 1:
                # Linear interpolation
                M1, M2 = M_values[idx_zero], M_values[idx_zero + 1]
                A1, A2 = A_M[idx_zero], A_M[idx_zero + 1]
                A_at_zero = A1 + (0 - M1) * (A2 - A1) / (M2 - M1)
            else:
                A_at_zero = A_M[idx_zero]
    
    # Barrier height
    barrier_height = A_at_zero - A_min
    
    return barrier_height, m_eq


def compute_susceptibility_from_curvature(A_M, M_values, N, kBT):
    """
    Compute magnetic susceptibility from curvature of A(M) at M=0
    
    Theoretical relationship: χ = Nβ / A''(M=0)
    where A(M) = -kBT ln P(M) and A'' is the second derivative.
    
    For T > Tc, A(M) is approximately quadratic near M=0:
    A(M) ≈ A(0) + (1/2) A''(0) M^2
    
    Parameters:
    - A_M: free energy values
    - M_values: corresponding M values
    - N: total number of spins
    - kBT: temperature
    
    Returns:
    - chi: magnetic susceptibility
    - A_double_prime: second derivative at M=0
    """
    if len(M_values) == 0 or len(A_M) == 0:
        return None, None
    
    # Find M=0 point
    idx_zero = np.argmin(np.abs(M_values))
    M_zero = M_values[idx_zero]
    
    # If we're not exactly at zero, find points around zero
    if abs(M_zero) > 0.5:
        # Find closest points to zero
        sorted_indices = np.argsort(np.abs(M_values))
        idx_zero = sorted_indices[0]
        M_zero = M_values[idx_zero]
    
    # Get points around M=0 for finite difference
    # Need at least 3 points: M-ΔM, M, M+ΔM
    delta_M = 5.0  # Step size for finite difference
    
    # Find points closest to -delta_M, 0, +delta_M
    idx_neg = np.argmin(np.abs(M_values - (-delta_M)))
    idx_pos = np.argmin(np.abs(M_values - delta_M))
    
    M_neg = M_values[idx_neg]
    M_pos = M_values[idx_pos]
    A_neg = A_M[idx_neg]
    A_pos = A_M[idx_pos]
    A_zero = A_M[idx_zero]
    
    # Compute second derivative using finite difference
    # A''(0) ≈ [A(ΔM) - 2A(0) + A(-ΔM)] / (ΔM)^2
    actual_delta = (M_pos - M_neg) / 2.0
    if actual_delta < 1.0:
        return None, None
    
    A_double_prime = (A_pos - 2 * A_zero + A_neg) / (actual_delta ** 2)
    
    # Compute susceptibility: χ = Nβ / A''(0)
    beta = 1.0 / kBT
    chi = N * beta / A_double_prime
    
    return chi, A_double_prime


# Run calculations for 10×10 system
print("=" * 60)
print("10×10 SYSTEM")
print("=" * 60)

print("\nT < Tc (10×10)")
print("-" * 60)
results_10x10_below = run_umbrella_sampling_10x10(
    T_below, M0_values_10x10, k_bias, equilibration_steps, steps_per_window
)
hist_10x10_below, bins_10x10_below, M_centers_10x10_below, M_10x10_below, A_10x10_below = results_10x10_below

print("\nT > Tc (10×10)")
print("-" * 60)
results_10x10_above = run_umbrella_sampling_10x10(
    T_above, M0_values_10x10, k_bias, equilibration_steps, steps_per_window
)
hist_10x10_above, bins_10x10_above, M_centers_10x10_above, M_10x10_above, A_10x10_above = results_10x10_above

# Run calculations for 20×20 system
print("\n" + "=" * 60)
print("20×20 SYSTEM")
print("=" * 60)

print("\nT < Tc (20×20)")
print("-" * 60)
results_20x20_below = run_umbrella_sampling_20x20(
    T_below, M0_values_20x20, k_bias, equilibration_steps, steps_per_window
)
hist_20x20_below, bins_20x20_below, M_centers_20x20_below, M_20x20_below, A_20x20_below = results_20x20_below

print("\nT > Tc (20×20)")
print("-" * 60)
results_20x20_above = run_umbrella_sampling_20x20(
    T_above, M0_values_20x20, k_bias, equilibration_steps, steps_per_window
)
hist_20x20_above, bins_20x20_above, M_centers_20x20_above, M_20x20_above, A_20x20_above = results_20x20_above

# Generate snapshots for 20×20 system
print("\n" + "=" * 60)
print("GENERATING SNAPSHOTS (20×20)")
print("=" * 60)

from umbrella_sampling_ec2_20x20 import run_umbrella_window_20x20_with_samples

# For snapshots, we need to sample configurations from windows
# We'll run short simulations to get configurations near target M values
target_M_values = [-EC2_20x20_N, 0, EC2_20x20_N]  # -Nm, 0, +Nm
target_M_names = ["-Nm", "0", "+Nm"]

snapshots_20x20 = {}
for target_M, name in zip(target_M_values, target_M_names):
    print(f"\nSampling snapshot at M = {name} (target M = {target_M})...")
    
    # Find window closest to target M
    closest_window_idx = np.argmin(np.abs(M0_values_20x20 - target_M))
    M0_target = M0_values_20x20[closest_window_idx]
    
    # Run a short simulation to get trajectory with sampled configurations
    M_traj, hist, bins, final_spins, sampled_spins, sampled_M = \
        run_umbrella_window_20x20_with_samples(
            T_below, M0_target, k_bias, 2000, 5000, None, sample_interval=50
        )
    
    # Find configuration closest to target M from sampled configurations
    if len(sampled_M) > 0:
        distances = np.abs(sampled_M - target_M)
        idx_closest = np.argmin(distances)
        best_spins = sampled_spins[idx_closest]
        actual_M = sampled_M[idx_closest]
        snapshots_20x20[name] = (best_spins.copy(), actual_M)
        print(f"  Found configuration with M = {actual_M:.1f}")
    else:
        # Fallback to final configuration
        actual_M = compute_magnetization_20x20(final_spins)
        snapshots_20x20[name] = (final_spins.copy(), actual_M)
        print(f"  Using final configuration with M = {actual_M:.1f}")

# Save snapshots
for name, (spins, M_actual) in snapshots_20x20.items():
    title = f"20×20 Ising Model: M = {name} (actual M = {M_actual:.0f})"
    filename = f"snapshot_ec2_20x20_M{name.replace('+', 'plus').replace('-', 'minus')}.png"
    visualize_snapshot(spins, filename, title)

# EC2 Part (a): Reversible Work
print("\n" + "=" * 60)
print("EC2 PART (a): REVERSIBLE WORK (T < Tc)")
print("=" * 60)

barrier_10x10, m_eq_10x10 = extract_reversible_work(
    A_10x10_below, M_10x10_below, EC2_10x10_N
)
barrier_20x20, m_eq_20x20 = extract_reversible_work(
    A_20x20_below, M_20x20_below, EC2_20x20_N
)

print(f"\n10×10 system:")
print(f"  Equilibrium magnetization per spin: m = {m_eq_10x10:.4f}")
print(f"  Barrier height: ΔA = {barrier_10x10:.4f} J")
print(f"\n20×20 system:")
print(f"  Equilibrium magnetization per spin: m = {m_eq_20x20:.4f}")
print(f"  Barrier height: ΔA = {barrier_20x20:.4f} J")

# Plot barrier height vs system size
if barrier_10x10 is not None and barrier_20x20 is not None:
    fig, ax = plt.subplots(figsize=(8, 6))
    N_values = [EC2_10x10_N, EC2_20x20_N]
    barriers = [barrier_10x10, barrier_20x20]
    ax.plot(N_values, barriers, 'o-', linewidth=2, markersize=10, label='Barrier height')
    
    # Expected scaling: N^(1/2) in 2D
    N_fit = np.array(N_values)
    # Fit to power law: ΔA = a * N^b
    log_N = np.log(N_fit)
    log_barrier = np.log(np.array(barriers))
    coeffs = np.polyfit(log_N, log_barrier, 1)
    exponent = coeffs[0]
    prefactor = np.exp(coeffs[1])
    
    N_plot = np.linspace(N_values[0], N_values[1], 100)
    barrier_fit = prefactor * (N_plot ** exponent)
    ax.plot(N_plot, barrier_fit, '--', alpha=0.7, 
            label=f'Fit: ΔA ∝ N^{exponent:.2f}')
    
    ax.set_xlabel('Number of spins N', fontsize=12)
    ax.set_ylabel('Barrier Height ΔA / J', fontsize=12)
    ax.set_title('Reversible Work (Barrier Height) vs System Size', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('reversible_work_ec2.png', dpi=300)
    print(f"\n  Saved: reversible_work_ec2.png")
    print(f"  Scaling exponent: {exponent:.3f} (expected: 0.5 for 2D)")

# EC2 Part (b): Susceptibility from Curvature
print("\n" + "=" * 60)
print("EC2 PART (b): SUSCEPTIBILITY FROM CURVATURE (T > Tc)")
print("=" * 60)

chi_10x10, A_dp_10x10 = compute_susceptibility_from_curvature(
    A_10x10_above, M_10x10_above, EC2_10x10_N, T_above
)
chi_20x20, A_dp_20x20 = compute_susceptibility_from_curvature(
    A_20x20_above, M_20x20_above, EC2_20x20_N, T_above
)

print(f"\n10×10 system:")
print(f"  A''(M=0) = {A_dp_10x10:.6f} J")
print(f"  Susceptibility: χ = {chi_10x10:.4f}")
print(f"\n20×20 system:")
print(f"  A''(M=0) = {A_dp_20x20:.6f} J")
print(f"  Susceptibility: χ = {chi_20x20:.4f}")

# Plot susceptibility vs system size
if chi_10x10 is not None and chi_20x20 is not None:
    fig, ax = plt.subplots(figsize=(8, 6))
    N_values = [EC2_10x10_N, EC2_20x20_N]
    chis = [chi_10x10, chi_20x20]
    ax.plot(N_values, chis, 'o-', linewidth=2, markersize=10, label='Susceptibility')
    
    ax.set_xlabel('Number of spins N', fontsize=12)
    ax.set_ylabel('Magnetic Susceptibility χ', fontsize=12)
    ax.set_title('Susceptibility vs System Size (T > Tc)', fontsize=14)
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig('susceptibility_ec2.png', dpi=300)
    print(f"\n  Saved: susceptibility_ec2.png")

# Generate A(M) plots
print("\n" + "=" * 60)
print("GENERATING A(M) PLOTS")
print("=" * 60)

# Plot 1: 10×10 system
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16, 6))

if len(M_10x10_below) > 0:
    ax1.plot(M_10x10_below, A_10x10_below, 'b-', linewidth=2, label=f'T = {T_below:.2f} < T_c')
if len(M_10x10_above) > 0:
    ax1.plot(M_10x10_above, A_10x10_above, 'r-', linewidth=2, label=f'T = {T_above:.2f} > T_c')
ax1.set_xlabel('Magnetization M', fontsize=12)
ax1.set_ylabel('Free Energy A(M) / J', fontsize=12)
ax1.set_title('Helmholtz Free Energy A(M) - 10×10 System', fontsize=14)
ax1.legend()
ax1.grid(True, alpha=0.3)

if len(M_20x20_below) > 0:
    ax2.plot(M_20x20_below, A_20x20_below, 'b-', linewidth=2, label=f'T = {T_below:.2f} < T_c')
if len(M_20x20_above) > 0:
    ax2.plot(M_20x20_above, A_20x20_above, 'r-', linewidth=2, label=f'T = {T_above:.2f} > T_c')
ax2.set_xlabel('Magnetization M', fontsize=12)
ax2.set_ylabel('Free Energy A(M) / J', fontsize=12)
ax2.set_title('Helmholtz Free Energy A(M) - 20×20 System', fontsize=14)
ax2.legend()
ax2.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('free_energy_ec2.png', dpi=300)
print("  Saved: free_energy_ec2.png")

# Comparison plot: system size dependence
fig, ax = plt.subplots(figsize=(10, 6))

if len(M_10x10_below) > 0:
    ax.plot(M_10x10_below / EC2_10x10_N, A_10x10_below, 'b--', linewidth=2, 
            label=f'10×10, T = {T_below:.2f} < T_c', alpha=0.7)
if len(M_20x20_below) > 0:
    ax.plot(M_20x20_below / EC2_20x20_N, A_20x20_below, 'b-', linewidth=2, 
            label=f'20×20, T = {T_below:.2f} < T_c', alpha=0.7)
if len(M_10x10_above) > 0:
    ax.plot(M_10x10_above / EC2_10x10_N, A_10x10_above, 'r--', linewidth=2, 
            label=f'10×10, T = {T_above:.2f} > T_c', alpha=0.7)
if len(M_20x20_above) > 0:
    ax.plot(M_20x20_above / EC2_20x20_N, A_20x20_above, 'r-', linewidth=2, 
            label=f'20×20, T = {T_above:.2f} > T_c', alpha=0.7)

ax.set_xlabel('Magnetization per spin m = M/N', fontsize=12)
ax.set_ylabel('Free Energy A(M) / J', fontsize=12)
ax.set_title('Free Energy Comparison: System Size Dependence', fontsize=14)
ax.legend()
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('free_energy_comparison_ec2.png', dpi=300)
print("  Saved: free_energy_comparison_ec2.png")

print("\n" + "=" * 60)
print("ALL CALCULATIONS COMPLETE!")
print("=" * 60)

