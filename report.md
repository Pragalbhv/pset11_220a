# Problem Set 11: Simulated Ising Model

## Introduction

This report presents results from Monte Carlo simulations of a two-dimensional Ising magnet. The Ising model describes a system of spins $s_i = \pm 1$ on a square lattice, with the Hamiltonian

\[
H = -J \sum_{\langle i,j \rangle} s_i s_j - h \sum_{i} s_i
\]

where $J > 0$ is the ferromagnetic exchange coupling, $h$ is the external magnetic field, and the first sum is over nearest-neighbor pairs. We employ the Metropolis Monte Carlo algorithm to sample configurations from the canonical ensemble at temperature $T$.

The simulations were performed on a $100 \times 100$ lattice ($N = 10,000$ spins) using periodic boundary conditions, with exchange coupling $J = 1.0$ (in units where $k_B = 1$). The critical temperature for the infinite system, as determined by Onsager, is $k_B T_c = 2.269 J$.

**Monte Carlo Algorithm:** The Metropolis algorithm proceeds as follows. In each Monte Carlo step, we attempt to flip $N$ randomly selected spins (one per spin). For each attempted flip of spin $s_i$ at site $(i,j)$, we compute the energy change $\Delta E = 2s_i(J \sum_{\text{neighbors}} s_j + h)$, where the sum is over the four nearest neighbors. The flip is accepted with probability $\min(1, e^{-\Delta E/(k_B T)})$. One Monte Carlo step thus consists of $N$ attempted spin flips, ensuring that on average each spin is considered once per step.

---

## Problem 1: Second-Order Phase Transition

In the absence of an external magnetic field ($h = 0$), the transition to a ferromagnetic state upon decreasing temperature is second order. The magnetization per spin

\[
\langle m \rangle = N^{-1} \left\langle \sum_{i=1}^{N} s_i \right\rangle
\]

changes continuously but not smoothly at $T = T_c$.

### Methodology

To confirm this behavior, we computed $\langle m \rangle$ from several Monte Carlo trajectories above and below $T_c$. The temperature range was divided into three regions: below $T_c$ ($T \in [1.5, 2.0]$), near $T_c$ ($T \in [2.1, 2.4]$), and above $T_c$ ($T \in [2.5, 3.5]$), with 5 temperatures in each region for a total of 15 temperatures.

For each temperature, we performed $n_{\text{runs}} = 5$ independent simulation runs, each consisting of 5000 Monte Carlo steps. The system was initialized in an ordered state (all spins up, `orderedt0 = True`) for each run. For each run, we computed the mean magnetization over the entire trajectory, then averaged these means across the $n_{\text{runs}}$ independent runs.

The sampling error associated with each computed value of $\langle m \rangle$ was estimated using the standard error of the mean:

\[
\sigma_{\langle m \rangle} = \frac{\sigma_m}{\sqrt{n_{\text{runs}}}}
\]

where $\sigma_m$ is the sample standard deviation of the mean magnetizations from the $n_{\text{runs}}$ independent runs, computed with Bessel's correction (using `ddof=1`, i.e., dividing by $n_{\text{runs}} - 1$).

### Results

Figure \ref{fig:magnetization} shows the absolute value of the average magnetization $|\langle m \rangle|$ as a function of temperature, with error bars representing the standard error. The absolute value is taken because in a finite system, the magnetization can fluctuate between positive and negative values, especially near the critical point. The data clearly demonstrate a continuous transition: the magnetization decreases smoothly from near unity at low temperatures to near zero at high temperatures, passing through the critical temperature $T_c = 2.269$ (indicated by the vertical dashed line).

![Magnetization vs Temperature with error bars](magnetization_vs_temperature.png)

The numerical results are summarized in Table \ref{tab:magnetization}. Below $T_c$, the magnetization remains large (e.g., $\langle m \rangle = 0.986 \pm 0.000$ at $T = 1.5$), indicating a ferromagnetic phase. Above $T_c$, the magnetization rapidly approaches zero (e.g., $\langle m \rangle = 0.002 \pm 0.002$ at $T = 3.0$), indicating a paramagnetic phase. Near the critical temperature, the magnetization shows increased fluctuations, as evidenced by larger error bars (e.g., $\langle m \rangle = 0.123 \pm 0.075$ at $T = 2.325$).

| Temperature | $\langle m \rangle$ | Standard Error |
|------------|---------------------|----------------|
| 1.500       | 0.986               | 0.000          |
| 1.625       | 0.977               | 0.000          |
| 1.750       | 0.964               | 0.000          |
| 1.875       | 0.944               | 0.000          |
| 2.000       | 0.912               | 0.000          |
| 2.100       | 0.869               | 0.001          |
| 2.175       | 0.817               | 0.002          |
| 2.250       | 0.677               | 0.023          |
| 2.325       | 0.122               | 0.075          |
| 2.400       | 0.067               | 0.017          |
| 2.500       | 0.020               | 0.003          |
| 2.750       | 0.007               | 0.002          |
| 3.000       | 0.002               | 0.002          |
| 3.250       | 0.001               | 0.000          |
| 3.500       | 0.001               | 0.000          |

**Table 1:** Average magnetization per spin $\langle m \rangle$ and standard error as a function of temperature.

### System Snapshots

To visualize the phase transition, we present snapshots of the system at three representative temperatures:

![Snapshot below $T_c$ at $T = 1.80$](snapshot_below_Tc_T1.80.png)

![Snapshot at $T_c$ at $T = 2.27$](snapshot_at_Tc_T2.27.png)

![Snapshot above $T_c$ at $T = 3.00$](snapshot_above_Tc_T3.00.png)

Below $T_c$ (Figure 2), the system exhibits long-range order with large domains of aligned spins. At $T_c$ (Figure 3), the system shows critical fluctuations with domains of various sizes. Above $T_c$ (Figure 4), the system is disordered with no long-range order.

---

## Problem 2: Deviations from Onsager's Solution

The results obtained from our finite-size simulation differ from the exact behavior of the infinite system determined by Onsager in two key respects:

1. **Shift in apparent critical temperature**: The apparent transition in our simulated system does not occur precisely at $k_B T_c = 2.269 J$. This is a finite-size effect: in a finite system, the correlation length $\xi$ cannot exceed the system size $L$. Since the correlation length diverges at the critical point in the thermodynamic limit, the finite system size prevents true critical behavior from developing. The apparent transition temperature is shifted from the infinite-system value.

2. **Smooth transition vs. sharp kink**: The transition appears smooth rather than exhibiting a sharp kink. This is also a finite-size effect known as "finite-size rounding." In the thermodynamic limit, the magnetization would exhibit a non-analyticity (a kink) at $T_c$. However, in a finite system, the transition is rounded over a temperature range of order $L^{-1/\nu}$, where $\nu$ is the correlation length critical exponent. For the 2D Ising model, $\nu = 1$, so the rounding occurs over a range $\sim L^{-1}$.

These deviations are expected for finite systems and would diminish as the system size increases, approaching the exact Onsager solution in the thermodynamic limit.

---

## Problem 3: Long-Ranged Correlations

Singularities at the critical point arise from correlated fluctuations of spins separated by macroscopically large distances. To confirm the existence of long-ranged correlations at the critical point, we computed the correlation function

\[
c(r_{ij}) = \langle s_i s_j \rangle - \langle s_i \rangle \langle s_j \rangle
\]

as a function of $r_{ij} = |\mathbf{r}_i - \mathbf{r}_j|$, the distance between spins $i$ and $j$.

### Methodology

We computed the correlation function at three temperatures: $T = 1.8$ (below $T_c$), $T = 2.27$ (at $T_c$), and $T = 3.0$ (above $T_c$). For each temperature, we ran a production simulation of 10,000 Monte Carlo steps, starting from an ordered state (`orderedt0 = True`). Configurations were sampled every 10 steps (`sample_interval = 10`), resulting in 1000 configurations per temperature.

The correlation function was computed for each sampled configuration using the function `compute_correlation_function`, which averages over all spin pairs at each distance $r$. For each spin pair, the distance is computed using the minimum image convention to account for periodic boundary conditions: the distance in each direction is taken modulo the system size, with the minimum image distance used. The maximum distance considered was $r_{\text{max}} = N_x/2 = 50$ to avoid wrap-around effects from periodic boundaries. For each configuration, we computed $c(r)$ by binning spin pairs by integer distance $r$, then averaged the correlation functions over all 1000 sampled configurations to obtain the final result.

### Results

Figure \ref{fig:correlation} shows the correlation function $c(r)$ on both linear and log-log scales. The correlation functions were computed and averaged over 1000 configurations at each temperature. At $T = 1.8 < T_c$ (blue), the correlation function decays relatively slowly, with an average magnetization of $\langle m \rangle = 0.9568$, reflecting the long-range order in the ferromagnetic phase. At $T = 2.27 = T_c$ (red), the correlation function exhibits power-law decay $c(r) \sim r^{-\eta}$ characteristic of critical behavior, where $\eta$ is the critical exponent, with an average magnetization of $\langle m \rangle = 0.4733$. At $T = 3.0 > T_c$ (green), the correlation function decays exponentially $c(r) \sim e^{-r/\xi}$, where $\xi$ is the correlation length, reflecting the short-range correlations in the paramagnetic phase. The plots show correlations up to $r = 30$ to avoid noise at large distances.

![Correlation function at different temperatures](correlation_function.png)

The log-log plot (lower panel) clearly shows the power-law behavior at the critical point, confirming the existence of long-ranged correlations. The correlation length diverges at $T_c$ in the thermodynamic limit, leading to power-law correlations that extend across the entire system.

---

## Problem 4: Fluctuation-Dissipation Theorem

A key concept in statistical mechanics is that fluctuations encode response. In the context of the Ising model, fluctuations in the magnetization report on the susceptibility of the magnetization to an applied magnetic field. Specifically, the relationship

\[
\chi = \left. \frac{d\langle m \rangle}{dh} \right|_{h=0} = N\beta \langle \delta m^2 \rangle
\]

where $\beta = 1/(k_B T)$ and $\langle \delta m^2 \rangle = \langle m^2 \rangle - \langle m \rangle^2$ is the variance of the magnetization, demonstrates the fluctuation-dissipation theorem.

### Methodology

We demonstrated this relation numerically at temperature $T = 3.0$ (above $T_c = 2.27$) using two independent methods:

**Method 1: Finite Difference**

We computed the average magnetization $\langle m \rangle$ at several values of $h$ around $h = 0$: $h \in \{-0.1, -0.05, 0.0, 0.05, 0.1\}$. For each value of $h$, we performed $n_{\text{runs}} = 3$ independent simulation runs of 10,000 Monte Carlo steps each. The system was initialized from a random state (`orderedt0 = False`) for each run. For each $h$ value, we computed the mean magnetization over the trajectory for each run, then averaged across runs to obtain $\langle m(h) \rangle$.

The susceptibility was then evaluated using the central difference approximation:

\[
\chi \approx \frac{\langle m(h) \rangle - \langle m(-h) \rangle}{2h}
\]

Using $h = \pm 0.05$, we obtained $\chi = 3.691645$. The magnetization values at the different field strengths were: $\langle m(-0.1) \rangle = -0.341190$, $\langle m(-0.05) \rangle = -0.184144$, $\langle m(0.0) \rangle = 0.001148$, $\langle m(0.05) \rangle = 0.185020$, and $\langle m(0.1) \rangle = 0.340900$.

**Method 2: Fluctuation Formula**

We computed the susceptibility directly from magnetization fluctuations at $h = 0$ using the formula

\[
\chi = N\beta \langle \delta m^2 \rangle
\]

where $\beta = 1/(k_B T)$ and $\langle \delta m^2 \rangle = \langle m^2 \rangle - \langle m \rangle^2$ is the variance of the magnetization. We performed $n_{\text{runs}} = 3$ independent simulation runs of 10,000 Monte Carlo steps each at $h = 0$, starting from random initial conditions. For each run, we computed $\chi$ from the trajectory of magnetization values using the function `compute_susceptibility_from_fluctuations`, then averaged over runs to obtain $\chi = 3.737958 \pm 0.060511$, where the error is the standard error of the mean across the three runs.

### Results

Figure \ref{fig:susceptibility} shows the comparison of the two methods. The left panel shows the magnetization as a function of magnetic field, demonstrating the linear response regime. The right panel compares the susceptibility values obtained from the two methods.

![Comparison of susceptibility calculation methods](susceptibility_comparison.png)

The two methods yield excellent agreement:
- Finite difference: $\chi = 3.691645$
- Fluctuation formula: $\chi = 3.737958 \pm 0.060511$

The relative difference is only $1.24\%$, which is well within the statistical uncertainty. This agreement demonstrates the fluctuation-dissipation theorem: the response of the system to an external field (susceptibility) is directly related to the equilibrium fluctuations of the order parameter (magnetization variance). This fundamental relationship shows that fluctuations encode information about the system's response to perturbations.

---

## Conclusion

Through Monte Carlo simulations of the 2D Ising model, we have:

1. Confirmed the second-order phase transition, with magnetization changing continuously but not smoothly at $T_c$.

2. Explained the deviations from Onsager's exact solution as finite-size effects: a shift in the apparent critical temperature and rounding of the transition.

3. Demonstrated long-ranged correlations at the critical point through power-law decay of the correlation function.

4. Verified the fluctuation-dissipation theorem by showing that the susceptibility computed from finite differences agrees with that computed from equilibrium fluctuations.

These results illustrate key concepts in statistical mechanics: phase transitions, critical phenomena, and the relationship between fluctuations and response.

