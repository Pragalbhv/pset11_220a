# 5.5 Ensemble reweighting

The Markov chain Monte Carlo algorithm we have discussed concentrates sampling  
to the microstates that have the highest probability by construction. While this aids  
the convergence of simple expectation values, it can render studying others difficult.

Take for example the distribution of magnetization in the Ising model,  
\[
P(M)=\langle \delta(M-\sum_i s_i)\rangle.
\]  
Above the critical temperature, P(M) is peaked near M = 0, and  
sampling in the vicinity of M = 0 is easy. However, below the critical temperature,  
P(M) is bimodal, having peaks at ± ⟨M⟩. In between those two peaks is a region of  
P(M) that has vanishing probability, yet to transition between configurations with  
M ≈ ⟨M⟩ and those with M ≈ − ⟨M⟩ requires passing through that rare region. Thus  
an accurate estimation of P(M) is made difficult because transitions between the two  
typical states is a rare event. Indeed, many systems exhibit activation barriers that  
separate distinct typical states of the system. It would be useful therefore to devise a  
means of sampling rare events efficiently, but in such a way that we can evaluate their  
likelihood relative to the typical behavior of the system.

In order to evaluate rare events, we can employ reweighing principles introduced  
previously. Specifically, let us consider the free energy  
\[
A(M) = -k_B T \ln P(M),
\]  
which by virtue of the probability being bimodal at low temperatures will have two minima  
separated by a high barrier. We can rewrite it by introducing an extra potential U_B(M)  
dependent on the magnetization,

\[
e^{-\beta A(M)} = 
\frac{1}{Q} \sum_{\{s^N\}} 
\delta\left(M-\sum_i s_i\right)
e^{-\beta E}
\]

\[
= \frac{Q_B}{Q} \frac{1}{Q_B} 
\sum_{\{s^N\}}
\delta\left(M-\sum_i s_i\right)
e^{-\beta E - \beta U_B(M) + \beta U_B(M)}
\]

\[
= e^{-\beta A_B(M) - \beta U_B(M) + \beta \Delta A}
\]

where we find that the free energy of the system we are interested in is equal to the  
free energy A_B(M) evaluated under the action of a biasing potential, less the biasing  
potential and an additive constant,

\[
\beta \Delta A = \ln \frac{Q_B}{Q}.
\]

The constant depends on the ratio of partition functions

\[
Q = \sum_{\{s^N\}} e^{-\beta E}, \qquad  
Q_B = \sum_{\{s^N\}} e^{-\beta E - \beta U_B(M)}
\]

for the reference and auxiliary systems. These relations are true for any potential  
U_B(M). However, if we choose U_B(M) such that it is small over a range of M we  
would like to sample, and very large outside of that particular range, then a Monte  
Carlo procedure using the energy E + U_B(M) will focus the sampling onto specific  
configurations of a prescribed range of M. This sampling technique is called  
**umbrella sampling**.


The method of umbrella sampling aims to enhance the sampling of specific microstates by adding a bias potential to localize the Monte Carlo sampling, and then employs the ensemble reweighting equation to relate the statistics measured under the  
bias to those of the system of interest. Take, for example, a bias potential of the form

\[
U_B(M) = \frac{k}{2}(M - M_0)^2
\]

parameterized by a stiffness k and a minimum M0. In the limit that k is large, this  
potential will ensure that sampling occurs in the vicinity of M0. Employing many  
simulations with different values of M0 will enable the full range of M to be sampled.  
With the reweighting expression, A(M) can then be reconstructed provided a set of  
normalization constants, additive shifts to A(M), can be found in order to render  
the free energy a smooth function of M. The procedure is schematically shown in  
Figure 5.7, where biased histograms are generated, reweighted, and then shifted  
to make a continuous free-energy profile.

The evaluation of the normalization constants can be accomplished in many  
ways. Provided two estimates of A(M) taken from different biasing potentials have a  
region of M for which they overlap, a naive estimate is to just average the difference along the range of overlapping M. A slightly more robust way is to fit the different  
A(M)’s to a polynomial and then solve for the constant offset. More sophisticated  
ways go by acronyms **WHAM** and **BAR**.

The free energy surfaces computed from umbrella sampling are routinely used to  
demonstrate the existence of phase transitions and their conditions of coexistence in  
detailed models. This is done by studying the system size dependence of the free energy as a function of an order parameter. Taking the Ising model as an example, below its critical point the system undergoes a first-order phase transition between states with predominately up spins and predominately down spins. If a first-order transition exists, there must also be a surface that would separate the two phases. Otherwise, lacking a finite surface tension the two states would mix, resulting in a single phase.

The surface free energy is encoded in A(M), illustrated in Figure 5.8, as the reversible work to start in one stable phase and create an interface. This is found by the difference between the free energy at the barrier and that at its minimum. Reflecting the interface scaling, this barrier height should scale like N^{(d−1)/d}, or N^{1/2} in 2d. This is distinct from the 1/√N scaling of the width of the basin. Computing free energy profiles and studying the finite system size scaling of the barrier provides a means of demonstrating the stability of the two phases in the thermodynamic limit.
