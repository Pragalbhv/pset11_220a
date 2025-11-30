# Problem Set 11 Specification - Ising Model Simulation

## Due Date
**Sunday, November 30**

## Overview
This assignment involves Monte Carlo simulations of a two-dimensional Ising magnet using Metropolis Monte Carlo methods.

---

## Code Requirements

### 1. Code Modifications
- **Complete missing sections**: Fill in code where marked with `######[Insert]#######`
- **Submission rule**: Print ONLY the lines of code you have changed
- **DO NOT**: Print unchanged code (penalty includes point deductions and "tree nymph toll")
- For loops/ other code changes, implement by changing arguements.
- **DO NOT**: edit Ising220a-2024_base.py - use it to reference changes. Each step, file difference  much be 
- **DO NOT**: Excessively modify functions in Ising220a-2024.py. Chainging the reference objects, function signatures, etc. is not encouraged.
- Utilize the functions in Ising220a-2024.py in notebooks for answering questions. Notebooks should be used to run loops, produce plots etc. While the functions for utilities, say c(rij) should be implemented in Ising220a-2024.py
- 

### 2. System Size Requirements
- Minimum lattice size: **N = 15 × 15 spins** (unless otherwise indicated)
- Exception: Some problems specify different sizes (e.g., EC problems use 10×10 or 20×20)

### 3. Trajectory Analysis
- Examine trajectories during calculations (e.g., instantaneous net magnetization vs. number of steps)
- Generate snapshot images of model system as PNG files