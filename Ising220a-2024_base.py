import numpy as np
from numba import njit
import matplotlib.pyplot as plt


@njit(parallel=False)
def energy(spins):
    en = 0

    for i in range(Nx):
        for j in range(Nx):
            up = spins[i, (j + 1) % Nx]
            down = spins[i, (j - 1) % Nx]
            left = spins[(i - 1) % Nx, j]
            right = spins[(i + 1) % Nx, j]
            neighs = up + down + left + right
            en -= J * spins[i, j] * neighs / 2 + h * spins[i, j]

    return en


@njit(parallel=False)
def monte_carlo(spins, kBT):

    for n in range(N):
        i = np.random.randint(Nx)
        j = np.random.randint(Nx)
        spins = flip(i, j, spins, kBT)
    return spins


# Try to flip spin
@njit(parallel=False)
def flip(i, j, spins, kBT):
    spinx = spins[i][j]
    up = spins[i][(j + 1) % Nx]
    down = spins[i][(j - 1) % Nx]
    left = spins[(i - 1) % Nx][j]
    right = spins[(i + 1) % Nx][j]
    neighs = up + down + left + right

    deltaE = ###[Insert]####
    if (np.random.random() < ###[Insert]###):
        spins[i][j] = -spinx
    return spins


Nx = 100  ## number of xgrid, equals to ygrid
N = Nx * Nx  ## total number of spins
J = 1.0  ## exchange coupling
h = 0.0  ## external field
kBT = 2.1

# Flag for initial condition
# 1- ordered (all up) 0-random
orderedt0 = 0

# Initial condition
if orderedt0:  ## ordered
    spins = np.zeros((Nx, Nx)) + 1
else:  ## random
    spins = np.reshape(np.random.randint(0, 2, N) * 2 - 1, (Nx, Nx))

steps = 1000
stat = 10

imflag = 1

if imflag:
    fig, ax = plt.subplots(1, 1, figsize=(5, 5))
    ax.set_aspect("equal")
    ax.set_xlim(-0.5, Nx - 0.5)
    ax.set_ylim(-0.5, Nx - 0.5)
    plt.setp(ax, xticks=[], yticks=[])
    img = ax.imshow(spins, cmap="winter", interpolation="None")
    plt.draw()

avmag = []
aven = []

print("Step m <m> E <E>")


with open("result.dat", "w") as f:
    for step in range(steps):
        spins = monte_carlo(spins, kBT)
        if step % stat == 0:
            mag = np.sum(spins)
            avmag.append(mag)
            en = energy(spins)
            aven.append(en)
            print(
                step,
                mag / N,
                np.mean(avmag) / N,
                en / N,
                np.mean(aven) / N,
                np.var(aven) / N,
            )
            f.write(
                "%d\t%5.5f\t%5.5f\t%5.5f\t%5.5f\t%5.5f\n"
                % (
                    step,
                    mag / N,
                    np.mean(avmag) / N,
                    en / N,
                    np.mean(aven) / N,
                    np.var(aven) / N,
                )
            )
            if imflag:
                img.set_data(spins)
                fig.canvas.draw()
                plt.pause(0.05)
        if step == steps - 1:
            plt.pause(10)
