import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import differential_evolution
from scipy.stats import norm

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from mpl_toolkits.mplot3d import Axes3D


# =====================================================
# LOAD DATA
# =====================================================

CSV_FILE = "2d test_data.csv"

df = pd.read_csv(CSV_FILE)

X = df[["x1", "x2"]].values
y = df["y"].values

print(f"\nLoaded {len(X)} samples")


# =====================================================
# OPTIONAL TARGET SCALING
# =====================================================

# Uncomment if objective values span many orders
# of magnitude and GP fitting becomes unstable.

# y = np.sign(y) * np.log10(np.abs(y) + 1e-300)


# =====================================================
# FIT GP MODEL
# =====================================================

kernel = Matern(
    length_scale=[0.2, 0.2],
    length_scale_bounds=(1e-3, 10),
    nu=2.5
)

gp = GaussianProcessRegressor(
    kernel=kernel,
    alpha=1e-6,
    normalize_y=True,
    n_restarts_optimizer=10,
    random_state=42
)

gp.fit(X, y)

print("\nOptimised Kernel:")
print(gp.kernel_)


# =====================================================
# EXPECTED IMPROVEMENT
# =====================================================

def expected_improvement(
        x,
        gp,
        y_best,
        xi=0.01):

    x = np.asarray(x).reshape(1, -1)

    mu, sigma = gp.predict(
        x,
        return_std=True
    )

    mu = mu[0]
    sigma = sigma[0]

    if sigma < 1e-12:
        return 0.0

    improvement = mu - y_best - xi

    z = improvement / sigma

    ei = (
        improvement * norm.cdf(z)
        + sigma * norm.pdf(z)
    )

    return max(ei, 0.0)


# =====================================================
# OPTIMISE ACQUISITION FUNCTION
# =====================================================

y_best = np.max(y)

bounds = [
    (0.0, 1.0),
    (0.0, 1.0)
]


def acquisition_objective(x):

    return -expected_improvement(
        x,
        gp,
        y_best,
        xi=0.01
    )


result = differential_evolution(
    acquisition_objective,
    bounds,
    seed=42,
    polish=True
)

x_next = result.x

print("\nSuggested next sample")
print(f"x1 = {x_next[0]:.6f}")
print(f"x2 = {x_next[1]:.6f}")


# =====================================================
# CREATE EVALUATION GRID
# =====================================================

grid_size = 150

x1 = np.linspace(0, 1, grid_size)
x2 = np.linspace(0, 1, grid_size)

X1, X2 = np.meshgrid(
    x1,
    x2
)

grid_points = np.column_stack(
    [
        X1.ravel(),
        X2.ravel()
    ]
)


# =====================================================
# GP PREDICTIONS
# =====================================================

mu, sigma = gp.predict(
    grid_points,
    return_std=True
)

MU = mu.reshape(grid_size, grid_size)
SIGMA = sigma.reshape(grid_size, grid_size)


# =====================================================
# EI SURFACE
# =====================================================

EI = np.zeros(len(grid_points))

for i, point in enumerate(grid_points):

    EI[i] = expected_improvement(
        point,
        gp,
        y_best,
        xi=0.01
    )

EI = EI.reshape(
    grid_size,
    grid_size
)

ei_next = expected_improvement(
    x_next,
    gp,
    y_best
)


# =====================================================
# 2D PLOTS
# =====================================================

fig, ax = plt.subplots(
    1,
    3,
    figsize=(18, 6)
)

# Posterior Mean
c1 = ax[0].contourf(
    X1,
    X2,
    MU,
    levels=30,
    cmap='viridis'
)

ax[0].scatter(
    X[:,0],
    X[:,1],
    c='white',
    edgecolors='black'
)

ax[0].plot(
    x_next[0],
    x_next[1],
    'r*',
    markersize=15
)

ax[0].set_title("Posterior Mean")
ax[0].set_xlabel("x1")
ax[0].set_ylabel("x2")

fig.colorbar(c1, ax=ax[0])


# Posterior Uncertainty
c2 = ax[1].contourf(
    X1,
    X2,
    SIGMA,
    levels=30,
    cmap='plasma'
)

ax[1].scatter(
    X[:,0],
    X[:,1],
    c='white',
    edgecolors='black'
)

ax[1].plot(
    x_next[0],
    x_next[1],
    'c*',
    markersize=15
)

ax[1].set_title("Posterior Uncertainty")
ax[1].set_xlabel("x1")
ax[1].set_ylabel("x2")

fig.colorbar(c2, ax=ax[1])


# Expected Improvement
c3 = ax[2].contourf(
    X1,
    X2,
    EI,
    levels=30,
    cmap='inferno'
)

ax[2].scatter(
    X[:,0],
    X[:,1],
    c='cyan',
    edgecolors='black'
)

ax[2].plot(
    x_next[0],
    x_next[1],
    'w*',
    markersize=15
)

ax[2].set_title("Expected Improvement")
ax[2].set_xlabel("x1")
ax[2].set_ylabel("x2")

fig.colorbar(c3, ax=ax[2])

plt.tight_layout()


# =====================================================
# 3D PLOTS
# =====================================================

fig = plt.figure(
    figsize=(21, 7)
)

# -----------------------------------------------------
# Posterior Mean
# -----------------------------------------------------

ax1 = fig.add_subplot(
    131,
    projection='3d'
)

surf1 = ax1.plot_surface(
    X1,
    X2,
    MU,
    cmap='viridis',
    linewidth=0,
    antialiased=True
)

ax1.scatter(
    X[:,0],
    X[:,1],
    y,
    color='red',
    s=40
)

ax1.set_title("Posterior Mean")
ax1.set_xlabel("x1")
ax1.set_ylabel("x2")
ax1.set_zlabel("Mean")

fig.colorbar(
    surf1,
    ax=ax1,
    shrink=0.6
)

# -----------------------------------------------------
# Posterior Uncertainty
# -----------------------------------------------------

ax2 = fig.add_subplot(
    132,
    projection='3d'
)

surf2 = ax2.plot_surface(
    X1,
    X2,
    SIGMA,
    cmap='plasma',
    linewidth=0,
    antialiased=True
)

ax2.scatter(
    X[:,0],
    X[:,1],
    np.zeros(len(X)),
    color='white',
    edgecolors='black',
    s=40
)

ax2.set_title("Posterior Uncertainty")
ax2.set_xlabel("x1")
ax2.set_ylabel("x2")
ax2.set_zlabel("σ")

fig.colorbar(
    surf2,
    ax=ax2,
    shrink=0.6
)

# -----------------------------------------------------
# Expected Improvement
# -----------------------------------------------------

ax3 = fig.add_subplot(
    133,
    projection='3d'
)

surf3 = ax3.plot_surface(
    X1,
    X2,
    EI,
    cmap='inferno',
    linewidth=0,
    antialiased=True
)

ax3.scatter(
    x_next[0],
    x_next[1],
    ei_next,
    color='cyan',
    marker='*',
    s=250
)

ax3.set_title("Expected Improvement")
ax3.set_xlabel("x1")
ax3.set_ylabel("x2")
ax3.set_zlabel("EI")

fig.colorbar(
    surf3,
    ax=ax3,
    shrink=0.6
)

plt.tight_layout()
plt.show()


# =====================================================
# SAVE RECOMMENDATION
# =====================================================

recommendation = pd.DataFrame(
    {
        "x1": [x_next[0]],
        "x2": [x_next[1]]
    }
)

recommendation.to_csv(
    "next_sample.csv",
    index=False
)

print("\nRecommendation saved to:")
print("next_sample.csv")