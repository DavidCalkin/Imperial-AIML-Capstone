import itertools
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.optimize import differential_evolution
from scipy.stats import norm

from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import Matern

from mpl_toolkits.mplot3d import Axes3D


# =====================================================
# USER SETTINGS
# =====================================================

CSV_FILE = "3d test_data.csv"
TARGET_COLUMN = "y"

XI = 0.01
GRID_SIZE = 100

# =====================================================
# LOAD DATA
# =====================================================

df = pd.read_csv(CSV_FILE)

feature_columns = [
    c for c in df.columns
    if c != TARGET_COLUMN
]

X = df[feature_columns].values
y = df[TARGET_COLUMN].values

n_dims = X.shape[1]

print()
print("===================================")
print(" Bayesian Optimisation")
print("===================================")
print()

print("Detected variables:")
for c in feature_columns:
    print("  ", c)

print()
print(f"Dimensions : {n_dims}")
print(f"Samples    : {len(X)}")


# =====================================================
# OPTIONAL TARGET TRANSFORMATION
# =====================================================

# Uncomment if necessary

# y = np.sign(y) * np.log10(np.abs(y) + 1e-300)


# =====================================================
# GP MODEL
# =====================================================

kernel = Matern(
    length_scale=np.ones(n_dims),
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
# FEATURE IMPORTANCE
# =====================================================

print("\nVariable Sensitivity")
print("--------------------")

length_scales = gp.kernel_.length_scale

for name, ls in zip(
        feature_columns,
        length_scales):

    print(
        f"{name:20s} {ls:10.5f}"
    )


# =====================================================
# EXPECTED IMPROVEMENT
# =====================================================

def expected_improvement(
        x,
        gp,
        y_best,
        xi=XI):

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

    return max(0.0, ei)


# =====================================================
# SEARCH BOUNDS
# =====================================================

bounds = []

for d in range(n_dims):

    low = X[:, d].min()
    high = X[:, d].max()

    span = high - low

    bounds.append(
        (
            low - 0.10 * span,
            high + 0.10 * span
        )
    )

print("\nSearch Bounds")

for name, b in zip(
        feature_columns,
        bounds):

    print(
        f"{name:20s} {b[0]:.4f}  ->  {b[1]:.4f}"
    )


# =====================================================
# ACQUISITION OPTIMISATION
# =====================================================

y_best = np.max(y)


def acquisition_objective(x):

    return -expected_improvement(
        x,
        gp,
        y_best
    )


result = differential_evolution(
    acquisition_objective,
    bounds,
    seed=42,
    polish=True
)

x_next = result.x

print("\nSuggested Next Experiment")
print("-------------------------")

for name, value in zip(
        feature_columns,
        x_next):

    print(
        f"{name:20s} {value:.6f}"
    )


# =====================================================
# SAVE RESULT
# =====================================================

recommendation = pd.DataFrame(
    [x_next],
    columns=feature_columns
)

recommendation.to_csv(
    "next_sample.csv",
    index=False
)

print("\nSaved next_sample.csv")


# =====================================================
# OPTIMISATION HISTORY
# =====================================================

plt.figure(figsize=(8, 5))

plt.plot(
    np.maximum.accumulate(y),
    linewidth=2
)

plt.xlabel("Sample Number")
plt.ylabel("Best Objective")
plt.title("Optimisation Progress")
plt.grid(True)

plt.tight_layout()
plt.show()


# =====================================================
# 2D VISUALISATION
# =====================================================

if n_dims == 2:

    print("\nGenerating 2D and 3D plots")

    x1 = np.linspace(
        bounds[0][0],
        bounds[0][1],
        GRID_SIZE
    )

    x2 = np.linspace(
        bounds[1][0],
        bounds[1][1],
        GRID_SIZE
    )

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

    mu, sigma = gp.predict(
        grid_points,
        return_std=True
    )

    MU = mu.reshape(
        GRID_SIZE,
        GRID_SIZE
    )

    SIGMA = sigma.reshape(
        GRID_SIZE,
        GRID_SIZE
    )

    EI = np.array([
        expected_improvement(
            p,
            gp,
            y_best
        )
        for p in grid_points
    ]).reshape(
        GRID_SIZE,
        GRID_SIZE
    )

    # -----------------------------------------------
    # Contours
    # -----------------------------------------------
    
    fig, ax = plt.subplots(
        1,
        3,
        figsize=(18, 6)
    )

    ax[0].contourf(X1, X2, MU, 30)
    ax[0].scatter(
        X[:,0],
        X[:,1],
        c="white",
        edgecolors="black"
    )
    ax[0].set_title("Posterior Mean")

    ax[1].contourf(
        X1,
        X2,
        SIGMA,
        30,
        cmap="plasma"
    )
    ax[1].scatter(
        X[:,0],
        X[:,1],
        c="white",
        edgecolors="black"
    )
    ax[1].set_title("Posterior Uncertainty")

    ax[2].contourf(
        X1,
        X2,
        EI,
        30,
        cmap="inferno"
    )
    ax[2].scatter(
        X[:,0],
        X[:,1],
        c="cyan",
        edgecolors="black"
    )
    ax[2].set_title("Expected Improvement")

    plt.tight_layout()
    plt.show()

    # -----------------------------------------------
    # 3D Surfaces
    # -----------------------------------------------

    fig = plt.figure(
        figsize=(21, 7)
    )

    ax1 = fig.add_subplot(
        131,
        projection='3d'
    )

    ax1.plot_surface(
        X1,
        X2,
        MU,
        cmap='viridis'
    )

    ax1.scatter(
        X[:,0],
        X[:,1],
        y,
        color='red'
    )

    ax1.set_title(
        'Posterior Mean'
    )

    ax2 = fig.add_subplot(
        132,
        projection='3d'
    )

    ax2.plot_surface(
        X1,
        X2,
        SIGMA,
        cmap='plasma'
    )

    ax2.set_title(
        'Posterior Uncertainty'
    )
    
    ax3 = fig.add_subplot(
        133,
        projection='3d'
    )

    ax3.plot_surface(
        X1,
        X2,
        EI,
        cmap='inferno'
    )

    ax3.scatter(
        x_next[0],
        x_next[1],
        np.max(EI),
        color='cyan',
        s=300,
        marker='*'
    )

    ax3.set_title(
        'Expected Improvement'
    )

    plt.tight_layout()
    plt.show()


# =====================================================
# N-DIMENSIONAL VISUALISATION
# =====================================================

if n_dims >= 3:

    print(
        "\nGenerating pairwise slices"
    )

    best_idx = np.argmax(y)
    x_fixed = X[best_idx].copy()

    pairs = list(
        itertools.combinations(
            range(n_dims),
            2
        )
    )

    n_pairs = min(
        len(pairs),
        6
    )

    fig, axes = plt.subplots(
        n_pairs,
        2,
        figsize=(10, 4 * n_pairs)
    )

    if n_pairs == 1:
        axes = np.array([axes])

    for row, (i, j) in enumerate(
            pairs[:n_pairs]):

        xi = np.linspace(
            bounds[i][0],
            bounds[i][1],
            GRID_SIZE
        )

        xj = np.linspace(
            bounds[j][0],
            bounds[j][1],
            GRID_SIZE
        )
        
        XI, XJ = np.meshgrid(
            xi,
            xj
        )

        xx = np.tile(
            x_fixed,
            (XI.size, 1)
        )

        xx[:, i] = XI.ravel()
        xx[:, j] = XJ.ravel()

        mu, sigma = gp.predict(
            xx,
            return_std=True
        )

        MU = mu.reshape(
            GRID_SIZE,
            GRID_SIZE
        )

        SIG = sigma.reshape(
            GRID_SIZE,
            GRID_SIZE
        )

        axes[row, 0].contourf(
            XI,
            XJ,
            MU,
            levels=20
        )

        axes[row, 0].set_title(
            f"Mean: "
            f"{feature_columns[i]} vs "
            f"{feature_columns[j]}"
        )        

        axes[row, 1].contourf(
            XI,
            XJ,
            SIG,
            levels=20,
            cmap='plasma'
        )

        axes[row, 1].set_title(
            f"Uncertainty: "
            f"{feature_columns[i]} vs "
            f"{feature_columns[j]}"
        )

    plt.tight_layout()
    plt.show()


print("\nFinished")