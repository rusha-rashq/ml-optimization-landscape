"""
ECE 50024 - Project 2026
Optimization Landscape Analysis of J(x) = ||y - f_theta(x)||^2
where f_theta(x) = h(Ax), h(z) = sigmoid with stiffness alpha and cutoff c

Experiments:
  1. Landscape Visualization (1D and 2D slices)
  2. Optimizer Comparison (SGD, Momentum, Adam, Projected GD)
  3. Parametric Sensitivity (varying alpha and c)

Run: python experiments.py
Outputs: PNG figures saved to ./figures/
"""

import os

import matplotlib.pyplot as plt
import numpy as np
from scipy.linalg import circulant

os.makedirs("figures", exist_ok=True)
plt.rcParams.update({"font.size": 12, "figure.dpi": 150})

# ─────────────────────────────────────────────
# Core model definitions
# ─────────────────────────────────────────────


def make_convolution_matrix(N, kernel=None):
    """Circulant convolution matrix from a kernel."""
    if kernel is None:
        # Simple smoothing kernel
        k = np.zeros(N)
        k[0] = 0.5
        k[1] = 0.25
        k[-1] = 0.25
    else:
        k = kernel
    return circulant(k).T  # shape (N, N)


def sigmoid(z, alpha, c):
    return 1.0 / (1.0 + np.exp(-alpha * (z - c)))


def sigmoid_deriv(z, alpha, c):
    s = sigmoid(z, alpha, c)
    return alpha * s * (1 - s)


def f_theta(x, A, alpha, c):
    return sigmoid(A @ x, alpha, c)


def cost(x, y, A, alpha, c):
    r = y - f_theta(x, A, alpha, c)
    return np.dot(r, r)


def grad_cost(x, y, A, alpha, c):
    z = A @ x
    r = y - sigmoid(z, alpha, c)
    ds = sigmoid_deriv(z, alpha, c)
    return -2.0 * (A.T @ (r * ds))


def project(x):
    """Project onto [0, 1]^N."""
    return np.clip(x, 0.0, 1.0)


# ─────────────────────────────────────────────
# Optimizers
# ─────────────────────────────────────────────


def run_pgd(x0, y, A, alpha, c, lr=0.1, n_iters=300):
    """Projected Gradient Descent."""
    x = x0.copy()
    losses = []
    for _ in range(n_iters):
        losses.append(cost(x, y, A, alpha, c))
        g = grad_cost(x, y, A, alpha, c)
        x = project(x - lr * g)
    return x, np.array(losses)


def run_sgd(x0, y, A, alpha, c, lr=0.1, n_iters=300):
    """Vanilla gradient descent (no projection)."""
    x = x0.copy()
    losses = []
    for _ in range(n_iters):
        losses.append(cost(x, y, A, alpha, c))
        g = grad_cost(x, y, A, alpha, c)
        x = x - lr * g
    return x, np.array(losses)


def run_momentum(x0, y, A, alpha, c, lr=0.05, beta=0.9, n_iters=300):
    """Projected Gradient Descent with Momentum."""
    x = x0.copy()
    v = np.zeros_like(x)
    losses = []
    for _ in range(n_iters):
        losses.append(cost(x, y, A, alpha, c))
        g = grad_cost(x, y, A, alpha, c)
        v = beta * v + g
        x = project(x - lr * v)
    return x, np.array(losses)


def run_adam(
    x0, y, A, alpha, c, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, n_iters=300
):
    """Adam with projection."""
    x = x0.copy()
    m = np.zeros_like(x)
    v = np.zeros_like(x)
    losses = []
    for t in range(1, n_iters + 1):
        losses.append(cost(x, y, A, alpha, c))
        g = grad_cost(x, y, A, alpha, c)
        m = beta1 * m + (1 - beta1) * g
        v = beta2 * v + (1 - beta2) * g**2
        m_hat = m / (1 - beta1**t)
        v_hat = v / (1 - beta2**t)
        x = project(x - lr * m_hat / (np.sqrt(v_hat) + eps))
    return x, np.array(losses)


def run_nesterov(x0, y, A, alpha, c, lr=0.05, beta=0.9, n_iters=300):
    """Nesterov Accelerated Gradient with projection."""
    x = x0.copy()
    v = np.zeros_like(x)
    losses = []
    for _ in range(n_iters):
        losses.append(cost(x, y, A, alpha, c))
        x_look = project(x - lr * beta * v)
        g = grad_cost(x_look, y, A, alpha, c)
        v = beta * v + g
        x = project(x - lr * v)
    return x, np.array(losses)


# ─────────────────────────────────────────────
# Experiment 1: 1D Landscape Visualization
# ─────────────────────────────────────────────


def experiment_1_landscape(N=16):
    print("Running Experiment 1: Landscape Visualization...")
    np.random.seed(42)
    A = make_convolution_matrix(N)
    y = (np.random.rand(N) > 0.5).astype(float)
    x_star = np.random.rand(N)  # reference point
    x_rand = np.random.rand(N)  # random direction

    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(
        "Experiment 1: Landscape Visualization (1D Slices of J(x))",
        fontsize=14,
        fontweight="bold",
    )

    alphas = [1.0, 5.0, 20.0]
    c = 0.5
    t_vals = np.linspace(-0.5, 1.5, 400)

    for col, alpha in enumerate(alphas):
        # 1D slice along a random direction through x_star
        J_vals = [cost(x_star + t * (x_rand - x_star), y, A, alpha, c) for t in t_vals]

        axes[0, col].plot(t_vals, J_vals, color="#2563eb", linewidth=2)
        axes[0, col].axvline(
            0, color="gray", linestyle="--", alpha=0.5, label="x_start"
        )
        axes[0, col].axvline(1, color="red", linestyle="--", alpha=0.5, label="x_end")
        axes[0, col].set_title(f"α = {alpha}, c = {c}")
        axes[0, col].set_xlabel("t (interpolation)")
        axes[0, col].set_ylabel("J(x)")
        axes[0, col].legend(fontsize=9)
        axes[0, col].grid(True, alpha=0.3)

    # 2D heatmap: vary two coordinates
    for col, alpha in enumerate(alphas):
        grid_size = 60
        v1 = np.linspace(0, 1, grid_size)
        v2 = np.linspace(0, 1, grid_size)
        Z = np.zeros((grid_size, grid_size))
        x_base = x_star.copy()
        idx1, idx2 = 0, 1  # vary first two dimensions
        for i, a in enumerate(v1):
            for j, b in enumerate(v2):
                x_tmp = x_base.copy()
                x_tmp[idx1] = a
                x_tmp[idx2] = b
                Z[j, i] = cost(x_tmp, y, A, alpha, c)

        im = axes[1, col].contourf(v1, v2, Z, levels=30, cmap="viridis")
        fig.colorbar(im, ax=axes[1, col])
        axes[1, col].set_title(f"2D Slice (α = {alpha})")
        axes[1, col].set_xlabel("x[0]")
        axes[1, col].set_ylabel("x[1]")

    plt.tight_layout()
    plt.savefig("figures/exp1_landscape.png", bbox_inches="tight")
    plt.close()
    print("  Saved: figures/exp1_landscape.png")


# ─────────────────────────────────────────────
# Experiment 2: Optimizer Comparison
# ─────────────────────────────────────────────


def experiment_2_optimizers(N=32):
    print("Running Experiment 2: Optimizer Comparison...")
    np.random.seed(0)
    A = make_convolution_matrix(N)
    y = (np.random.rand(N) > 0.5).astype(float)

    configs = [
        {"alpha": 2.0, "c": 0.5, "label": "Low Stiffness (α=2)"},
        {"alpha": 10.0, "c": 0.5, "label": "High Stiffness (α=10)"},
    ]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle(
        "Experiment 2: Optimizer Convergence Comparison", fontsize=14, fontweight="bold"
    )

    colors = {
        "PGD": "#2563eb",
        "Momentum": "#16a34a",
        "Adam": "#dc2626",
        "Nesterov": "#9333ea",
        "SGD": "#ea580c",
    }

    for ax, cfg in zip(axes, configs):
        alpha, c = cfg["alpha"], cfg["c"]
        x0 = np.random.rand(N) * 0.5 + 0.25  # warm start near center

        results = {
            "PGD": run_pgd(x0, y, A, alpha, c, lr=0.05, n_iters=400)[1],
            "Momentum": run_momentum(x0, y, A, alpha, c, lr=0.02, n_iters=400)[1],
            "Adam": run_adam(x0, y, A, alpha, c, lr=0.01, n_iters=400)[1],
            "Nesterov": run_nesterov(x0, y, A, alpha, c, lr=0.02, n_iters=400)[1],
            "SGD": run_sgd(x0, y, A, alpha, c, lr=0.05, n_iters=400)[1],
        }

        for name, losses in results.items():
            ax.semilogy(losses, label=name, color=colors[name], linewidth=2)

        ax.set_title(cfg["label"])
        ax.set_xlabel("Iteration")
        ax.set_ylabel("J(x)  [log scale]")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/exp2_optimizers.png", bbox_inches="tight")
    plt.close()
    print("  Saved: figures/exp2_optimizers.png")


# ─────────────────────────────────────────────
# Experiment 3: Parametric Sensitivity
# ─────────────────────────────────────────────


def experiment_3_sensitivity(N=24):
    print("Running Experiment 3: Parametric Sensitivity...")
    np.random.seed(7)
    A = make_convolution_matrix(N)
    y = (np.random.rand(N) > 0.5).astype(float)
    x0 = np.random.rand(N) * 0.5 + 0.25

    # --- 3a: vary alpha, fixed c ---
    alphas = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    c = 0.5
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Experiment 3: Parametric Sensitivity", fontsize=14, fontweight="bold")

    cmap = plt.cm.plasma
    for i, alpha in enumerate(alphas):
        color = cmap(i / len(alphas))
        _, losses = run_pgd(x0, y, A, alpha, c, lr=0.05, n_iters=500)
        axes[0].semilogy(losses, label=f"α={alpha}", color=color, linewidth=1.8)

    axes[0].set_title("Varying Stiffness α (c = 0.5, PGD)")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("J(x)  [log scale]")
    axes[0].legend(fontsize=9)
    axes[0].grid(True, alpha=0.3)

    # --- 3b: vary c, fixed alpha ---
    c_vals = [0.1, 0.3, 0.5, 0.7, 0.9]
    alpha = 5.0
    cmap2 = plt.cm.cool
    for i, c_val in enumerate(c_vals):
        color = cmap2(i / len(c_vals))
        _, losses = run_pgd(x0, y, A, alpha, c_val, lr=0.05, n_iters=500)
        axes[1].semilogy(losses, label=f"c={c_val}", color=color, linewidth=1.8)

    axes[1].set_title("Varying Cutoff c (α = 5, PGD)")
    axes[1].set_xlabel("Iteration")
    axes[1].set_ylabel("J(x)  [log scale]")
    axes[1].legend(fontsize=9)
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/exp3_sensitivity.png", bbox_inches="tight")
    plt.close()
    print("  Saved: figures/exp3_sensitivity.png")


# ─────────────────────────────────────────────
# Experiment 4: Gradient Norm vs Alpha (vanishing gradient analysis)
# ─────────────────────────────────────────────


def experiment_4_gradient_norms(N=32):
    print("Running Experiment 4: Gradient Norm Analysis...")
    np.random.seed(3)
    A = make_convolution_matrix(N)
    y = (np.random.rand(N) > 0.5).astype(float)
    x0 = np.random.rand(N) * 0.5 + 0.25
    c = 0.5

    alphas = np.linspace(0.5, 25, 50)
    grad_norms = []
    for alpha in alphas:
        g = grad_cost(x0, y, A, alpha, c)
        grad_norms.append(np.linalg.norm(g))

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle(
        "Experiment 4: Gradient Norm and Reconstruction Quality vs α",
        fontsize=13,
        fontweight="bold",
    )

    axes[0].plot(alphas, grad_norms, color="#dc2626", linewidth=2.5)
    axes[0].set_xlabel("Stiffness α")
    axes[0].set_ylabel("‖∇J(x₀)‖")
    axes[0].set_title("Gradient Norm at Initialization vs α")
    axes[0].grid(True, alpha=0.3)

    # Final reconstruction error after 300 PGD steps vs alpha
    final_losses = []
    for alpha in alphas:
        _, losses = run_pgd(x0, y, A, alpha, c, lr=0.05, n_iters=300)
        final_losses.append(losses[-1])

    axes[1].plot(alphas, final_losses, color="#2563eb", linewidth=2.5)
    axes[1].set_xlabel("Stiffness α")
    axes[1].set_ylabel("J(x) after 300 iterations")
    axes[1].set_title("Final Loss (PGD, 300 iters) vs α")
    axes[1].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/exp4_gradients.png", bbox_inches="tight")
    plt.close()
    print("  Saved: figures/exp4_gradients.png")


# ─────────────────────────────────────────────
# Experiment 5: Multi-start analysis (local minima count)
# ─────────────────────────────────────────────


def experiment_5_multistart(N=16, n_starts=50):
    print("Running Experiment 5: Multi-start Analysis (Local Minima)...")
    np.random.seed(99)
    A = make_convolution_matrix(N)
    y = (np.random.rand(N) > 0.5).astype(float)
    c = 0.5

    alphas = [1.0, 5.0, 15.0]
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle(
        "Experiment 5: Final Loss Distribution from Random Initializations",
        fontsize=13,
        fontweight="bold",
    )

    for ax, alpha in zip(axes, alphas):
        final_losses = []
        for _ in range(n_starts):
            x0 = np.random.rand(N)
            _, losses = run_pgd(x0, y, A, alpha, c, lr=0.05, n_iters=400)
            final_losses.append(losses[-1])

        ax.hist(final_losses, bins=15, color="#2563eb", edgecolor="white", alpha=0.85)
        ax.set_title(f"α = {alpha}\n(spread = {np.std(final_losses):.3f})")
        ax.set_xlabel("Final J(x)")
        ax.set_ylabel("Count")
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figures/exp5_multistart.png", bbox_inches="tight")
    plt.close()
    print("  Saved: figures/exp5_multistart.png")


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 55)
    print("ECE 50024 Project 2026 — Experiment Suite")
    print("=" * 55)
    experiment_1_landscape(N=16)
    experiment_2_optimizers(N=32)
    experiment_3_sensitivity(N=24)
    experiment_4_gradient_norms(N=32)
    experiment_5_multistart(N=16, n_starts=50)
    print("\nAll experiments complete. Figures saved to ./figures/")
    print("=" * 55)
