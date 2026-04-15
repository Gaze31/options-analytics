import numpy as np
import matplotlib.pyplot as plt
import os

def simulate_paths(S, T, r, sigma, n_paths=50, n_steps=252):
    dt = T/n_steps
    paths = np.zeros((n_paths, n_steps+1))
    paths[:, 0] = S
    for t in range(1, n_steps+1):
        Z = np.random.standard_normal(n_paths)
        paths[:, t] = paths[:, t-1] * np.exp((r - 0.5*sigma**2)*dt + sigma*np.sqrt(dt)*Z)
    return paths

def plot_paths(paths, S, K, T, title="Monte Carlo Simulation"):
    fig, ax = plt.subplots(figsize=(12, 6))
    t = np.linspace(0, T, paths.shape[1])
    for i in range(min(50, paths.shape[0])):
        ax.plot(t, paths[i], alpha=0.3, linewidth=0.8, color="#1D9E75")
    ax.axhline(K, color="#E24B4A", linewidth=2, linestyle="--", label=f"Strike K={K}")
    ax.axhline(S, color="#534AB7", linewidth=1.5, linestyle=":", label=f"Spot S={S}")
    ax.set_title(title)
    ax.set_xlabel("Time (years)")
    ax.set_ylabel("Stock Price")
    ax.legend()
    ax.grid(True, alpha=0.3)
    plt.tight_layout()
    save_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(save_dir, exist_ok=True)
    plt.savefig(os.path.join(save_dir, "monte_carlo_paths.png"), dpi=150, bbox_inches="tight")
    plt.show()
    print("Chart saved.")
