"""Multi Coulomb estimation error analysis: plot errors vs noise levels."""

import sys
import os

# Add parent directory (Numerics) to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import pickle
import numpy as np
import matplotlib.pyplot as plt

from coulomb_estimator import solve_multi_coulomb
from data_acquisition import generate_probe_points, normal_noise
from config import (
    num_coulomb,
    m_discrete,
    lambda_range,
    domain_size,
    los,
    multi_filename,
    pltnoise,
    pltconv,
)


def generate_iid_data(num_samples, sigma=0):
    """Generate and save multiple versioned data files.

    Creates num_samples data files with names ..._vXX.pkl where XX is zero-padded.
    Each file contains charge, position, local_averages, and Noise_std.

    Args:
        num_samples (int): Number of data files to generate.
        sigma (float): Noise standard deviation (default: 0 for noiseless).
    """

    # Ensure data directory exists and construct full path
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)

    # Extract base name without version suffix
    # base_name, ext = os.path.splitext(os.path.basename(multi_filename))
    # prefix = base_name.split("_v")[0] if "_v" in base_name else base_name

    print(f"Generating {num_samples} versioned data files...")
    start_total = time.time()

    for idx in range(num_samples):
        # Generate data
        start = time.time()
        lam, y, omega = generate_probe_points(
            m_discrete, lambda_range, domain_size, sigma, compl_rate=False
        )

        # Create versioned filename
        fname = f"{os.path.basename(multi_filename)}_v{idx + 1:02d}"
        fpath = os.path.join(data_dir, fname)

        # Save to file
        data = {
            "charge": lam,
            "position": y,
            "local_averages": omega,
            "Noise_std": sigma,
        }
        with open(fpath, "wb") as f:
            pickle.dump(data, f)

        end = time.time()
        print(f"Saved: {fname} ({idx + 1}/{num_samples}) - {end - start:.2f} s")

    end_total = time.time()
    print(f"Total elapsed time - data generation: {end_total - start_total:.2f} s")
    print(f"All files saved to: {data_dir}")


def plot_error_vs_noise(num_errors, num_samples):
    """Plot estimation errors over varying noise levels.

    Args:
        num_errors (int): Number of noise levels (log-spaced 10^-3 to 10^-(num_errors+2)).
        num_samples (int): Samples per noise level.
    """
    # Generate noise levels (log-spaced from 10^-12 to 10^-2)
    sigma_values = 10 ** (-np.arange(3, num_errors + 3, 1, dtype=np.float64))
    abs_errors = np.zeros((num_errors, num_samples))

    # Construct data path inside multi_coulomb/data/
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)

    omega_list = np.zeros(tuple([num_samples]) + tuple(m_discrete))
    lam_list = np.zeros(tuple([num_samples, num_coulomb]))
    y_list = np.zeros(tuple([num_samples, num_coulomb, 3]))

    base_name, ext = os.path.splitext(os.path.basename(multi_filename))
    prefix = base_name.split("_v")[0] if "_v" in base_name else base_name

    # Load all noiseless data samples
    print("Loading noiseless data samples...")
    for idx in range(num_samples):
        fname = f"{prefix}_v{idx + 1:02d}{ext}"
        print(f"Loading: {fname}")
        fpath = os.path.join(data_dir, fname)

        with open(fpath, "rb") as f:
            data = pickle.load(f)
        lam_list[idx] = np.asarray(data["charge"])
        y_list[idx] = np.asarray(data["position"])
        omega_list[idx] = np.asarray(data["local_averages"])
    print("All noiseless data loaded.")

    start = time.time()
    print("Starting error analysis over noise levels...")
    for i in range(num_errors):
        for j in range(num_samples):
            # Generate perturbed data from loaded noiseless data
            omega = normal_noise(omega_list[j], sigma_values[i])
            error_y, error_lam, it = solve_multi_coulomb(
                omega, lam_list[j], y_list[j], False
            )[2:]

            # Record maximum error (charge or position)
            abs_errors[i, j] = np.max([error_y[it - 1], error_lam[it - 1]])
        print(f"{i / num_errors * 100:.0f}%", end="\r")
    end = time.time()
    print("Error analysis completed.")
    print(f"Elapsed time: {end - start:.6f} seconds")

    # Plot
    plt.figure(figsize=(7, 5))

    # Scatter individual samples
    for i in range(num_errors):
        plt.scatter(
            sigma_values[i] * np.ones(num_samples),
            abs_errors[i, :],
            color="blue",
            s=2,
            alpha=0.5,
        )

    # Plot median
    median_errors = np.median(abs_errors, axis=1)
    plt.scatter(
        sigma_values, median_errors, marker="D", color="red", label="Median error", s=20
    )

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Noise level σ (log scale)")
    plt.ylabel("Max of absolute errors |Δλ|, |Δy| (log scale)")
    plt.title(
        f"Estimation errors vs noise (grid: {m_discrete[0]}×{m_discrete[1]}×{m_discrete[2]})"
    )
    # plt.legend()
    plt.gca().invert_xaxis()
    plt.tight_layout()

    # Save figure to multi_coulomb/figures/
    fig_dir = os.path.join(os.path.dirname(__file__), "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fname = os.path.join(fig_dir, f"multi_errors_c{num_coulomb}_m{m_discrete[0]}.png")
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.show()


def plot_convergence(m_discrete, sigma):
    """Plot convergence of iterative refinement (single run).
    Args:
        m_discrete (list): Grid resolution [nx, ny, nz].
        sigma (float): Noise standard deviation if data is generated.
    """

    # Construct data path inside multi_coulomb/data/
    data_dir = os.path.join(os.path.dirname(__file__), "data")
    os.makedirs(data_dir, exist_ok=True)
    filepath = os.path.join(data_dir, os.path.basename(multi_filename))

    # Data acquisition
    if los == "0":  # Load
        with open(filepath, "rb") as f:
            data = pickle.load(f)
        lam = data["charge"]
        y = data["position"]
        omega = data["local_averages"]

    elif los == "1":  # Sample and save
        start = time.time()
        lam, y, omega = generate_probe_points(
            m_discrete, lambda_range, domain_size, sigma, False
        )
        data = {
            "charge": lam,
            "position": y,
            "local_averages": omega,
            "Noise_std": sigma,
        }
        with open(filepath, "wb") as f:
            pickle.dump(data, f)
        end = time.time()
        print(f"Elapsed time - data acquisition: {end - start:.2f} s")
        print(f"Data saved to: {filepath}")

    elif los == "2":  # Sample without saving
        start = time.time()
        lam, y, omega = generate_probe_points(
            m_discrete, lambda_range, domain_size, sigma, False
        )
        end = time.time()
        print(f"Elapsed time - data acquisition: {end - start:.2f} s")

    else:
        raise ValueError("Invalid 'los' in config. Use '0', '1', or '2'.")

    # Parameter estimation
    start = time.time()
    error_y, error_lam, it = solve_multi_coulomb(omega, lam, y, False)[2:]
    end = time.time()
    print(f"Elapsed time - estimation: {end - start:.2f} s")

    # Print per-iteration errors
    print("\nConvergence (per iteration):")
    for k in range(it):
        print(f"  it {k+1:2d}: |Δy|={error_y[k]:.3e}, |Δλ|={error_lam[k]:.3e}")

    # Plot convergence
    plt.semilogy(
        range(1, it + 1), error_lam[0:it], marker="D", label="Charge error |Δλ|"
    )
    plt.semilogy(
        range(1, it + 1), error_y[0:it], marker="D", label="Position error |Δy|"
    )
    plt.xlabel("Iterations")
    plt.ylabel("Absolute errors (log scale)")
    plt.title(f"Convergence (K={num_coulomb}, σ={sigma:g}, m={m_discrete[0]})")
    plt.xticks(range(1, it + 1))
    # plt.grid(True, which="both", ls="--", alpha=0.3)
    plt.legend()
    plt.tight_layout()

    # Save figure to multi_coulomb/figures/
    fig_dir = os.path.join(os.path.dirname(__file__), "figures")
    os.makedirs(fig_dir, exist_ok=True)
    fname = os.path.join(fig_dir, f"multi_convergence_c{num_coulomb}.png")
    plt.savefig(fname, dpi=300, bbox_inches="tight")
    print(f"Saved: {fname}")
    plt.show()


if __name__ == "__main__":
    if pltnoise:
        if los == "1":
            generate_iid_data(num_samples=10, sigma=0)
        plot_error_vs_noise(num_errors=10, num_samples=10)
    if pltconv:
        plot_convergence(m_discrete=[100, 100, 100], sigma=1e-6)
