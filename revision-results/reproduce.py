"""Recheck the revision on saved data and regenerate the affected plots.

Run from the repository root with:
    python revision-results/reproduce.py
Existing input data and historical figures are left unchanged.
"""

import csv
import hashlib
import json
import os
from pathlib import Path
import pickle
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

os.environ.setdefault("MPLBACKEND", "Agg")
ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "multi_coulomb"), str(ROOT)]
import coulomb_estimator as estimator


def run_case(job):
    level, sample = job
    sigma = 10.0 ** (-level - 3)
    seed = 20261205 + level * 100 + sample
    path = ROOT / "multi_coulomb" / "data" / f"multi10_data_m100_v{sample:02d}.pkl"
    with path.open("rb") as f:
        data = pickle.load(f)
    assert data["Noise_std"] == 0
    omega = data["local_averages"] + np.random.default_rng(seed).normal(
        0, sigma, data["local_averages"].shape)
    charges, positions, ey, el, iterations = estimator.solve_multi_coulomb(
        omega, data["charge"], data["position"], compl_rate=False)
    perm = estimator.best_permutation(data["position"], positions)
    actual_y = float(np.linalg.norm(data["position"] - positions[perm]))
    actual_lam = float(np.linalg.norm(data["charge"] - charges[perm]))
    assert np.isfinite(charges).all() and np.isfinite(positions).all()
    np.testing.assert_allclose(ey[iterations - 1], actual_y, rtol=1e-12, atol=1e-14)
    np.testing.assert_allclose(el[iterations - 1], actual_lam, rtol=1e-12, atol=1e-14)
    return dict(level=level, sample=sample, sigma=sigma, seed=seed,
                iterations=iterations, position_error=actual_y, charge_error=actual_lam)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    jobs = [(level, sample) for level in range(10) for sample in range(1, 11)]
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(run_case, job) for job in jobs]
        for future in as_completed(futures):
            rows.append(future.result())
            if len(rows) % 10 == 0:
                print(f"Validated {len(rows)}/100 saved-data noise cases", flush=True)
    rows.sort(key=lambda row: (row["level"], row["sample"]))
    with (OUT / "noise-sweep.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    sigma_values = 10.0 ** (-np.arange(3, 13, dtype=float))
    errors = np.array([max(r["position_error"], r["charge_error"])
                       for r in rows]).reshape(10, 10)
    plt.figure(figsize=(7, 5))
    for i, sigma in enumerate(sigma_values):
        plt.scatter(np.full(10, sigma), errors[i], color="blue", s=2, alpha=0.5)
    plt.scatter(sigma_values, np.median(errors, axis=1), marker="D", color="red",
                label="Median error", s=10)
    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Noise level (standard deviation)")
    plt.ylabel("Maximum of position and charge error norms")
    plt.title("Estimation errors vs noise")
    plt.gca().invert_xaxis()
    plt.tight_layout()
    plt.savefig(OUT / "multi_errors_c10_m100.png", dpi=300, bbox_inches="tight")
    plt.close()

    # Exercise the original convergence plotting function, including saved metadata.
    import plotter
    original_savefig = plotter.plt.savefig
    def save_revision_figure(filename, *args, **kwargs):
        return original_savefig(OUT / Path(filename).name, *args, **kwargs)
    original_mode = plotter.los
    plotter.plt.savefig = save_revision_figure
    plotter.los = "0"
    try:
        plotter.plot_convergence([100, 100, 100], sigma=1e-6)
        title = plt.gca().get_title()
        assert "1e-05" in title
    finally:
        plt.close("all")
        plotter.plt.savefig = original_savefig
        plotter.los = original_mode

    inputs = sorted((ROOT / "multi_coulomb" / "data").glob("*.pkl"))
    summary = dict(noise_cases=len(rows), all_final_errors_checked=True,
                   seed_rule="20261205 + 100 * level + sample (sample=1..10)",
                   workers=4,
                   max_iterations=max(r["iterations"] for r in rows),
                   cases_at_iteration_limit=sum(r["iterations"] == estimator.max_approx_step
                                                for r in rows),
                   convergence_noise_std=1e-5, convergence_title=title,
                   environment=dict(python=sys.version.split()[0], numpy=np.__version__,
                                    scipy=__import__("scipy").__version__,
                                    matplotlib=matplotlib.__version__),
                   inputs={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in inputs})
    (OUT / "validation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps({k:v for k,v in summary.items() if k != "inputs"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
