# Multi Coulomb Parameter Estimation

## Overview

Estimates charge (λ) and position (y) for multiple Coulomb sources from noisy local averages using iterative refinement with Hungarian algorithm matching.

## Algorithm

**Iterative Refinement:**
1. Detect source candidates from potential maxima
2. Iteratively refine positions (search in local boxes)
3. Estimate charges (using isolated regions)
4. Stop when convergence threshold reached

## Files

| File | Purpose |
|------|---------|
| `multi_main.py` | Entry point; orchestrates data generation and estimation |
| `data_acquisition.py` | Generates synthetic data; computes local averages |
| `coulomb_estimator.py` | Core iterative refinement algorithm |
| `plotter.py` | Error analysis; plots errors vs. noise levels |
| `config.py` | Configuration parameters (grid, noise, optimization) |
| `data/` | Data storage directory (created at runtime) |
| `figures/` | Output plots and figures |

## Configuration

Edit `config.py` for key parameters:
- `domain_size`, `m_discrete` - domain and grid resolution
- `num_coulomb` - number of sources (typical: 2-5)
- `y_dist` - minimum separation between sources
- `sigma` - noise level (higher = harder)
- `lambda_range` - charge parameter range
- **Refinement:** `box_size1`, `box_size2`, `max_approx_step`, `prec_step`
- `los` - "0": load, "1": save, "2": sample only (used by main, time-expensive for plotter)
- **Plotting:**
  - `pltnoise` - whether to plot error vs. noise
  - `pltconv` - whether to plot convergence behavior
  - `multi_filename` - base filename for data storage (e.g., `multi10_data_m100.pkl`)

**Note:** Generating multiple samples with `los="1"` is very time consuming. Use `generate_iid_data()` once, then reuse the saved data for efficient error sweeps.

## Usage

**Run estimation:**
```bash
python multi_main.py
```

**Error analysis (plotting errors vs. noise levels):**

The `plotter.py` workflow has two stages:

1. **Generate sample data (one-time setup):**
   ```bash
   from plotter import generate_iid_data
   generate_iid_data(num_samples=10, sigma=0)
   ```
   Creates versioned data files (`multi10_data_m100_v01.pkl`, etc.) in the `data/` directory for reuse across noise sweeps.

2. **Plot error vs. noise:**
   ```bash
   python plotter.py
   ```
   Loads pre-generated noiseless samples, applies varying noise levels, and plots estimation errors. This is much faster than regenerating data for each noise level.

**Configuration:**
- Set `pltnoise = True` in `config.py` to enable error plotting
- Set `num_samples` (samples per noise level) and `num_errors` (number of noise levels) as function arguments

## Algorithm

Uses superposed potential: Φ(x) = Σ λ_n / ||x - y_n||

Iterative refinement:
1. Refine positions in local boxes
2. Estimate charges in isolated regions
3. Match sources with Hungarian algorithm
4. Repeat until convergence

## Key Parameters

- `box_size1` - position search width (tight)
- `box_size2` - charge estimation width (wider)
- `max_approx_step` - iteration limit
- `prec_step` - convergence tolerance
- `y_dist` - minimum source separation

## Troubleshooting

- **Convergence:** Increase `max_approx_step`, reduce `prec_step`
- **Poor position:** Increase `box_size1` or `m_discrete`
- **Poor charge:** Increase `box_size2` or `y_dist`
- **Slow:** Use `integration_mode = "fast"` or reduce grid size
- **Separation error:** Increase `domain_size` or reduce `num_coulomb`
