# Learning Coulomb Potentials in Continuous Space

Code for estimating Coulomb potential parameters in continuous space.

The software was developed by Tim Möbus. The associated research paper was written
by Andreas Bluhm, Marius Lemm, Tim Möbus and Oliver Siebert.

**Paper:** [arXiv:2510.08471](https://arxiv.org/abs/2510.08471) - "Learning Coulomb Potentials and Beyond with Fermions in Continuous Space"

## Quick Start

**Installation:**
```bash
git clone https://github.com/moebustim/learning_coulomb_potentials_in_continuous_space.git
pip install numpy scipy matplotlib
```

**Single Coulomb (linear solver):**
```bash
cd single_coulomb
python single_main.py
```

**Multi Coulomb (iterative refinement):**
```bash
cd multi_coulomb
python multi_main.py
```

See module READMEs for detailed documentation.

## Project Structure

```
├── geometry.py                 # Shared utilities (space/grid helpers)
├── single_coulomb/             # Single source estimation (linear solver)
│   ├── config.py               # Config (domain, noise, integration, I/O)
│   ├── single_main.py          # Entry point (load/generate → estimate)
│   ├── data_acquisition.py   # Probe generation + local averages
│   ├── coulomb_estimator.py  # Linear system solver (λ, y)
│   ├── plotter.py       # Error vs noise plots
│   ├── data/                   # Generated data
│   └── figures/                # Generated figures
└── multi_coulomb/              # Multiple sources (iterative refinement)
  ├── config.py               # Config (sources, refinement, I/O)
  ├── multi_main.py          # Entry point (load/generate → estimate)
  ├── data_acquisition.py     # Probe generation + local averages
  ├── coulomb_estimator.py    # Iterative refinement + matching
  ├── plotter.py              # Error vs noise + convergence plots
  ├── data/                   # Generated data
  └── figures/                # Generated figures
```

## Scope of the numerical examples

The data are local averages computed by classical quadrature with added Gaussian noise.
The examples illustrate classical post-processing, rather than simulating the quantum
measurement protocol or verifying its experimental resource bounds. Charges are positive
in the supplied examples. The multi-centre solver takes the number of centres `num_coulomb`
as input, selects probe points from the data, and refines positions successively in place.
It is a practical variant of the reconstruction, rather than an implementation of every
probe-selection and centre-counting step in the proof. True parameters are used only to
match and evaluate estimation errors, not to determine the reconstruction order.

The multi-centre error histories record errors after each completed refinement step.
Position errors use the Euclidean norm of all coordinate errors (the Frobenius norm
for the position array), and charge errors use the Euclidean norm. They are not
maximum per-centre errors. With `los="0"`, convergence plots use the noise level
recorded in the saved data, rather than the requested generation noise level.

## Checking this revision

Run `python -m pytest tests` after installing `requirements.txt` and `pytest`.
The focused tests check truth-independent reconstruction, final-error bookkeeping,
noise forwarding, sample filenames and saved-data plot labels.

`python revision-results/reproduce.py` reuses the ten saved noiseless multi-centre
samples for the full 10-by-10 noise sweep, checks final errors against the returned
estimates, and regenerates the affected plots in `revision-results/`. It also
regenerates the convergence plot using the saved base sample and its recorded
noise level. Random seeds, results and input-file hashes are recorded beside the
plots. Existing input data and historical figures are not overwritten.

The corrected multi-centre figures for this release are in `revision-results/`.
The figures shipped in `multi_coulomb/figures/` are retained from version 1.0.0.

## Configuration

Each module has `config.py` with key parameters:
- `domain_size`, `m_discrete` - domain and grid
- `sigma` - noise level
- `lambda_range` - charge parameter range
- `los` - "0": load, "1": save, "2": sample only

See module documentation for full details.

## License

- Code: CC0 1.0 Universal (Public Domain)
- Paper: Creative Commons Attribution 4.0 International

## Citation

```bibtex
@misc{Bluhm.2025,
  doi = {10.48550/ARXIV.2510.08471},
  url = {https://arxiv.org/abs/2510.08471},
  author = {Bluhm,  Andreas and Lemm,  Marius and M\"{o}bus,  Tim and Siebert,  Oliver},
  title = {Learning Coulomb Potentials and Beyond with Fermions in Continuous Space},
  publisher = {arXiv},
  year = {2025},
  copyright = {Creative Commons Attribution 4.0 International}
}
```
