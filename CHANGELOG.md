# Changes

## 1.0.1 - 2026-12-05

- Record multi-centre errors after each update so final errors describe the returned estimates.
- Use true-parameter matching only for error evaluation, leaving reconstruction order data-dependent.
- Forward the requested noise level during multi-centre data generation.
- Generate sample filenames consistent with the loader and use saved noise metadata in convergence plots.
- Correct documentation and repository metadata, and clarify the scope and error norms of the examples.
- Add regression tests and reproducible plots from the existing saved inputs in `revision-results/`.

The reconstruction strategy, default numerical parameters and saved input data are unchanged.
