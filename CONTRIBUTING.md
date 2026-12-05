# Contributing

Thank you for your interest in contributing!

## Reporting Issues

Please open an issue on GitHub with:
- Clear description of the problem
- Steps to reproduce (if applicable)
- Python version and package versions (numpy, scipy, matplotlib)

## Code Contributions

1. Fork and create a branch: `git checkout -b feature/your-feature`
2. Make your changes and test them:
   ```bash
   python single_coulomb/single_main.py
   python multi_coulomb/multi_main.py
   ```
   Regression tests (requires `pytest` in addition to `requirements.txt`):
   ```bash
   python -m pytest tests
   ```
3. Follow PEP 8 style and add docstrings for new functions
4. Push your branch and create a Pull Request

## Code Style

- Use clear variable names
- Add docstrings to functions and classes
- Keep lines under 100 characters
- Follow PEP 8 conventions

## License

By contributing, you agree your contributions will be licensed under CC0 1.0 Universal (same as this project).
