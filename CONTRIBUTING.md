# Contributing to Distributed Training Profiler

Thank you for your interest in contributing! This document provides guidelines for contributing to the project.

## Code of Conduct

This project follows a code of conduct that all contributors are expected to uphold. Please be respectful and professional in all interactions.

## How to Contribute

### Reporting Bugs

If you find a bug, please create an issue with:
- Clear description of the problem
- Steps to reproduce
- Expected vs actual behavior
- System information (GPU, CUDA version, PyTorch version)
- Relevant logs or profiling data

### Suggesting Enhancements

Enhancement suggestions are welcome! Please create an issue with:
- Clear description of the enhancement
- Use cases and benefits
- Potential implementation approach

### Pull Requests

1. **Fork the repository** and create a new branch
2. **Make your changes** with clear, focused commits
3. **Add tests** for new functionality
4. **Update documentation** as needed
5. **Run tests** to ensure everything passes
6. **Submit a pull request** with a clear description

## Development Setup

```bash
# Clone your fork
git clone https://github.com/yourusername/distributed-training-profiler.git
cd distributed-training-profiler

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install in development mode
pip install -e ".[dev]"

# Run tests
pytest tests/
```

## Code Style

- Follow PEP 8 guidelines
- Use type hints where appropriate
- Write docstrings for all public functions and classes
- Keep functions focused and modular

Format code with:
```bash
black src/ tests/
flake8 src/ tests/
mypy src/
```

## Testing

- Write unit tests for new functionality
- Include integration tests for distributed features
- Use pytest fixtures for common setups
- Aim for >80% code coverage

Run tests:
```bash
# All tests
pytest tests/ -v

# Specific test
pytest tests/test_communication.py -v

# With coverage
pytest tests/ --cov=src --cov-report=html
```

## Documentation

- Update README.md for user-facing changes
- Add docstrings for new functions/classes
- Include examples in docstrings
- Update configuration documentation

## Performance Benchmarks

When contributing optimizations:
1. Run baseline benchmarks
2. Implement your optimization
3. Run new benchmarks
4. Document performance improvements
5. Include profiling data in PR

Example:
```bash
# Baseline
bash scripts/run_experiments.sh

# Your optimization
# ... make changes ...

# New benchmark
bash scripts/run_experiments.sh

# Compare results
python scripts/compare_results.py --baseline results/baseline --optimized results/optimized
```

## Commit Messages

Use clear, descriptive commit messages:
- Start with a verb (Add, Fix, Update, Remove)
- Keep first line under 72 characters
- Add detailed description if needed

Good examples:
```
Add gradient accumulation support to DDP wrapper
Fix NCCL trace parsing for multi-node setups
Update profiling documentation with roofline example
```

## Areas for Contribution

We especially welcome contributions in:

### High Priority
- [ ] DeepSpeed ZeRO integration
- [ ] Automatic bucket size tuning
- [ ] Multi-node profiling improvements
- [ ] Roofline model generator

### Medium Priority
- [ ] Additional model architectures
- [ ] AMD GPU support (ROCm)
- [ ] Advanced visualization tools
- [ ] Performance regression tests

### Nice to Have
- [ ] Web UI for result visualization
- [ ] Automated optimization recommendations
- [ ] Integration with MLOps platforms
- [ ] Cloud deployment guides

## Review Process

All pull requests go through:
1. Automated tests (CI/CD)
2. Code review by maintainers
3. Performance validation (for optimization PRs)
4. Documentation review

Expect feedback within 3-5 business days.

## Questions?

- Open an issue for questions
- Join discussions in GitHub Discussions
- Check existing issues and PRs

## License

By contributing, you agree that your contributions will be licensed under the MIT License.

---

Thank you for helping make distributed training more efficient! 🚀
