# Contributing to Vietnamese LLM Fine-Tuning

Thank you for your interest in contributing to this project! We welcome contributions from the community.

## Ways to Contribute

There are many ways you can contribute to this project:

- **Report Bugs**: Found a bug? Open an issue with details
- **Suggest Features**: Have an idea? Share it in discussions
- **Improve Documentation**: Help make our docs clearer and more comprehensive
- **Submit Pull Requests**: Fix bugs, add features, or improve code
- **Share Results**: Train the model and share your VMLU scores
- **Add Examples**: Create tutorials, notebooks, or use cases

## Getting Started

### 1. Fork and Clone

```bash
# Fork the repository on GitHub, then:
git clone https://github.com/YOUR_FORK_USERNAME/vietnamese-llm-finetuning.git
cd vietnamese-llm-finetuning

# Add upstream remote
git remote add upstream https://github.com/andreidhoang/vietnamese-llm-finetuning.git
```

### 2. Set Up Development Environment

```bash
# Create virtual environment
python3 -m venv venv
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Install development tools
pip install black flake8 pytest
```

### 3. Create a Branch

```bash
# Create a new branch for your feature or bugfix
git checkout -b feature/your-feature-name
# or
git checkout -b fix/bug-description
```

## Development Guidelines

### Code Style

We follow [PEP 8](https://pep8.org/) style guidelines for Python code.

**Format your code**:
```bash
# Use black for automatic formatting
black fine-tuning/

# Check for style issues
flake8 fine-tuning/
```

### Code Quality

- Write clear, readable code with meaningful variable names
- Add docstrings to functions and classes
- Include type hints where appropriate
- Add comments for complex logic
- Keep functions focused and modular

**Example**:
```python
def format_vmlu_prompt(example: dict, tokenizer) -> str:
    """
    Format VMLU question with ChatML template.

    Args:
        example: Dictionary containing 'question' and 'choices'
        tokenizer: HuggingFace tokenizer with chat template

    Returns:
        Formatted prompt string ready for model input
    """
    choices_text = "\n".join(example['choices'])
    # ... rest of implementation
```

### Testing

- Write tests for new features
- Ensure existing tests pass
- Test on clean environment before submitting

```bash
# Run tests
pytest tests/

# Run specific test
pytest tests/test_data_processing.py
```

### Documentation

- Update README.md if adding new features
- Add docstrings to new functions
- Update relevant documentation in docs/
- Include usage examples

## Pull Request Process

### 1. Before Submitting

- [ ] Code follows style guidelines (run `black` and `flake8`)
- [ ] All tests pass
- [ ] Documentation is updated
- [ ] Commit messages are clear and descriptive
- [ ] Branch is up to date with main

```bash
# Update your branch
git fetch upstream
git rebase upstream/main
```

### 2. Commit Messages

Write clear, descriptive commit messages:

**Good**:
```
Add VMLU subject-level evaluation breakdown

- Extract subject information from VMLU dataset
- Calculate per-subject accuracy metrics
- Add subject statistics to output JSON
```

**Bad**:
```
Update code
Fix bug
```

### 3. Submit Pull Request

1. Push your branch to your fork
2. Open a Pull Request on GitHub
3. Fill out the PR template
4. Link related issues (e.g., "Fixes #123")

**PR Title Format**:
- `Feature: Add XYZ`
- `Fix: Resolve issue with XYZ`
- `Docs: Update XYZ documentation`
- `Refactor: Improve XYZ implementation`

### 4. Review Process

- Maintainers will review your PR
- Address feedback and requested changes
- Once approved, your PR will be merged
- Celebrate your contribution! 🎉

## Reporting Bugs

When reporting bugs, please include:

1. **Description**: What happened vs. what you expected
2. **Steps to Reproduce**: Detailed steps to recreate the bug
3. **Environment**:
   - OS (Ubuntu 22.04, Windows 11, etc.)
   - Python version
   - GPU model and VRAM
   - Package versions (`pip list`)
4. **Error Messages**: Full error traceback
5. **Screenshots**: If applicable

**Use this template**:

```markdown
**Describe the bug**
Clear description of what the bug is.

**To Reproduce**
Steps to reproduce:
1. Run command '...'
2. See error

**Expected behavior**
What you expected to happen.

**Environment**
- OS: [e.g., Ubuntu 22.04]
- Python: [e.g., 3.10.12]
- GPU: [e.g., A100 80GB]
- Transformers: [e.g., 4.38.0]

**Error message**
```
Paste full error traceback here
```

**Additional context**
Any other relevant information.
```

## Feature Requests

When suggesting features:

1. **Use Case**: Explain the problem this solves
2. **Proposed Solution**: How would it work?
3. **Alternatives**: What alternatives have you considered?
4. **Impact**: Who would benefit from this?

## Questions and Discussions

For questions or general discussions:

- Use [GitHub Discussions](https://github.com/andreidhoang/vietnamese-llm-finetuning/discussions)
- Check existing documentation in `docs/`
- Search closed issues for similar questions

## Code of Conduct

### Our Standards

- Be respectful and inclusive
- Welcome newcomers and help them learn
- Accept constructive criticism gracefully
- Focus on what's best for the community
- Show empathy towards others

### Unacceptable Behavior

- Harassment, discrimination, or offensive comments
- Trolling, insulting, or derogatory remarks
- Publishing others' private information
- Other conduct inappropriate in a professional setting

### Enforcement

Violations may result in:
- Warning
- Temporary ban
- Permanent ban

Report issues to project maintainers.

## License

By contributing, you agree that your contributions will be licensed under the Apache 2.0 License.

## Recognition

Contributors will be:
- Listed in CONTRIBUTORS.md (if we create one)
- Credited in release notes
- Thanked in the community

## Questions?

If you have questions about contributing:

- Open a [Discussion](https://github.com/andreidhoang/vietnamese-llm-finetuning/discussions)
- Check the [Documentation](docs/)
- Open an [Issue](https://github.com/andreidhoang/vietnamese-llm-finetuning/issues)

---

Thank you for contributing to Vietnamese LLM fine-tuning! Together we can build better Vietnamese language models. 🇻🇳🤖
