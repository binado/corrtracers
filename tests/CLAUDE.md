# Testing guidelines

- Use pytest fixtures and `pytest.mark.parametrize` for organizing tests
- Avoid tests that re-implement functions
- Use `np.testing.assert_allclose` for floating-point comparisons
- If array tests need fine-tuning tolerances, they are probably badly designed.
Discuss them with the user
