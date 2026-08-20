"""Smoke test: the package imports and torch is present."""

import torch

import tiny_llm


def test_package_imports() -> None:
    assert tiny_llm.__version__


def test_torch_cpu_available() -> None:
    x = torch.zeros(2, 2)
    assert x.sum().item() == 0.0
