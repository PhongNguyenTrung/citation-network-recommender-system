"""Pytest configuration and reusable fixtures."""

import os

import pytest


@pytest.fixture(scope="session")
def sample_data_path() -> str:
    """Path to sample papers dataset for testing."""
    path = os.path.join(
        os.path.dirname(os.path.dirname(__file__)),
        "data",
        "sample",
        "sample_papers.json",
    )
    return path
