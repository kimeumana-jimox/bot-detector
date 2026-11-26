"""Shared fixtures: one small model trained once for the whole test run."""

import pytest

from src.feature_engineering import build_features
from src.generate_synthetic_data import generate_traffic
from src.preprocessing import clean_traffic
from src.train_model import train


def features_from_synthetic(sessions, seed, mix=None):
    raw = generate_traffic(sessions, seed, mix=mix).astype(str)
    clean, _ = clean_traffic(raw)
    return build_features(clean)


@pytest.fixture(scope="session")
def synthetic_features():
    return features_from_synthetic(800, seed=11)


@pytest.fixture(scope="session")
def trained(synthetic_features):
    bundle, train_set, test_set = train(synthetic_features, seed=11, verbose=False)
    return bundle, train_set, test_set
