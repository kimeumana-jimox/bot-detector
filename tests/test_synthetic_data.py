"""Tests for src/generate_synthetic_data.py.

These check the generator is reproducible, safe (no real IPs) and produces
data the loader accepts. They do NOT claim the synthetic data is realistic.
"""

import io
import ipaddress

import pytest

from src.data_loader import load_traffic_csv
from src.generate_synthetic_data import TRAFFIC_MIX, generate_traffic
from src.preprocessing import clean_traffic


@pytest.fixture(scope="module")
def traffic():
    return generate_traffic(n_sessions=300, seed=7)


def test_same_seed_gives_same_data():
    a = generate_traffic(n_sessions=50, seed=1)
    b = generate_traffic(n_sessions=50, seed=1)
    assert a.equals(b)


def test_session_count(traffic):
    assert traffic["session_id"].nunique() == 300


def test_traffic_mix_adds_up_to_one():
    assert abs(sum(TRAFFIC_MIX.values()) - 1.0) < 1e-9


def test_labels_match_bot_types(traffic):
    humans = traffic["bot_type"] == "human"
    assert (traffic.loc[humans, "label"] == "human").all()
    assert (traffic.loc[~humans, "label"] == "bot").all()
    assert traffic["bot_type"].nunique() >= 4


def test_all_ips_are_in_the_benchmark_range(traffic):
    reserved = ipaddress.ip_network("198.18.0.0/15")
    assert all(ipaddress.ip_address(ip) in reserved for ip in traffic["client_ip"].unique())


def test_each_session_belongs_to_one_client(traffic):
    assert (traffic.groupby("session_id")["client_ip"].nunique() == 1).all()


def test_some_clients_return_for_several_sessions(traffic):
    # This is what makes a grouped train/test split necessary later.
    assert (traffic.groupby("client_ip")["session_id"].nunique() > 1).any()


def test_output_passes_loader_and_cleaning_unchanged(traffic):
    buffer = io.BytesIO(traffic.to_csv(index=False).encode("utf-8"))
    buffer.name = "synthetic.csv"
    df, _ = load_traffic_csv(buffer)
    clean, report = clean_traffic(df)
    assert report.rows_out == len(traffic)
    assert report.dropped == {}


def test_invalid_session_count_is_rejected():
    with pytest.raises(ValueError):
        generate_traffic(n_sessions=0)
