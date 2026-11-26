"""Tests for training, thresholds, saving and loading models."""

import numpy as np
import pytest

from src.model_store import ModelIntegrityError, load_bundle, save_bundle
from src.train_model import apply_feedback, choose_threshold


def test_train_and_test_never_share_a_client(trained):
    _, train_set, test_set = trained
    assert not set(train_set["client_id"]) & set(test_set["client_id"])


def test_split_is_reproducible_even_though_client_ids_are_random(synthetic_features):
    """I10: IDs are salted per run; the split must not depend on them."""
    from src.train_model import train
    renamed = synthetic_features.copy()
    mapping = {c: "x_" + c[::-1] for c in renamed["client_id"].unique()}
    renamed["client_id"] = renamed["client_id"].map(mapping)
    bundle_a, _, test_a = train(synthetic_features, seed=3, verbose=False)
    bundle_b, _, test_b = train(renamed.sample(frac=1, random_state=1), seed=3, verbose=False)
    assert sorted(test_a["start"].astype(str)) == sorted(test_b["start"].astype(str))
    assert bundle_a["thresholds"] == bundle_b["thresholds"]          # same models, too


def test_bundle_has_everything_the_engine_needs(trained):
    bundle, _, _ = trained
    assert set(bundle["models"]) == {"logistic_regression", "random_forest"}
    assert bundle["primary_model"] in bundle["models"]
    assert 0 < bundle["thresholds"][bundle["primary_model"]] < 1
    assert bundle["anomaly_cutoff"] > 0
    assert set(bundle["human_baseline"]["gap_cv"]) == {1, 5, 50, 95, 99}


def test_models_beat_the_user_agent_rule_on_held_out_clients(trained):
    from src.evaluate_model import evaluate_frame
    bundle, _, test_set = trained
    results = evaluate_frame(bundle, test_set)
    assert results["random_forest"]["f1"] > results["baseline_user_agent_rule"]["f1"]
    assert results["random_forest"]["false_positive_rate"] <= 0.05
    # Disguised bots are invisible to the user-agent rule but not to the model.
    assert results["baseline_user_agent_rule"]["detected_by_type"]["evasive_bot"] == 0
    assert results["random_forest"]["detected_by_type"]["evasive_bot"] >= 0.9


def test_threshold_respects_false_positive_limit():
    y = np.array([0] * 100 + [1] * 20)
    p = np.r_[np.linspace(0, 0.6, 100), np.linspace(0.4, 1, 20)]
    threshold, f1, fpr = choose_threshold(y, p, max_fpr=0.02)
    assert fpr <= 0.02
    assert ((p[:100] >= threshold).mean()) <= 0.02


def test_model_round_trip_and_tamper_detection(trained, tmp_path):
    bundle, _, _ = trained
    path, hash_path = save_bundle(bundle, tmp_path / "m.joblib")
    loaded = load_bundle(path, models_dir=tmp_path)
    assert loaded["primary_model"] == bundle["primary_model"]

    with open(path, "ab") as handle:
        handle.write(b"tampered")
    with pytest.raises(ModelIntegrityError, match="SHA-256"):
        load_bundle(path, models_dir=tmp_path)


def test_models_outside_models_folder_are_refused(tmp_path):
    with pytest.raises(ModelIntegrityError, match="models/"):
        load_bundle(tmp_path / "evil.joblib")


def test_missing_model_gives_a_clear_message(tmp_path):
    with pytest.raises(ModelIntegrityError, match="train_model"):
        load_bundle(tmp_path / "none.joblib", models_dir=tmp_path)


def test_analyst_feedback_overrides_labels(synthetic_features, tmp_path):
    features = synthetic_features.copy()
    key = features.loc[features["label"] == 0, "session_key"].iloc[0]
    feedback = tmp_path / "fb.csv"
    feedback.write_text(f"session_key,analyst_label\n{key},bot\nunknown#1,human\n", encoding="utf-8")
    assert apply_feedback(features, feedback) == 1
    assert features.set_index("session_key").loc[key, "label"] == 1
