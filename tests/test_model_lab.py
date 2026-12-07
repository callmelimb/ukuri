import csv
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))

from model_lab import (
    DatasetExample,
    classification_metrics,
    grouped_train_test_split,
    grouped_train_validation_test_split,
    load_examples,
    load_ukuri_dataset,
    load_nli_pairs,
    normalize_label,
    retrieval_metrics,
    run_claim_text_experiments,
    run_article_experiments,
    structured_features,
)


def test_dataset_labels_remain_task_specific():
    assert normalize_label("WELFake", 1) == "FAKE"
    assert normalize_label("WELFake", 0) == "REAL"
    assert normalize_label("LIAR", "half-true") == "MISLEADING"
    assert normalize_label("FEVER", "NOT ENOUGH INFO") == "NOT_ENOUGH_INFO"
    with pytest.raises(ValueError):
        normalize_label("FEVER", "FAKE")


def test_welfake_csv_loader_and_grouped_split_preserve_groups(tmp_path):
    path = tmp_path / "WELFake_Dataset.csv"
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["title", "text", "label", "story_id"])
        writer.writeheader()
        for index in range(20):
            writer.writerow({
                "title": f"Headline {index}",
                "text": f"Article content for story {index}",
                "label": index % 2,
                "story_id": f"event-{index}",
            })

    examples = load_examples("welfake", path)
    train, test = grouped_train_test_split(examples, test_size=0.25, seed=13)

    assert len(examples) == 20
    assert {examples[index].label for index in train} == {"FAKE", "REAL"}
    assert {examples[index].label for index in test} == {"FAKE", "REAL"}
    assert {
        examples[index].group_id for index in train
    }.isdisjoint({examples[index].group_id for index in test})


def test_liar_tsv_maps_claim_truth_grades_separately(tmp_path):
    path = tmp_path / "train.tsv"
    row = [
        "claim-1", "half-true", "The statement is partly accurate.", "economy",
        "Speaker", "Senator", "State", "party", "1", "2", "3", "4", "5", "speech",
    ]
    path.write_text("\t".join(row) + "\n", encoding="utf-8")

    examples = load_examples("liar", path)

    assert examples[0].task == "claim_veracity"
    assert examples[0].label == "MISLEADING"
    assert examples[0].text == "The statement is partly accurate."


def test_fakenewsnet_file_name_can_supply_binary_class(tmp_path):
    path = tmp_path / "gossipcop_fake.csv"
    path.write_text("title,text\nA headline,Article body\n", encoding="utf-8")

    examples = load_examples("fakenewsnet", path)

    assert examples[0].label == "FAKE"
    assert examples[0].task == "article_classification"


def test_synthetic_smoke_fixture_is_explicit_and_loadable():
    path = Path(__file__).parent / "fixtures" / "synthetic_smoke_only_welfake_shape.csv"

    examples = load_examples("welfake", path)

    assert len(examples) == 20
    assert {example.label for example in examples} == {"FAKE", "REAL"}
    assert all("synthetic fictional" in example.text.casefold() for example in examples)
    assert all(example.group_id.startswith("synthetic-event-") for example in examples)


def test_ukuri_combined_loader_preserves_labels_and_removes_duplicates(tmp_path):
    fake_path = tmp_path / "Fake.csv"
    true_path = tmp_path / "True.csv"
    fieldnames = ["title", "text", "subject", "date"]
    with fake_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(12):
            title = f"Fake story {index}"
            writer.writerow({
                "title": title,
                "text": f"Fabricated article body {index}",
                "subject": "News",
                "date": "December 1, 2024",
            })
    with true_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for index in range(12):
            writer.writerow({
                "title": f"Real story {index}",
                "text": f"Verified article body {index}",
                "subject": "politicsNews",
                "date": "2024-12-01",
            })

    examples = load_ukuri_dataset(tmp_path)

    assert len(examples) == 24
    assert {example.label for example in examples} == {"FAKE", "REAL"}
    assert all(not example.metadata["missing_body"] for example in examples)


def test_ukuri_loader_removes_conflicting_titles_and_exact_duplicates(tmp_path):
    fake_path = tmp_path / "Fake.csv"
    true_path = tmp_path / "True.csv"
    fake_rows = [
        ["Conflict story", "Fabricated text"],
        ["Duplicate story", "Same text"],
        ["Duplicate story", "Same text"],
    ]
    true_rows = [
        ["Conflict story", "Verified text"],
        ["Another real story", "Real text"],
    ]
    for path, rows in ((fake_path, fake_rows), (true_path, true_rows)):
        with path.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(["title", "text"])
            writer.writerows(rows)

    examples = load_ukuri_dataset(tmp_path)
    normalized = {
        " ".join(example.metadata["title"].casefold().split())
        for example in examples
    }

    assert len(examples) == 2
    assert "conflict story" not in normalized
    assert "duplicate story" in normalized


def test_three_way_grouped_split_keeps_every_label_in_each_partition():
    examples = [
        DatasetExample(
            "ukuri",
            "article_classification",
            f"{'fake' if index % 2 == 0 else 'real'} article {index}",
            "FAKE" if index % 2 == 0 else "REAL",
            f"event-{index}",
        )
        for index in range(30)
    ]

    train, validation, test = grouped_train_validation_test_split(
        examples, validation_size=0.15, test_size=0.15, seed=9,
    )

    partitions = (train, validation, test)
    assert all(
        {examples[index].label for index in partition} == {"FAKE", "REAL"}
        for partition in partitions
    )
    group_sets = [
        {examples[index].group_id for index in partition}
        for partition in partitions
    ]
    assert group_sets[0].isdisjoint(group_sets[1])
    assert group_sets[0].isdisjoint(group_sets[2])
    assert group_sets[1].isdisjoint(group_sets[2])


def test_fever_loader_and_explicit_nli_pairs(tmp_path):
    fever_path = tmp_path / "claims.jsonl"
    fever_path.write_text(json.dumps({
        "id": 10,
        "claim": "Kigali is in Rwanda.",
        "label": "SUPPORTS",
        "evidence": [],
    }) + "\n", encoding="utf-8")
    pair_path = tmp_path / "pairs.jsonl"
    pair_path.write_text(json.dumps({
        "premise": "Kigali is the capital of Rwanda.",
        "hypothesis": "Kigali is in Rwanda.",
        "label": "SUPPORTS",
    }) + "\n", encoding="utf-8")

    examples = load_examples("fever", fever_path)
    pairs = load_nli_pairs(pair_path)

    assert examples[0].task == "nli"
    assert examples[0].label == "SUPPORTED"
    assert pairs[0].label == "SUPPORTED"


def test_grouped_split_rejects_insufficient_groups():
    examples = [
        DatasetExample("test", "article_classification", "a", "FAKE", "same"),
        DatasetExample("test", "article_classification", "b", "REAL", "same"),
    ]

    with pytest.raises(ValueError, match="distinct groups"):
        grouped_train_test_split(examples)


def test_classification_metrics_include_confusion_and_calibration():
    metrics = classification_metrics(
        ["FAKE", "REAL"],
        ["FAKE", "REAL"],
        labels=["FAKE", "REAL"],
        probabilities=[
            {"FAKE": 0.9, "REAL": 0.1},
            {"FAKE": 0.1, "REAL": 0.9},
        ],
    )

    assert metrics["accuracy"] == 1
    assert metrics["macro_f1"] == 1
    assert metrics["confusion_matrix"]["FAKE"]["FAKE"] == 1
    assert metrics["calibration"]["multiclass_brier_score"] == pytest.approx(0.01)
    assert metrics["calibration"]["expected_calibration_error"] == pytest.approx(0.1)


def test_retrieval_metrics_measure_recall_at_k_and_mrr():
    metrics = retrieval_metrics(
        {"q1": ["a", "b", "c"], "q2": ["x", "y"]},
        {"q1": {"b"}, "q2": {"x", "z"}},
        ks=(1, 2),
    )

    assert metrics["recall_at_1"] == pytest.approx(0.25)
    assert metrics["recall_at_2"] == pytest.approx(0.75)
    assert metrics["mrr"] == pytest.approx(0.75)


def test_structured_features_use_numeric_metadata_not_source_identity():
    example = DatasetExample(
        "welfake", "article_classification", "one two three", "FAKE", "event",
        {"title": "headline", "author": "person", "source": "publisher",
         "source_reliability": 0.8, "corroboration_count": 3},
    )

    features = structured_features(example)

    assert features[:3] == [3.0, 1.0, 1.0]
    assert features[3:5] == [0.8, 3.0]


@pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None,
    reason="Optional scikit-learn experiment dependencies are not installed.",
)
def test_classical_experiments_write_metrics_and_keep_models_separate(tmp_path):
    examples = []
    for index in range(30):
        label = "FAKE" if index % 2 else "REAL"
        wording = "fabricated rumor lacks sources" if label == "FAKE" else "official report confirms facts"
        examples.append(DatasetExample(
            "welfake", "article_classification", f"{wording} story {index}",
            label, f"event-{index}", {"title": f"headline {index}"},
        ))

    models = ["logistic_regression", "linear_svm", "random_forest"]
    report = run_article_experiments(
        examples,
        tmp_path,
        models=tuple(models),
        seed=7,
    )

    assert set(report["models"]) == set(models)
    assert report["models"]["linear_svm"]["calibration"] is None
    assert (tmp_path / "metrics.json").is_file()
    assert (tmp_path / "random_forest.joblib").is_file()


@pytest.mark.skipif(
    importlib.util.find_spec("sklearn") is None,
    reason="Optional scikit-learn experiment dependencies are not installed.",
)
def test_liar_claim_benchmarks_keep_three_truth_labels(tmp_path):
    examples = []
    labels = [
        ("SUPPORTED", "accurate statement confirmed"),
        ("MISLEADING", "partly true statement missing context"),
        ("REFUTED", "false statement contradicted by records"),
    ]
    for label, wording in labels:
        for index in range(10):
            examples.append(DatasetExample(
                "liar", "claim_veracity", f"{wording} example {index}",
                label, f"{label}-{index}",
            ))

    report = run_claim_text_experiments(
        examples, tmp_path, models=("logistic_regression", "linear_svm"), seed=11,
    )

    assert report["task"] == "claim_truthfulness_classification"
    assert set(report["models"]) == {"logistic_regression", "linear_svm"}
    assert set(report["models"]["logistic_regression"]["confusion_matrix"]) == {
        "SUPPORTED", "MISLEADING", "REFUTED",
    }
