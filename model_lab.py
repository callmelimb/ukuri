"""Reproducible, task-separated experiments for Ukuri's model candidates."""
import argparse
import csv
import hashlib
import json
import math
import random
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


MODEL_ROLES = {
    "logistic_regression": "TF-IDF text-classification baseline",
    "linear_svm": "TF-IDF text-classification benchmark",
    "random_forest": "structured article/evidence-feature classifier",
    "xgboost": "candidate structured article/evidence-feature classifier",
    "roberta": "contextual article-text classifier",
    "sentence_bert": "semantic retrieval; Recall@K and MRR",
    "deberta_nli": "claim/evidence entailment, contradiction, or neutral",
}

_LIAR_LABELS = {
    "true": "SUPPORTED",
    "mostly-true": "MISLEADING",
    "half-true": "MISLEADING",
    "barely-true": "MISLEADING",
    "false": "REFUTED",
    "pants-fire": "REFUTED",
}
_FEVER_LABELS = {
    "supports": "SUPPORTED",
    "refutes": "REFUTED",
    "not enough info": "NOT_ENOUGH_INFO",
    "not_enough_info": "NOT_ENOUGH_INFO",
}
_NEWS_LABELS = {
    "fake": "FAKE",
    "fake news": "FAKE",
    "false": "FAKE",
    "real": "REAL",
    "true": "REAL",
    "real news": "REAL",
}
_STRUCTURED_FIELDS = (
    "source_reliability",
    "corroboration_count",
    "retrieval_relevance",
    "semantic_relevance",
    "evidence_support",
    "evidence_contradiction",
    "days_since_publication",
)


@dataclass(frozen=True)
class DatasetExample:
    dataset: str
    task: str
    text: str
    label: str
    group_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class NliExample:
    premise: str
    hypothesis: str
    label: str
    group_id: str


def normalize_label(dataset, label):
    """Map dataset labels without conflating article veracity and NLI labels."""
    name = dataset.strip().casefold().replace("-", "").replace("_", "")
    value = str(label).strip().casefold().replace("_", " ")
    if name == "fever":
        if value in _FEVER_LABELS:
            return _FEVER_LABELS[value]
    elif name == "liar":
        value = value.replace(" ", "-")
        if value in _LIAR_LABELS:
            return _LIAR_LABELS[value]
    elif name in {"isot", "fakenewsnet", "welfake"}:
        if name == "welfake" and value in {"0", "0.0"}:
            return "REAL"
        if name == "welfake" and value in {"1", "1.0"}:
            return "FAKE"
        if value in _NEWS_LABELS:
            return _NEWS_LABELS[value]
    raise ValueError(f"Unsupported label {label!r} for dataset {dataset!r}.")


def _normalized_text(text):
    return " ".join(re.findall(r"[a-z0-9]+", str(text).casefold()))


def clean_text(text):
    """Remove encoding/whitespace artifacts without rewriting the original dataset."""
    value = str(text or "").replace("\ufffd", " ")
    value = re.sub(r"\s+", " ", value)
    value = value.replace("\u2018", "'").replace("\u2019", "'")
    value = value.replace("\u201c", '"').replace("\u201d", '"')
    return value.strip()


def _group_id(record, text):
    for key in ("event_id", "story_id", "cluster_id", "group_id"):
        value = record.get(key)
        if value not in (None, ""):
            return str(value)
    material = _normalized_text(record.get("title") or text)
    if not material:
        material = _normalized_text(text)
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


def _task_for_dataset(dataset):
    name = dataset.casefold().replace("-", "").replace("_", "")
    if name == "fever":
        return "nli"
    if name == "liar":
        return "claim_veracity"
    return "article_classification"


def _data_files(path, suffixes):
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Dataset path does not exist: {path}")
    files = sorted(
        file for file in path.rglob("*")
        if file.is_file() and file.suffix.casefold() in suffixes
    )
    if not files:
        raise FileNotFoundError(f"No {', '.join(sorted(suffixes))} files found under {path}")
    return files


def _news_text(row):
    title = str(row.get("title") or row.get("headline") or "").strip()
    body = str(
        row.get("text") or row.get("content") or row.get("article")
        or row.get("statement") or row.get("claim") or ""
    ).strip()
    return "\n".join(part for part in (title, body) if part), title


def _path_label(path):
    parts = [
        re.split(r"[_\-\s]+", part.casefold())
        for part in (path.stem, path.parent.name)
    ]
    for part in parts:
        if "fake" in part:
            return "FAKE"
        if "true" in part or "real" in part:
            return "REAL"
    return None


def _record_example(dataset, row, path):
    text, title = _news_text(row)
    if not text:
        return None
    raw_label = row.get("label") or row.get("class") or row.get("veracity")
    if raw_label in (None, ""):
        raw_label = _path_label(path)
    if raw_label in (None, ""):
        raise ValueError(f"No label column or recognizable label in {path}.")
    label = normalize_label(dataset, raw_label)

    metadata = {
        "title": title,
        "source": str(row.get("source") or row.get("publisher") or ""),
        "author": str(row.get("author") or ""),
    }
    for key in _STRUCTURED_FIELDS:
        if row.get(key) not in (None, ""):
            metadata[key] = row[key]
    for key in ("event_id", "story_id", "cluster_id", "group_id"):
        if row.get(key) not in (None, ""):
            metadata[key] = row[key]
    return DatasetExample(
        dataset=dataset,
        task=_task_for_dataset(dataset),
        text=text,
        label=label,
        group_id=_group_id(row, text),
        metadata=metadata,
    )


def load_examples(dataset, path):
    """Load common FEVER JSONL, LIAR TSV, or labeled news CSV files."""
    name = dataset.strip().casefold().replace("-", "").replace("_", "")
    examples = []
    if name == "ukuri":
        return load_ukuri_dataset(path)
    if name == "fever":
        for file in _data_files(path, {".jsonl"}):
            with file.open(encoding="utf-8") as handle:
                for line_number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    text = str(row.get("claim") or "").strip()
                    if not text:
                        continue
                    label = normalize_label(dataset, row.get("label", ""))
                    examples.append(DatasetExample(
                        dataset=dataset,
                        task="nli",
                        text=text,
                        label=label,
                        group_id=_group_id(row, text),
                        metadata={"evidence_ids": row.get("evidence", [])},
                    ))
        return examples

    if name == "liar":
        columns = (
            "id", "label", "statement", "subject", "speaker", "job_title",
            "state", "party", "barely_true_count", "false_count",
            "half_true_count", "mostly_true_count", "pants_on_fire_count", "context",
        )
        for file in _data_files(path, {".tsv", ".txt"}):
            with file.open(encoding="utf-8", newline="") as handle:
                for line_number, values in enumerate(csv.reader(handle, delimiter="\t"), start=1):
                    if not values or values[0].strip().casefold() == "id":
                        continue
                    if len(values) < len(columns):
                        raise ValueError(
                            f"Expected {len(columns)} LIAR fields at {file}:{line_number}."
                        )
                    row = dict(zip(columns, values))
                    text = row["statement"].strip()
                    if not text:
                        continue
                    metadata = {
                        key: row[key] for key in
                        ("subject", "speaker", "job_title", "state", "party", "context")
                    }
                    for key in columns[8:13]:
                        metadata[key] = row[key]
                    examples.append(DatasetExample(
                        dataset=dataset,
                        task="claim_veracity",
                        text=text,
                        label=normalize_label(dataset, row["label"]),
                        group_id=_group_id(row, text),
                        metadata=metadata,
                    ))
        return examples

    if name not in {"isot", "fakenewsnet", "welfake"}:
        raise ValueError(f"Unsupported dataset adapter: {dataset!r}")
    for file in _data_files(path, {".csv"}):
        with file.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                normalized_row = {str(key).strip().casefold(): value for key, value in row.items()}
                example = _record_example(dataset, normalized_row, file)
                if example is not None:
                    examples.append(example)
    return examples


def load_ukuri_dataset(path):
    """Load and prepare the local ISOT/FakeNewsNet-style dataset directory."""
    raw_examples = []
    source_counts = {}
    skipped_missing_text = 0
    title_label_map = {}
    url_label_map = {}

    for file in _data_files(path, {".csv"}):
        file_name = file.name.casefold()
        if "fake" in file_name:
            label = "FAKE"
            dataset_name = "fakenewsnet" if "gossipcop" in file_name or "politifact" in file_name else "isot"
        elif "true" in file_name or "real" in file_name:
            label = "REAL"
            dataset_name = "fakenewsnet" if "gossipcop" in file_name or "politifact" in file_name else "isot"
        else:
            raise ValueError(f"Cannot infer FAKE/REAL label from filename: {file}")

        with file.open(encoding="utf-8-sig", newline="") as handle:
            csv.field_size_limit(max(csv.field_size_limit(), 16 * 1024 * 1024))
            rows = list(csv.DictReader(handle))
        source_counts[file.name] = len(rows)

        for row_index, row in enumerate(rows, start=1):
            title = clean_text(row.get("title") or row.get("headline") or "")
            body = clean_text(row.get("text") or row.get("article") or row.get("content") or "")
            text = "\n".join(part for part in (title, body) if part)
            if not text:
                skipped_missing_text += 1
                continue
            if not body:
                skipped_missing_text += 1

            url = clean_text(row.get("news_url") or "")
            title_key = _normalized_text(title)
            url_key = url.casefold().rstrip("/")
            if title_key:
                title_label_map.setdefault(title_key, set()).add(label)
            if url_key:
                url_label_map.setdefault(url_key, set()).add(label)

            tweet_ids = str(row.get("tweet_ids") or "").split()
            metadata = {
                "title": title,
                "url": url,
                "subject": clean_text(row.get("subject") or ""),
                "date": clean_text(row.get("date") or ""),
                "source_file": file.name,
                "row_number": row_index,
                "tweet_id_count": len(set(tweet_ids)),
                "missing_body": not bool(body),
            }
            group_material = url or title or text
            raw_examples.append(DatasetExample(
                dataset=dataset_name,
                task="article_classification",
                text=text,
                label=label,
                group_id=_normalized_text(group_material),
                metadata=metadata,
            ))

    conflicting_titles = {
        title for title, labels in title_label_map.items()
        if "FAKE" in labels and "REAL" in labels
    }
    conflicting_urls = {
        url for url, labels in url_label_map.items()
        if "FAKE" in labels and "REAL" in labels
    }

    prepared = []
    seen = set()
    skipped_duplicates = 0
    skipped_conflicts = 0
    for example in raw_examples:
        title_key = _normalized_text(example.metadata.get("title") or "")
        url_key = str(example.metadata.get("url") or "").casefold().rstrip("/")
        if title_key in conflicting_titles or url_key in conflicting_urls:
            skipped_conflicts += 1
            continue
        duplicate_key = (example.label, hashlib.sha256(
            _normalized_text(example.text).encode("utf-8")
        ).hexdigest())
        if duplicate_key in seen:
            skipped_duplicates += 1
            continue
        seen.add(duplicate_key)
        prepared.append(example)

    if len(prepared) < 2:
        raise ValueError("The prepared UKURI dataset contains fewer than two examples.")
    return prepared


def load_nli_pairs(path, dataset="fever"):
    """Read an explicit JSONL premise/hypothesis pair file for NLI evaluation."""
    pairs = []
    for file in _data_files(path, {".jsonl"}):
        with file.open(encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                if not line.strip():
                    continue
                row = json.loads(line)
                premise = str(row.get("premise") or row.get("evidence") or "").strip()
                hypothesis = str(row.get("hypothesis") or row.get("claim") or "").strip()
                if not premise or not hypothesis:
                    raise ValueError(
                        f"Expected premise/evidence and hypothesis/claim at {file}:{line_number}."
                    )
                pairs.append(NliExample(
                    premise=premise,
                    hypothesis=hypothesis,
                    label=normalize_label(dataset, row.get("label", "")),
                    group_id=_group_id(row, hypothesis),
                ))
    return pairs


def grouped_train_test_split(examples, test_size=0.2, seed=42, attempts=200):
    """Split whole groups; reject splits that omit a class from either side."""
    if not 0 < test_size < 1:
        raise ValueError("test_size must be between 0 and 1.")
    if len(examples) < 2:
        raise ValueError("At least two examples are required.")
    groups = {}
    for index, example in enumerate(examples):
        groups.setdefault(example.group_id, []).append(index)
    if len(groups) < 2:
        raise ValueError("At least two distinct groups are required for a leakage-safe split.")
    labels = {example.label for example in examples}
    if len(labels) < 2:
        raise ValueError("At least two labels are required for classification evaluation.")
    target = max(1, min(len(examples) - 1, round(len(examples) * test_size)))
    group_ids = list(groups)
    for attempt in range(attempts):
        random.Random(seed + attempt).shuffle(group_ids)
        test_groups = set()
        test_count = 0
        for group_id in group_ids:
            if test_count >= target and test_groups:
                break
            test_groups.add(group_id)
            test_count += len(groups[group_id])
        train_groups = set(groups) - test_groups
        train_labels = {examples[i].label for group in train_groups for i in groups[group]}
        test_labels = {examples[i].label for group in test_groups for i in groups[group]}
        if train_labels == labels and test_labels == labels:
            train_indices = [i for group in train_groups for i in groups[group]]
            test_indices = [i for group in test_groups for i in groups[group]]
            return sorted(train_indices), sorted(test_indices)
    raise ValueError(
        "Could not create a grouped split containing every label on both sides; "
        "provide more groups or adjust test_size."
    )


def grouped_train_validation_test_split(
    examples,
    validation_size=0,
    test_size=0.15,
    seed=42,
    attempts=500,
):
    """Partition examples into train/validation/test without sharing group IDs."""
    if not 0 < validation_size < 1 or not 0 < test_size < 1:
        raise ValueError("validation_size and test_size must be between 0 and 1.")
    if validation_size + test_size >= 1:
        raise ValueError("validation_size plus test_size must be less than 1.")

    groups = {}
    for index, example in enumerate(examples):
        groups.setdefault(example.group_id, []).append(index)
    if len(groups) < 3:
        raise ValueError("At least three distinct groups are required for three-way splitting.")
    labels = {example.label for example in examples}
    if len(labels) < 2:
        raise ValueError("At least two labels are required for classification evaluation.")

    validation_target = max(1, min(len(examples) - 1, round(len(examples) * validation_size)))
    test_target = max(1, min(len(examples) - 1, round(len(examples) * test_size)))
    group_ids = list(groups)
    for attempt in range(attempts):
        random.Random(seed + attempt).shuffle(group_ids)
        validation_groups = set()
        validation_count = 0
        test_groups = set()
        test_count = 0

        for group_id in group_ids:
            if validation_count < validation_target:
                validation_groups.add(group_id)
                validation_count += len(groups[group_id])
            elif test_count < test_target:
                test_groups.add(group_id)
                test_count += len(groups[group_id])
            else:
                break

        train_groups = set(groups) - validation_groups - test_groups
        partitions = (
            (train_groups, "train"),
            (validation_groups, "validation"),
            (test_groups, "test"),
        )
        partition_indices = {}
        valid = True
        for partition_groups, name in partitions:
            indices = [
                index
                for group_id in partition_groups
                for index in groups[group_id]
            ]
            if not indices or {examples[index].label for index in indices} != labels:
                valid = False
                break
            partition_indices[name] = sorted(indices)
        if valid:
            train = partition_indices["train"]
            validation = partition_indices["validation"]
            test = partition_indices["test"]
            if train and validation and test:
                return train, validation, test
    raise ValueError(
        "Could not create a three-way grouped split containing every label in "
        "train, validation and test."
    )


def classification_metrics(y_true, y_pred, labels=None, probabilities=None, bins=10):
    if len(y_true) != len(y_pred) or not y_true:
        raise ValueError("y_true and y_pred must be non-empty and have equal lengths.")
    labels = list(labels or sorted(set(y_true) | set(y_pred)))
    if not labels or bins <= 0:
        raise ValueError("At least one label and a positive calibration-bin count are required.")
    confusion = {actual: {predicted: 0 for predicted in labels} for actual in labels}
    for actual, predicted in zip(y_true, y_pred):
        if actual not in confusion or predicted not in confusion[actual]:
            raise ValueError("All true/predicted labels must be listed in labels.")
        confusion[actual][predicted] += 1
    per_class = {}
    f1_values = []
    for label in labels:
        tp = confusion[label][label]
        fp = sum(confusion[actual][label] for actual in labels if actual != label)
        fn = sum(confusion[label][predicted] for predicted in labels if predicted != label)
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        per_class[label] = {"precision": precision, "recall": recall, "f1": f1}
        f1_values.append(f1)
    result = {
        "accuracy": sum(y == p for y, p in zip(y_true, y_pred)) / len(y_true),
        "macro_precision": sum(item["precision"] for item in per_class.values()) / len(labels),
        "macro_recall": sum(item["recall"] for item in per_class.values()) / len(labels),
        "macro_f1": sum(f1_values) / len(labels),
        "confusion_matrix": confusion,
        "per_class": per_class,
        "calibration": None,
    }
    if probabilities is not None:
        if len(probabilities) != len(y_true):
            raise ValueError("probabilities must have one row per example.")
        brier_total = 0.0
        confidence_correct = []
        for truth, row in zip(y_true, probabilities):
            if set(row) != set(labels):
                raise ValueError("Each probability row must contain every label.")
            if any(not math.isfinite(float(value)) or float(value) < 0 for value in row.values()):
                raise ValueError("Probabilities must be finite and non-negative.")
            if not math.isclose(sum(map(float, row.values())), 1.0, rel_tol=1e-4, abs_tol=1e-4):
                raise ValueError("Each probability row must sum to 1.")
            brier_total += sum(
                (float(row[label]) - float(label == truth)) ** 2 for label in labels
            )
            predicted = max(labels, key=lambda label: float(row[label]))
            confidence_correct.append((float(row[predicted]), float(predicted == truth)))
        ece = 0.0
        for bucket in range(bins):
            low, high = bucket / bins, (bucket + 1) / bins
            members = [
                (confidence, correct) for confidence, correct in confidence_correct
                if low <= confidence < high or (bucket == bins - 1 and confidence == 1.0)
            ]
            if members:
                avg_conf = sum(confidence for confidence, _ in members) / len(members)
                avg_acc = sum(correct for _, correct in members) / len(members)
                ece += len(members) / len(y_true) * abs(avg_conf - avg_acc)
        result["calibration"] = {
            "multiclass_brier_score": brier_total / (len(y_true) * len(labels)),
            "expected_calibration_error": ece,
        }
    return result


def retrieval_metrics(rankings, relevant_documents, ks=(1, 3, 5)):
    if not rankings or set(rankings) != set(relevant_documents):
        raise ValueError("Rankings and relevance judgments must contain the same query IDs.")
    if not ks or any(k <= 0 for k in ks):
        raise ValueError("All retrieval cutoffs must be positive.")
    results = {}
    for k in ks:
        recalls = []
        for query_id, ranked_ids in rankings.items():
            relevant = set(relevant_documents[query_id])
            if not relevant:
                raise ValueError(f"Query {query_id!r} has no relevant document IDs.")
            recalls.append(len(set(ranked_ids[:k]) & relevant) / len(relevant))
        results[f"recall_at_{k}"] = sum(recalls) / len(recalls)
    reciprocal_ranks = []
    for query_id, ranked_ids in rankings.items():
        relevant = set(relevant_documents[query_id])
        reciprocal_ranks.append(next(
            (1 / rank for rank, document_id in enumerate(ranked_ids, start=1)
             if document_id in relevant),
            0.0,
        ))
    results["mrr"] = sum(reciprocal_ranks) / len(reciprocal_ranks)
    return results


def structured_features(example):
    words = re.findall(r"\b\w+\b", example.text)
    title = str(example.metadata.get("title") or "")
    features = [
        float(len(words)),
        float(len(re.findall(r"\b\w+\b", title))),
        float(bool(example.metadata.get("author"))),
    ]
    for name in _STRUCTURED_FIELDS:
        try:
            value = float(example.metadata.get(name, 0.0))
        except (TypeError, ValueError):
            value = 0.0
        features.append(value if math.isfinite(value) else 0.0)
    return features


def _binary_article_examples(examples):
    selected = [example for example in examples if example.task == "article_classification"]
    if not selected or any(example.label not in {"FAKE", "REAL"} for example in selected):
        raise ValueError(
            "Article classifiers require labeled FAKE/REAL article examples. "
            "Evaluate LIAR and FEVER on their separate claim/NLI tasks."
        )
    if {example.label for example in selected} != {"FAKE", "REAL"}:
        raise ValueError("Both FAKE and REAL labels are required.")
    return selected


def _probability_rows(model, features, labels):
    if not hasattr(model, "predict_proba"):
        return None
    raw = model.predict_proba(features)
    model_labels = list(model.classes_)
    return [
        {label: float(row[model_labels.index(label)]) for label in labels}
        for row in raw
    ]


def _fit_roberta(train_examples, test_examples, output_path, seed, epochs, batch_size):
    try:
        import torch
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            Trainer,
            TrainingArguments,
        )
    except ImportError as exc:
        raise RuntimeError(
            "RoBERTa training requires the optional neural dependencies in requirements-neural.txt."
        ) from exc

    labels = sorted({example.label for example in train_examples})
    label_to_id = {label: index for index, label in enumerate(labels)}
    tokenizer = AutoTokenizer.from_pretrained("roberta-base")

    class EncodedDataset(torch.utils.data.Dataset):
        def __init__(self, examples):
            self.encodings = tokenizer(
                [example.text for example in examples],
                truncation=True,
                padding="max_length",
                max_length=256,
            )
            self.labels = [label_to_id[example.label] for example in examples]

        def __len__(self):
            return len(self.labels)

        def __getitem__(self, index):
            item = {
                key: torch.tensor(value[index])
                for key, value in self.encodings.items()
            }
            item["labels"] = torch.tensor(self.labels[index])
            return item

    train_dataset = EncodedDataset(train_examples)
    test_dataset = EncodedDataset(test_examples)
    model = AutoModelForSequenceClassification.from_pretrained(
        "roberta-base",
        num_labels=len(labels),
        label2id=label_to_id,
        id2label={index: label for label, index in label_to_id.items()},
    )
    arguments = TrainingArguments(
        output_dir=str(output_path / "roberta-checkpoints"),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        learning_rate=2e-5,
        seed=seed,
        eval_strategy="no",
        save_strategy="no",
        logging_strategy="no",
        report_to=[],
    )
    trainer = Trainer(model=model, args=arguments, train_dataset=train_dataset)
    trainer.train()
    predictions = trainer.predict(test_dataset).predictions
    probabilities = torch.softmax(torch.tensor(predictions), dim=-1).tolist()
    probability_rows = [
        {label: float(row[index]) for index, label in enumerate(labels)}
        for row in probabilities
    ]
    predicted = [labels[index] for index in predictions.argmax(axis=1)]
    trainer.save_model(str(output_path / "roberta"))
    tokenizer.save_pretrained(str(output_path / "roberta"))
    return classification_metrics(
        [example.label for example in test_examples], predicted, labels, probability_rows,
    )


def run_article_experiments(
    examples,
    output_dir,
    models=("logistic_regression", "linear_svm", "random_forest", "xgboost", "roberta"),
    test_size=0.2,
    validation_size=0,
    seed=42,
    roberta_epochs=3,
    batch_size=8,
):
    """Train and evaluate article classifiers; no classifier creates a truth verdict."""
    examples = _binary_article_examples(examples)
    supported = {"logistic_regression", "linear_svm", "random_forest", "xgboost", "roberta"}
    unknown = set(models) - supported
    if unknown:
        raise ValueError(f"Unsupported article-classification model(s): {sorted(unknown)}")
    if not models:
        raise ValueError("Select at least one model to train.")
    if "roberta" in models:
        try:
            import torch
            from transformers import AutoModelForSequenceClassification, Trainer, TrainingArguments
        except ImportError as exc:
            raise RuntimeError(
                "RoBERTa training requires the optional neural dependencies in requirements-neural.txt."
            ) from exc
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.svm import LinearSVC
    except ImportError as exc:
        raise RuntimeError("Install requirements-models.txt to run scikit-learn experiments.") from exc

    xgb_classifier = None
    if "xgboost" in models:
        try:
            from xgboost import XGBClassifier
        except ImportError as exc:
            raise RuntimeError(
                "XGBoost was requested; install requirements-models.txt."
            ) from exc
        xgb_classifier = XGBClassifier

    if validation_size == 0:
        train_indices, test_indices = grouped_train_test_split(
            examples, test_size=test_size, seed=seed,
        )
        validation_indices = []
    else:
        train_indices, validation_indices, test_indices = grouped_train_validation_test_split(
            examples,
            validation_size=validation_size,
            test_size=test_size,
            seed=seed,
        )
    train = [examples[index] for index in train_indices]
    validation = [examples[index] for index in validation_indices]
    test = [examples[index] for index in test_indices]
    train_text = [example.text for example in train]
    validation_text = [example.text for example in validation]
    test_text = [example.text for example in test]
    y_train = [example.label for example in train]
    y_validation = [example.label for example in validation]
    y_test = [example.label for example in test]
    labels = ["FAKE", "REAL"]
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    reports = {}

    for name in models:
        model_y_train = y_train
        if name == "logistic_regression":
            model = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=50000),
                LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
            )
            x_train = train_text
            x_validation = validation_text
            x_test = test_text
        elif name == "linear_svm":
            model = make_pipeline(
                TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=50000),
                LinearSVC(class_weight="balanced", random_state=seed),
            )
            x_train = train_text
            x_validation = validation_text
            x_test = test_text
        elif name == "random_forest":
            model = RandomForestClassifier(
                n_estimators=100, min_samples_leaf=2,
                class_weight="balanced_subsample", random_state=seed, n_jobs=1,
            )
            x_train = [structured_features(example) for example in train]
            x_validation = [structured_features(example) for example in validation]
            x_test = [structured_features(example) for example in test]
        elif name == "xgboost":
            model = xgb_classifier(
                n_estimators=150, max_depth=6, learning_rate=0.05,
                subsample=0.8, colsample_bytree=0.8,
                objective="binary:logistic", eval_metric="logloss",
                random_state=seed, n_jobs=1,
            )
            x_train = [structured_features(example) for example in train]
            x_validation = [structured_features(example) for example in validation]
            x_test = [structured_features(example) for example in test]
            model_y_train = [int(label == "REAL") for label in y_train]
        else:
            reports[name] = _fit_roberta(
                train, test, output_path, seed, roberta_epochs, batch_size,
            )
            continue

        model.fit(x_train, model_y_train)
        predicted = list(model.predict(x_test))
        if name == "xgboost":
            predicted = ["REAL" if int(value) == 1 else "FAKE" for value in predicted]
            y_test_for_metrics = y_test
            raw_probabilities = model.predict_proba(x_test)[:, 1]
            probabilities = [
                {"FAKE": float(1 - value), "REAL": float(value)}
                for value in raw_probabilities
            ]
        else:
            y_test_for_metrics = y_test
            probabilities = _probability_rows(model, x_test, labels)
        test_metrics = classification_metrics(
            y_test_for_metrics, predicted, labels, probabilities,
        )
        if validation:
            validation_predicted = list(model.predict(x_validation))
            if name == "xgboost":
                validation_predicted = [
                    "REAL" if int(value) == 1 else "FAKE"
                    for value in validation_predicted
                ]
                validation_probabilities = [
                    {"FAKE": float(1 - value), "REAL": float(value)}
                    for value in model.predict_proba(x_validation)[:, 1]
                ]
            else:
                validation_probabilities = _probability_rows(
                    model, x_validation, labels,
                )
            reports[name] = {
                "validation": classification_metrics(
                    y_validation,
                    validation_predicted,
                    labels,
                    validation_probabilities,
                ),
                "test": test_metrics,
            }
        else:
            reports[name] = test_metrics
        try:
            import joblib
        except ImportError as exc:
            raise RuntimeError("The installed scikit-learn environment is missing joblib.") from exc
        joblib.dump(model, output_path / f"{name}.joblib")

    report = {
        "task": "binary_article_classification",
        "dataset": sorted({example.dataset for example in examples}),
        "split": {
            "method": "grouped random holdout",
            "seed": seed,
            "validation_size_requested": validation_size,
            "test_size_requested": test_size,
            "train_examples": len(train),
            "validation_examples": len(validation),
            "test_examples": len(test),
            "train_groups": len({example.group_id for example in train}),
            "validation_groups": len({example.group_id for example in validation}),
            "test_groups": len({example.group_id for example in test}),
        },
        "roles": {name: MODEL_ROLES[name] for name in models},
        "models": reports,
        "caveats": [
            "These article classifiers are benchmarks, not claim-verification verdict voters.",
            "Source identity is not included as a structured feature.",
            "Group IDs must represent event/story families to prevent near-duplicate leakage.",
        ],
    }
    (output_path / "metrics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8",
    )
    return report


def run_claim_text_experiments(
    examples,
    output_dir,
    models=("logistic_regression", "linear_svm", "roberta"),
    test_size=0.2,
    seed=42,
    roberta_epochs=3,
    batch_size=8,
):
    """Benchmark claim-text classifiers on LIAR-style truthfulness labels."""
    examples = [example for example in examples if example.task == "claim_veracity"]
    allowed = {"logistic_regression", "linear_svm", "roberta"}
    unknown = set(models) - allowed
    if unknown:
        raise ValueError(
            f"Claim-text benchmarks support only {sorted(allowed)}; "
            f"unsupported: {sorted(unknown)}."
        )
    if not examples or not models:
        raise ValueError("Claim examples and at least one text model are required.")
    labels = sorted({example.label for example in examples})
    train_indices, test_indices = grouped_train_test_split(
        examples, test_size=test_size, seed=seed,
    )
    train = [examples[index] for index in train_indices]
    test = [examples[index] for index in test_indices]
    try:
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.linear_model import LogisticRegression
        from sklearn.pipeline import make_pipeline
        from sklearn.svm import LinearSVC
    except ImportError as exc:
        raise RuntimeError("Install requirements-models.txt to run scikit-learn experiments.") from exc

    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    reports = {}
    for name in models:
        if name == "roberta":
            reports[name] = _fit_roberta(
                train, test, output_path, seed, roberta_epochs, batch_size,
            )
            continue
        classifier = (
            LogisticRegression(
                max_iter=1000, class_weight="balanced", random_state=seed,
            )
            if name == "logistic_regression"
            else LinearSVC(class_weight="balanced", random_state=seed)
        )
        model = make_pipeline(
            TfidfVectorizer(ngram_range=(1, 2), min_df=1, max_features=50000),
            classifier,
        )
        train_text = [example.text for example in train]
        test_text = [example.text for example in test]
        model.fit(train_text, [example.label for example in train])
        predicted = list(model.predict(test_text))
        reports[name] = classification_metrics(
            [example.label for example in test],
            predicted,
            labels,
            _probability_rows(model, test_text, labels),
        )
        import joblib
        joblib.dump(model, output_path / f"{name}.joblib")

    report = {
        "task": "claim_truthfulness_classification",
        "dataset": sorted({example.dataset for example in examples}),
        "split": {
            "method": "grouped random holdout",
            "seed": seed,
            "test_size_requested": test_size,
            "train_examples": len(train),
            "test_examples": len(test),
            "train_groups": len({example.group_id for example in train}),
            "test_groups": len({example.group_id for example in test}),
        },
        "roles": {name: MODEL_ROLES[name] for name in models},
        "models": reports,
        "label_mapping": {
            "true": "SUPPORTED",
            "mostly-true/half-true/barely-true": "MISLEADING",
            "false/pants-fire": "REFUTED",
        },
    }
    (output_path / "claim-metrics.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8",
    )
    return report


def evaluate_sentence_bert_retrieval(model_name, queries, corpus, ks=(1, 3, 5)):
    """Evaluate an embedding retriever using explicit query-to-document judgments."""
    if not queries or not corpus:
        raise ValueError("Queries and corpus must both be non-empty.")
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError("Sentence-BERT evaluation requires requirements-neural.txt.") from exc
    relevant = {str(item["id"]): set(map(str, item["relevant_ids"])) for item in queries}
    normalized_corpus = {str(key): value for key, value in corpus.items()}
    if len(normalized_corpus) != len(corpus):
        raise ValueError("Corpus document IDs must remain unique when converted to strings.")
    corpus_ids = list(normalized_corpus)
    for query_id, relevant_ids in relevant.items():
        if not relevant_ids or not relevant_ids.issubset(set(corpus_ids)):
            raise ValueError(f"Query {query_id!r} has missing or empty relevance judgments.")
    model = SentenceTransformer(model_name)
    document_vectors = model.encode(
        [normalized_corpus[document_id] for document_id in corpus_ids],
        normalize_embeddings=True,
    )
    query_vectors = model.encode(
        [item["text"] for item in queries], normalize_embeddings=True,
    )
    rankings = {}
    for item, vector in zip(queries, query_vectors):
        scores = (document_vectors @ vector).tolist()
        ranked_indices = sorted(range(len(scores)), key=lambda index: -scores[index])
        rankings[str(item["id"])] = [corpus_ids[index] for index in ranked_indices]
    return {
        "task": "semantic_retrieval",
        "model": model_name,
        "query_count": len(queries),
        "corpus_count": len(corpus_ids),
        "metrics": retrieval_metrics(rankings, relevant, ks),
    }


def evaluate_deberta_nli(examples, model_name="cross-encoder/nli-deberta-v3-small", batch_size=16):
    """Evaluate an NLI model on explicit premise/hypothesis gold-label pairs."""
    if not examples:
        raise ValueError("At least one NLI example is required.")
    try:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
    except ImportError as exc:
        raise RuntimeError("DeBERTa evaluation requires requirements-neural.txt.") from exc
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(model_name).eval()
    model_labels = {
        int(index): str(label).casefold()
        for index, label in model.config.id2label.items()
    }
    label_map = {}
    for index, model_label in model_labels.items():
        if "entail" in model_label:
            label_map[index] = "SUPPORTED"
        elif "contrad" in model_label:
            label_map[index] = "REFUTED"
        elif "neutral" in model_label:
            label_map[index] = "NOT_ENOUGH_INFO"
    if len(label_map) != 3:
        raise ValueError(f"Unexpected NLI model label mapping: {model_labels}")

    predictions = []
    probability_rows = []
    labels = ["NOT_ENOUGH_INFO", "REFUTED", "SUPPORTED"]
    with torch.no_grad():
        for start in range(0, len(examples), batch_size):
            batch = examples[start:start + batch_size]
            encoded = tokenizer(
                [example.premise for example in batch],
                [example.hypothesis for example in batch],
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            probabilities = torch.softmax(model(**encoded).logits, dim=-1)
            for row in probabilities.tolist():
                predictions.append(label_map[max(range(len(row)), key=row.__getitem__)])
                probability_rows.append({
                    label_map[index]: float(value) for index, value in enumerate(row)
                })
    y_true = [example.label for example in examples]
    return {
        "task": "claim_evidence_nli",
        "model": model_name,
        "examples": len(examples),
        "metrics": classification_metrics(y_true, predictions, labels, probability_rows),
    }


def _main():
    parser = argparse.ArgumentParser(
        description="Run local dataset experiments for articles and claim text."
    )
    parser.add_argument(
        "--dataset", choices=("isot", "fakenewsnet", "ukuri", "welfake", "liar"), required=True,
    )
    parser.add_argument("--data", required=True, help="Local CSV file or directory; datasets are not downloaded.")
    parser.add_argument("--output-dir", default="model-results")
    parser.add_argument(
        "--models",
        default=None,
        help="Comma-separated models; defaults depend on the dataset task.",
    )
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument("--validation-size", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    examples = load_examples(args.dataset, args.data)
    if args.dataset == "ukuri":
        from pathlib import Path
        output_path = Path(args.output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        with (output_path / "processed-ukuri.csv").open(
            "w", encoding="utf-8-sig", newline=""
        ) as handle:
            fieldnames = (
                "title", "text", "label", "group_id", "subject", "date",
                "url", "source_file", "row_number", "tweet_id_count", "missing_body",
            )
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for example in examples:
                writer.writerow({
                    "title": example.metadata.get("title", ""),
                    "text": example.text,
                    "label": example.label,
                    "group_id": example.group_id,
                    "subject": example.metadata.get("subject", ""),
                    "date": example.metadata.get("date", ""),
                    "url": example.metadata.get("url", ""),
                    "source_file": example.metadata.get("source_file", ""),
                    "row_number": example.metadata.get("row_number", ""),
                    "tweet_id_count": example.metadata.get("tweet_id_count", 0),
                    "missing_body": example.metadata.get("missing_body", False),
                })
        (output_path / "preprocessing-report.json").write_text(
            json.dumps({
                "dataset": "ukuri-combined",
                "source_directory": str(Path(args.data)),
                "original_files_preserved": True,
                "prepared_examples": len(examples),
                "label_counts": {
                    label: sum(example.label == label for example in examples)
                    for label in sorted({example.label for example in examples})
                },
                "preprocessing": [
                    "UTF-8 decoding and whitespace normalization",
                    "missing text removed or replaced by title where body is absent",
                    "exact normalized duplicate text/label pairs removed",
                    "titles or URLs with conflicting FAKE/REAL labels excluded",
                    "group IDs use URL or normalized title",
                ],
            }, indent=2, sort_keys=True),
            encoding="utf-8",
        )
    if args.dataset == "liar":
        default_models = "logistic_regression,linear_svm,roberta"
        models = tuple(name.strip() for name in (args.models or default_models).split(",") if name.strip())
        report = run_claim_text_experiments(
            examples, args.output_dir, models=models,
            test_size=args.test_size, seed=args.seed,
        )
    else:
        default_models = "logistic_regression,linear_svm,random_forest,xgboost,roberta"
        models = tuple(name.strip() for name in (args.models or default_models).split(",") if name.strip())
        report = run_article_experiments(
            examples, args.output_dir, models=models,
            test_size=args.test_size,
            validation_size=args.validation_size,
            seed=args.seed,
        )
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    _main()
