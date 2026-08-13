import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.dataset import dataset_stats, validate_dataset  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent.parent / "data"


def test_train_dataset_is_fully_schema_valid():
    report = validate_dataset(DATA_DIR / "train.jsonl")
    assert report["valid_rate"] == 1.0, report["errors"]


def test_eval_dataset_is_fully_schema_valid():
    report = validate_dataset(DATA_DIR / "eval.jsonl")
    assert report["valid_rate"] == 1.0, report["errors"]


def test_dataset_stats_covers_multiple_categories():
    stats = dataset_stats(DATA_DIR / "train.jsonl")
    assert stats["n_examples"] == 12
    assert len(stats["category_distribution"]) >= 5  # dataset couvre plusieurs catégories
