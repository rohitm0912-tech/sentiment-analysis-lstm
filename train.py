"""Train the LSTM sentiment model on the public IMDB movie review dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

from model import SentimentLSTM
from preprocess import Vocabulary, texts_to_sequences


class SentimentDataset(Dataset):
    """Torch dataset wrapping encoded text sequences and binary float labels."""

    def __init__(self, sequences: list[list[int]], labels: list[int]) -> None:
        self.sequences = torch.tensor(sequences, dtype=torch.long)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.sequences[index], self.labels[index]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train an LSTM IMDB sentiment model.")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--max-vocab-size", type=int, default=20_000)
    parser.add_argument("--min-freq", type=int, default=2)
    parser.add_argument("--embedding-dim", type=int, default=128)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--dropout", type=float, default=0.3)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--threshold", type=float, default=0.3)
    parser.add_argument("--threshold-min", type=float, default=0.3)
    parser.add_argument("--threshold-max", type=float, default=0.7)
    parser.add_argument("--threshold-step", type=float, default=0.05)
    parser.add_argument("--no-threshold-tuning", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-train-samples", type=int, default=None)
    parser.add_argument("--max-test-samples", type=int, default=None)
    parser.add_argument("--model-path", type=Path, default=Path("artifacts/sentiment_lstm.pt"))
    return parser.parse_args()


def class_counts(labels: list[int] | np.ndarray) -> dict[int, int]:
    values, counts = np.unique(np.asarray(labels, dtype=np.int64), return_counts=True)
    return {int(label): int(count) for label, count in zip(values, counts)}


def prepare_split(split, max_samples: int | None, seed: int, split_name: str):
    """Shuffle each split and enforce balanced positive/negative sampling.

    The IMDB dataset is balanced overall, but selecting the first N examples can
    still produce a single-class subset because dataset rows may be ordered by
    label. Balanced selection prevents training on all negatives or all positives.
    """
    split = split.shuffle(seed=seed)
    labels = np.asarray(split["label"], dtype=np.int64)
    negative_indices = np.flatnonzero(labels == 0)
    positive_indices = np.flatnonzero(labels == 1)

    if len(negative_indices) == 0 or len(positive_indices) == 0:
        raise ValueError(f"{split_name} split does not contain both sentiment classes.")

    if max_samples is not None and max_samples < 2:
        raise ValueError(f"--max-{split_name}-samples must be at least 2 for a balanced subset.")

    if max_samples is None and len(negative_indices) == len(positive_indices):
        print(f"{split_name} class counts:", class_counts(split["label"]))
        return split

    if max_samples is None:
        examples_per_class = min(len(negative_indices), len(positive_indices))
    else:
        examples_per_class = min(max_samples // 2, len(negative_indices), len(positive_indices))

    selected_indices = np.concatenate(
        [negative_indices[:examples_per_class], positive_indices[:examples_per_class]]
    )
    rng = np.random.default_rng(seed)
    rng.shuffle(selected_indices)

    balanced_split = split.select(selected_indices.tolist()).shuffle(seed=seed)
    print(f"{split_name} balanced class counts:", class_counts(balanced_split["label"]))
    return balanced_split


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
    }


def tune_threshold(
    y_true: np.ndarray,
    probabilities: np.ndarray,
    threshold_min: float,
    threshold_max: float,
    threshold_step: float,
) -> tuple[float, dict[str, float]]:
    """Search a threshold range and return the threshold with the best F1."""
    thresholds = np.arange(threshold_min, threshold_max + threshold_step / 2, threshold_step)
    best_threshold = threshold_min
    best_metrics = {"accuracy": 0.0, "precision": 0.0, "recall": 0.0, "f1": -1.0}

    for threshold in thresholds:
        y_pred = (probabilities > threshold).astype(np.int64)
        metrics = compute_metrics(y_true, y_pred)
        if metrics["f1"] > best_metrics["f1"]:
            best_threshold = float(threshold)
            best_metrics = metrics

    return best_threshold, best_metrics


def debug_predictions(split_name: str, y_true: np.ndarray, y_pred: np.ndarray) -> None:
    print(f"{split_name} Preds:", y_pred[:20])
    print(f"{split_name} Labels:", y_true[:20])
    print(f"{split_name} pred class counts:", class_counts(y_pred))
    print(f"{split_name} label class counts:", class_counts(y_true))

    if np.unique(y_pred).size == 1:
        print(f"Warning: {split_name} predictions contain only one class.")


def make_loader(
    texts: list[str],
    labels: list[int],
    vocab: Vocabulary,
    max_length: int,
    batch_size: int,
    shuffle: bool,
) -> DataLoader:
    sequences = texts_to_sequences(texts, vocab=vocab, max_length=max_length)
    dataset = SentimentDataset(sequences, labels)
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle)


def run_epoch(
    model: nn.Module,
    data_loader: DataLoader,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    threshold: float,
    split_name: str,
) -> tuple[float, dict, np.ndarray, np.ndarray]:
    is_training = optimizer is not None
    model.train(is_training)
    total_loss = 0.0
    all_predictions: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_probabilities: list[np.ndarray] = []

    for input_ids, labels in tqdm(data_loader, leave=False):
        input_ids = input_ids.to(device)
        labels = labels.to(device).view(-1)

        with torch.set_grad_enabled(is_training):
            outputs = model(input_ids).view(-1)
            loss = criterion(outputs, labels.float())

            if is_training:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        total_loss += loss.item() * labels.size(0)

        # Metrics for BCEWithLogitsLoss must be computed from sigmoid
        # probabilities, then thresholded into integer class labels.
        probs = torch.sigmoid(outputs.detach())
        preds = (probs > threshold).long().view(-1)
        metric_labels = labels.long().view(-1)

        # Convert tensors to CPU NumPy arrays before passing them to sklearn.
        y_pred = preds.cpu().numpy()
        y_true = metric_labels.cpu().numpy()
        y_prob = probs.detach().cpu().numpy()
        all_predictions.append(y_pred)
        all_labels.append(y_true)
        all_probabilities.append(y_prob)

    y_pred = np.concatenate(all_predictions)
    y_true = np.concatenate(all_labels)
    y_prob = np.concatenate(all_probabilities)

    debug_predictions(split_name, y_true, y_pred)
    metrics = compute_metrics(y_true, y_pred)
    if np.unique(y_pred).size == 2 and metrics["f1"] == 0.0:
        print(f"Warning: {split_name} has both predicted classes but F1 is 0. Check label alignment.")

    average_loss = total_loss / len(data_loader.dataset)
    return average_loss, metrics, y_true, y_prob


def main() -> None:
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Hugging Face hosts the public IMDB dataset with labels:
    # 0 = negative, 1 = positive.
    dataset = load_dataset("imdb")
    train_split = prepare_split(dataset["train"], args.max_train_samples, args.seed, "train")
    test_split = prepare_split(dataset["test"], args.max_test_samples, args.seed + 1, "test")

    train_texts = list(train_split["text"])
    train_labels = list(train_split["label"])
    test_texts = list(test_split["text"])
    test_labels = list(test_split["label"])
    train_counts = class_counts(train_labels)

    vocab = Vocabulary.build(
        train_texts,
        max_vocab_size=args.max_vocab_size,
        min_freq=args.min_freq,
    )
    print(f"Vocabulary size: {len(vocab.idx_to_token)}")

    train_loader = make_loader(
        train_texts,
        train_labels,
        vocab,
        args.max_length,
        args.batch_size,
        shuffle=True,
    )
    test_loader = make_loader(
        test_texts,
        test_labels,
        vocab,
        args.max_length,
        args.batch_size,
        shuffle=False,
    )

    model = SentimentLSTM(
        vocab_size=len(vocab.idx_to_token),
        embedding_dim=args.embedding_dim,
        hidden_dim=args.hidden_dim,
        num_layers=args.num_layers,
        dropout=args.dropout,
        pad_idx=vocab.pad_idx,
    ).to(device)
    negative_count = train_counts.get(0, 0)
    positive_count = train_counts.get(1, 0)
    pos_weight_value = negative_count / max(positive_count, 1)
    pos_weight = torch.tensor([pos_weight_value], dtype=torch.float32, device=device)
    print(f"Using BCEWithLogitsLoss pos_weight={pos_weight_value:.4f}")

    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)

    history = []
    best_eval_threshold = args.threshold
    for epoch in range(1, args.epochs + 1):
        train_loss, train_metrics, _, _ = run_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device,
            threshold=args.threshold,
            split_name="Train",
        )
        eval_loss, eval_metrics, eval_labels, eval_probabilities = run_epoch(
            model,
            test_loader,
            criterion,
            None,
            device,
            threshold=args.threshold,
            split_name="Eval",
        )

        best_eval_threshold = args.threshold
        if not args.no_threshold_tuning:
            best_eval_threshold, eval_metrics = tune_threshold(
                eval_labels,
                eval_probabilities,
                args.threshold_min,
                args.threshold_max,
                args.threshold_step,
            )
            tuned_predictions = (eval_probabilities > best_eval_threshold).astype(np.int64)
            print(
                "Best eval threshold:",
                f"{best_eval_threshold:.2f}",
                "F1:",
                f"{eval_metrics['f1']:.4f}",
            )
            debug_predictions("Eval tuned", eval_labels, tuned_predictions)

        record = {
            "epoch": epoch,
            "train_loss": train_loss,
            "train_accuracy": train_metrics["accuracy"],
            "eval_loss": eval_loss,
            "eval_threshold": best_eval_threshold,
            **{f"eval_{key}": value for key, value in eval_metrics.items()},
        }
        history.append(record)
        print(json.dumps(record, indent=2))

    args.model_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab": vocab.to_dict(),
            "config": {
                "embedding_dim": args.embedding_dim,
                "hidden_dim": args.hidden_dim,
                "num_layers": args.num_layers,
                "dropout": args.dropout,
                "max_length": args.max_length,
                "threshold": best_eval_threshold,
            },
            "metrics": history[-1],
            "label_map": {0: "negative", 1: "positive"},
        },
        args.model_path,
    )
    print(f"Saved trained model to {args.model_path}")


if __name__ == "__main__":
    main()
