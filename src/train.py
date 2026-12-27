from pathlib import Path
import csv
import json
import random

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
import torch.nn as nn
from torch.optim import Adam
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)
import matplotlib.pyplot as plt

from src.audio_utils import load_audio_bytes, audio_to_logmel
from src.model import AudioCNN

AUDIO_EXTENSIONS = {".wav", ".mp3", ".ogg", ".flac", ".m4a", ".aiff"}


class FolderAudioDataset(Dataset):
    def __init__(self, dataset_path, config, augment=False):
        self.dataset_path = Path(dataset_path)
        self.config = config
        self.augment = augment
        self.classes = sorted([
            p.name for p in self.dataset_path.iterdir()
            if p.is_dir() and not p.name.startswith(".")
        ])
        self.class_to_idx = {name: i for i, name in enumerate(self.classes)}
        self.samples = []
        for class_name in self.classes:
            folder = self.dataset_path / class_name
            for path in sorted(folder.rglob("*")):
                if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS:
                    self.samples.append((path, self.class_to_idx[class_name]))

        if len(self.classes) < 2:
            raise ValueError("At least two class folders are required.")
        if len(self.samples) < 8:
            raise ValueError("Add more audio files. At least 8 files are required.")

        counts = {name: sum(label == self.class_to_idx[name] for _, label in self.samples)
                  for name in self.classes}
        too_small = [name for name, count in counts.items() if count < 3]
        if too_small:
            raise ValueError(
                "Each class needs at least 3 audio files for train, validation, and test splits. "
                f"Classes with too few files: {', '.join(too_small)}"
            )

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        try:
            audio, sr = load_audio_bytes(
                path.read_bytes(), path.name,
                self.config["sample_rate"], self.config["duration"]
            )
            feature = audio_to_logmel(
                audio, sr, self.config["sample_rate"], self.config["duration"],
                self.config["n_mels"], self.config["n_fft"], self.config["hop_length"]
            )

            if self.augment:
                if random.random() < 0.5:
                    feature = feature * random.uniform(0.85, 1.15)
                if random.random() < 0.3:
                    feature = feature + np.random.normal(
                        0, 0.015, feature.shape
                    ).astype(np.float32)

            return torch.tensor(feature, dtype=torch.float32).unsqueeze(0), torch.tensor(label, dtype=torch.long)
        except Exception as exc:
            raise RuntimeError(f"Could not process '{path}': {exc}") from exc


def make_data_split(samples, class_count, seed=42):
    """Create stratified 70% train, 15% validation, and 15% test splits."""
    by_class = {i: [] for i in range(class_count)}
    for index, (_, label) in enumerate(samples):
        by_class[label].append(index)

    rng = random.Random(seed)
    train_indices, val_indices, test_indices = [], [], []
    for indices in by_class.values():
        rng.shuffle(indices)
        count = len(indices)
        test_count = max(1, round(count * 0.15))
        val_count = max(1, round(count * 0.15))
        train_count = count - val_count - test_count
        if train_count < 1:
            raise ValueError("Each class needs enough files to create train, validation, and test sets.")
        test_indices.extend(indices[:test_count])
        val_indices.extend(indices[test_count:test_count + val_count])
        train_indices.extend(indices[test_count + val_count:])

    return train_indices, val_indices, test_indices


def save_test_results(model, loader, classes, device, output_dir):
    model.eval()
    all_labels, all_predictions = [], []
    with torch.no_grad():
        for features, labels in loader:
            logits = model(features.to(device))
            predictions = logits.argmax(1).cpu().numpy().tolist()
            all_predictions.extend(predictions)
            all_labels.extend(labels.numpy().tolist())

    accuracy = accuracy_score(all_labels, all_predictions)
    precision, recall, f1, _ = precision_recall_fscore_support(
        all_labels, all_predictions, average="weighted", zero_division=0
    )
    matrix = confusion_matrix(all_labels, all_predictions, labels=list(range(len(classes))))
    report = classification_report(
        all_labels, all_predictions, labels=list(range(len(classes))),
        target_names=classes, zero_division=0, digits=4
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics = {
        "test_accuracy": float(accuracy),
        "weighted_precision": float(precision),
        "weighted_recall": float(recall),
        "weighted_f1_score": float(f1),
        "test_samples": len(all_labels),
        "classes": classes,
    }
    (output_dir / "test_metrics.json").write_text(
        json.dumps(metrics, indent=4), encoding="utf-8"
    )
    (output_dir / "classification_report.txt").write_text(report, encoding="utf-8")

    with (output_dir / "test_predictions.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow(["actual_class", "predicted_class", "correct"])
        for actual, predicted in zip(all_labels, all_predictions):
            writer.writerow([classes[actual], classes[predicted], actual == predicted])

    fig, ax = plt.subplots(figsize=(8, 6))
    image = ax.imshow(matrix, interpolation="nearest")
    ax.set_title("EchoSense - Test Confusion Matrix")
    fig.colorbar(image, ax=ax)
    positions = np.arange(len(classes))
    ax.set_xticks(positions, labels=classes, rotation=45, ha="right")
    ax.set_yticks(positions, labels=classes)
    ax.set_xlabel("Predicted class")
    ax.set_ylabel("Actual class")
    threshold = matrix.max() / 2 if matrix.size else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(column, row, str(matrix[row, column]), ha="center", va="center",
                    color="white" if matrix[row, column] > threshold else "black")
    fig.tight_layout()
    fig.savefig(output_dir / "confusion_matrix.png", dpi=150)
    plt.close(fig)
    return metrics


def train_model(dataset_path, output_path, epochs=25, batch_size=16,
                learning_rate=0.001, progress_callback=None):
    config = {
        "sample_rate": 22050,
        "duration": 5.0,
        "n_mels": 64,
        "n_fft": 1024,
        "hop_length": 512
    }
    torch.manual_seed(42)
    np.random.seed(42)
    random.seed(42)

    train_dataset = FolderAudioDataset(dataset_path, config, augment=True)
    eval_dataset = FolderAudioDataset(dataset_path, config, augment=False)
    train_indices, val_indices, test_indices = make_data_split(
        train_dataset.samples, len(train_dataset.classes)
    )

    train_set = Subset(train_dataset, train_indices)
    val_set = Subset(eval_dataset, val_indices)
    test_set = Subset(eval_dataset, test_indices)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=0)
    val_loader = DataLoader(val_set, batch_size=batch_size, shuffle=False, num_workers=0)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=0)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = AudioCNN(n_mels=config["n_mels"], n_classes=len(train_dataset.classes)).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = Adam(model.parameters(), lr=learning_rate)

    history = {"train_loss": [], "val_loss": [], "val_accuracy": []}
    best_accuracy = -1.0
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    for epoch in range(epochs):
        model.train()
        running_loss = 0.0
        for features, labels in train_loader:
            features, labels = features.to(device), labels.to(device)
            optimizer.zero_grad()
            logits = model(features)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()
            running_loss += loss.item() * labels.size(0)
        train_loss = running_loss / len(train_set)

        model.eval()
        val_loss_total = 0.0
        correct = 0
        with torch.no_grad():
            for features, labels in val_loader:
                features, labels = features.to(device), labels.to(device)
                logits = model(features)
                loss = criterion(logits, labels)
                val_loss_total += loss.item() * labels.size(0)
                correct += (logits.argmax(1) == labels).sum().item()

        val_loss = val_loss_total / len(val_set)
        val_accuracy = correct / len(val_set)
        history["train_loss"].append(round(train_loss, 5))
        history["val_loss"].append(round(val_loss, 5))
        history["val_accuracy"].append(round(val_accuracy, 5))

        if val_accuracy > best_accuracy:
            best_accuracy = val_accuracy
            torch.save({
                "model_state": model.cpu().state_dict(),
                "classes": train_dataset.classes,
                "config": config,
                "validation_accuracy": best_accuracy,
                "validation_samples": len(val_set),
                "training_samples": len(train_set),
                "test_samples": len(test_set),
            }, output_path)
            model.to(device)

        if progress_callback:
            progress_callback(
                (epoch + 1) / epochs,
                f"Epoch {epoch + 1}/{epochs} • train loss {train_loss:.4f} • "
                f"validation accuracy {val_accuracy * 100:.1f}%"
            )

    checkpoint = torch.load(output_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint["model_state"])
    test_metrics = save_test_results(
        model, test_loader, train_dataset.classes, device, output_path.parent / "evaluation"
    )

    history["best_val_accuracy"] = float(best_accuracy)
    history["training_samples"] = len(train_set)
    history["validation_samples"] = len(val_set)
    history["test_samples"] = len(test_set)
    history["test_metrics"] = test_metrics
    return history