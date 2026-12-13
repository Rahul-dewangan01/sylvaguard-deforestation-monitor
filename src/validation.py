"""Scientific validation: confusion matrix, accuracy metrics, and ESA WorldCover cross-comparison."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    cohen_kappa_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from src.config import CLASS_LABELS, CLASS_NODATA


@dataclass
class ValidationReport:
    validation_available: bool
    source_name: str
    overall_accuracy: float | None
    kappa: float | None
    precision_macro: float | None
    recall_macro: float | None
    f1_macro: float | None
    labels: list[int]
    label_names: list[str]
    confusion_matrix: np.ndarray | None
    per_class_metrics: list[dict[str, Any]]
    note: str


def evaluate_classification(
    predicted_map: np.ndarray,
    reference_map: np.ndarray | None,
    source_name: str = "ESA WorldCover 10m",
) -> ValidationReport:
    """Compute honest accuracy metrics against a reference map; never fabricate metrics if unavailable."""
    if reference_map is None:
        return ValidationReport(
            validation_available=False,
            source_name="None",
            overall_accuracy=None,
            kappa=None,
            precision_macro=None,
            recall_macro=None,
            f1_macro=None,
            labels=[],
            label_names=[],
            confusion_matrix=None,
            per_class_metrics=[],
            note="Model validation is incomplete: no external reference dataset (e.g. ESA WorldCover or ground-truth labels) was available.",
        )

    valid = (predicted_map != CLASS_NODATA) & (reference_map != CLASS_NODATA)
    if int(np.sum(valid)) < 50:
        return ValidationReport(
            validation_available=False,
            source_name=source_name,
            overall_accuracy=None,
            kappa=None,
            precision_macro=None,
            recall_macro=None,
            f1_macro=None,
            labels=[],
            label_names=[],
            confusion_matrix=None,
            per_class_metrics=[],
            note="Insufficient overlapping valid pixels between predicted map and reference dataset.",
        )

    y_pred = predicted_map[valid]
    y_true = reference_map[valid]
    labels = sorted(list(set(np.unique(y_true)) | set(np.unique(y_pred))))
    label_names = [CLASS_LABELS.get(int(l), f"Class {l}") for l in labels]

    cm = confusion_matrix(y_true, y_pred, labels=labels)
    oa = float(accuracy_score(y_true, y_pred))
    kappa = float(cohen_kappa_score(y_true, y_pred))
    prec_m = float(precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    rec_m = float(recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))
    f1_m = float(f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0))

    prec_c = precision_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    rec_c = recall_score(y_true, y_pred, labels=labels, average=None, zero_division=0)
    f1_c = f1_score(y_true, y_pred, labels=labels, average=None, zero_division=0)

    per_class = []
    for i, lbl in enumerate(labels):
        per_class.append(
            {
                "Class": CLASS_LABELS.get(int(lbl), f"Class {lbl}"),
                "Precision": round(float(prec_c[i]), 4),
                "Recall": round(float(rec_c[i]), 4),
                "F1-Score": round(float(f1_c[i]), 4),
                "Support (px)": int(np.sum(y_true == lbl)),
            }
        )

    return ValidationReport(
        validation_available=True,
        source_name=source_name,
        overall_accuracy=round(oa, 4),
        kappa=round(kappa, 4),
        precision_macro=round(prec_m, 4),
        recall_macro=round(rec_m, 4),
        f1_macro=round(f1_m, 4),
        labels=labels,
        label_names=label_names,
        confusion_matrix=cm,
        per_class_metrics=per_class,
        note=f"Cross-validated against {source_name} across {int(np.sum(valid)):,} valid pixels.",
    )
