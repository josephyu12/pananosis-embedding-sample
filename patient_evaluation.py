"""Compare encoder representations on held-out synthetic patients."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray

from embedding_representations import extract_representations


@dataclass(frozen=True)
class PatientExamples:
    ids: tuple[str, ...]
    labels: NDArray[np.int_]
    features: NDArray[np.floating]


@dataclass(frozen=True)
class Evaluation:
    patient_ids: tuple[str, ...]
    predictions: NDArray[np.int_]
    accuracy: float
    balanced_accuracy: float


def summarize_patients(
    features: ArrayLike, patient_ids: list[str], labels: ArrayLike
) -> PatientExamples:
    """Give every patient one feature vector and one label."""
    vectors = np.asarray(features, dtype=float)
    record_labels = np.asarray(labels)
    if vectors.ndim != 2 or 0 in vectors.shape or not np.isfinite(vectors).all():
        raise ValueError("features must be a nonempty matrix of finite values")
    if record_labels.shape != (len(vectors),) or len(patient_ids) != len(vectors):
        raise ValueError("each input row needs a patient ID and a label")
    if not np.issubdtype(record_labels.dtype, np.integer):
        raise ValueError("labels must be integers")

    rows_by_patient: dict[str, list[int]] = {}
    for row, patient_id in enumerate(patient_ids):
        if not patient_id:
            raise ValueError("patient IDs must be nonempty")
        rows_by_patient.setdefault(patient_id, []).append(row)

    summaries = []
    patient_labels = []
    for patient_id, rows in rows_by_patient.items():
        labels_for_patient = record_labels[rows]
        if not np.all(labels_for_patient == labels_for_patient[0]):
            raise ValueError(f"inconsistent labels for patient {patient_id}")
        summaries.append(vectors[rows].mean(axis=0))
        patient_labels.append(labels_for_patient[0])

    return PatientExamples(
        ids=tuple(rows_by_patient),
        labels=np.asarray(patient_labels, dtype=int),
        features=np.stack(summaries),
    )


def evaluate_holdout(
    patients: PatientExamples, held_out_patients: set[str]
) -> Evaluation:
    """Fit a nearest-centroid baseline on training patients and score the holdout."""
    if held_out_patients - set(patients.ids):
        raise ValueError("holdout contains an unknown patient ID")
    test = np.array([patient_id in held_out_patients for patient_id in patients.ids])
    if not test.any() or test.all():
        raise ValueError("both training and held-out patients are required")

    train_features, train_labels = patients.features[~test], patients.labels[~test]
    test_features, test_labels = patients.features[test], patients.labels[test]
    classes = np.unique(train_labels)
    if len(classes) < 2 or not np.array_equal(classes, np.unique(test_labels)):
        raise ValueError("each class must have training and held-out patients")

    centroids = np.stack([
        train_features[train_labels == label].mean(axis=0) for label in classes
    ])
    distances = np.square(test_features[:, None, :] - centroids[None, :, :]).sum(axis=2)
    predictions = classes[distances.argmin(axis=1)]
    correct = predictions == test_labels
    return Evaluation(
        patient_ids=tuple(patient_id for patient_id, held_out in zip(patients.ids, test) if held_out),
        predictions=predictions,
        accuracy=float(correct.mean()),
        balanced_accuracy=float(np.mean([correct[test_labels == label].mean() for label in classes])),
    )


def compare_representations(
    hidden_states: ArrayLike,
    attention_mask: ArrayLike,
    patient_ids: list[str],
    labels: ArrayLike,
    held_out_patients: set[str],
) -> dict[str, Evaluation]:
    """Evaluate both representations with the same records and held-out patients."""
    embeddings = extract_representations(hidden_states, attention_mask)
    return {
        name: evaluate_holdout(summarize_patients(vectors, patient_ids, labels), held_out_patients)
        for name, vectors in (
            ("Start token", embeddings.summary),
            ("Mean of residue vectors", embeddings.residue_mean),
        )
    }


def main() -> None:
    """Run the comparison on invented encoder outputs."""
    states = []
    masks = []
    patient_ids = []
    labels = []
    for patient in range(8):
        label = patient % 2
        for record in range(2 + patient % 3):
            # The signal is in the residue vectors. The start, end, and
            # padding vectors are constant across both groups.
            signal = 4.0 * label - 2.0 + 0.1 * record
            residues = [[signal, 1.0]] * (1 + record % 2)
            row = [[0.0, 0.0], *residues, [30.0, 30.0]]
            padding = 5 - len(row)
            states.append(row + [[90.0, 90.0]] * padding)
            masks.append([1] * len(row) + [0] * padding)
            patient_ids.append(f"p{patient}")
            labels.append(label)

    held_out = {"p4", "p5", "p6", "p7"}
    for name, result in compare_representations(
        states, masks, patient_ids, labels, held_out
    ).items():
        print(f"{name:<26} Balanced accuracy {result.balanced_accuracy:.0%} "
              f"across {len(result.patient_ids)} held-out patients")


if __name__ == "__main__":
    main()
