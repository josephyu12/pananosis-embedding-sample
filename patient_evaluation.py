import numpy as np

from embedding_representations import extract_representations


def summarize_patients(features, patient_ids, labels):
    """Return a mapping from patient ID to (label, mean feature vector)."""
    features = np.asarray(features, dtype=float)
    labels = np.asarray(labels)
    if features.ndim != 2 or 0 in features.shape or not np.isfinite(features).all():
        raise ValueError("features must be a nonempty matrix of finite values")
    if labels.shape != (len(features),) or len(patient_ids) != len(features):
        raise ValueError("each input row needs a patient ID and a label")
    if not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("labels must be integers")

    rows_by_patient = {}
    for row, patient_id in enumerate(patient_ids):
        if not patient_id:
            raise ValueError("patient IDs must be nonempty")
        rows_by_patient.setdefault(patient_id, []).append(row)

    patients = {}
    for patient_id, rows in rows_by_patient.items():
        patient_labels = labels[rows]
        label = patient_labels[0]
        if not (patient_labels == label).all():
            raise ValueError(f"inconsistent labels for patient {patient_id}")
        patients[patient_id] = (label, features[rows].mean(axis=0))
    return patients


def evaluate_holdout(patients, held_out_patients):
    """Return patient predictions and balanced accuracy."""
    if held_out_patients - set(patients):
        raise ValueError("holdout contains an unknown patient ID")

    training_by_label = {}
    held_out = {}
    for patient_id, (label, vector) in patients.items():
        if patient_id in held_out_patients:
            held_out[patient_id] = (label, vector)
        else:
            training_by_label.setdefault(label, []).append(vector)

    if not training_by_label or not held_out:
        raise ValueError("both training and held-out patients are required")
    test_labels = {label for label, _ in held_out.values()}
    if len(training_by_label) < 2 or test_labels != set(training_by_label):
        raise ValueError("each class must have training and held-out patients")

    # Sorting makes distance ties go to the lowest label.
    centroids = {
        label: np.mean(training_by_label[label], axis=0)
        for label in sorted(training_by_label)
    }

    predictions = {}
    correct_by_label = {label: [] for label in centroids}
    for patient_id, (true_label, vector) in held_out.items():
        distances = {
            label: np.linalg.norm(vector - center)
            for label, center in centroids.items()
        }
        predicted_label = min(distances, key=distances.get)
        predictions[patient_id] = predicted_label
        correct_by_label[true_label].append(predicted_label == true_label)

    class_accuracies = [np.mean(correct) for correct in correct_by_label.values()]
    return predictions, float(np.mean(class_accuracies))


def compare_representations(
    hidden_states, attention_mask, patient_ids, labels, held_out_patients
):
    start_tokens, residue_means, _ = extract_representations(
        hidden_states, attention_mask
    )
    representations = {
        "Start token": start_tokens,
        "Mean of residue vectors": residue_means,
    }
    results = {}
    for name, features in representations.items():
        patients = summarize_patients(features, patient_ids, labels)
        results[name] = evaluate_holdout(patients, held_out_patients)
    return results


def main():
    examples = [
        ("p0", 0, [-3.0, -2.0]),
        ("p1", 1, [2.0, 3.0]),
        ("p2", 0, [-2.0]),
        ("p3", 1, [2.0, 3.0, 4.0]),
        ("p4", 0, [-2.5, -2.0]),
        ("p5", 1, [2.5]),
        ("p6", 0, [-3.0]),
        ("p7", 1, [3.0, 4.0]),
    ]
    states = []
    patient_ids = []
    labels = []
    for patient_id, label, values in examples:
        for value in values:
            # Only the residue vector carries a signal about the label.
            states.append([[0.0], [value], [90.0], [100.0]])
            patient_ids.append(patient_id)
            labels.append(label)

    mask = [[1, 1, 1, 0]] * len(states)
    held_out = {"p4", "p5", "p6", "p7"}
    results = compare_representations(states, mask, patient_ids, labels, held_out)
    for name, (predictions, score) in results.items():
        print(f"{name:<26} Balanced accuracy {score:.0%} "
              f"across {len(predictions)} held-out patients")


if __name__ == "__main__":
    main()
