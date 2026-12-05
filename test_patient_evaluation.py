import unittest

import numpy as np

from patient_evaluation import compare_representations, evaluate_holdout, summarize_patients


class PatientEvaluationTests(unittest.TestCase):
    def test_interleaved_records_produce_one_mean_per_patient(self):
        patients = summarize_patients(
            [[1.0], [8.0], [3.0], [12.0], [5.0]],
            ["a", "b", "a", "b", "a"],
            [0, 1, 0, 1, 0],
        )

        self.assertEqual(list(patients), ["a", "b"])
        np.testing.assert_array_equal(patients["a"][1], [3.0])
        np.testing.assert_array_equal(patients["b"][1], [10.0])

    def test_inconsistent_labels_for_one_patient_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "inconsistent labels"):
            summarize_patients([[1.0], [2.0]], ["a", "a"], [0, 1])

    def test_each_training_patient_has_the_same_weight(self):
        # Patient a has more records, but it still gets one vote in its centroid.
        patients = summarize_patients(
            [[0.0], [0.0], [0.0], [8.0], [10.0], [6.0], [11.0]],
            ["a", "a", "a", "b", "c", "d", "e"],
            [0, 0, 0, 0, 1, 0, 1],
        )

        predictions, score = evaluate_holdout(patients, {"d", "e"})

        self.assertEqual(predictions, {"d": 0, "e": 1})
        self.assertEqual(score, 1.0)

    def test_unknown_patient_in_holdout_is_rejected(self):
        patients = summarize_patients([[1.0]], ["a"], [0])
        with self.assertRaisesRegex(ValueError, "unknown patient"):
            evaluate_holdout(patients, {"b"})

    def test_representations_use_the_same_held_out_patients(self):
        records = [
            [[0.0], [residue], [90.0]]
            for residue in (-3.0, 3.0, -2.0, 2.0, -4.0)
        ]
        result = compare_representations(
            records, [[1, 1, 1]] * 5, ["a", "b", "c", "d", "a"], [0, 1, 0, 1, 0], {"c", "d"},
        )

        start_predictions, start_score = result["Start token"]
        mean_predictions, mean_score = result["Mean of residue vectors"]
        self.assertEqual(set(start_predictions), {"c", "d"})
        self.assertEqual(set(mean_predictions), {"c", "d"})
        self.assertEqual(start_score, 0.5)
        self.assertEqual(mean_score, 1.0)
