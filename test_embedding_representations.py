import unittest

import numpy as np

from embedding_representations import extract_representations


class EmbeddingRepresentationTests(unittest.TestCase):
    def test_pooling_handles_different_lengths_in_the_same_batch(self):
        # Large padding and end-token values reveal accidental inclusion.
        states = np.array([
            [[9, 9], [1, 2], [3, 4], [90, 90], [100, 100]],
            [[8, 8], [5, 6], [7, 8], [9, 10], [90, 90]],
        ], dtype=float)
        mask = [[1, 1, 1, 1, 0], [1, 1, 1, 1, 1]]

        result = extract_representations(states, mask)

        np.testing.assert_array_equal(result.summary, [[9, 9], [8, 8]])
        np.testing.assert_array_equal(result.residue_mean, [[2, 3], [7, 8]])
        np.testing.assert_array_equal(result.residues[0], [[1, 2], [3, 4]])
        np.testing.assert_array_equal(result.residues[1], [[5, 6], [7, 8], [9, 10]])

    def test_one_residue_is_pooled_without_padding(self):
        states = np.array([[[0.0], [2.5], [90.0], [100.0]]])

        result = extract_representations(states, [[1, 1, 1, 0]])

        np.testing.assert_array_equal(result.residue_mean, [[2.5]])

    def test_rejects_a_mask_with_a_gap(self):
        with self.assertRaisesRegex(ValueError, "right-padded"):
            extract_representations(np.zeros((1, 4, 2)), [[1, 0, 1, 1]])

    def test_rejects_a_sequence_with_only_special_tokens(self):
        with self.assertRaisesRegex(ValueError, "a residue"):
            extract_representations(np.zeros((1, 4, 2)), [[1, 1, 0, 0]])

    def test_rejects_a_mask_from_a_different_batch(self):
        with self.assertRaisesRegex(ValueError, "match the batch and token axes"):
            extract_representations(np.zeros((2, 4, 2)), [[1, 1, 1, 0]])

    def test_rejects_nonbinary_mask_values(self):
        with self.assertRaisesRegex(ValueError, "only zeros and ones"):
            extract_representations(np.zeros((1, 4, 2)), [[1, 1, 2, 0]])
