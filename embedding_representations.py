"""Extract three input representations from one encoder pass."""

from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike, NDArray


@dataclass(frozen=True)
class EmbeddingRepresentations:
    summary: NDArray[np.floating]
    residue_mean: NDArray[np.floating]
    residues: tuple[NDArray[np.floating], ...]


def extract_representations(
    hidden_states: ArrayLike, attention_mask: ArrayLike
) -> EmbeddingRepresentations:
    """Pool sequences with a start token, at least one residue, and an end token.

    The encoder output has shape (batch, tokens, features). The binary mask
    marks those real tokens with ones and any right padding with zeros.
    """
    states = np.asarray(hidden_states)
    mask = np.asarray(attention_mask)
    if states.ndim != 3 or 0 in states.shape:
        raise ValueError("hidden_states must have nonempty batch, token, and feature axes")
    if not np.issubdtype(states.dtype, np.floating):
        raise ValueError("hidden_states must contain floating-point embeddings")
    if mask.shape != states.shape[:2]:
        raise ValueError("attention_mask must match the batch and token axes")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("attention_mask must contain only zeros and ones")

    lengths = np.count_nonzero(mask, axis=1)
    if np.any(lengths < 3):
        raise ValueError("each sequence needs a start token, a residue, and an end token")
    token_positions = np.arange(states.shape[1])
    if not np.array_equal(mask.astype(bool), token_positions < lengths[:, None]):
        raise ValueError("attention_mask must mark a contiguous, right-padded prefix")

    residues = tuple(
        row[1 : length - 1] for row, length in zip(states, lengths)
    )
    return EmbeddingRepresentations(
        summary=states[:, 0],
        residue_mean=np.stack([sequence.mean(axis=0) for sequence in residues]),
        residues=residues,
    )
