import numpy as np


def extract_representations(hidden_states, attention_mask):
    """Return start-token vectors, residue means, and per-residue vectors.

    hidden_states has shape (batch, tokens, features). The mask marks the
    start token, residues, and end token with ones and right padding with zeros.
    """
    states = np.asarray(hidden_states)
    mask = np.asarray(attention_mask)
    if states.ndim != 3 or 0 in states.shape:
        raise ValueError("hidden_states must have three nonempty axes")
    if not np.issubdtype(states.dtype, np.floating):
        raise ValueError("hidden_states must contain floating-point embeddings")
    if mask.shape != states.shape[:2]:
        raise ValueError("attention_mask must match the batch and token axes")
    if not np.all((mask == 0) | (mask == 1)):
        raise ValueError("attention_mask must contain only zeros and ones")

    residues = []
    for sequence, token_mask in zip(states, mask):
        length = np.count_nonzero(token_mask)
        if length < 3:
            raise ValueError("each sequence needs two special tokens and a residue")
        if not token_mask[:length].all():
            raise ValueError("attention_mask must mark a right-padded prefix")
        residues.append(sequence[1 : length - 1])

    start_tokens = states[:, 0]
    residue_means = np.stack([sequence.mean(axis=0) for sequence in residues])
    return start_tokens, residue_means, tuple(residues)
