# Pananosis embedding and evaluation sample

In my early Pananosis experiments, I compared three representations from one
ProtBERT-BFD pass. The [embedding extractor](embedding_representations.py)
adapts that work into a short example of how to handle special tokens and
sequences of different lengths within a batch. Averaging the residue vectors
gave me the most promising results in the original comparison.
[Original research notebook](https://github.com/josephyu12/11th-science-fair/blob/e72778a20eb12dd3e7e8984c5aec5e0e3d3634d6/bert/prot_bert_bfd_v6.ipynb)

The [patient-level demo](patient_evaluation.py) shows how to compare two
representations when several records belong to the same patient. It summarizes
records into one vector per patient, fits a nearest-centroid baseline on
training patients, and scores both representations on the same held-out
patients. Each patient contributes one prediction, regardless of how many
records that patient has.

The demo uses invented encoder outputs. The synthetic label signal is placed in
the residue vectors, so the example makes it easy to check that the two
representations are evaluated correctly.

## Run the demo and tests

```sh
python3 -m pip install numpy
python3 patient_evaluation.py
python3 -m unittest -v
```

The tests cover [embedding extraction](test_embedding_representations.py) and
[patient-level evaluation](test_patient_evaluation.py).
