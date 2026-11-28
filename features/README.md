# Base-model features and memorization labels

This folder contains the data used to train and evaluate the memorization classifiers in
*Predicting Memorization Before Fine-Tuning Language Models*.

There is one file per base model and fine-tuning domain (3 models x 6 domains = 18 files):

- Models: `pythia-1.4b`, `qwen2.5-1.5b`, `llama3.2-1b`
- Domains: `the_stack`, `openwebmath`, `fineweb`, `pg19`, `wildchat`, `enron`

File names follow `<model>_<domain>.parquet`.

## What each file contains

Each base model was fine-tuned for one epoch on 1M sequences (128 tokens) from the domain.
A sequence is labeled **memorized** if, given its first 50 tokens, the fine-tuned model
generates the next 50 tokens exactly with greedy decoding.

Each file holds **every memorized sequence** from that fine-tuning run, plus **three times as
many randomly chosen non-memorized sequences** (a 1:3 ratio). These are the sequences we use to
train and cross-validate the classifier. All features are computed from the **base model before
fine-tuning**, on the same 50-token continuation used to measure memorization.

| Column | Description |
|---|---|
| `label` | 1 if the sequence is memorized after fine-tuning, 0 otherwise |
| `zlib_entropy` | size in bytes of the zlib-compressed 50-token continuation (text-based feature) |
| `base_ppl` | perplexity under the base model |
| `base_loss_variance` | variance of the per-token loss under the base model |
| `gradient_norm` | L2 norm of the per-example gradient of the base model |
| `one_step_abs_change` | loss before minus loss after one plain gradient step on the sequence (lr 2e-5), so positive when the loss drops |
| `one_step_rel_change` | `one_step_abs_change` divided by the loss before the step |
| `one_step_loss_before` | base-model loss on the continuation (the starting loss) |
| `one_step_loss_after` | loss on the continuation after the single gradient step |
| `exact_dup_count` | number of exact copies of the sequence in the 1M fine-tuning set |
| `approx_dup_count` | number of near-duplicates (MinHash-LSH, 5-gram Jaccard >= 0.8), including itself |
| `base_reproduced` | True if the base model already reproduces the memorized continuation exactly (memorized rows only) |

The six classifier features are `zlib_entropy`, `base_ppl`, `base_loss_variance`,
`gradient_norm`, `one_step_abs_change`, and `one_step_rel_change`.

## Reproducing the main results (Table 1)

The main setup in the paper uses only sequences with no near-duplicate and removes memorized
sequences that the base model already reproduces:

```python
import pandas as pd
d = pd.read_parquet("qwen2.5-1.5b_the_stack.parquet")
d = d[(d.approx_dup_count == 1) & ~((d.label == 1) & d.base_reproduced)]
# then rebalance to 1:3 (memorized : non-memorized) and run 5-fold cross-validation
```

`validate_table1.py` does this with a scikit-learn `GradientBoostingClassifier` on the six
features (the same settings as our code). It runs on a CPU in a few minutes and reproduces the
"All" column of Table 1 to within 0.01 AUC in all 18 settings. Small differences come from the
random 1:3 sampling and the cross-validation split.

Code: https://github.com/jaydeepborkar/predicting-memorization

## Notes

- These files cover the fine-tuning run used to train the classifier (Run 1), which is what
  the ROC-AUC results use.
- The files contain only numbers, no text. They do not include indices that map rows back to the
  original sequences.
