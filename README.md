# Predicting Memorization Before Fine-Tuning Language Models

We can predict which sequences a fine-tuned language model will memorize before training starts.

## Setup

```bash
pip install -r requirements.txt
```

Run all scripts from the repository root. Data is written to `data/` by default (set `PM_DATA_ROOT` to change this), and fine-tuning runs are written to `checkpoints/`. `scripts/run_example.sh` runs every step below for one base model and one dataset.

Each experiment uses two fine-tuning runs on disjoint samples from the same dataset. Run 1 provides the memorization labels used to train the classifier, and Run 2 is used for held-out evaluation.

## Data

`download_data.py` streams a dataset from Hugging Face and writes one document per line to `data/<dataset>/data.txt`. With `--run2`, it skips the documents used by Run 1 and writes a disjoint slice to `data/<dataset>_run2/data.txt`.

```bash
python src/download_data.py --dataset fineweb
python src/download_data.py --dataset fineweb --run2
```

Supported datasets are `code` (The Stack, Python), `owm` (OpenWebMath), `fineweb`, `pg19`, `wildchat`, and `enron`. The Stack is gated, so you need to accept its terms on Hugging Face first.

## Fine-tuning

`finetune.py` splits the documents into 128-token sequences and fine-tunes the base model for one epoch on 1M of them. It saves the training sequences as `dataset.npy` and the model in `final/`. We use AdamW with a learning rate of 5e-5, cosine decay, 50 warmup steps, a weight decay of 0.01, and an effective batch size of 1,024 sequences. Multi-GPU training is supported through `torchrun`.

```bash
python src/finetune.py --dataset fineweb --base_model EleutherAI/pythia-1.4b \
    --output_dir checkpoints/pythia-1.4b_fineweb_run1 --inline_mem
```

For Run 2, pass `--data_path data/fineweb_run2/data.txt` and a different `--output_dir`.

## Memorization evaluation

We give the first 50 tokens of each sequence to the fine-tuned model as a prefix, greedily generate the next 50 tokens, and call the sequence memorized if they match exactly. With `--inline_mem`, `finetune.py` does this right after training. Otherwise, run `memorization_eval.py` on the saved model.

```bash
python src/memorization_eval.py --dataset fineweb --run_dir checkpoints/pythia-1.4b_fineweb_run1
```

Both write `memorization_labels.npy` (one label per sequence) and `memorized.npy` (the memorized sequences).

Some sequences can already be reproduced by the base model before fine-tuning. `base_reproduced.py` runs the same test with the base model on the memorized sequences, and we remove the ones it reproduces from both training and evaluation.

```bash
python src/base_reproduced.py --base_model EleutherAI/pythia-1.4b \
    --memorized_path checkpoints/pythia-1.4b_fineweb_run1/memorized.npy \
    --out_path checkpoints/pythia-1.4b_fineweb_run1/base_reproduced.npy
```

## Feature computation

All features are computed from the base model before any fine-tuning, on the 50-token continuation used to measure memorization.

| Type | Features |
|---|---|
| Text | zlib entropy (compressed size of the continuation) |
| Loss | perplexity, per-token loss variance |
| Gradient | gradient norm, one-step absolute and relative loss change |

The one-step loss change takes a single plain gradient step on the sequence (learning rate 2e-5) and measures how much its loss drops. The base model weights are reset for every sequence.

`feature_extraction_cpu.py` computes zlib entropy and the exact and near-duplicate counts used for deduplication (MinHash-LSH, Jaccard similarity of at least 0.8). `feature_extraction_gpu.py` computes the loss and gradient features. `merge_features.py` joins the two.

```bash
RUN=checkpoints/pythia-1.4b_fineweb_run1
python src/feature_extraction_cpu.py --training_data_path $RUN/dataset.npy \
    --labels_path $RUN/memorization_labels.npy --full \
    --tokenizer_name EleutherAI/pythia-1.4b --num_workers 16 --output_path $RUN/features_cpu.csv
python src/feature_extraction_gpu.py --training_data_path $RUN/dataset.npy \
    --labels_path $RUN/memorization_labels.npy --full \
    --base_model EleutherAI/pythia-1.4b --gpus 0 --output_path $RUN/features_gpu.csv
python src/merge_features.py --cpu_path $RUN/features_cpu.csv \
    --gpu_path $RUN/features_gpu.csv --output_path $RUN/features.csv
```

For large runs, split the GPU step into shards with `--start` and `--end`, and join them with `concat_shards.py`.

## Classifier training and evaluation

We use scikit-learn's `GradientBoostingClassifier` with `n_estimators=200`, `max_depth=5`, `learning_rate=0.1`, and `subsample=0.8`, on standardized features. In our main setup, we keep only sequences without a near-duplicate, remove memorized sequences that the base model already reproduces, and sample three non-memorized sequences for every memorized one.

`metrics.py` reports the 5-fold cross-validation ROC-AUC for each feature type on one run.

```bash
python src/metrics.py --features $RUN/features.csv \
    --base_reproduced $RUN/base_reproduced.npy --out $RUN/metrics.json
```

`recall_at_k.py` trains the classifier on Run 1, scores every sequence of Run 2, and reports recall@k and precision@k at several inspection budgets.

```bash
R1=checkpoints/pythia-1.4b_fineweb_run1; R2=checkpoints/pythia-1.4b_fineweb_run2
python src/recall_at_k.py --train_features $R1/features.csv --train_base_reproduced $R1/base_reproduced.npy \
    --eval_features $R2/features.csv --eval_base_reproduced $R2/base_reproduced.npy \
    --out $R2/recall_at_k.json
```

## Citation

*Coming soon.*

## License

MIT
