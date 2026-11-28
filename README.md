# Predicting Memorization Before Fine-Tuning Language Models

We can predict which sequences a fine-tuned language model will memorize before training starts.

## Setup

```bash
pip install -r requirements.txt
```

Each experiment uses two fine-tuning runs on disjoint data. Run 1 trains the classifier and Run 2 is used for held-out evaluation. `scripts/run_example.sh` runs all steps below.

## Data

```bash
python src/download_data.py --dataset fineweb          # Run 1
python src/download_data.py --dataset fineweb --run2   # Run 2
```

Datasets: `code` (The Stack), `owm` (OpenWebMath), `fineweb`, `pg19`, `wildchat`, `enron`.

## Fine-tuning

```bash
python src/finetune.py --dataset fineweb --base_model EleutherAI/pythia-1.4b \
    --output_dir checkpoints/pythia-1.4b_fineweb_run1 --inline_mem
```

For Run 2, add `--data_path data/fineweb_run2/data.txt`.

## Memorization evaluation

`--inline_mem` above already labels memorization. To run it separately:

```bash
python src/memorization_eval.py --dataset fineweb --run_dir checkpoints/pythia-1.4b_fineweb_run1
```

Remove sequences the base model already reproduces:

```bash
python src/base_reproduced.py --base_model EleutherAI/pythia-1.4b \
    --memorized_path checkpoints/pythia-1.4b_fineweb_run1/memorized.npy \
    --out_path checkpoints/pythia-1.4b_fineweb_run1/base_reproduced.npy
```

## Feature computation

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

## Classifier training and evaluation

Cross-validation ROC-AUC on one run:

```bash
python src/metrics.py --features $RUN/features.csv \
    --base_reproduced $RUN/base_reproduced.npy --out $RUN/metrics.json
```

Train on Run 1, evaluate recall@k and precision@k on Run 2:

```bash
R1=checkpoints/pythia-1.4b_fineweb_run1; R2=checkpoints/pythia-1.4b_fineweb_run2
python src/recall_at_k.py --train_features $R1/features.csv --train_base_reproduced $R1/base_reproduced.npy \
    --eval_features $R2/features.csv --eval_base_reproduced $R2/base_reproduced.npy \
    --out $R2/recall_at_k.json
```

## Learning categories

```bash
python src/learnability.py --features $RUN/features.csv \
    --base_reproduced $RUN/base_reproduced.npy --out $RUN/learnability.csv
```

## Transfer across domains, models, and sizes

Make a manifest with one row per run (`tag,features,base_reproduced`, with `base_reproduced` left empty as in the paper), then:

```bash
python src/transfer.py --manifest manifest.csv --out_dir results/transfer
```

## Scaling laws

Make a manifest with one row per run (`dataset,params,seed,metrics_json,recall_json`), then:

```bash
python src/scaling_laws.py --manifest scaling_manifest.csv --budget 1% --out scaling_laws.json
```

## Citation

*Coming soon.*

## License

MIT
