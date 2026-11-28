#!/bin/bash
# End-to-end example for one base model and one dataset.
# Run 1 trains the classifier, Run 2 is a separate fine-tuning run on disjoint data used for held-out evaluation.
# Each step can be run as its own job. Fine-tuning, memorization evaluation, base-model reproduction,
# and GPU features need a GPU. Data download and CPU features run on CPU.
set -euo pipefail

MODEL=${MODEL:-EleutherAI/pythia-1.4b}   # or Qwen/Qwen2.5-1.5B, meta-llama/Llama-3.2-1B
DS=${DS:-fineweb}                         # fineweb, pg19, code, owm, wildchat, enron
NAME=$(basename "$MODEL")
export PM_DATA_ROOT=${PM_DATA_ROOT:-data}

# 1. Download raw text for Run 1 and a disjoint slice for Run 2.
python src/download_data.py --dataset "$DS"
python src/download_data.py --dataset "$DS" --run2

for RUN in run1 run2; do
  OUT=checkpoints/${NAME}_${DS}_${RUN}
  DATA=$PM_DATA_ROOT/$DS/data.txt
  [ "$RUN" = run2 ] && DATA=$PM_DATA_ROOT/${DS}_run2/data.txt

  # 2. Fine-tune for one epoch on 1M sequences of 128 tokens, then measure memorization
  #    (50-token prefix, greedy 50-token continuation, exact match).
  #    Writes dataset.npy, memorization_labels.npy, memorized.npy, final/.
  python src/finetune.py --dataset "$DS" --data_path "$DATA" --base_model "$MODEL" \
      --output_dir "$OUT" --inline_mem

  # 3. Contamination filter: which memorized sequences the base model already reproduces.
  python src/base_reproduced.py --base_model "$MODEL" \
      --memorized_path "$OUT/memorized.npy" --out_path "$OUT/base_reproduced.npy"

  # 4. Base-model features for all 1M sequences.
  #    CPU: zlib entropy and exact / near-duplicate counts (MinHash-LSH).
  python src/feature_extraction_cpu.py --training_data_path "$OUT/dataset.npy" \
      --labels_path "$OUT/memorization_labels.npy" --full \
      --tokenizer_name "$MODEL" --num_workers 16 --output_path "$OUT/features_cpu.csv"
  #    GPU: perplexity, loss variance, gradient norm, one-step loss change.
  #    For large runs, shard with --start/--end and join with src/concat_shards.py.
  python src/feature_extraction_gpu.py --training_data_path "$OUT/dataset.npy" \
      --labels_path "$OUT/memorization_labels.npy" --full \
      --base_model "$MODEL" --gpus 0 --output_path "$OUT/features_gpu.csv"
  python src/merge_features.py --cpu_path "$OUT/features_cpu.csv" \
      --gpu_path "$OUT/features_gpu.csv" --output_path "$OUT/features.csv"
done

R1=checkpoints/${NAME}_${DS}_run1
R2=checkpoints/${NAME}_${DS}_run2

# 5. In-domain classifier evaluation (5-fold cross-validation ROC-AUC per feature type).
python src/metrics.py --features "$R1/features.csv" --base_reproduced "$R1/base_reproduced.npy" \
    --out "$R1/metrics.json"

# 6. Held-out evaluation: train on Run 1, score all of Run 2, report recall@k and precision@k.
python src/recall_at_k.py --train_features "$R1/features.csv" --train_base_reproduced "$R1/base_reproduced.npy" \
    --eval_features "$R2/features.csv" --eval_base_reproduced "$R2/base_reproduced.npy" \
    --out "$R2/recall_at_k.json"
