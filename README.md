# Predicting Memorization Before Fine-Tuning Language Models

Jaydeep Borkar, Niloofar Mireshghallah, and David A. Smith.  
In Proceedings of The 20th Conference of the European Chapter of the Association for Computational Linguistics (EACL) 2027. 
https://arxiv.org/abs/2611.38437



We can predict which sequences a fine-tuned language model will memorize before training starts.

- Try it in our 🎬 [demo](https://huggingface.co/spaces/jaydeepb/predicting_memorization).

<p align="center"><b>Gotta catch 'em all... before fine-tuning</b></p>
<p align="center">
  <img src="assets/recallk_pythia.png" height="230"/>
  <img src="https://media1.tenor.com/m/GPY_xF7gVOoAAAAC/gotta-catch-em-all.gif" height="230"/>
</p>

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

Our fine-tuned models (Pythia, Qwen, and Llama, Run 1 and Run 2) are on 🤗 [Hugging Face](https://huggingface.co/collections/jaydeepb/predicting-memorization-fine-tuned-models-6ade8df126d7d158c7a917e3).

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

### Reproduce Table 1

You can reproduce the results in Table 1 of our paper on your CPU by using our already computed features in [`features/`](features):

```bash
python features/validate_table1.py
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

### Trained classifiers

[`classifiers/`](classifiers) has our 18 trained classifiers (3 base models × 6 domains), trained on Run 1. To score your own sequences, compute their features with the matching base model, then:

```bash
python classifiers/predict.py --classifier classifiers/qwen2.5-1.5b_the_stack.joblib \
    --features $RUN/features.csv --out scores.csv
```

The classifiers were saved with scikit-learn 1.7.2. `python classifiers/train_classifiers.py` rebuilds them from `features/` in a few minutes.

## Learning categories

Groups the sequences of a run by how the base model learns them: (1) a low starting loss, (2) a higher starting loss and a faster one-step loss drop, (3) a higher starting loss and a moderate drop, and (4) a higher starting loss and a slower drop. It also reports how the memorized sequences are spread across these four categories.

```bash
python src/learnability.py --features $RUN/features.csv \
    --base_reproduced $RUN/base_reproduced.npy --out $RUN/learnability.csv
```

## Transfer across domains, models, and sizes

Trains the classifier on one fine-tuning run and tests it on another, to check whether it still predicts memorization on a different domain, model family, or model size. List the runs in `runs.csv`, one row per run with a name and its features file.

```bash
python src/transfer.py --runs runs.csv --out_dir results/transfer
```

## Scaling laws

Fits power laws to how the memorization rate and the classifier's precision and recall change with model size, with 95% confidence intervals. List the runs in `runs.csv`, one row per run with its dataset, model size, seed, and the output files of `metrics.py` and `recall_at_k.py`.

```bash
python src/scaling_laws.py --runs runs.csv --budget 1% --out scaling_laws.json
```

## Citation

```bibtex
@misc{borkar2026predictingmemorizationfinetuninglanguage,
      title={Predicting Memorization Before Fine-Tuning Language Models}, 
      author={Jaydeep Borkar and Niloofar Mireshghallah and David A. Smith},
      year={2026},
      eprint={2611.38437},
      archivePrefix={arXiv},
      primaryClass={cs.CL},
      url={https://arxiv.org/abs/2611.38437}, 
}
```


**AI usage statement:** We used Claude Opus 5.5 to generate code for our experiments, and we checked the code for correctness.
