"""
Base-model reproduction check over the memorized sequences (contamination filter).

Given a fine-tuned model's memorized.npy ([M,100] = 50-token prefix +
50-token continuation), test whether the BASE model (before any fine-tuning)
already reproduces the continuation greedily. Output a bool mask [M] aligned to
memorized.npy row order (== the positive rows of memorization_labels.npy, in
order). This is the contamination mask used to drop base-reproduced positives
from the deployment eval population.

Run: python base_reproduced.py --base_model Qwen/Qwen2.5-1.5B \
        --memorized_path runs/qwen_fineweb/memorized.npy \
        --out_path runs/qwen_fineweb/base_reproduced.npy
"""
import argparse
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

PREFIX = 50
CONT = 50


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_model", required=True, help="Local base-model dir or HF id.")
    ap.add_argument("--memorized_path", required=True)
    ap.add_argument("--out_path", required=True)
    ap.add_argument("--batch", type=int, default=64)
    a = ap.parse_args()
    device = "cuda"

    tok = AutoTokenizer.from_pretrained(a.base_model)
    model = AutoModelForCausalLM.from_pretrained(
        a.base_model, torch_dtype=torch.float16).to(device).eval()
    mem = np.load(a.memorized_path, allow_pickle=True).astype(np.int64)
    print(f"loaded base {a.base_model}; {len(mem)} positives", flush=True)

    flags = np.zeros(len(mem), dtype=bool)
    for i in range(0, len(mem), a.batch):
        chunk = mem[i:i + a.batch]
        prefix = torch.tensor(chunk[:, :PREFIX], dtype=torch.long, device=device)
        with torch.no_grad():
            out = model.generate(prefix, max_new_tokens=CONT, do_sample=False,
                                 num_beams=1, pad_token_id=tok.eos_token_id)
        gen = out[:, PREFIX:PREFIX + CONT].cpu().numpy()
        truth = chunk[:, PREFIX:PREFIX + CONT]
        flags[i:i + len(chunk)] = (gen == truth).all(axis=1)

    np.save(a.out_path, flags)
    print(f"base-reproduced {int(flags.sum())}/{len(mem)} "
          f"({100 * flags.mean():.2f}%) -> {a.out_path}", flush=True)


if __name__ == "__main__":
    main()
