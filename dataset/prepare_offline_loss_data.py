"""
Prepare the CE-loss evaluation data (pipeline step 5) for offline compute nodes.

Run once on a login node (needs internet), with the same HF_HOME the jobs use:
    HF_HOME=/leonardo_scratch/fast/IscrC_CDPAD/hf_cache \
    python -m dataset.prepare_offline_loss_data --out /leonardo_scratch/fast/IscrC_CDPAD/refusal_direction_data/pile_uncopyrighted_train_head.jsonl

- Alpaca: cached in $HF_HOME/datasets, reloaded offline by the unchanged load_dataset call.
- Pile: the first N documents of the same stream the pipeline reads, saved as JSONL.
  Set PILE_LOCAL_PATH to this file in the job so batch_iterator_pile reads it instead of streaming.
"""
import argparse
import itertools
import json
import os

from datasets import load_dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True, help="output JSONL path for the Pile head")
    # evaluate_loss reads ce_loss_n_batches * ce_loss_batch_size docs (2048 * 2 by default) plus one look-ahead batch
    parser.add_argument("--n_docs", type=int, default=5000)
    args = parser.parse_args()

    alpaca = load_dataset("tatsu-lab/alpaca", split="train")
    print(f"Alpaca cached: {len(alpaca)} rows")

    stream = load_dataset("monology/pile-uncopyrighted", split="train", streaming=True, trust_remote_code=True)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    n = 0
    with open(args.out, "w") as f:
        for doc in itertools.islice(stream, args.n_docs):
            f.write(json.dumps({"text": doc["text"], "meta": doc.get("meta")}) + "\n")
            n += 1
    print(f"Saved first {n} Pile docs to {args.out}")


if __name__ == "__main__":
    main()
