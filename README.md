# Assignment 1: Build and train a small language model

Course: Fundamentals of LLMs, University of Graz. Individual submission.

## What is in this repository

| Path | Content |
|---|---|
| `assignment1/code/model.py` | My attention, block and `GPT.forward` (TODO 1 to 3) |
| `assignment1/code/train.py` | My `make_targets` and `train_step` (TODO 4 and 5) |
| `assignment1/tests/test_student.py` | My three tests |
| `assignment1/tests/bug_demo.md`, `bug_demo_fail.txt`, `bug_demo_pass.txt` | Bug demonstration: code change, failing output, passing output |
| `assignment1/overfit_check.py` | One-fixed-batch learning check (1 layer, width 16, 100 updates) |
| `assignment1/expected_effect.md` | Expected effect of the modification, written before the final runs |
| `report.pdf` | Report (at most two pages) |
| `a1-receipt.json` | Hugging Face upload receipt |

## Models on Hugging Face

- Repository: TODO (link)
- Full revision ID: TODO (from `a1-receipt.json`)
- `baseline/`: SiLU gated feed-forward layer
- `variant/`: GELU instead of SiLU (the only change)

## How to run

All commands run from `practicals/` with the course `.venv` activated.

```sh
# 1. split the data (validation fraction 0.01, seed 0)
python assignment1/code/tools.py split-data --input data/raw/training-data.txt --out data/a1/splits --val-fraction 0.01 --seed 0

# 2. train the tokenizer (4,096 tokens) and encode the data
python assignment1/code/tools.py train-tokenizer --input data/a1/splits/train.txt --out data/a1/tokenizer --vocab-size 4096
python assignment1/code/tools.py prepare --input data/a1/splits/train.txt --val-input data/a1/splits/val.txt --out data/a1/final --tokenizer data/a1/tokenizer/tokenizer.json

# 3. tests
python -m pytest assignment1/tests -q

# 4. laptop check
python assignment1/code/train.py --config assignment1/configs/laptop.json --data data/a1/laptop --out runs/laptop-baseline --device cpu

# 5. final runs on GSC1: TODO (exact sbatch commands for baseline and variant)
```

## Split

Validation fraction 0.01, seed 0: 535,601 training and 5,440 validation documents, no overlap.

## Results

TODO (table of vocabulary size, parameters, trained tokens, best validation bits per byte, runtime, device)

## Use of AI assistance

TODO (short account of how a coding assistant was used and which sources were consulted)