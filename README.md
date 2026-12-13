# Assignment 1: Build and train a small language model

Course: Fundamentals of LLMs, University of Graz. Individual submission.
Author: Md Shafikul Islam (UNIGRAZonline `26islamm`, GitHub `Shafiqqislam`, Hugging Face `shafikul26`).

## Models on Hugging Face

- Repository: https://huggingface.co/shafikul26/llm-assignment1
- Full revision ID: `1fc7286f44e11a955fccfcfc28d9513fefffc92b`
- Commit link: https://huggingface.co/shafikul26/llm-assignment1/commit/1fc7286f44e11a955fccfcfc28d9513fefffc92b
- Upload receipt: [`submissions/a1-receipt.json`](submissions/a1-receipt.json)
- `baseline/`: SiLU gated feed-forward layer
- `variant/`: GELU instead of SiLU (the only change)

The large checkpoint files are on Hugging Face only, not in this repository.

## What is in this repository

| Path | Content |
|---|---|
| `report.pdf` | Report (at most two pages) |
| `assignment1/code/model.py` | My attention, block and `GPT.forward` (TODO 1 to 3) |
| `assignment1/code/train.py` | My `make_targets` and `train_step` (TODO 4 and 5) |
| `assignment1/tests/test_student.py` | My three tests |
| `assignment1/tests/test_explanations.md` | For each test: a bug it catches and something it misses |
| `assignment1/tests/bug_demo.md`, `bug_demo_fail.txt`, `bug_demo_pass.txt` | Bug demonstration: code change, failing output, passing output |
| `assignment1/overfit_check.py` | One-fixed-batch learning check (1 layer, width 16, 100 updates) |
| `assignment1/expected_effect.md` | Expected effect of the modification, written before the final runs |
| `submissions/a1-receipt.json` | Hugging Face upload receipt |
| `submissions/a1-comparison.png` | Loss plots of both runs |

## How to run

All commands run from the repository root with a Python 3.12 virtual environment (`uv venv --python 3.12 .venv`, then `uv pip install numpy pytest`, `uv pip install -r assignment1/code/requirements.txt` and PyTorch).

```sh
# 1. split the data (validation fraction 0.01, seed 0)
python assignment1/code/tools.py