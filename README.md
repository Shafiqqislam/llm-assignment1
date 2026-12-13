# Assignment 1: Small Language Model

Course: Fundamentals of LLMs, University of Graz
Author: Md Shafikul Islam (UNIGRAZonline `26islamm`, GitHub `Shafiqqislam`, Hugging Face `shafikul26`)

## What I did

I finished the missing parts of a small GPT model, wrote three tests, and trained two models on the same data. The baseline uses SiLU in the feed-forward layer. The variant uses GELU instead. This is the only difference.

## Models on Hugging Face

- Repository: https://huggingface.co/shafikul26/llm-assignment1
- Revision: `1fc7286f44e11a955fccfcfc28d9513fefffc92b`
- Upload receipt: `submissions/a1-receipt.json`

The big checkpoint files are on Hugging Face only, not in this repository.

## Files

- `report.pdf`: my report
- `assignment1/code/model.py` and `train.py`: my code (the five TODOs)
- `assignment1/tests/`: my three tests, the explanations (`test_explanations.md`) and the bug demo (`bug_demo.md`, `bug_demo_fail.txt`, `bug_demo_pass.txt`)
- `assignment1/overfit_check.py`: small check that the model can learn one batch
- `assignment1/expected_effect.md`: what I expected before training
- `submissions/`: upload receipt and loss plot

## Setup

- Data split: validation fraction 0.01, seed 0 (535,601 train and 5,440 validation documents)
- Tokenizer: 4,096 tokens
- Model: 8 layers, width 512, 8 heads, 27,795,968 parameters
- Training: 500,006,912 tokens, one RTX 2080 Ti per run, about 4.4 hours

## Results

| Model | Best validation bits/byte |
|---|---|
| Baseline (SiLU) | 1.3446 |
| Variant (GELU) | 1.3511 |

The difference is small (0.0065) and I trained only one run per model, so I conclude that both perform about the same. Details are in `report.pdf`.

## How to run

```sh
python -m pytest assignment1/tests -q
python assignment1/overfit_check.py
```

The full training commands are in `assignment1/submission.md` and `setup.md`.

## AI use

I used Claude (Anthropic) as a tutor and for help with setup and drafting. I ran every command myself. More details are in section 4 of `report.pdf`.