# Expected effect of the modification: SiLU -> GELU

Date written: 2026-12-06, before the final GPU runs.

Change: in the gated feed-forward layer, GELU replaces SiLU as the activation.
Nothing else changes: same data, tokenizer, seed, token budget, batch size,
learning-rate schedule and evaluation.

Expectation: a very small difference. Both are smooth, similar-looking
activations, the parameter count is identical, and the compute is nearly
identical. I expect the final validation bits per byte of the two models to be
within about 0.03 of each other, with no clear winner.

Evidence so far (laptop run, 500 updates, one seed): baseline 2.637 vs GELU
2.589 bits per byte. This is a short single run, so I treat it as a hint, not
a result. If the 500M-token runs show a gap larger than the run-to-run noise,
I will say so; if not, I will conclude the two activations perform the same here.