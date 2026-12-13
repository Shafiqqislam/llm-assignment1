# My three tests: what they check, a bug they catch, and something they miss

All three tests are in `assignment1/tests/test_student.py` and use a tiny model (vocabulary 32, context 8, 2 layers, width 16), so they run in seconds on a CPU.

## Test 1: `test_future_tokens_do_not_change_earlier_logits`

**What it checks.** I change only the last token of the input. The outputs (logits) for all earlier positions must stay the same, and the output for the last position must change.

**A bug it catches.** A missing or wrong causal mask in attention, so a position can look at later tokens. Then changing the last token also changes earlier outputs and the test fails. This is the bug I use in the bug demonstration (the line that applies the mask is commented out).

**Something it would miss.** A model whose attention is causal but wrong in another way, for example a wrong RoPE rotation or a wrong scale in the scores. These keep the "no future leakage" property, so this test still passes. It also does not check that the output values are correct, only that they do not depend on the future.

## Test 2: `test_loss_ignores_masked_targets_and_matches_manual_cross_entropy`

**What it checks.** I mark the first 5 targets as `-100` and compare the model loss with a cross-entropy that I compute by hand from the logits of the last 3 positions only.

**A bug it catches.** Wrong handling of ignored targets, for example counting the `-100` positions in the average, using the wrong `ignore_index`, or shifting the targets a second time inside `GPT.forward` (the targets are already shifted by `make_targets`). The loss would then differ from the hand-computed value.

**Something it would miss.** A bug inside the model that changes the logits, such as a wrong attention or wrong feed-forward. The test compares the loss with the same model's own logits, so both sides are equally wrong and still match. It also does not test `make_targets` itself.

## Test 3: `test_train_step_changes_weights_and_lowers_loss_on_fixed_batch`

**What it checks.** I run `train_step` on one fixed batch. After the first step the weights must have changed. After 30 steps the loss must be below 80% of the first loss.

**A bug it catches.** A training step that does not really train: a missing `backward()`, a missing `optimizer.step()`, a wrong sign, or parameters that never get gradients. Then the weights do not change, or the loss does not go down.

**Something it would miss.** Problems that do not stop the loss from falling on a single easy batch, for example a missing `zero_grad` (gradients pile up), a wrong clipping value, or no clipping at all. It also does not check the exact AdamW update, only that learning happens.
