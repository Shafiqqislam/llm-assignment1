# Bug demonstration: missing causal mask

Test: `test_future_tokens_do_not_change_earlier_logits`

Bug introduced in `Attention.forward` (model.py): the masking line was commented out.

```diff
-        scores = scores.masked_fill(mask, float("-inf"))
+        # scores = scores.masked_fill(mask, float("-inf"))
```

Failing output: `bug_demo_fail.txt`. After restoring the line: `bug_demo_pass.txt`.