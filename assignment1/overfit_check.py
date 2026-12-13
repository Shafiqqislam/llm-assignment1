import sys
import math
from contextlib import nullcontext

import torch

sys.path.insert(0, "assignment1/code")
from model import Config, GPT
from train import make_targets, train_step

torch.manual_seed(0)
vocab = 32
model = GPT(Config(vocab_size=vocab, context=8, layers=1, heads=2, width=16))
optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
windows = torch.randint(vocab, (2, 9))
x, y = make_targets(windows)

print("start loss should be near ln(32) =", round(math.log(vocab), 3))
for step in range(100):
    loss, grad_norm = train_step(model, optimizer, x, y, nullcontext())
    if step % 10 == 0 or step == 99:
        print(step, round(loss, 4), round(grad_norm, 4))