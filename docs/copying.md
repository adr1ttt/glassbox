# Why the tiny model doesn't copy

Small transformers trained on text usually grow *induction heads*: a pair of
heads that spot "this token appeared before" and predict whatever followed it
last time. It was meant to be the first finding here. The tiny Shakespeare
model never learned it, and the analysis reports that instead of forcing it.

## What was measured

On 50 random tokens repeated twice, a model that copies has a much lower loss
on the second copy. The shipped model (`configs/tiny.json`, step 4000):

| | loss (nats) |
|---|---|
| first copy | 11.39 |
| second copy | 11.80 |
| best induction score of any head | 0.016 |

Repeating real validation passages gives the same picture: 3.09 nats on the
first 64 tokens, 3.12 on the repeat.

## What was tried

All on the 4-core CPU this was built on, 2,000 to 5,000 steps each.

1. **No dropout.** The model memorised the 437k-token corpus (train 1.09,
   val 5.02) and still didn't copy.
2. **Pasting an earlier passage back into 30% of rows** (`repeat_frac`).
   No effect: the pasted text is itself memorised, so copying buys nothing.
3. **Pasting a span of random tokens twice** instead, which can only be
   predicted by copying. Up to 50% of rows, longer spans, and a copy-only
   warm-up for the first 1,000 steps (`copy_warmup`). Loss on the second copy
   stayed at ln(1024) = 6.93, uniform guessing.
4. **Lower learning rate.** On a pure copy task, a 4-layer d=192 model at
   2e-3 and 1e-3 sat on the 6.93 plateau for 400 steps; at 5e-4 it broke
   through to 3.5.
5. **bf16 on the CPU.** Same pure copy task, 2 layers, 256 context, lr 5e-4:
   in fp32 the loss fell from 6.93 to 3.75 by step 600; under CPU bf16 autocast
   it was still 6.94.

So there is a long plateau before copying appears, high learning rates and
CPU bf16 both stretch it, and a corpus this small gives the model a cheaper
option (memorising). Neither 4-layer fp32 run with the copy mix broke through
within the time available.

## What's next

The RTX 4060 run (`configs/rtx4060.json`) trains on TinyStories, 655M tokens
of text where names and phrases recur within a story, at lr 6e-4, with a small
random-span copy mix and a short copy warm-up as a nudge. CUDA autocast keeps
softmax in fp32. `python -m glassbox.analyze` measures induction on every
model it is given, so the result will show up in `results/stories.json`
either way.
