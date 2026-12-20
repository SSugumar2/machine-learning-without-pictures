# Fine-tuning large models

- **Category**: Transformers and language models
- **Graphs used**: none.
- **Prerequisites**: [Transfer learning and fine-tuning](../15-training-deep-networks-well/07-transfer-learning-and-fine-tuning.md), [GPT-2 and text generation](07-gpt-2-and-text-generation.md)
- **Code file**: [09-fine-tuning-large-models.py](../code/18-transformers-and-language-models/09-fine-tuning-large-models.py)

## The idea in plain words

Large language models have billions of weights. Updating all of them for a new task needs a lot of memory. Several methods adapt them more cheaply, or shape how they behave:

- **LoRA**, low-rank adaptation: freeze the original table W and learn a small correction made of two thin tables, B times A.
- **Adapters:** small bottleneck layers inserted into each block; only they are trained.
- **Instruction tuning:** fine-tune on examples of instructions and good answers, counting the loss only on the answers.
- **RLHF**, reinforcement learning from human feedback: train a **reward model** from human preferences between pairs of answers, then tune the language model to get high rewards.
- **DPO**, direct preference optimisation: skip the reward model and tune directly on the preference pairs.

## The example we will use

- A 4096 by 4096 table, adapted with LoRA of rank 8.
- A 3 by 3 table W, with B = 0.1, 0, 0.2 as a column and A = 1, -1, 0.5 as a row, scaled by 2.
- A preference pair with rewards **2 and 0.5**.
- A DPO example with log chances from the model and from a frozen reference copy.

## The equation, piece by piece

### LoRA

```
W' = W + (alpha / r) * B A        B is d by r, A is r by k
trainable numbers = r (d + k)
```

### Reward model, Bradley-Terry

```
chance that answer 1 is preferred = sigmoid(reward 1 - reward 2)
```

### DPO

```
margin = beta * [ (log pi(chosen) - log ref(chosen)) - (log pi(rejected) - log ref(rejected)) ]
loss = -ln sigmoid(margin)
```

## The derivation

Why low rank is enough: experiments showed that the change a task needs in a big table is usually simple, close to a few directions. B times A, with r small, can only express r directions, but that is often enough, and costs r (d + k) numbers instead of d times k.

Why DPO compares with a reference: the margin measures how much more the tuned model prefers the chosen answer than the original model did. This rewards the change, and keeps the model from drifting too far.

## Walkthrough with numbers

### LoRA sizes

- Full update of a 4096 by 4096 table: **16777216** numbers.
- LoRA with rank 8: **65536**, a share of **0.00391**.

### LoRA by hand

W is the identity. 2 times B A, row by row: 0.2, -0.2, 0.1; 0, 0, 0; 0.4, -0.4, 0.2.

Merged, W' is: **1.2, -0.2, 0.1; 0, 1, 0; 0.4, -0.4, 1.2**.

For the input 1, 2, 3, the original path plus the LoRA path gives **1.1, 2, 3.2**; the merged table gives the same. After training, the correction can be merged into W, so the model runs as fast as before.

### Adapters

With model size 768 and a bottleneck of 64, down and up with biases: **99136** numbers per adapter.

### Preferences

Rewards 2 and 0.5: answer 1 is preferred with a chance of **0.8176**.

### DPO

Log chances: tuned model, chosen **-10** and rejected **-12**; reference, chosen **-11** and rejected **-11.5**. With beta 0.1, the margin is **0.15** and the loss **0.621**.

### Instruction tuning

A 20-token instruction followed by a 30-token answer: the model sees **50** tokens, but only the **30** answer tokens count in the loss.

## The code

```python
W2 = W + alpha_over_r * B @ A
margin = beta * ((lp_c - ref_c) - (lp_r - ref_r))
```

The package peft from Hugging Face provides `LoraConfig` and `get_peft_model`; the package trl provides `SFTTrainer` for instruction tuning and `DPOTrainer`. Not run here.

## What the sighted picture shows

A large square table, greyed out as frozen, with two thin strips beside it, one tall and one wide, whose product is a correction added on top.

## When it goes wrong

- **Rank too small** for a very different task.
- **Reward hacking** in RLHF: the model finds ways to score high that people would not like.
- **Forgetting.** Strong tuning can erase general skills.
- **Low-quality preference data** teaches the wrong preferences.

## The most important line

```python
W2 = W + alpha_over_r * B @ A
```

Keep the big table, add a small learned correction.

## Mental model to keep

### As a picture

A large printed map that cannot be reprinted. LoRA is a thin transparent sheet laid on top with a few corrections drawn on it. Preference tuning is a guide who, shown two routes, learns which one travellers liked better.

### As a rule, without a picture

LoRA: W + B A, r (d + k) numbers. Adapters: small bottlenecks per block. Instruction tuning: loss on answers only. RLHF: reward model, then tune. DPO: tune directly on preference pairs against a reference.

## If you get confused, explore it by touch

Lay a large grid of coins as the frozen table. Place a few extra coins on some squares as the correction. Picking the corrections up returns the original exactly.

## Check yourself

1. LoRA rank 8 on a 1024 by 1024 table. How many numbers?
2. Two answers with equal rewards. Chance that the first is preferred?
3. Why can the LoRA correction be merged after training?

### Answers

1. 16384.
2. 0.5.
3. B A is a table of the same shape as W, so it can simply be added.

## Try next

- [Retrieval-augmented generation](10-retrieval-augmented-generation.md)
