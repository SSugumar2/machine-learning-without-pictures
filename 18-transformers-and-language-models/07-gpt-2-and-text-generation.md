# GPT-2 and text generation

- **Category**: Transformers and language models
- **Graphs used**: none. Next-word chances are given as lists.
- **Prerequisites**: [The full transformer](04-the-full-transformer.md), [Output activations](../13-neural-network-basics/05-output-activations.md)
- **Code file**: [07-gpt-2-and-text-generation.py](../code/18-transformers-and-language-models/07-gpt-2-and-text-generation.py)

## The idea in plain words

**GPT-2**, generative pretrained transformer, is a stack of transformer **decoder** blocks with causal masking. It is trained on one simple game: **predict the next token**, from all the tokens before it.

To generate text, feed in a prompt, get the chances for the next token, choose one, add it to the text, and repeat. How the token is chosen matters a lot:

- **Greedy:** always the most likely. Often dull and repetitive.
- **Beam search:** keep several best partial texts. Good for translation, dull for stories.
- **Temperature:** divide the scores by T before softmax. Below 1 is safer; above 1 is more adventurous.
- **Top-k:** sample only from the k most likely tokens.
- **Top-p**, also called nucleus sampling: sample from the smallest set of tokens whose chances add up to at least p.

## The example we will use

After the prompt "I would like a cup of", the model gives scores for five words: **tea 2, coffee 1.5, juice 0.5, water 0, soup -1**.

## The equation, piece by piece

```
chances = softmax(scores / T)
top-k: keep the k largest chances, divide by their total
top-p: sort, add up until the total reaches p, keep those, divide by their total
perplexity = e^(average of -ln(chance of each real next token))
```

## The derivation

Why training on next-token prediction is so powerful: to predict the next word well across all kinds of text, a model must learn grammar, facts, styles and some reasoning. Every position in every text is a training example, so the data is enormous without any labelling.

## Walkthrough with numbers

### Chances at temperature 1

**tea 0.496, coffee 0.301, juice 0.111, water 0.067, soup 0.025**

Greedy picks **tea**. Sampling 10000 times picks tea in a share of **0.5**.

### Temperature

- T = 0.5: **0.695, 0.256, 0.035, 0.013, 0.002**. Tea dominates.
- T = 2: **0.352, 0.274, 0.166, 0.129, 0.079**. Much flatter.

### Top-k, k = 2

Keep tea and coffee, and divide by their total: **0.622 and 0.378**.

### Top-p, p = 0.9

Running totals in order: **0.496, 0.797, 0.908**, ... Keep **tea, coffee and juice**, the first three, whose total reaches 0.9. Water and soup cannot be chosen.

Top-p adapts: when the model is sure, it keeps few words; when unsure, many.

### Perplexity

A sentence whose real words had chances 0.2, 0.5, 0.1 and 0.4: the average loss is **1.3804** and the perplexity **3.976**, about as unsure as choosing among 4 equal options.

## The code

```python
def softmax(z, t=1.0):
    e = np.exp((z - z.max()) / t)
    return e / e.sum()
```

With Hugging Face transformers: `AutoModelForCausalLM.from_pretrained("gpt2")` and `model.generate(ids, do_sample=True, temperature=0.8, top_k=50, top_p=0.9)`. Not run here.

## What the sighted picture shows

A bar chart of the next-word chances. Temperature makes the tallest bar taller or the bars more even; top-k and top-p draw a line after which bars are removed.

## When it goes wrong

- **Repetition** with greedy and beam search. Add a repetition penalty or sample.
- **Nonsense** with high temperature or a very large p.
- **Made-up facts.** The model predicts likely text, not checked truth.
- **Perplexities** are only comparable between models with the same tokenizer.

## The most important line

```python
keep = order[: int(np.searchsorted(cum, 0.9) + 1)]
```

Keep the most likely words until their chances add up to p.

## Mental model to keep

### As a picture

Someone finishing your sentences. Greedy always says the most obvious next word. With temperature, they are sometimes bolder. Top-k lets them choose only among their few best ideas; top-p among however many ideas together make up most of their confidence.

### As a rule, without a picture

Decoder stack, causal mask, next-token loss. Generate one token at a time. Greedy, beam, temperature, top-k, top-p. Perplexity = e^average loss.

## If you get confused, explore it by touch

Put 50 tea beads, 30 coffee, 11 juice, 7 water and 2 soup in a bag. Drawing at random is sampling. Removing the water and soup beads first is top-p.

## Check yourself

1. Two words with equal scores. Their chances?
2. Every real word had a chance of 0.25. Perplexity?
3. What does a low temperature do?

### Answers

1. 0.5 each.
2. 4.
3. It sharpens the chances, making the most likely words even more likely.

## Try next

- [T5](08-t5.md)
