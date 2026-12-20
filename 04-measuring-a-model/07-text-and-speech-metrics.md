# Text and speech metrics

- **Category**: Measuring a model
- **Graphs used**: none. Sentences are given as lists of words.
- **Prerequisites**: [Information](../00-foundations/19-information.md), [Confusion matrix metrics](02-confusion-matrix-metrics.md)
- **Code file**: [07-text-and-speech-metrics.py](../code/04-measuring-a-model/07-text-and-speech-metrics.py)

## The idea in plain words

When a model writes text or turns speech into words, there is no single right answer to compare with. "The cat sat on the mat" and "The cat was sitting on the mat" are both fine. These metrics count shared words and word pairs, or count the edits needed:

- **Perplexity:** how surprised is a language model by real text?
- **BLEU:** how much of the model's sentence appears in a reference? Used for translation.
- **ROUGE:** how much of the reference appears in the model's sentence? Used for summaries.
- **Word error rate, WER:** how many words must be changed? Used for speech recognition.

## The example we will use

- **Reference:** the cat sat on the mat
- **Model output:** the cat on the mat
- **Speech said:** please call me at six
- **Speech heard:** please fall me at six thirty

## The equation, piece by piece

### Perplexity

```
perplexity = e^( -(1/n) * sum of log(p_i) )
```

p_i is the probability the model gave to each real next word. Perplexity is the number of equally likely choices that would cause the same surprise.

### BLEU

```
clipped precision_n = matching n-word pieces (each counted at most as often as in the reference) / all n-word pieces of the output
BLEU = brevity penalty * geometric mean of the clipped precisions
brevity penalty = e^(1 - reference length / output length) if the output is shorter, else 1
```

An n-word piece is called an **n-gram**: a single word is a unigram, a pair a bigram.

### ROUGE

- **ROUGE-1 recall:** shared words / words in the reference.
- **ROUGE-L:** based on the **longest common subsequence**: the longest list of words that appears in both, in the same order, gaps allowed.

### Word error rate

```
WER = (substitutions + deletions + insertions) / words said
```

The smallest number of such edits is found by edit distance, also called Levenshtein distance.

## The derivation

### Why perplexity counts choices

1. Suppose the model always spreads its belief equally over k words, and the real word is always one of them. Each p_i is 1 / k.
2. The average of log(p_i) is log(1 / k) = -log(k).
3. Minus that, and e to the power: **k**.

So perplexity 4 means "as confused as choosing between 4 equally likely words". It is e to the cross-entropy of [Information](../00-foundations/19-information.md).

### Why BLEU clips

An output "the the the" contains only words of the reference, so plain precision would be 1. Clipping counts "the" at most twice, as often as it appears in the reference: 2 / 3 = **0.667**.

## Walkthrough with numbers

### Perplexity

- Four words each given 0.25: perplexity **4**.
- Words given 0.5, 0.25, 0.1 and 0.5: **3.56**.
- Three words each given 0.001: **1000**.

### BLEU

1. **Unigrams.** The output has 5 words, all in the reference: precision **1**.
2. **Bigrams.** The output has: the cat, cat on, on the, the mat. The reference has the cat, cat sat, sat on, on the, the mat. Three match: **0.75**.
3. **Geometric mean** of 1 and 0.75: the square root of 0.75 = 0.866.
4. **Brevity penalty.** The output has 5 words and the reference 6: e^(1 - 6/5) = **0.819**.
5. **BLEU-2:** 0.819 times 0.866 = **0.709**.

Usual BLEU uses pieces up to 4 words and many sentences together. With one short sentence, the higher pieces are often 0.

### ROUGE

- **ROUGE-1 recall:** 5 of the 6 reference words are in the output: **0.833**.
- **ROUGE-L:** the longest common subsequence is "the cat on the mat", 5 words. Recall 5 / 6 = **0.833**, precision 5 / 5 = **1**.

### Word error rate

Said: please, call, me, at, six. Heard: please, fall, me, at, six, thirty.

- "call" became "fall": 1 substitution.
- "thirty" was added: 1 insertion.
- WER: 2 / 5 = **0.4**.

WER can be above 1, when the recogniser adds many words.

## The code

```python
import math


def perplexity(chances):
    return math.exp(-sum(math.log(p) for p in chances) / len(chances))


def ngrams(words, n):
    return [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]


def clipped_precision(candidate, reference, n):
    c, ref = Counter(ngrams(candidate, n)), Counter(ngrams(reference, n))
    return sum(min(k, ref[g]) for g, k in c.items()) / max(1, sum(c.values()))


def bleu(candidate, reference, max_n=2):
    precisions = [clipped_precision(candidate, reference, n) for n in range(1, max_n + 1)]
    mean = math.exp(sum(math.log(p) for p in precisions) / max_n)
    short = len(candidate) < len(reference)
    penalty = math.exp(1 - len(reference) / len(candidate)) if short else 1.0
    return penalty * mean


def lcs(a, b):
    table = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(len(a)):
        for j in range(len(b)):
            table[i + 1][j + 1] = table[i][j] + 1 if a[i] == b[j] else max(table[i][j + 1], table[i + 1][j])
    return table[-1][-1]


def word_error_rate(heard, said):
    d = list(range(len(said) + 1))
    for i, h in enumerate(heard, 1):
        prev, d[0] = d[0], i
        for j, s in enumerate(said, 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (h != s))
    return d[-1] / len(said)
```

Common packages: `sacrebleu` for BLEU, `rouge-score` for ROUGE, and `jiwer` for WER. Their exact settings, such as smoothing and how words are split, change the numbers, so always report which package and settings you used.

## What the sighted picture shows

Two sentences printed one above the other, with lines joining the shared words. For WER, an alignment: the said and heard words in two rows, with marks for S (substituted), D (deleted) and I (inserted).

## When it goes wrong

- **Treating BLEU as quality.** A correct translation with other words scores low. Read the outputs too.
- **Perplexities from different vocabularies.** A model with fewer, larger word pieces is not comparable with one using whole words.
- **WER on text with different spelling or numbers.** "six thirty" and "6:30" count as different. Normalise first.
- **One reference only.** More references give fairer scores.

## The most important line

```python
return sum(min(k, ref[g]) for g, k in c.items()) / max(1, sum(c.values()))
```

Credit for shared pieces, but never more often than the reference has them.

## Mental model to keep

### As a picture

Two people copy the same paragraph from dictation. BLEU asks how much of the first copy can be found in the second. ROUGE asks how much of the second can be found in the first. WER is a teacher counting the red pen marks needed to turn one into the other. Perplexity is how often a listener says "I did not expect that word".

### As a rule, without a picture

Perplexity: e to the average surprise, lower is better. BLEU: clipped piece precision times a brevity penalty. ROUGE: recall of words or of the longest shared order. WER: edits divided by words said.

## If you get confused, explore it by touch

Write each word of the two sentences on a separate card. Lay the reference cards in a row and match each output card to one of them, keeping the order. The cards that match without crossing form the longest common subsequence.

## Check yourself

1. A model gives every real word a probability of 0.5. What is its perplexity?
2. Said four words, heard only the first two. What is the WER?
3. Why is BLEU clipped?

### Answers

1. 2.
2. Two deletions out of four: 0.5.
3. So that repeating a common word does not earn a perfect score.

## Try next

- The next categories: neighbours, probability and margins, and trees and ensembles
