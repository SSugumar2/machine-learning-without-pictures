# ICA, NMF and factor analysis

- **Category**: Clustering, reduction and patterns
- **Graphs used**: two signals over time, described in words.
- **Prerequisites**: [Principal component analysis](07-principal-component-analysis.md), [Matrices](../00-foundations/11-matrices.md)
- **Code file**: [10-ica-nmf-and-factor-analysis.py](../code/09-clustering-reduction-and-patterns/10-ica-nmf-and-factor-analysis.py)

## The idea in plain words

PCA finds directions of spread. Three other methods look for **hidden parts** that combine to make the data, each with a different idea of what a part is.

- **ICA**, independent component analysis: the data is a **mix of independent sources**. Two people talking in a room, recorded by two microphones: each microphone hears a mix. ICA un-mixes them.
- **NMF**, non-negative matrix factorisation: the data is a **sum of parts that only add**, never subtract. A shopping table is made of "kinds of shopping"; a face, of eyes, nose and mouth.
- **Factor analysis**: each column is driven by a few hidden **factors**, plus its **own noise**. Test scores are driven by an ability, and each test has its own luck.

## The example we will use

- **ICA:** two sources over 200 moments: a square wave that jumps between 1 and -1, and a sawtooth that rises from -1 to 1 and drops back. Mixed by:
  - microphone 1 = source 1 + 0.5 times source 2
  - microphone 2 = 0.5 times source 1 + source 2
- **NMF:** four shoppers and three items. The table, row by row: (2, 4, 0), (1, 3, 1), (0, 3, 3) and (1, 2, 0).
- **Factor analysis:** three test scores for 5000 students, driven by one ability with strengths 0.9, 0.8 and 0.5, and their own noise with variances 0.09, 0.25 and 0.64.

## The equation, piece by piece

### ICA

```
x = A s          mixes = mixing table times sources
s = W x          find W that makes the recovered signals as independent as possible
```

### NMF

```
V is about W H,  with every number in W and H at least 0
```

- Each row of H is a **part**, a pattern across the items.
- Each row of W says how much of each part a shopper uses.

The classic way to fit it, the multiplicative update:

```
H = H * (W^T V) / (W^T W H)      cell by cell
```

### Factor analysis

```
x = L f + e
```

- **L** holds the loadings: how strongly each column follows each factor.
- **e** is each column's own noise, with its own variance.

## The derivation

Why ICA looks for signals that are **not** bell-shaped:

1. By the central limit theorem, a sum of independent signals looks **more like a bell curve** than the signals themselves.
2. So a mix is more bell-shaped than its sources.
3. Turned around: among all ways of combining the mixes, the one that is **least** bell-shaped is likely a single source.
4. ICA measures "not bell-shaped" with kurtosis or similar, and searches for the least bell-shaped combinations.

This also means ICA cannot separate sources that are themselves bell-shaped. And it cannot know each source's original size, sign or order.

Why the NMF update never makes anything negative: it only multiplies by a ratio of sums of non-negative numbers.

## Walkthrough with numbers

### ICA

At moment 10, the sources are **1** and **-0.2**. The microphones hear 1 + 0.5 times -0.2 = **0.9** and 0.5 - 0.2 = **0.3**.

Excess kurtosis, which is 0 for a bell curve:

- square wave: **-1.99**
- sawtooth: **-1.2**
- microphone 1, a mix: **-1.71**, closer to 0

FastICA recovers two signals. The best match of each source with a recovered signal has an absolute correlation of **1.0** for both: an almost perfect separation. The microphones themselves match the sources with only **0.96** and **0.754**.

### NMF

The table was built from two kinds of shopping, "a lot of item 2 with some item 1" and "items 2 and 3 together". NMF with 2 parts rebuilds it with an error of **0**, and every number in its parts is **0 or more**.

One multiplicative update of H, from a rough start, lowers the squared error from **22.75** to **9.069**.

### Factor analysis

From 5000 students:

- Loadings found: **0.89, 0.8 and 0.51**. The truth: 0.9, 0.8 and 0.5.
- Noise variances found: **0.1, 0.25 and 0.63**. The truth: 0.09, 0.25 and 0.64.

PCA would mix each test's own noise into its components. Factor analysis gives each column its own noise, so the factor describes only what the columns share.

## The code

```python
def excess_kurtosis(v):
    v = v - v.mean()
    return (v ** 4).mean() / (v ** 2).mean() ** 2 - 3
```

With scikit-learn: `FastICA(n_components=2)`, `NMF(n_components=2)` and `FactorAnalysis(n_components=1)`.

## What the sighted picture shows

For ICA, three rows of wavy lines: the two clean sources at the top, the two messy mixtures in the middle, and the two recovered signals at the bottom, which look like the sources, perhaps upside down or swapped. For NMF on faces, a grid of small ghostly images, each showing one part, such as a nose or a pair of eyebrows.

## When it goes wrong

- **ICA with bell-shaped sources.** It cannot separate them.
- **ICA's sign, size and order.** A recovered signal may be upside down, scaled, or in a different position.
- **NMF with negative data.** It needs all values 0 or more.
- **Choosing the number of parts.** All three need it given, and results change with it.
- **Naming factors.** A factor is a pattern in the data; calling it "intelligence" is a claim that needs other evidence.

## The most important line

```python
return (v ** 4).mean() / (v ** 2).mean() ** 2 - 3
```

Mixing makes signals more bell-shaped; un-mixing looks for the least bell-shaped combinations.

## Mental model to keep

### As a picture

ICA: two people talking at a party and two microphones, each hearing both; your brain can follow one voice, and ICA does the same with numbers. NMF: a recipe card for every dish, made by adding ingredients, never removing any. Factor analysis: several thermometers in one room, all following the room's temperature, each with its own small error.

### As a rule, without a picture

ICA: x = A s; find independent, least bell-shaped sources. NMF: V about W H, all parts 0 or more, parts only add. Factor analysis: x = L f + own noise; loadings show what columns share.

## If you get confused, explore it by touch

Pour two cups of water, one warm and one cold, into two bowls in different proportions. Feel each bowl. Each is a mix. Knowing the proportions, you could work out the original two temperatures: that is un-mixing.

## Check yourself

1. Sources are 2 and 4. With the mixing table of the example, what do the two microphones hear?
2. Why can NMF parts not cancel each other out?
3. What does factor analysis have that PCA does not?

### Answers

1. 2 + 2 = 4, and 1 + 4 = 5.
2. All parts and amounts are 0 or more, so they can only add.
3. A separate noise variance for each column.

## Try next

- [Self-organising map](11-self-organising-map.md)
