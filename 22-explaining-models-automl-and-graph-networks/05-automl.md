# AutoML

- **Category**: Explaining models, AutoML and graph networks
- **Graphs used**: none.
- **Prerequisites**: [Searching for settings](../01-data-preparation/10-searching-for-settings.md), [Splitting and cross-validation](../01-data-preparation/09-splitting-and-cross-validation.md)
- **Code file**: [05-automl.py](../code/22-explaining-models-automl-and-graph-networks/05-automl.py)

## The idea in plain words

**AutoML** automates choosing the preparation steps, the model and its settings. It is a search: a **space** of possible pipelines, a **score** for each (usually cross-validation), and a **strategy** to explore the space without trying everything.

- **Random search:** try random pipelines from the space.
- **Successive halving:** try many with a small budget, keep the best share, give them more budget, and repeat.
- **TPOT:** evolves pipelines like a population, mixing and mutating the best each generation.
- **auto-sklearn:** Bayesian optimisation over scikit-learn pipelines, with a warm start from datasets seen before.
- **AutoKeras** and **neural architecture search**, NAS: search over network designs, such as the number of layers, their widths and their activations.

## The example we will use

300 rows, 8 features, two classes. Feature 1 is multiplied by 100, so scaling matters. The space: a scaling choice (none, standard, min-max), k from 1 to 10 for k-nearest neighbours, and uniform or distance weighting. 5-fold cross-validation scores each.

## The equation, piece by piece

```
size of the space = product of the number of choices for each step
successive halving budget = sum over rounds of (settings left * budget each)
```

## The derivation

Why successive halving saves work: with 27 settings, keeping a third each round, and budgets 1, 3, 9, 27, each round costs 27 units: 27 times 1, 9 times 3, 3 times 9, 1 times 27. Four rounds cost 108, against 729 to train all 27 at full budget. The risk: a setting that starts slowly but would finish best can be dropped early.

## Walkthrough with numbers

### The space

3 times 10 times 2 = **60** pipelines.

### 8 random tries

As scaling, k, weighting, accuracy:

- minmax, 3, distance: **0.91**
- none, 3, uniform: **0.623**
- none, 1, uniform: **0.637**
- standard, 5, uniform: **0.913**
- none, 9, distance: **0.56**
- none, 8, distance: **0.56**
- none, 2, uniform: **0.623**
- standard, 8, uniform: **0.9**

Best: standard, 5, uniform, **0.913**.

### Trying all 60

Best: standard, 10, distance, **0.93**. The best for each scaling choice: none **0.637**, standard **0.93**, min-max **0.923**.

Random search with 8 tries got within 0.017 of the best, and the most important finding is clear: scale the features.

### Successive halving

27 settings with budgets 1, 3, 9, 27: **108** units in total, against **729**.

### Other searches

- TPOT with a population of 20 for 5 generations: **120** pipelines scored.
- NAS with 4 layers, each choosing from 3 widths and 3 activations: **6561** networks.

## The code

```python
space = [(sn, k, wt) for sn in scalers for k in range(1, 11) for wt in ("uniform", "distance")]
for i in rng.choice(len(space), 8, replace=False):
    ...
    s_ = cross_val_score(make_pipeline(*steps), X, y, cv=5).mean()
```

With scikit-learn: `RandomizedSearchCV` and `HalvingRandomSearchCV`. With TPOT: `TPOTClassifier(generations=5, population_size=20).fit(X, y)`. Not run here.

## What the sighted picture shows

A scatter of every tried pipeline's score against time, rising quickly and flattening. For successive halving, a bracket shape: many lines at the left, fewer and longer towards the right.

## When it goes wrong

- **Overfitting the validation score** when thousands of pipelines are compared.
- **Cost:** neural architecture search can take enormous computing power.
- **Opaque results:** a strange pipeline nobody understands.
- **Leakage:** preparation steps must be inside each fold.

## The most important line

```python
s_ = cross_val_score(make_pipeline(*steps), X, y, cv=5).mean()
```

Every choice is judged the same way: by held-out score.

## Mental model to keep

### As a picture

A cooking competition: many recipes get a quick taste, the best third go to the next round with more time, until one winner remains.

### As a rule, without a picture

Space x score x strategy. Random search, successive halving, evolution, Bayesian optimisation. Always score with cross-validation, with preparation inside the pipeline.

## If you get confused, explore it by touch

Lay out 27 cards. Give each a quick check, keep 9, check those more carefully, keep 3, and finally pick 1.

## Check yourself

1. 81 settings, keep a third, budgets 1, 3, 9, 27, 81. Total budget?
2. 4 scalers, 5 models, 3 settings each. Size of the space?
3. Why must scaling be inside the pipeline?

### Answers

1. 81 + 81 + 81 + 81 + 81 = 405.
2. 60.
3. Otherwise the scaling learns from the validation rows, leaking information.

## Try next

- [Graph neural networks](06-graph-neural-networks.md)
