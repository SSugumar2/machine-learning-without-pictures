# Types of learning and the project steps

- **Category**: Data preparation
- **Graphs used**: none. Data are given as short lists.
- **Prerequisites**: [How to read these walkthroughs](../00-foundations/01-how-to-read-these-walkthroughs.md)
- **Code file**: [01-types-of-learning-and-the-project-steps.py](../code/01-data-preparation/01-types-of-learning-and-the-project-steps.py)

## The idea in plain words

Every machine learning method learns from examples. They differ in **what the examples tell them**.

- **Supervised:** every example comes with the right answer, called the **label**. The model learns to give the answer for new examples.
- **Unsupervised:** there are no answers. The model looks for structure by itself, such as groups.
- **Semi-supervised:** a few examples have answers and many do not.
- **Self-supervised:** the data make their own answers, for example by hiding a word and asking for it.
- **Reinforcement:** no answers at all, only a score after acting, called a **reward**.

Every project also follows the same steps, from the question to the working model and beyond. This file names them, so that the rest of this category has a place to stand.

## The example we will use

Eight fruits from one basket, weighed in units of 50 grams. Only some of them have a label.

- Fruit 1: weight 1, lime
- Fruit 2: weight 2, lime
- Fruit 3: weight 3, no label
- Fruit 4: weight 6, mango
- Fruit 5: weight 7, no label
- Fruit 6: weight 8, no label
- Fruit 7: weight 2.5, no label
- Fruit 8: weight 6.5, mango

Half of them, 4 of 8, are labelled.

## The equation, piece by piece

The types differ in what one example contains.

```
supervised:       (x, y)
unsupervised:     (x)
semi-supervised:  some (x, y), many (x)
self-supervised:  (x with a part hidden, the hidden part)
reinforcement:    (state, action, reward, next state)
```

**Read aloud:** "Supervised learning sees pairs of x and y. Unsupervised learning sees only x." And so on.

- **x** is what we know about an example: its weight, its words, its pixels. It is also called the **features** or the inputs.
- **y** is the answer: the label for a class, or a number.

Supervised learning has two kinds. If y is a class, such as lime or mango, it is **classification**. If y is a number, such as a fare, it is **regression**.

## The derivation

Each type rests on one reason why learning is possible at all.

1. **Supervised:** examples that are alike in x are alike in y. So the answers we know tell us about new examples.
2. **Unsupervised:** if the data come from different kinds of things, the examples of one kind lie close together, with empty space between the kinds. So the gaps show the groups.
3. **Semi-supervised:** both reasons together. The groups come from all the examples, and the few labels give each group its name.
4. **Self-supervised:** the parts of one example depend on each other. If you can fill in a missing part, you have understood something about the whole.
5. **Reinforcement:** actions that led to high rewards before will probably do so again.

If none of these reasons holds, no method can learn. For example, if lime and mango had the same weights, weight could never tell them apart.

## Walkthrough with numbers

### Supervised

Use only the four labelled fruits: weights 1 and 2 are lime, and 6 and 6.5 are mango. A simple rule is: "a new fruit gets the label of the nearest known fruit."

### Unsupervised

Forget all the labels. Sort the eight weights: 1, 2, 2.5, 3, 6, 6.5, 7, 8. The gaps between neighbours are 1, 0.5, 0.5, 3, 0.5, 0.5 and 1. The largest gap is **3**, between 3 and 6. Cut there:

- group 1: 1, 2, 2.5, 3
- group 2: 6, 6.5, 7, 8

The method found two groups, but it cannot say which is lime. It has no names.

### Semi-supervised

Give labels step by step, always to the unlabelled fruit that is nearest to a labelled one.

1. Weight 2.5 is 0.5 from lime 2. It becomes **lime**.
2. Weight 3 is now 0.5 from lime 2.5. It becomes **lime**.
3. Weight 7 is 0.5 from mango 6.5. It becomes **mango**.
4. Weight 8 is now 1 from mango 7. It becomes **mango**.

Four labels became eight. The structure of all the fruits did the work.

### Self-supervised

Take the list 2, 4, ?, 8, 10. Hide the middle and ask for it. Its neighbours suggest (4 + 8) / 2 = **6**. Nobody had to write a label. Large language models learn in this way: the next word is the hidden part.

### Reinforcement

A robot in a corridor gets -1 for each step and 10 at the door. Reaching the door in 3 steps gives -3 + 10 = **7**. In 5 steps it gives **5**. The robot is never told the way. It only learns that some ways pay better.

## The steps of a project

Most projects follow a cycle such as CRISP-ML(Q). Its six phases are:

1. **Business and data understanding.** What exactly is the question? What would a good answer be worth? Which data exist?
2. **Data preparation.** Clean, fill, scale and encode. This category is about this phase.
3. **Model engineering.** Choose and train models.
4. **Model evaluation.** Measure them on data they have not seen. See [Measuring a model](../04-measuring-a-model/01-regression-metrics.md).
5. **Deployment.** Put the model where people use it.
6. **Monitoring and maintenance.** Watch it, because the world changes and the model gets old.

The Q stands for quality assurance: each phase ends with a check before the next one starts.

Before anything else, put some data aside for the end. If you have 1000 rows, a common choice is 800 for learning and 200 for the final test.

## The code

```python
def nearest_label(x, known):
    best = min(known, key=lambda pair: abs(pair[0] - x))
    return best[1]


def spread_labels(weights, labels):
    """Semi-supervised: give each unlabelled fruit the label of its nearest labelled one, nearest first."""
    labels = list(labels)
    while None in labels:
        known = [(w, l) for w, l in zip(weights, labels) if l is not None]
        waiting = [i for i, l in enumerate(labels) if l is None]
        i = min(waiting, key=lambda k: min(abs(weights[k] - w) for w, _ in known))
        labels[i] = nearest_label(weights[i], known)
    return labels


def two_groups(weights):
    """Unsupervised: cut the sorted weights at the largest gap."""
    s = sorted(weights)
    gaps = [b - a for a, b in zip(s, s[1:])]
    cut = gaps.index(max(gaps))
    return s[:cut + 1], s[cut + 1:]
```

## What the sighted picture shows

Often a map of dots. In the supervised picture, the dots have two colours and a line separates them. In the unsupervised picture, all dots are grey, and circles are drawn around the groups. In the semi-supervised one, most dots are grey and a few are coloured. The project steps are drawn as a circle of six boxes with arrows.

## When it goes wrong

- **The question is vague.** "Use AI on our data" is not a question. "Predict which customers will leave next month" is.
- **The labels are wrong or unfair.** A supervised model copies its labels, mistakes included.
- **Groups found without labels are taken as truth.** Unsupervised methods always return groups, even in data that have none.
- **The test data were used while building.** Then the final score is too good to be true. Keep them locked away.

## The most important line

```python
best = min(known, key=lambda pair: abs(pair[0] - x))
```

Similar inputs, similar answers. Most of machine learning rests on this assumption.

## Mental model to keep

### As a picture

Learning to cook. Supervised: a teacher tastes every dish and tells you what it should have been. Unsupervised: you taste many dishes alone and notice that they fall into a few kinds. Semi-supervised: the teacher names a few dishes and you sort the rest. Self-supervised: you cover one ingredient of a recipe and guess it. Reinforcement: nobody says anything, but your family either finishes the plate or does not.

### As a rule, without a picture

With answers: supervised, either classification or regression. Without answers: unsupervised. Few answers: semi-supervised. Answers made from the data: self-supervised. Only rewards: reinforcement. Steps: understand, prepare, model, evaluate, deploy, monitor.

## If you get confused, explore it by touch

Mix a handful of large and small coins on a table. Without looking at any value, slide them into two heaps by size. That is unsupervised. Now pick one coin from each heap and read its value. The two heaps get their names. That is semi-supervised.

## Check yourself

1. You have 120 emails, and 30 of them are marked spam or not spam. What share is labelled, and which type of learning fits?
2. A robot takes 3 steps of -1 each and then gets 10. What is its total reward?
3. Is predicting a house price classification or regression?

### Answers

1. 30 / 120 = 0.25. Semi-supervised.
2. 7.
3. Regression, because the answer is a number.

## Try next

- [Missing values](02-missing-values.md)
