# Sentiment and emotion scoring

- **Category**: Text and topics
- **Graphs used**: none.
- **Prerequisites**: [Preparing text](01-preparing-text.md)
- **Code file**: [04-sentiment-and-emotion-scoring.py](../code/11-text-and-topics/04-sentiment-and-emotion-scoring.py)

## The idea in plain words

Sentiment analysis says whether a text is positive or negative. Emotion scoring says which feelings it shows: joy, anger, fear.

The simplest method is a **word list**: each word gets a score, and a text's score is the sum. It is fast and needs no training, but it misses negation, emphasis and contrast.

**VADER**, the valence aware dictionary and sentiment reasoner, adds rules for exactly those: "very", "not", "but", capital letters and exclamation marks. It is made for short social media texts.

Modern systems train models such as logistic regression or neural networks on labelled texts. Word lists remain useful as a quick baseline that explains itself.

## The example we will use

A small word list: good 2, great 3, bad -2, terrible -3, slow -1, friendly 2.

Six sentences about a restaurant:

1. The food was good.
2. The food was very good.
3. The food was GOOD.
4. The food was good!!!
5. The food was not good.
6. The food was good, but the service was slow.

## The equation, piece by piece

### Word list

```
score = sum of the scores of the words found in the list
```

### VADER's compound score

```
compound = x / square root of (x^2 + 15)
```

- **x** is the sum of the word scores after applying the rules.
- This squeezes any sum into the range -1 to 1.

Some of VADER's rules, with its own constants:

- **"very"** and similar boosters add 0.293 to the next word's strength.
- **"not"** multiplies the word's score by -0.74.
- **A word in capitals**, when the sentence is not all capitals, adds 0.733.
- **Each exclamation mark**, up to four, adds 0.292.
- **"but":** words before it count half, words after it count 1.5 times.

## The derivation

Why x / square root of (x^2 + 15):

1. For small x, the bottom is about the square root of 15, so the result is about x / 3.87: it grows almost in a straight line.
2. For large x, the bottom is about |x|, so the result approaches 1 or -1.
3. So strong texts never exceed 1, and differences between weak texts are kept.

## Walkthrough with numbers

### The word list

- "great food, slow service": 3 - 1 = **2**. Positive.
- "the food was not good": **2**. Positive! The list misses the "not".

### VADER

VADER's own list gives good **1.9**, great **3.1**, bad **-2.5** and horrible **-2.5**.

The compound scores of the six sentences, each worked by hand:

1. **Good alone:** 1.9 / square root of (1.9^2 + 15) = **0.4404**
2. **Very good:** 1.9 + 0.293 = 2.193, compound **0.4927**
3. **GOOD:** 1.9 + 0.733, compound **0.5622**
4. **good!!!:** 1.9 + 3 times 0.292, compound **0.5826**
5. **Not good:** 1.9 times -0.74 = -1.406, compound **-0.3412**
6. **Good, but slow:** "slow" is not in VADER's list. "good" comes before "but", so it counts half: 0.95, compound **0.2382**

The VADER package gives exactly these values.

### Emotions

With small lists for joy (happy, glad, delighted), anger (angry, furious, annoyed) and fear (afraid, scared):

"i was happy and glad at first but then annoyed and a little scared": joy **2**, anger **1**, fear **1**.

## The code

```python
import math


def word_list_score(text):
    return sum(LEX.get(w, 0) for w in text.lower().replace(",", "").replace(".", "").split())


def normalise(x, alpha=15):
    return x / math.sqrt(x * x + alpha)
```

With the package vaderSentiment: `SentimentIntensityAnalyzer().polarity_scores(text)`, which returns negative, neutral and positive shares and the compound score.

## What the sighted picture shows

A horizontal bar from -1 to 1 with a marker for each sentence's compound score, or coloured highlights: green for positive words and red for negative ones.

## When it goes wrong

- **Sarcasm.** "Great, another delay" is negative, but every rule sees "great".
- **Domain words.** "unpredictable" is good for a film plot and bad for a car.
- **Word lists in other languages** or dialects may not exist.
- **Long texts.** Scores averaged over many sentences can hide strong parts.

## The most important line

```python
return x / math.sqrt(x * x + alpha)
```

Any sum of word scores becomes a number between -1 and 1.

## Mental model to keep

### As a picture

A judge reading a review with a scorecard. Each word adds or removes points. "very" makes the next word count more, "not" turns it around, shouting in capitals makes it louder, and "but" tells the judge to listen more to what comes after.

### As a rule, without a picture

Add word scores. Adjust with rules: boosters, negation, capitals, exclamations, "but". Squeeze with x / square root of (x^2 + 15).

## If you get confused, explore it by touch

Put a bead in a bowl on the right for each positive word, and on the left for each negative word. When you meet "not", move the next bead to the other side.

## Check yourself

1. With the small word list, what is the score of "good but slow"?
2. What is the compound score for a sum of 2?
3. Why does a word list fail on "not good"?

### Answers

1. 2 - 1 = 1.
2. 2 / square root of 19 = 0.459.
3. It adds up words one at a time and does not see that "not" reverses "good".

## Try next

- [Text summarisation](05-text-summarisation.md)
