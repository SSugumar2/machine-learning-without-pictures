# Chatbots with Rasa

- **Category**: Transformers and language models
- **Graphs used**: none. A conversation is given turn by turn.
- **Prerequisites**: [Bag of words and TF-IDF](../11-text-and-topics/02-bag-of-words-and-tf-idf.md), [Logistic regression](../06-regression-models/10-logistic-regression.md)
- **Code file**: [11-chatbots-with-rasa.py](../code/18-transformers-and-language-models/11-chatbots-with-rasa.py)

## The idea in plain words

**Rasa** is an open-source framework for task-oriented chatbots, such as one that books a table. It splits a chatbot into clear parts:

- **Intent classification:** what does the user want? Greet, book a table, say goodbye.
- **Entity extraction:** what details did they give? Number of people, time.
- **Slots:** the bot's memory of the details so far.
- **Dialogue policy:** given the intent and slots, what should the bot do next? Greet, ask for the time, confirm the booking.

Unlike a free-writing language model, each step is controlled and can be tested.

## The example we will use

Nine training messages for three intents:

- greet: "hello", "hi there", "good morning"
- book_table: "book a table for two", "i want a table for four people", "reserve a table"
- goodbye: "bye", "see you later", "goodbye then"

Rules: greet is answered with a greeting, goodbye with a goodbye; booking asks for the time if it is missing, and confirms when it is known.

## The equation, piece by piece

The code builds simple versions of each part:

```
intent  = logistic regression on TF-IDF of the message
entities: number words give "people"; "at" followed by a number gives "time"
policy:  a table from (intent, which slots are filled) to an action
```

Rasa's own default intent and entity model is a transformer called DIET, and its policies include learned ones, but the structure is the same.

## The derivation

Why split into parts: each part can be trained and tested on its own, the bot's behaviour stays predictable, and adding a new intent or rule does not change the others.

## Walkthrough with numbers

### Intents of new messages

- "hi": **greet**
- "can i book a table for three": **book_table**, with a confidence of **0.86**
- "ok bye": **goodbye**

### Entities

"book a table for three at 7" gives **people 3** and **time 7**.

### A conversation

1. User: "hi". Intent greet; action **utter_greet**.
2. User: "book a table for three". Intent book_table; slots: people 3; time missing, so action **ask_time**.
3. User: "at 7". The code treats a message giving only a time as continuing the booking. Slots: people 3, time 7; action **confirm_booking**.
4. User: "bye". Intent goodbye; action **utter_goodbye**.

At the end, the slots hold **people 3, time 7**.

## The code

```python
def entities(text):
    out = {}
    for w in text.split():
        if w in NUM:
            out["people"] = NUM[w]
    m = re.search(r"at (\d{1,2})", text)
    if m:
        out["time"] = int(m.group(1))
    return out


def policy(intent, slots):
    if intent in RULES:
        return RULES[intent]
    if intent == "book_table":
        return "ask_time" if "time" not in slots else "confirm_booking"
    return "utter_default"
```

In Rasa itself, intents and examples go in an `nlu.yml` file, rules and stories in `rules.yml` and `stories.yml`, slots and actions in `domain.yml`, and you train with `rasa train`. Rasa was not installed or run here; the code file builds the same parts with scikit-learn and plain Python.

## What the sighted picture shows

A flow chart: the user's message goes into an intent box and an entity box, their results go into a slots box, and the slots and intent go into a policy box that picks one of several action boxes.

## When it goes wrong

- **Too few examples per intent.** Add varied phrasings.
- **Overlapping intents** confuse the classifier.
- **Conversations that leave the script.** Add fallback actions and rules for interruptions.
- **Entities with many forms**, such as dates, need dedicated extractors.

## The most important line

```python
return "ask_time" if "time" not in slots else "confirm_booking"
```

The bot's next step depends on what it still needs to know.

## Mental model to keep

### As a picture

A restaurant host with a form. Listening to each sentence, the host first decides what the guest wants, then fills in any details mentioned, then looks at the empty boxes on the form and asks about the next one.

### As a rule, without a picture

Message to intent and entities. Entities fill slots. The policy chooses an action from intent and slots. Each part is separate and testable.

## If you get confused, explore it by touch

Draw a small booking form with two boxes, people and time. For each message in the conversation, fill in what you can, and say the next question aloud based on the empty box.

## Check yourself

1. The intent is book_table and only people is known. What does the policy do?
2. Which entity does "for two at 8" give for time?
3. Why separate intents from dialogue policy?

### Answers

1. Ask for the time.
2. 8.
3. So understanding the message and deciding what to do next can be changed and tested independently.

## Try next

- [Vision transformer](12-vision-transformer.md)
