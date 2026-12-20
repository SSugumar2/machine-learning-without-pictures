# Retrieval-augmented generation

- **Category**: Transformers and language models
- **Graphs used**: none.
- **Prerequisites**: [Bag of words and TF-IDF](../11-text-and-topics/02-bag-of-words-and-tf-idf.md), [GPT-2 and text generation](07-gpt-2-and-text-generation.md)
- **Code file**: [10-retrieval-augmented-generation.py](../code/18-transformers-and-language-models/10-retrieval-augmented-generation.py)

## The idea in plain words

A language model only knows what was in its training text. **Retrieval-augmented generation**, RAG, gives it the right facts at the moment of answering:

1. **Chunk:** cut your documents into small overlapping pieces.
2. **Embed:** turn each chunk into a vector.
3. **Search:** turn the question into a vector and find the most similar chunks.
4. **Generate:** put those chunks into the prompt, and ask the model to answer using them.

The model then answers from your documents, and can point to the chunks it used.

## The example we will use

A short notice about a library, 45 words:

"The library opens at nine in the morning. It closes at six in the evening. Members can borrow five books at a time. Books are lent for two weeks. Late returns cost ten rupees a day. The reading room is quiet and has free wifi."

The question: **how much is the fine for late books?**

To keep the example small and checkable, the vectors here are TF-IDF vectors. Real systems use learned embedding models, which match meaning rather than words.

## The equation, piece by piece

```
chunks of S words, each starting S - overlap words after the last
similarity = cosine(question vector, chunk vector)
context = the top k chunks
```

## The derivation

Why overlap: a fact may sit across the border between two chunks. With overlap, it is complete in at least one of them.

## Walkthrough with numbers

### Chunks

Chunks of 12 words with an overlap of 4: **6** chunks from 45 words.

1. "The library opens at nine in the morning. It closes at six"
2. "It closes at six in the evening. Members can borrow five books"
3. "can borrow five books at a time. Books are lent for two"
4. "are lent for two weeks. Late returns cost ten rupees a day."
5. "ten rupees a day. The reading room is quiet and has free"
6. "quiet and has free wifi."

### Similarities to the question

**0.151, 0.204, 0.346, 0.29, 0.264 and 0**.

The best chunk is the **third**, about borrowing books: it matched the word "books" twice. The chunk with the answer, the **fourth**, came second.

With the top 2, the answer is included: recall at 2 is **1**. With only the top 1, it would have been missed. This is why RAG systems retrieve several chunks, and why learned embeddings, which know that "fine" and "cost" are related, work better than word matching.

### The prompt

"Answer using only this context:", the two chunks, and the question: **38** words.

## The code

```python
def chunks(words, size, overlap):
    out, step = [], size - overlap
    for s in range(0, len(words), step):
        out.append(" ".join(words[s:s + size]))
        if s + size >= len(words):
            break
    return out
```

Real systems use an embedding model, such as one from the package sentence-transformers, and a vector index such as FAISS, Chroma or a vector database. Not run here.

## What the sighted picture shows

A flow diagram: documents cut into chunks, chunks turned into dots in a space, a question also turned into a dot, the nearest chunk dots highlighted, and arrows carrying them, with the question, into the language model box.

## When it goes wrong

- **Chunks too small** lose context; too large dilute the match.
- **Word matching misses meaning**, as here.
- **The model ignores the context** or mixes in its own knowledge. Instruct it clearly and check answers against the chunks.
- **Out-of-date or wrong documents** give wrong answers confidently.

## The most important line

```python
best = np.argsort(-sims)[:2]
```

Find the pieces of your own text most like the question, and hand them to the model.

## Mental model to keep

### As a picture

An open-book exam. Instead of answering from memory, the student first finds the right pages in the book, puts them on the desk, and answers from them.

### As a rule, without a picture

Chunk with overlap, embed, search by cosine, put the top k chunks in the prompt, generate. Retrieve several chunks; check recall.

## If you get confused, explore it by touch

Write each chunk on a card. Read the question, and pick the two cards that share the most important words with it. Feel how a card about books, not fines, can win on words alone.

## Check yourself

1. How many chunks of 10 words with overlap 5 come from 20 words?
2. What is recall at 2 if the answer is in the third best chunk?
3. Why do chunks overlap?

### Answers

1. 3.
2. 0.
3. So that a fact cut at a chunk border is still whole in one chunk.

## Try next

- [Chatbots with Rasa](11-chatbots-with-rasa.md)
