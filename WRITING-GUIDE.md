# Writing guide

This repository is a research project by Sugumar S ([ssugumar2001@gmail.com](mailto:ssugumar2001@gmail.com)). Contributions follow the method below.

The goal: a reader who cannot see a graph, a network drawing or an animation should understand the method fully, either by building a picture in the mind or by rules alone.

## Files and names

- Put the walkthrough in the folder of its category, for example `06-regression-models`.
- Name it with a number and a short title: `01-simple-linear-regression.md`.
- The code file has the same folder and file name under `code`: `code/06-regression-models/01-simple-linear-regression.py`.

## The sections of a model walkthrough

In this order. The ones marked optional are left out where they do not fit.

1. The idea in plain words
2. The example we will use
3. Act it out (optional, only for a real action that helps)
4. The equation, piece by piece
5. The graph, step by step (optional)
6. Turn one knob at a time (optional)
7. How wrong is it? (optional)
8. How it learns (optional)
9. The derivation
10. Walkthrough with numbers
11. The code
12. What the sighted picture shows
13. When it goes wrong
14. The most important line
15. Mental model to keep
16. If you get confused, explore it by touch
17. Check yourself, with a part called Answers
18. Try next

Foundation files need: The idea in plain words, Mental model to keep, Check yourself, and Try next. They have a section called The derivation wherever a formula is introduced.

## Graphs

- How a graph looks, the origin, the quadrants and the common shapes are explained once, in [The graph picture in your mind](00-foundations/02-the-graph-picture-in-your-mind.md). Do not explain them again in a walkthrough. Link to that file.
- In a walkthrough, use **coordinates**. Say what x and y measure, give the important points from left to right, say what each one means, and end with the whole shape in one sentence.
- Do not guide the reader's finger or steps across the graph.
- When one value changes, give the new points first. Then compare old and new at the same x, and name the gap.
- Other kinds of graph follow [The graph language](00-foundations/03-the-graph-language.md).

## Equations

- Plain text in a code block. Then a line that begins with **Read aloud**.
- Then a list of the symbols: what each one means, its job, and its value in the example.
- Say the textbook name of anything we write differently, such as "y hat" for `y_pred`.
- Give the LaTeX for the main equations.
- Words for Greek letters: alpha, sigma, lambda.

## Derivations

- Every model walkthrough has one.
- One change per line, with the reason.
- Check the result with numbers, or with the nudge test.

## Mental model

- **As a picture**: an everyday thing that blind people know by touch, sound or use, such as a handrail, a shared rope or a sound mixer. Each part of the model should match a part of the thing. Check that it stays correct when a value changes.
- **As a rule, without a picture**: complete on its own.

## Accessibility

- Plain ASCII characters only. No emoji, no box-drawing characters, no ASCII art.
- Tables only for step-by-step numbers, with 7 columns at most. Before each table, say how to read it, and read one row in words.
- In normal text, write "times" and "divided by".
- Never write "as you can see" or "look at the figure".
- Touch activities are short, optional, and use everyday things.

## Numbers and code

- Choose a small example and keep it from beginning to end.
- Write the code first. Then write the text from its results. Every result in the text has a check in the code file.
- Plain Python loops first. Then compare with NumPy, scikit-learn, PyTorch or Keras.
- Round only when writing a number down.

## Copyright

Use your own words, examples and data. Do not copy text, figures or exercises from books, courses or websites.

## Before submitting

1. `python code/run_all.py`: every file passes.
2. `python tools/check_repo.py`: no problems.
3. Read the walkthrough once with a screen reader, from the top to the bottom.

## Credits

Credits live in one place: [CREDITS.md](CREDITS.md), with a short summary in the README. Walkthroughs carry no credit section, so a screen reader user does not hear the same lines in every file. Each code file keeps its one-line credit under the first line, because code files are often copied on their own.
