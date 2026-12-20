# How to read these walkthroughs

- **Category**: Foundations
- **Read this before**: everything else
- **Code file**: none, because this file has no calculations

## The idea in plain words

Machine learning and deep learning are usually taught with pictures: a line through some dots, a ball rolling into a valley, a network drawn as circles and arrows. A blind learner is given the formula and is told that the picture explains it.

Here there is no picture to miss. Each topic is explained with one small example, real numbers, and words that say what each number means. Every step of the calculation is written down. If a sighted person would draw something, we give its coordinates, its movement and its shape in words.

## The sections of a model walkthrough

Most walkthroughs about a model or a method have these sections, in this order.

1. **The idea in plain words.** What the method does and why anyone wants it.
2. **The example we will use.** A few rows of data, the same ones all the way through.
3. **Act it out.** Only where a real action helps. Many walkthroughs do not have it.
4. **The equation, piece by piece.** The formula, how to read it aloud, and the job of every symbol.
5. **The graph, step by step.** The important points, as coordinates.
6. **Turn one knob at a time.** One number changes, the rest stay the same, and we list what happens.
7. **How wrong is it?** The loss for one example, and the cost for all of them.
8. **How it learns.** The gradient and the update.
9. **The derivation.** Where the formulas come from, one change per line, with the reason.
10. **Walkthrough with numbers.** The whole method, calculated step by step.
11. **The code.** Plain Python first, then the usual library.
12. **What the sighted picture shows.** So that you can talk about it with sighted colleagues.
13. **When it goes wrong.** Common mistakes and how to notice them.
14. **The most important line.** The one line of code that carries the idea.
15. **Mental model to keep.** One picture and one rule.
16. **If you get confused, explore it by touch.** Optional examples with everyday things.
17. **Check yourself.** Questions with answers.
18. **Try next.** Where to go from here.

The foundation files are shorter. They keep the beginning, the derivation, the mental model and the questions, and the middle follows the topic.

## Two ways to study

Some learners build a picture in their mind. Others never picture anything, and work from rules and lists. Both ways are complete here.

- If you picture things, read **As a picture** in the mental model section.
- If you do not, read **As a rule, without a picture**. It says the same thing without any image.

You can skip the other one. Nothing later depends on it.

## How numbers and equations are written

- Equations are plain text inside a code block, for example `y_pred = m * x + c`.
- Under each important equation there is a line that starts with **Read aloud**. It gives the equation in words.
- The LaTeX is given for the main equations, so that you can copy it into a paper or a notebook.
- The star `*` means times, `/` means divided by, and `^` means to the power of. So `x^2` is x squared.
- An underscore starts a small lowered label. So `x_2` is "x two", the second x.
- Greek letters are written by name, such as alpha and sigma.
- Coordinates are written (x, y).
- Positions in a table of numbers are written (row, column), and we count from 1, as in maths books.
- Many programming languages, including Python, which we use throughout these walkthroughs, index sequence elements starting at 0. If `sequence` contains 10, 20 and 30 in that order, `sequence[1]` gives you 20, even if you expected 10. The first element has index 0, the second has index 1 and the third has index 2. Trying to get the third element with `sequence[3]` raises an `IndexError` because index 3 is out of range. If you count positions from 1, the element in position n has index `n - 1` in Python. We point out this difference wherever it matters.

## How numbers are rounded

We round only when writing a number down, never in the middle of a calculation. So if you calculate from the rounded numbers in the text, your last digit may differ by 1. That is not a mistake.

## Screen reader settings

These are for NVDA. Other screen readers have similar settings.

- **Symbols.** While reading equations and code, press NVDA+P until you hear "symbol level all". Then brackets, stars and minus signs are all spoken. The minus sign matters a lot here.
- **Headings.** Press H for the next heading, 2 for the next main section, and 3 for the next part inside it. Add Shift to go back.
- **Tables.** Press T to reach the next table. Inside it, hold Ctrl and Alt and use the arrow keys to move between cells. Before each table we explain how to read it, and we read one row in words.
- **Code.** Indentation matters in Python. In NVDA's document formatting settings you can have indentation reported.

## How to study one walkthrough

1. Read the idea and the example. Stop there, and say the example back to yourself from memory.
2. Read the equation section with symbols turned on.
3. Follow the calculation with your own calculator or a Python prompt. Do not only listen to it.
4. Leave the derivation for a second reading if it is heavy. The rest still makes sense without it.
5. Answer "Check yourself" before reading the answers.
6. Run the code file, change one number, and say what you expect before you look at the result.

## The code files

Every number in a walkthrough is checked by a small Python file. The link is at the top of each walkthrough. Running it prints one line for each check, starting with PASS. To run everything at once, use this from the main folder:

```
python code/run_all.py
```

## The order of the foundation files

You do not need all of them before starting. This is the shortest path to your first model:

1. [The graph picture in your mind](02-the-graph-picture-in-your-mind.md)
2. [Reading equations](04-reading-equations.md)
3. [Derivatives by the nudge test](07-derivatives-by-the-nudge-test.md)
4. [Simple linear regression](../06-regression-models/01-simple-linear-regression.md)

Come back for the others when a walkthrough lists them as prerequisites.

## Try next

- [The graph picture in your mind](02-the-graph-picture-in-your-mind.md)
