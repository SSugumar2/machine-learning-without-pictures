# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
# Checks sections, headers, links, characters, tables and code files.
# Usage: python tools/check_repo.py
import pathlib
import re
import sys

root = pathlib.Path(__file__).resolve().parents[1]
problems = []

MODEL = ["The idea in plain words", "The example we will use", "Act it out", "The equation, piece by piece",
         "The graph, step by step", "Turn one knob at a time", "How wrong is it?", "How it learns", "The derivation",
         "Walkthrough with numbers", "The code", "What the sighted picture shows", "When it goes wrong",
         "The most important line", "Mental model to keep", "If you get confused, explore it by touch",
         "Check yourself", "Try next"]
OPTIONAL = {"Act it out", "The graph, step by step", "Turn one knob at a time", "How wrong is it?", "How it learns"}
FOUNDATION = ["The idea in plain words", "Mental model to keep", "Check yourself", "Try next"]
GUIDE = "01-how-to-read-these-walkthroughs.md"


def headings(text):
    """Headings outside code blocks, as (level, title)."""
    text = re.sub(r"```.*?```", "", text, flags=re.S)
    return [(len(m[0]), m[1].strip()) for m in re.findall(r"^(#+) (.+)$", text, flags=re.M)]


def slug(title):
    return re.sub(r"[^\w\- ]", "", title.lower()).replace(" ", "-")


md = sorted(p for p in root.rglob("*.md") if ".git" not in p.parts)
for p in md:
    text = p.read_text(encoding="utf-8")
    name = p.relative_to(root).as_posix()
    for n, line in enumerate(text.splitlines(), 1):
        if not line.isascii():
            problems.append(f"{name}, line {n}: a character outside plain ASCII")
        if line.startswith("|") and line.count("|") > 8:
            problems.append(f"{name}, line {n}: more than 7 columns")
    if text.count("```") % 2:
        problems.append(f"{name}: a code block is not closed")
    for target in re.findall(r"\]\(([^)]+)\)", re.sub(r"```.*?```", "", text, flags=re.S)):
        if target.startswith(("http", "mailto:")):
            continue
        path, _, anchor = target.partition("#")
        other = (p.parent / path).resolve() if path else p
        if not other.exists():
            problems.append(f"{name}: broken link {target}")
        elif anchor and anchor not in [slug(t) for _, t in headings(other.read_text(encoding="utf-8"))]:
            problems.append(f"{name}: no heading for {target}")
    heads = headings(text)
    if sum(1 for level, _ in heads if level == 1) != 1:
        problems.append(f"{name}: there must be exactly one main title")
    for (a, _), (b, title) in zip(heads, heads[1:]):
        if b > a + 1:
            problems.append(f"{name}: heading level skipped at '{title}'")

walkthroughs = [p for p in md if re.match(r"\d\d-", p.parent.name)]
for p in walkthroughs:
    text = p.read_text(encoding="utf-8")
    name = p.relative_to(root).as_posix()
    second = [t for level, t in headings(text) if level == 2]
    third = [t for level, t in headings(text) if level == 3]
    if "- **Category**:" not in text or "- **Code file**:" not in text:
        problems.append(f"{name}: a header line is missing")
    if p.name == GUIDE:
        continue
    code = root / "code" / p.parent.name / (p.stem + ".py")
    if not code.exists():
        problems.append(f"{name}: no code file")
    wanted = FOUNDATION if p.parent.name.startswith("00") else [s for s in MODEL if s not in OPTIONAL]
    for s in wanted:
        if s not in second:
            problems.append(f"{name}: section missing: {s}")
    order = [s for s in second if s in MODEL]
    if order != sorted(order, key=MODEL.index):
        problems.append(f"{name}: sections are out of order")
    for s in ("As a picture", "As a rule, without a picture", "Answers"):
        if s not in third:
            problems.append(f"{name}: part missing: {s}")

for line in problems:
    print("PROBLEM:", line)
print(f"{len(md)} Markdown files, {len(walkthroughs)} walkthroughs, {len(problems)} problems.")
sys.exit(1 if problems else 0)
