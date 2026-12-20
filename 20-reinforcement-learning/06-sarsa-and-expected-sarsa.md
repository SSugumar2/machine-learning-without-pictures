# SARSA and expected SARSA

- **Category**: Reinforcement learning
- **Graphs used**: a map of rooms on a grid, given by (row, column).
- **Prerequisites**: [Q-learning](05-q-learning.md)
- **Code file**: [06-sarsa-and-expected-sarsa.py](../code/20-reinforcement-learning/06-sarsa-and-expected-sarsa.py)

## The idea in plain words

**SARSA** is like Q-learning, but its target uses the action the agent **will actually take** next, not the best one. Its name comes from what each update uses: State, Action, Reward, next State, next Action. It is **on-policy**: it learns the value of how it really behaves, exploring included.

**Expected SARSA** uses the **average** over next actions, weighted by how likely the agent is to take each. Steadier than SARSA.

The difference shows when exploring is dangerous.

## The example we will use

A **cliff walk**. A grid of 3 rows and 6 columns, row 1 at the top.

- Start: (3, 1), bottom left. Goal: (3, 6), bottom right.
- The cliff: (3, 2) to (3, 5), the bottom row between them. Stepping onto it costs **-100** and sends the agent back to the start.
- Every other move: **-1**. No discount.

The agent explores with chance 0.1. Step size 0.2. 2000 trips.

## The equation, piece by piece

```
Q-learning target:      r + max over a' of Q(s', a')
SARSA target:           r + Q(s', a'),  a' the action actually chosen next
expected SARSA target:  r + sum over a' of chance(a') * Q(s', a')
```

With exploring chance 0.1 and 4 actions, the best action has chance 0.9 + 0.025 = 0.925, each other 0.025.

## The derivation

Why SARSA avoids the cliff edge: its target includes the agent's own random moves. Next to the cliff, a random step down costs -100, so SARSA's scores near the cliff are low, and it learns a path further away. Q-learning's target assumes perfect play afterwards, so it values the edge path as if it never slipped.

## Walkthrough with numbers

### Targets by hand

Reward -1. The next room's scores for up, down, left, right: 0, -5, -2, -3. The agent will actually choose left.

- Q-learning: -1 + 0 = **-1**
- SARSA: -1 + (-2) = **-3**
- Expected SARSA: -1 + (0.925 times 0 + 0.025 times (-5 - 2 - 3)) = **-1.25**

### The routes learned

Following each one's best actions from the start:

- **Q-learning:** up to row 2, along row 2 right beside the cliff, down to the goal. **7** moves, the shortest.
- **SARSA:** up to row 1, along the top row, down twice to the goal. **9** moves.
- **Expected SARSA:** the same safe route as SARSA, **9** moves.

### Reward while learning

Average reward per trip over the last 500 trips, exploring included:

- Q-learning: **-21.1**. Its edge route often slips into the cliff.
- SARSA: **-12.6**
- Expected SARSA: **-13**

Q-learning learned the best route for a perfect player, but did worse while still exploring.

## The code

```python
def learn(kind, episodes=2000, alpha=0.2, eps=0.1, seed=0):
    rng = random.Random(seed)
    Q = {((r_, c), a): 0.0 for r_ in range(1, ROWS + 1) for c in range(1, COLS + 1) for a in ORDER}
    totals = []
    for _ in range(episodes):
        s, a, tot = START, None, 0.0
        a = pick(Q, s, rng, eps)
        while s != GOAL:
            nxt, rw = step(s, a)
            tot += rw
            a2 = pick(Q, nxt, rng, eps)
            if nxt == GOAL:
                target = rw
            elif kind == "q":
                target = rw + max(Q[(nxt, x)] for x in ORDER)
            elif kind == "sarsa":
                target = rw + Q[(nxt, a2)]
            else:
                best = max(ORDER, key=lambda x: Q[(nxt, x)])
                exp = sum(((1 - eps) + eps / 4 if x == best else eps / 4) * Q[(nxt, x)] for x in ORDER)
                target = rw + exp
            Q[(s, a)] += alpha * (target - Q[(s, a)])
            s, a = nxt, a2
        totals.append(tot)
    return Q, totals
```

## What the sighted picture shows

The cliff grid with two paths drawn: Q-learning's hugging the cliff edge, SARSA's arching along the top. A chart of reward per trip, SARSA's line above Q-learning's.

## When it goes wrong

- **SARSA** is cautious and finds a longer path while exploring continues.
- **Q-learning** pays for risky exploring.
- If exploring is shrunk to 0, both end up with the shortest path.

## The most important line

```python
target = rw + Q[(nxt, a2)]
```

SARSA scores a move by what it will really do next.

## Mental model to keep

### As a picture

Two hikers on a cliff path. One reasons "I never stumble" and walks the edge. The other knows she sometimes trips and keeps one path in from the edge.

### As a rule, without a picture

Q-learning: max next score, off-policy. SARSA: the next score of the action actually chosen, on-policy. Expected SARSA: the chance-weighted average of next scores.

## If you get confused, explore it by touch

Walk along a table edge with your eyes closed, sometimes taking a random step. You learn quickly to walk a hand's width in from the edge.

## Check yourself

1. Next scores 4 and 2, chosen with chances 0.9 and 0.1. What is the expected next score?
2. Which method uses the action actually chosen next?
3. Why did Q-learning earn less while learning?

### Answers

1. 3.8.
2. SARSA.
3. Its route runs beside the cliff, and random exploring steps fall off.

## Try next

- [Deep Q-network](07-deep-q-network.md)
