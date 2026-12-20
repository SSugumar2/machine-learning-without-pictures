# Q-learning

- **Category**: Reinforcement learning
- **Graphs used**: a map of rooms on a grid, given by (row, column).
- **Prerequisites**: [Monte Carlo and temporal difference learning](04-monte-carlo-and-temporal-difference-learning.md), [Explore or exploit](02-explore-or-exploit.md)
- **Code file**: [05-q-learning.py](../code/20-reinforcement-learning/05-q-learning.py)

## The idea in plain words

**Q-learning** learns a **score table**: for every room and every action, Q(s, a) is the return expected after taking action a in room s and acting best afterwards. With the table, the best action in a room is the one with the highest score. No map rules are needed: the agent learns only from its own moves.

After each move, the score for the move just made is nudged towards: the reward, plus the discounted **best** score in the new room.

## The example we will use

### The map

A grid of rooms, 3 rows and 4 columns. Each room is named by (row, column), counted from 1, with row 1 at the top.

- Row 1: (1, 1), (1, 2), (1, 3), and the **goal** at (1, 4).
- Row 2: (2, 1), a **wall** at (2, 2), (2, 3), and a **trap** at (2, 4).
- Row 3: (3, 1), (3, 2), (3, 3), (3, 4).

The goal sits directly above the trap, in the right-hand column. The start is (3, 1), the bottom-left room.

Rewards:

- Entering the goal: **+10**, and the trip ends.
- Entering the trap: **-10**, and the trip ends.
- Any other move: **-1**, so shorter trips are better.

Moving into the wall or off the edge means staying in the same room, and still costs -1.

Discount 0.9, step size alpha 0.5. The agent picks a random action with chance 0.2, otherwise its best so far. 300 trips from (3, 1). All scores start at 0.

## The equation, piece by piece

```
Q(s, a) = Q(s, a) + alpha * ( r + gamma * max over a' of Q(s', a') - Q(s, a) )
```

- **s'**: the room the move led to. At the goal or trap the max is 0.

## The derivation

The Bellman equation for scores: Q(s, a) = reward + gamma times the best score in the next room. Q-learning is TD learning towards that target. Because the target uses the **best** next action, not the one the agent will actually take, it learns the best policy even while exploring. That makes it **off-policy**.

## Walkthrough with numbers

### The first four updates

All scores are 0, so every target is -1 + 0.9 times 0 = -1, and each updated score becomes 0 + 0.5 times (-1 - 0) = **-0.5**:

1. (3, 1), up: to (2, 1). New score -0.5.
2. (2, 1), up: to (1, 1). New score -0.5.
3. (1, 1), up: off the edge, stays. New score -0.5.
4. (1, 1), down: back to (2, 1). New score -0.5.

### One update by hand

Old score 2, reward -1, best score in the next room 5: 2 + 0.5 times (-1 + 4.5 - 2) = **2.75**.

### After 300 trips

Best action in each room, in the order (1, 1), (1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2), (3, 3), (3, 4): right, right, right, down, up, right, right, up, left.

The best scores: **2.95, 8, 10, 1.81, 8, 3.12, 4.58, 6.2, 4.58**.

Compare with the true values from [Value functions and the Bellman equation](03-value-functions-and-the-bellman-equation.md): 6.2, 8, 10, 4.58, 8, 3.122, 4.58, 6.2, 4.58.

- On the route the agent uses, along the bottom row and up the third column, the scores are right, including **3.12** at the start.
- (1, 1) and (2, 1) are off that route, rarely visited, and still wrong. At (2, 1) it even prefers down. Q-learning only learns well where it goes.

## The code

```python
best = 0.0 if nxt in END else max(Q[(nxt, x)] for x in ORDER)
Q[(s, a)] += ALPHA * (rw + G * best - Q[(s, a)])
```

## What the sighted picture shows

The grid with four small numbers in each square, one per direction, and an arrow on the largest.

## When it goes wrong

- **Too little exploring:** rooms off the usual route stay wrong, as seen here.
- **Too many rooms** for a table: see [Deep Q-network](07-deep-q-network.md).
- **Overestimating:** taking the max of noisy scores is biased upwards. Double Q-learning fixes this.

## The most important line

```python
Q[(s, a)] += ALPHA * (rw + G * best - Q[(s, a)])
```

Score the move by its reward plus the best that can follow.

## Mental model to keep

### As a picture

A notebook with a page for each room and a line for each door. After walking through a door, you update that line with what you got plus the best line on the next room's page.

### As a rule, without a picture

Q += alpha (r + gamma max Q(next) - Q). Explore with epsilon. Policy: the action with the largest Q.

## If you get confused, explore it by touch

A grid of 12 squares, each with four coins at its edges, one per door. After each move, add or remove coins on the door you used according to the update.

## Check yourself

1. Old score 0, reward 10 for reaching the goal, alpha 0.5. New score?
2. Old 4, reward -1, best next 6, alpha 0.5, gamma 0.9. New score?
3. Why is Q-learning called off-policy?

### Answers

1. 5.
2. 4 + 0.5 times (-1 + 5.4 - 4) = 4.2.
3. It learns the best policy's scores while following a different, exploring policy.

## Try next

- [SARSA and expected SARSA](06-sarsa-and-expected-sarsa.md)
