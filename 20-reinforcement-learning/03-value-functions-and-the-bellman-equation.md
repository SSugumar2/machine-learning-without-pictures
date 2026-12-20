# Value functions and the Bellman equation

- **Category**: Reinforcement learning
- **Graphs used**: a map of rooms on a grid, given by (row, column).
- **Prerequisites**: [Agent, states, actions and rewards](01-agent-states-actions-and-rewards.md)
- **Code file**: [03-value-functions-and-the-bellman-equation.py](../code/20-reinforcement-learning/03-value-functions-and-the-bellman-equation.py)

## The idea in plain words

The **value** of a room is the return you can expect from it, if you act well from then on. Once every room has a value, the best action is easy: move towards the neighbour with the best reward plus discounted value.

The **Bellman equation** says a room's value equals the best, over actions, of the reward plus the discounted value of where you land. It links each room to its neighbours.

- **Value iteration:** start with all values 0 and apply the Bellman equation to every room, again and again, until nothing changes.
- **Policy iteration:** pick a policy, work out its values, improve the policy using those values, and repeat until the policy stops changing.

Both need the map's rules to be known.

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

Discount 0.9. The rooms are listed in this order: (1, 1), (1, 2), (1, 3), (2, 1), (2, 3), (3, 1), (3, 2), (3, 3), (3, 4).

## The equation, piece by piece

```
V(s) = max over actions a of [ reward(s, a) + gamma * V(next room) ]
```

The goal and trap have value 0, since the trip ends there.

## The derivation

1. The return from s is the first reward plus gamma times the return from the next room.
2. If you act best from the next room on, that later return is V(next room).
3. So the best return from s is the best, over the first action, of reward + gamma V(next). That is the Bellman equation.

Why value iteration settles: each sweep shrinks the largest error by at least a factor gamma, so the errors die away.

## Walkthrough with numbers

### Sweep 1

All values start at 0. Only (1, 3) can reach the goal in one move: its value becomes **10**. Every other room gets **-1**.

### Sweep 2

(1, 2) and (2, 3) are next to (1, 3): -1 + 0.9 times 10 = **8**. The rest become -1 + 0.9 times -1 = **-1.9**.

### Sweep 3

(1, 1) and (3, 3) are next to a room worth 8: -1 + 7.2 = **6.2**. Others **-2.71**.

The good news spreads backwards from the goal, one room per sweep.

### After 50 sweeps

In the listed order: **6.2, 8, 10, 4.58, 8, 3.122, 4.58, 6.2, 4.58**.

The start (3, 1) is worth **3.122**, the same as the return of the five-step trip in [Agent, states, actions and rewards](01-agent-states-actions-and-rewards.md).

### Checking (1, 3) by hand

Right: 10. Left: -1 + 0.9 times 8 = **6.2**. Up and down are worse. The best is 10.

### The best actions

In the listed order: right, right, right, up, up, up, right, up, left.

At (2, 3) the best is up, away from the trap below the goal. At (3, 1), up and right are equally good; the code takes the first it finds.

### Policy iteration

Starting from "always left", it needs **5** rounds and ends with the same policy.

## The code

```python
def backup(V, s):
    return max(rw + (0 if nxt in END else G * V[nxt]) for nxt, rw in (move(s, a) for a in ACTIONS))
```

## What the sighted picture shows

The grid with a number in each square, large near the goal and smaller further away, and an arrow in each square pointing to the best neighbour.

## When it goes wrong

- **Unknown rules:** value iteration needs to know where each action leads. When you do not, learn from experience instead: see [Q-learning](05-q-learning.md).
- **Too many states** to sweep: values must be approximated by a network.

## The most important line

```python
return max(rw + (0 if nxt in END else G * V[nxt]) for nxt, rw in (move(s, a) for a in ACTIONS))
```

Each room is worth its best move's reward plus the discounted worth of where it lands.

## Mental model to keep

### As a picture

News of the prize spreading through the building: the room beside the goal hears first, its neighbours next, each passing on a slightly smaller amount.

### As a rule, without a picture

V(s) = max over a of reward + gamma V(next). Repeat over all rooms until it settles. Best action: the one achieving the max.

## If you get confused, explore it by touch

Lay out 12 paper squares. Put 10 coins beside the goal's neighbour. Each sweep, give each square 0.9 times its best neighbour's coins, minus 1. Watch the coins spread back towards the start.

## Check yourself

1. Reward -1, gamma 0.9, the next room worth 5. What is the value of this move?
2. Two moves: one into the goal (10), one to a room worth 7 (reward -1). What is the room's value?
3. Why is (2, 3) better going up than right?

### Answers

1. -1 + 4.5 = 3.5.
2. max(10, -1 + 6.3) = 10.
3. Right leads into the trap at (2, 4); up leads to (1, 3), next to the goal.

## Try next

- [Monte Carlo and temporal difference learning](04-monte-carlo-and-temporal-difference-learning.md)
