# Agent, states, actions and rewards

- **Category**: Reinforcement learning
- **Graphs used**: a map of rooms on a grid, given by (row, column).
- **Prerequisites**: [Types of learning and the project steps](../01-data-preparation/01-types-of-learning-and-the-project-steps.md)
- **Code file**: [01-agent-states-actions-and-rewards.py](../code/20-reinforcement-learning/01-agent-states-actions-and-rewards.py)

## The idea in plain words

In **reinforcement learning**, nobody gives the right answers. An **agent** acts in a world and gets **rewards**, and must learn which actions lead to the most reward over time.

- **State:** where the agent is now.
- **Action:** what it can do.
- **Reward:** a number it receives after each action.
- **Policy:** its rule for choosing an action in each state.
- **Return:** the total reward from now on, with later rewards counted a little less.
- **Discount**, gamma, between 0 and 1: how much a reward one step later is worth compared with now.

A world where the next state depends only on the current state and action, not on the history, is a **Markov decision process**, MDP.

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

The same map is used across this category. It is shared in code/gridworld.py.

## Act it out (optional)

Mark 12 squares on the floor, 3 rows of 4, with a chair as the wall. Walk from the bottom-left square, paying one coin per step, until you reach the top-right square, which pays 10 coins.

## The equation, piece by piece

```
return G = r1 + gamma * r2 + gamma^2 * r3 + ...
```

- **r1, r2, ...**: rewards in order, starting with the next one.
- **gamma**: the discount.

## The derivation

Why discount at all:

1. Without a discount, an endless trip could have an endless return, so returns could not be compared.
2. With gamma below 1, the most any trip can return, if every reward is at most R, is R (1 + gamma + gamma^2 + ...) = R / (1 - gamma). For gamma 0.9, that is 10 R.
3. The discount also expresses a preference for sooner rewards.

## Walkthrough with numbers

### The world

11 rooms (the 12 squares minus the wall), **4** actions (up, down, left, right), **2** ending rooms.

### Some moves

- From (3, 1), up: to (2, 1), reward -1.
- From (3, 1), right: to (3, 2), reward -1.
- From (3, 1), left: off the edge, stays at (3, 1), reward -1.
- From (1, 3), right: into the goal (1, 4), reward 10.
- From (1, 2), down: into the wall, stays at (1, 2), reward -1.

### One trip

Up, up, right, right, right from (3, 1): through (2, 1), (1, 1), (1, 2), (1, 3), into the goal. Rewards: **-1, -1, -1, -1, 10**.

Returns:

- Discount 1: **6**
- Discount 0.9: -1 - 0.9 - 0.81 - 0.729 + 10 times 0.6561 = **3.122**
- Discount 0.5: **-1.25**. With a small discount, the far-off goal hardly counts.

A reward of 10 arriving 20 steps later, with discount 0.9, is worth only **1.2158** now.

## The code

```python
def ret(rs, g):
    return sum(rw * g ** k for k, rw in enumerate(rs))
```

The map and the move rule are in code/gridworld.py.

## What the sighted picture shows

A grid drawing with a small robot in one corner, a green goal square, a red trap square under it, and a dark wall square. Arrows show the robot's path.

## When it goes wrong

- **Rewards that teach the wrong thing:** if every step gave +1, the agent would learn to wander forever.
- **Discount too small:** the agent becomes short-sighted.
- **States that miss something important** break the Markov assumption.

## The most important line

```python
return sum(rw * g ** k for k, rw in enumerate(rs))
```

Rewards, each shrunk by how far away it is.

## Mental model to keep

### As a picture

A traveller with a purse: every step costs a coin, the goal pays a prize, and a coin promised further in the future is worth a little less than one in the hand.

### As a rule, without a picture

State, action, reward, next state. Policy picks actions. Return = sum of gamma^k times the reward k steps ahead. The agent's aim: the policy with the largest expected return.

## If you get confused, explore it by touch

Put coins on a table in a row: the first full, then each later reward with a bite taken out, bigger bites for later coins. The total of what is left is the return.

## Check yourself

1. Rewards 1, 2, 4 with discount 0.5. What is the return?
2. Every reward is 1, forever, with discount 0.9. What is the return?
3. What happens if the agent bumps into the wall?

### Answers

1. 1 + 1 + 1 = 3.
2. 1 / (1 - 0.9) = 10.
3. It stays where it is and still gets -1.

## Try next

- [Explore or exploit](02-explore-or-exploit.md)
