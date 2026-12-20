# Deep Q-network

- **Category**: Reinforcement learning
- **Graphs used**: none.
- **Prerequisites**: [Q-learning](05-q-learning.md), [Building networks in code](../13-neural-network-basics/07-building-networks-in-code.md)
- **Code file**: [07-deep-q-network.py](../code/20-reinforcement-learning/07-deep-q-network.py)

## The idea in plain words

When there are too many states for a table, such as every possible screen of a video game, a **deep Q-network**, DQN, uses a network that takes the state and outputs one score per action. It is trained like Q-learning, with the target as the label.

Two tricks keep it stable:

- **Replay memory:** store past moves and train on random batches from it, so consecutive, very similar moves are not learned all at once.
- **Target network:** a slowly updated copy of the network that computes the targets, so the target does not move every step.

Improvements:

- **Double DQN:** the main network picks the best next action, the target network scores it. This reduces overestimation.
- **Dueling DQN:** the network outputs a state value V and an advantage A for each action, and combines them.

## The example we will use

One move with reward **1**, discount **0.9**. In the next state:

- The main network's scores: **2, 5, 4.5**
- The target network's scores: **3, 3.5, 4**

## The equation, piece by piece

```
DQN target         = r + gamma * max of target network's scores
double DQN target  = r + gamma * target network's score of (main network's best action)
loss               = (network's score for the action taken - target)^2
dueling: Q = V + A - average of A
soft target update: target = (1 - tau) * target + tau * main
```

## The derivation

Why max overestimates: if the scores are noisy guesses, the max picks the one with the most upward noise, so it is biased upwards. Double DQN chooses with one set of guesses and scores with another, independent set, so the noise in the choice does not inflate the score.

Why dueling subtracts the average: V and A could otherwise trade any constant between them. Subtracting the average advantage pins it down.

## Walkthrough with numbers

### Replay memory

A memory of size 5, after 8 moves, holds the latest 5: **s3 to s7**. A random batch of 3: **s6, s7, s5**.

### Targets

- DQN: 1 + 0.9 times 4 = **4.6**
- Double DQN: the main network's best is action **1**, counting from 0, with score 5. The target network scores it 3.5: 1 + 3.15 = **4.15**.

If the network's score for the action taken was 4, the losses are **0.36** and **0.0225**.

### Dueling

V = 3, advantages 1, -0.5, 2.5, average 1. Q = **3, 1.5, 4.5**.

### Soft update

Target weight 1, main weight 2, tau 0.01: **1.01**.

### Atari

The original DQN took the last 4 frames, 84 by 84: **28224** numbers per state.

## The code

```python
rwd + g * Q_target_next.max()
rwd + g * Q_target_next[a_star]
V + A - A.mean()
```

In PyTorch, a network maps state to scores, `loss = F.mse_loss(q.gather(1, actions), targets)`, and the targets are computed with `torch.no_grad()` from the target network. Not run here.

## What the sighted picture shows

A diagram: game screens going into a stack of convolution layers, ending in one output per joystick action. A curve of game score rising over millions of frames.

## When it goes wrong

- **Unstable training** without replay or a target network.
- **Overestimated scores**, fixed by double DQN.
- **Very slow:** millions of moves.
- Only **discrete actions**; for continuous ones, see [Actor-critic family](09-actor-critic-family.md).

## The most important line

```python
rwd + g * Q_target_next[a_star]
```

The target, chosen by one network and scored by the other.

## Mental model to keep

### As a picture

A student revising from a shuffled pile of old practice questions (replay), checking answers against last month's answer sheet (target network) rather than one that changes every minute.

### As a rule, without a picture

Network outputs Q for each action. Target r + gamma max Q_target. Replay batches. Double: choose with main, score with target. Dueling: V + A - mean A.

## If you get confused, explore it by touch

Write moves on cards and drop them in a box. Learn from a handful pulled at random, not from the last few in order.

## Check yourself

1. Reward 0, gamma 0.99, target network's best score 10. DQN target?
2. V 5, advantages 1, -1, 0. What is Q for the first action?
3. Why use a target network?

### Answers

1. 9.9.
2. 5 + 1 - 0 = 6.
3. So the target does not shift every step as the main network learns.

## Try next

- [Policy gradient](08-policy-gradient.md)
