# Actor-critic family

- **Category**: Reinforcement learning
- **Graphs used**: none.
- **Prerequisites**: [Policy gradient](08-policy-gradient.md), [Monte Carlo and temporal difference learning](04-monte-carlo-and-temporal-difference-learning.md)
- **Code file**: [09-actor-critic-family.py](../code/20-reinforcement-learning/09-actor-critic-family.py)

## The idea in plain words

An **actor-critic** method has two parts:

- The **actor**: the policy, choosing actions.
- The **critic**: a value function, judging them.

Instead of waiting for whole-trip returns, the actor is scaled by the **advantage**, from the critic: how much better the step turned out than the critic expected. That is the TD error.

Members of the family:

- **A2C**, advantage actor-critic: exactly this, often with several copies of the world running at once.
- **PPO**, proximal policy optimisation: limits how far the policy can change in one update by **clipping** the ratio of new to old chances.
- **DDPG**: for continuous actions, such as a steering angle. The actor outputs the action directly, and is pushed in the direction that raises the critic's score.
- **SAC**, soft actor-critic: adds a reward for **entropy**, keeping the policy random enough to explore.

## The example we will use

A step with reward **1**, discount **0.9**. The critic values the current state at **2** and the next state at **3**.

## The equation, piece by piece

```
advantage A = r + gamma * V(next) - V(now)
critic: V(now) = V(now) + rate * A
actor: step = rate * A * slope of ln chance(action)
PPO objective = min( ratio * A,  clip(ratio, 1 - 0.2, 1 + 0.2) * A )
DDPG: actor slope = dQ/da * da/dweights
SAC soft value = sum of chance(a) * ( Q(a) - alpha * ln chance(a) )
```

## The derivation

Why the advantage can stand in for the return: in [Policy gradient](08-policy-gradient.md), any baseline that does not depend on the action can be subtracted. Use V(now) as the baseline: G - V(now). Then replace G by one real step plus the critic's guess, r + gamma V(next), as in TD learning.

Why PPO takes the min: when the advantage is positive, the objective stops growing once the ratio passes 1.2, so there is no gain from pushing further. When negative, it stops once the ratio falls below 0.8. But the min keeps the unclipped value when that is worse, so a bad change is always fully penalised.

## Walkthrough with numbers

### A2C

- Advantage: 1 + 2.7 - 2 = **1.7**. The step went better than expected.
- Critic update, rate 0.1: V(now) becomes **2.17**.
- Actor step, with slope of ln chance 0.5 and rate 0.1: **0.085**.

### PPO, clip 0.2

Advantage +1, ratios 0.7, 1 and 1.3: **0.7, 1, 1.2**. The gain stops at 1.2.

Advantage -1, same ratios: **-0.8, -1, -1.3**. At ratio 0.7 the clip limits it to -0.8; at 1.3 the full penalty -1.3 stands.

### DDPG

The actor gives action a = 0.5 times the state. The critic says Q = -(a - 2) squared + state, best at a = 2. For state 1: action **0.5**, slope of Q with respect to the action **3**, so the slope for the actor's weight is **3**: increase it, moving the action towards 2.

### SAC

Chances **0.7, 0.2, 0.1**, scores 1, 0.5, 0, alpha 0.2. Soft value: **0.9604**. The policy's entropy: **0.8018**.

## The code

```python
def ppo(ratio, A, eps=0.2):
    return min(ratio * A, max(min(ratio, 1 + eps), 1 - eps) * A)
```

In practice, libraries such as Stable-Baselines3 provide A2C, PPO, DDPG and SAC ready to use. Not run here.

## What the sighted picture shows

A diagram of two boxes, actor and critic, both reading the state; the actor sends an action to the world, the critic sends a judgement to the actor. Videos of simulated robots learning to walk.

## When it goes wrong

- **A bad critic** misleads the actor.
- **PPO's clip** too tight: slow; too loose: unstable.
- **DDPG** is sensitive to settings and overestimates; TD3 and SAC fix much of this.
- **SAC's alpha:** too large and the policy stays random.

## The most important line

```python
return min(ratio * A, max(min(ratio, 1 + eps), 1 - eps) * A)
```

Improve the policy, but not too far in one step.

## Mental model to keep

### As a picture

A performer and a coach. The performer acts; the coach says "better than I expected" or "worse". The performer adjusts, but PPO's coach says: never change your routine too much in one rehearsal.

### As a rule, without a picture

Advantage = r + gamma V(next) - V(now). Critic learns V by TD; actor steps by advantage times slope of ln chance. PPO clips the ratio to 0.8 to 1.2. DDPG for continuous actions. SAC adds entropy.

## If you get confused, explore it by touch

Throw a ball at a target while a friend tells you, after each throw, only whether it was better or worse than she expected. Adjust a little each time.

## Check yourself

1. Reward 0, gamma 0.9, V(next) 1, V(now) 1. What is the advantage?
2. PPO, ratio 1.5, advantage 2. What is the objective?
3. What does SAC's entropy term encourage?

### Answers

1. -0.1.
2. min(3, 2.4) = 2.4.
3. Keeping the policy random enough to keep exploring.

## Try next

- [Sound as numbers](../21-speech/01-sound-as-numbers.md)
