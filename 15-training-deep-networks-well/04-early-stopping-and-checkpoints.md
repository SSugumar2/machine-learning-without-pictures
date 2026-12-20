# Early stopping and checkpoints

- **Category**: Training deep networks well
- **Graphs used**: two loss curves, given step by step.
- **Prerequisites**: [L1, L2 and weight decay](01-l1-l2-and-weight-decay.md), [Splitting and cross-validation](../01-data-preparation/09-splitting-and-cross-validation.md)
- **Code file**: [04-early-stopping-and-checkpoints.py](../code/15-training-deep-networks-well/04-early-stopping-and-checkpoints.py)

## The idea in plain words

While training, watch the loss on **validation** data the network does not train on. It usually falls, then rises as the network starts to overfit. **Early stopping** stops training when the validation loss has not improved for a while, and keeps the weights from the best moment.

Saving those best weights is a **checkpoint**. Checkpoints also protect long training runs from crashes.

The waiting time is the **patience**: how many checks without improvement to allow before stopping.

## The example we will use

The shared network and data, trained without any penalty for 6000 steps, checking the validation loss every 250 steps. A separate **test set** of 1000 points gives the final, honest score.

## The equation, piece by piece

```
best = infinity
for each check:
    if validation loss < best: best = it, save the weights, waited = 0
    else: waited = waited + 1
    if waited >= patience: stop, and load the saved weights
```

## The graph, step by step

The validation loss, every 1000 steps: **0.803, 0.355, 0.501, 0.602, 0.689, 0.773 and 0.827**.

The training loss at the same steps: **0.779, 0.09, 0.058, 0.034, 0.017, 0.008 and 0.005**.

Shape in one sentence: the training loss slides steadily towards zero, while the validation loss drops quickly to a low point near the start and then climbs for the rest of the run, the two curves drawing further apart.

## The derivation

Why early stopping works like a penalty:

1. Gradient descent starting from small weights grows them gradually.
2. Stopping early keeps the weights from growing large.
3. For simple models, stopping after a certain number of steps has been shown to act much like an L2 penalty, with fewer steps corresponding to a larger lambda.

## Walkthrough with numbers

### The best moment

Checking every 250 steps, the lowest validation loss is at **step 500**, with **0.253**.

### Patience 4

The rule sees the best value at step 500, then four checks without improvement, and stops at **step 1500**, going back to the weights of step **500**. It saved 4500 steps of training.

### The test

- Final weights, after 6000 steps: test accuracy **0.838**, validation loss **0.827**.
- Checkpoint at step 500: test accuracy **0.876**, validation loss **0.253**.

The early checkpoint is better on new data, and was much cheaper.

## The code

```python
def stop_at(log, patience):
    best_loss, best_step, waited = float("inf"), 0, 0
    for s, a, b, c, d in log:
        if b < best_loss:
            best_loss, best_step, waited = b, s, 0
        else:
            waited += 1
            if waited >= patience:
                return s, best_step
    return log[-1][0], best_step
```

In Keras: `keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)` and `keras.callbacks.ModelCheckpoint`. In PyTorch: write the loop yourself and save with `torch.save(model.state_dict(), path)`, or use a training library's early-stopping callback.

## What the sighted picture shows

The two loss curves, with a vertical line at the lowest point of the validation curve marking the checkpoint, and a second vertical line a little later where patience ran out.

## When it goes wrong

- **Noisy validation loss.** Too little patience stops at a random dip. Too much wastes time.
- **Using the test set to stop.** Then the test score is no longer honest. Stop on a validation set, report on the test set.
- **Learning rate schedules.** A loss that flattens may drop again when the rate falls; allow enough patience.
- **Not restoring the best weights.** Stopping alone leaves the network a few checks past its best.

## The most important line

```python
if b < best_loss:
    best_loss, best_step, waited = b, s, 0
```

Remember the best moment, and how long ago it was.

## Mental model to keep

### As a picture

Baking bread while checking it through the oven window. It gets better and better, then starts to burn. You take a photo of it at its best, and when it has been getting worse for a few minutes, you take it out and serve the bread from the photo moment, thanks to a time machine called the checkpoint.

### As a rule, without a picture

Watch the validation loss. Save the weights whenever it improves. Stop after patience checks without improvement. Restore the best weights. Report on a separate test set.

## If you get confused, explore it by touch

Lay out a row of seven coins whose stack heights follow the validation loss. Run your hand along them: the lowest stack is the one to keep.

## Check yourself

1. Validation losses 1.0, 0.8, 0.9, 0.85, 0.95 with patience 2. When does training stop, and which check is kept?
2. Why not stop on the test set?
3. How is early stopping like L2?

### Answers

1. Counting the checks from 0, it stops at check 3 and keeps check 1, with 0.8.
2. The test score would then be chosen to look good, and stop being an honest estimate.
3. Both keep the weights from growing large.

## Try next

- [Data augmentation](05-data-augmentation.md)
