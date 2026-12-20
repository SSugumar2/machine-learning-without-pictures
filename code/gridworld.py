# Part of Machine Learning and Deep Learning Without Pictures by Sugumar S. MIT License; see CREDITS.md.
# A small map of rooms, shared by the reinforcement learning walkthroughs.
# Rooms are (row, column), counted from 1. Row 1 is the top.
# Goal at (1, 4): +10. Trap at (2, 4): -10. Wall at (2, 2). Every move costs -1.
ROWS, COLS = 3, 4
GOAL, TRAP, WALL = (1, 4), (2, 4), (2, 2)
ACTIONS = {"up": (-1, 0), "down": (1, 0), "left": (0, -1), "right": (0, 1)}
STATES = [(r, c) for r in range(1, ROWS + 1) for c in range(1, COLS + 1) if (r, c) != WALL]
END = {GOAL, TRAP}


def move(state, action):
    """Returns (next state, reward). Bumping into the wall or the edge means staying put."""
    dr, dc = ACTIONS[action]
    nr, nc = state[0] + dr, state[1] + dc
    nxt = (nr, nc) if 1 <= nr <= ROWS and 1 <= nc <= COLS and (nr, nc) != WALL else state
    if nxt == GOAL:
        return nxt, 10.0
    if nxt == TRAP:
        return nxt, -10.0
    return nxt, -1.0
