"""Flat Monte Carlo search with a configurable rollout (follow-up for the RQ2
hypothesis).

Same algorithm as make_mcts_policy in the objective's solvers.py, except that
the rollout length and the rollout policy (greedy or uniform random) can be
changed, and the rollouts are seeded so every game can be replayed.
Import only after OBJECTIVE is set (see mcts_rollouts.py).
"""
import os

import numpy as np
from numba import njit

import paths  # noqa: F401
from engine import apply_move_grid, get_empty_cells
from solvers import heuristic_eval

SIGN = 1.0 if os.environ.get("OBJECTIVE", "1") == "1" else -1.0


@njit(cache=True)
def seed_rollouts(seed):
    np.random.seed(seed)


@njit(cache=True)
def rollout(grid, max_steps, uniform):
    """Play up to max_steps moves from grid and return the heuristic of the last board.

    uniform=False: greedy on the heuristic (as in the benchmark).
    uniform=True: a uniformly random legal move.
    """
    g = grid.copy()
    steps = 0
    h, w = g.shape
    options = np.zeros((4, h, w), dtype=g.dtype)
    while steps < max_steps:
        count = 0
        best_v = -1.0e18
        best_i = -1
        for d in range(4):
            new_grid, gained, changed = apply_move_grid(g, d)
            if not changed:
                continue
            options[count] = new_grid
            if not uniform:
                v = heuristic_eval(new_grid)
                if v > best_v:
                    best_v = v
                    best_i = count
            count += 1
        if count == 0:
            break
        if uniform:
            best_i = np.random.randint(0, count)
        g = options[best_i].copy()
        cells = get_empty_cells(g)
        n = cells.shape[0]
        if n > 0:
            idx = np.random.randint(0, n)
            if np.random.random() < 0.9:
                g[cells[idx, 0], cells[idx, 1]] = 1
            else:
                g[cells[idx, 0], cells[idx, 1]] = 2
        steps += 1
    return heuristic_eval(g)


@njit(cache=True)
def move_total(new_grid, gained, iters, max_steps, uniform, sign):
    """Sum of rollout values for one candidate move (spawn first, then roll out)."""
    total = 0.0
    for it in range(iters):
        cells = get_empty_cells(new_grid)
        n = cells.shape[0]
        g = new_grid.copy()
        if n > 0:
            idx = np.random.randint(0, n)
            if np.random.random() < 0.9:
                g[cells[idx, 0], cells[idx, 1]] = 1
            else:
                g[cells[idx, 0], cells[idx, 1]] = 2
        total += sign * gained + rollout(g, max_steps, uniform)
    return total


def make_policy(iterations, max_steps, uniform):
    def policy(game):
        moves = game.legal_moves_with_results()
        if not moves:
            return None
        per_move = max(1, iterations // len(moves))
        scores = {}
        for d, new_grid, gained in moves:
            scores[d] = move_total(new_grid, gained, per_move, max_steps, uniform, SIGN) / per_move
        return max(scores, key=scores.get)
    return policy
