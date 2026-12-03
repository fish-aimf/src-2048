import math

import numpy as np
from numba import njit

from engine import apply_move_grid, get_empty_cells

WEIGHT_SETS = {
    "default": (270.0, 1.0, 0.1, 3.0, 1.0),
    "empty_only": (1.0, 0.0, 0.0, 0.0, 0.0),
    "no_empty": (0.0, 1.0, 0.1, 3.0, 1.0),
    "equal": (1.0, 1.0, 1.0, 1.0, 1.0),
}


@njit(cache=True)
def evaluate(grid, w, sign):
    h, wd = grid.shape
    empties = 0
    for r in range(h):
        for c in range(wd):
            if grid[r, c] == 0:
                empties += 1

    mono = 0.0
    for r in range(h):
        inc = 0.0
        dec = 0.0
        for c in range(wd - 1):
            diff = float(grid[r, c + 1]) - float(grid[r, c])
            if diff > 0:
                inc += diff
            else:
                dec += -diff
        mono -= min(inc, dec)
    for c in range(wd):
        inc = 0.0
        dec = 0.0
        for r in range(h - 1):
            diff = float(grid[r + 1, c]) - float(grid[r, c])
            if diff > 0:
                inc += diff
            else:
                dec += -diff
        mono -= min(inc, dec)

    smooth = 0.0
    for r in range(h):
        for c in range(wd - 1):
            if grid[r, c] != 0 and grid[r, c + 1] != 0:
                smooth -= abs(float(grid[r, c]) - float(grid[r, c + 1]))
    for r in range(h - 1):
        for c in range(wd):
            if grid[r, c] != 0 and grid[r + 1, c] != 0:
                smooth -= abs(float(grid[r, c]) - float(grid[r + 1, c]))

    m = 0
    for r in range(h):
        for c in range(wd):
            if grid[r, c] > m:
                m = grid[r, c]

    corner = 0.0
    if grid[0, 0] == m or grid[0, wd - 1] == m or grid[h - 1, 0] == m or grid[h - 1, wd - 1] == m:
        corner = float(m)

    return sign * (empties * w[0] + mono * w[1] + smooth * w[2] + corner * w[3] + float(m) * w[4])


@njit
def expectimax(grid, depth, is_player, w, sign):
    if depth == 0:
        return evaluate(grid, w, sign)

    if is_player:
        best = -1.0e18
        moved = False
        for d in range(4):
            new_grid, gained, changed = apply_move_grid(grid, d)
            if not changed:
                continue
            moved = True
            v = sign * gained + expectimax(new_grid, depth - 1, False, w, sign)
            if v > best:
                best = v
        if not moved:
            return evaluate(grid, w, sign)
        return best

    cells = get_empty_cells(grid)
    n = cells.shape[0]
    if n == 0:
        return evaluate(grid, w, sign)
    p = 1.0 / n
    total = 0.0
    for i in range(n):
        r = cells[i, 0]
        c = cells[i, 1]
        grid[r, c] = 1
        total += p * 0.9 * expectimax(grid, depth - 1, True, w, sign)
        grid[r, c] = 2
        total += p * 0.1 * expectimax(grid, depth - 1, True, w, sign)
        grid[r, c] = 0
    return total


def make_policy(depth, weights, objective):
    w = np.array(WEIGHT_SETS[weights], dtype=np.float64)
    sign = 1.0 if objective == 1 else -1.0

    def policy(game):
        moves = game.legal_moves_with_results()
        if not moves:
            return None
        best, best_val = None, -math.inf
        for d, new_grid, gained in moves:
            if depth == 1:
                v = evaluate(new_grid, w, sign)
            else:
                v = sign * gained + expectimax(new_grid, depth - 1, False, w, sign)
            if v > best_val:
                best_val, best = v, d
        return best

    return policy
