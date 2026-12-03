"""Do paired search depths pick the same move? (follow-up for RQ3)

Plays seeded games with one "driver" solver and, at every position it reaches,
asks greedy (depth 1) and expectimax / minimax at depths 2..D which move they
would choose. If depth pairing comes from the extra spawn layer rarely changing
the decision, then d1/d2, d3/d4, d5/d6 should agree far more often than
d2/d3, d4/d5.

One CSV per objective and board. Each finished game is written in one go, so
stopping and re-running just carries on from the next unfinished seed.

    python src/followup/decision_agreement.py --objective 1 --boards 3x3,4x4 --games 100
"""
import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]

_policies = None
_driver = None
_Game = None


def init_worker(objective, max_depth, driver, priority):
    global _policies, _driver, _Game
    os.environ["OBJECTIVE"] = objective
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    sys.path.insert(0, str(HERE.parent / "run"))
    import paths  # noqa: F401
    import solvers
    from engine import Game
    from core import apply_power_saving
    apply_power_saving(priority)

    _Game = Game
    _policies = {"E1": solvers.greedy_policy, "M1": solvers.greedy_policy}
    for d in range(2, max_depth + 1):
        _policies[f"E{d}"] = solvers.make_expectimax_policy(d)
        _policies[f"M{d}"] = solvers.make_minimax_policy(d)
    family, depth = driver.split("_")
    _driver = f"{'E' if family == 'expectimax' else 'M'}{depth}"
    if _driver not in _policies:
        _policies[_driver] = (solvers.make_expectimax_policy(int(depth)) if family == "expectimax"
                              else solvers.make_minimax_policy(int(depth)))


def play(job):
    w, h, seed, every = job
    game = _Game(width=w, height=h, seed=seed)
    rows = []
    move = 0
    t0 = time.time()
    while not game.is_over():
        legal = len(game.legal_moves())
        if move % every == 0 and legal >= 2:
            row = {"seed": seed, "move": move, "empty": int((game.grid == 0).sum()), "legal": legal}
            for name, pol in _policies.items():
                row[name] = pol(game)
            rows.append(row)
            d = row[_driver]
        else:
            d = _policies[_driver](game)
        if d is None:
            break
        game.step(d)
        move += 1
    return w, h, seed, rows, game.score, time.time() - t0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", choices=["1", "2"], required=True)
    ap.add_argument("--boards", default="3x3,4x4")
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--max_depth", type=int, default=6)
    ap.add_argument("--driver", default="expectimax_3", help="solver whose games supply the positions")
    ap.add_argument("--every", type=int, default=1, help="only test every n-th position (long games)")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--priority", default="idle")
    ap.add_argument("--out_dir", default=str(REPO / "data" / "followup"))
    a = ap.parse_args()

    out_dir = Path(a.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cols = ["seed", "move", "empty", "legal"] + [f"{f}{d}" for f in "EM" for d in range(1, a.max_depth + 1)]

    jobs, files = [], {}
    for b in a.boards.split(","):
        w, h = map(int, b.split("x"))
        path = out_dir / f"agreement_obj{a.objective}_{b}.csv"
        files[(w, h)] = path
        done = set()
        if path.exists():
            with open(path, newline="") as f:
                done = {int(r["seed"]) for r in csv.DictReader(f)}
        else:
            with open(path, "w", newline="") as f:
                csv.DictWriter(f, fieldnames=cols).writeheader()
        jobs += [(w, h, s, a.every) for s in range(a.games) if s not in done]
    jobs.sort(key=lambda j: (j[2], j[0] * j[1]))  # seed by seed, so a partial run stays balanced

    print(f"objective {a.objective}: {len(jobs)} games to play, depths 1-{a.max_depth}, "
          f"driver {a.driver}, {a.workers} workers")
    t0 = time.time()
    with Pool(a.workers, initializer=init_worker,
              initargs=(a.objective, a.max_depth, a.driver, a.priority)) as pool:
        for i, (w, h, seed, rows, score, secs) in enumerate(pool.imap_unordered(play, jobs), 1):
            with open(files[(w, h)], "a", newline="") as f:
                wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
                for r in rows:
                    wr.writerow(r)
            el = time.time() - t0
            print(f"[{i}/{len(jobs)}] {w}x{h} seed {seed}: {len(rows)} positions, score {score}, "
                  f"{secs:.0f}s  (elapsed {el / 3600:.2f} h, ~{el / i * (len(jobs) - i) / 3600:.1f} h left)",
                  flush=True)


if __name__ == "__main__":
    main()
