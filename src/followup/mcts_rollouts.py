"""Does the rollout explain why Monte Carlo search is poor at minimising? (follow-up
for RQ2)

Plays seeded games of flat Monte Carlo search (default 300 rollouts per move)
for every combination of rollout length and rollout policy (greedy or uniform
random). Length 40 with greedy rollouts is the setting used in the benchmark.

Results go to one CSV per objective. Jobs run seed by seed across all
settings, so a run stopped early still has the same seeds for every setting;
re-running skips finished games.

    python src/followup/mcts_rollouts.py --objective 2 --boards 3x3,4x4 --games 500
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
COLS = ["board", "iterations", "rollout", "max_steps", "seed", "score", "moves", "max_tile", "seconds"]

_Game = None
_make_policy = None
_seed = None


def init_worker(objective, priority):
    global _Game, _make_policy, _seed
    os.environ["OBJECTIVE"] = objective
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    sys.path[:0] = [str(HERE), str(HERE.parent / "run")]
    import rollout_variants
    from engine import Game
    from core import apply_power_saving
    apply_power_saving(priority)
    _Game, _make_policy, _seed = Game, rollout_variants.make_policy, rollout_variants.seed_rollouts


def play(job):
    w, h, iters, kind, steps, seed = job
    _seed(seed)
    policy = _make_policy(iters, steps, kind == "uniform")
    game = _Game(width=w, height=h, seed=seed)
    t0 = time.time()
    moves = 0
    while not game.is_over():
        d = policy(game)
        if d is None:
            break
        game.step(d)
        moves += 1
    return {"board": f"{w}x{h}", "iterations": iters, "rollout": kind, "max_steps": steps, "seed": seed,
            "score": game.score, "moves": moves, "max_tile": game.max_tile_value(),
            "seconds": round(time.time() - t0, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objective", choices=["1", "2"], default="2")
    ap.add_argument("--boards", default="3x3,4x4")
    ap.add_argument("--games", type=int, default=500)
    ap.add_argument("--iterations", type=int, default=300)
    ap.add_argument("--lengths", default="5,10,20,40,80")
    ap.add_argument("--rollouts", default="greedy,uniform")
    ap.add_argument("--workers", type=int, default=3)
    ap.add_argument("--priority", default="idle")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    out = Path(a.out or REPO / "data" / "followup" / f"mcts_rollouts_obj{a.objective}.csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, newline="") as f:
            done = {(r["board"], int(r["iterations"]), r["rollout"], int(r["max_steps"]), int(r["seed"]))
                    for r in csv.DictReader(f)}
    else:
        with open(out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=COLS).writeheader()

    jobs = []
    for seed in range(a.games):
        for b in a.boards.split(","):
            w, h = map(int, b.split("x"))
            for kind in a.rollouts.split(","):
                for steps in map(int, a.lengths.split(",")):
                    if (b, a.iterations, kind, steps, seed) not in done:
                        jobs.append((w, h, a.iterations, kind, steps, seed))

    print(f"objective {a.objective}: {len(jobs)} games to play with {a.workers} workers -> {out}")
    t0 = time.time()
    with Pool(a.workers, initializer=init_worker, initargs=(a.objective, a.priority)) as pool:
        for i, row in enumerate(pool.imap(play, jobs), 1):
            with open(out, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=COLS).writerow(row)
            if i % 20 == 0 or i == len(jobs):
                el = time.time() - t0
                print(f"[{i}/{len(jobs)}] last: {row['board']} {row['rollout']} len {row['max_steps']} "
                      f"seed {row['seed']} score {row['score']}  (elapsed {el / 3600:.2f} h, "
                      f"~{el / i * (len(jobs) - i) / 3600:.1f} h left)", flush=True)


if __name__ == "__main__":
    main()
