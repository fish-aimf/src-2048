import argparse
import csv
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
COLS = ["objective", "weights", "board", "depth", "seed", "score", "moves", "max_tile", "seconds"]

_Game = None
_make_policy = None


def init_worker():
    global _Game, _make_policy
    os.environ.setdefault("NUMBA_NUM_THREADS", "1")
    sys.path[:0] = [str(HERE.parent / "common"), str(HERE)]
    from engine import Game
    from weighted import make_policy
    _Game, _make_policy = Game, make_policy


def play(job):
    objective, weights, w, h, depth, seed, _ = job
    policy = _make_policy(depth, weights, objective)
    game = _Game(width=w, height=h, seed=seed)
    t0 = time.time()
    moves = 0
    while not game.is_over():
        d = policy(game)
        if d is None:
            break
        game.step(d)
        moves += 1
    return {"objective": objective, "weights": weights, "board": f"{w}x{h}", "depth": depth, "seed": seed,
            "score": game.score, "moves": moves, "max_tile": game.max_tile_value(),
            "seconds": round(time.time() - t0, 3)}


def parse_plan(text):
    plan = []
    for part in text.split(";"):
        board, depths, games = part.split(":")
        lo, hi = map(int, depths.split("-"))
        plan.append((board, range(lo, hi + 1), int(games)))
    return plan


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--objectives", default="1,2")
    ap.add_argument("--weights", default="empty_only,no_empty,equal")
    ap.add_argument("--plan", default="3x3:1-7:5000;3x4:1-6:5000;4x4:1-6:2000")
    ap.add_argument("--check", default="3x3:1-5:200;3x4:1-5:200")
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", default=str(REPO / "data" / "followup" / "heuristic_weights.csv"))
    a = ap.parse_args()

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        with open(out, newline="") as f:
            done = {(int(r["objective"]), r["weights"], r["board"], int(r["depth"]), int(r["seed"]))
                    for r in csv.DictReader(f)}
    else:
        with open(out, "w", newline="") as f:
            csv.DictWriter(f, fieldnames=COLS).writeheader()

    tasks = []
    objectives = [int(o) for o in a.objectives.split(",")]
    for weights, plan in [("default", parse_plan(a.check))] + [(w, parse_plan(a.plan)) for w in a.weights.split(",")]:
        for board, depths, games in plan:
            w, h = map(int, board.split("x"))
            for obj in objectives:
                for depth in depths:
                    for seed in range(games):
                        if (obj, weights, board, depth, seed) not in done:
                            tasks.append((obj, weights, w, h, depth, seed, games))
    tasks.sort(key=lambda t: (t[5] / t[6], -t[2] * t[3], -t[4]))

    print(f"{len(tasks)} games to play on {a.workers} workers -> {out}", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=init_worker) as pool:
        for i, row in enumerate(pool.imap_unordered(play, tasks, chunksize=4), 1):
            with open(out, "a", newline="") as f:
                csv.DictWriter(f, fieldnames=COLS).writerow(row)
            if i % 200 == 0 or i == len(tasks):
                el = time.time() - t0
                print(f"[{i}/{len(tasks)}] {el / 3600:.2f} h elapsed, about {el / i * (len(tasks) - i) / 3600:.1f} h left",
                      flush=True)


if __name__ == "__main__":
    main()
