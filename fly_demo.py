"""Fly the learned policy and the greedy planner on a few random planar storeys (CPU, no private data).

Run:  python fly_demo.py                                   one floor plan at three prop densities, about one minute
      python fly_demo.py --all                             the nine storeys of seeds 2000 to 2002, about four minutes
      python fly_demo.py --seeds 2000 --levels low mid     chosen storeys

The storeys come from code and a seed (code/scripts/samedata_next3/dr_world.py, make_storey), not from a building model.
Only the validation seeds 2000 to 2002 are accepted. The test seeds were flown for the report and are not flown again
here. Each flight is compared with the recorded validation flight in expected/fly_demo.json. A flight can differ
on another version of PyTorch or on another processor, because one changed step changes the rest of the flight; the
script then prints "differs" and still exits with 0.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
HERE = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
sys.path.insert(0, str(HERE / "code" / "scripts" / "samedata_next3"))
SEEDS, LEVELS = (2000, 2001, 2002), ("low", "mid", "high")
ARM = "e2e_mask_mem_nr"                                 # the observation and the two mask rules of the selected policy


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seeds", type=int, nargs="+", default=[2001], choices=SEEDS)
    ap.add_argument("--levels", nargs="+", default=list(LEVELS), choices=LEVELS, help="prop density")
    ap.add_argument("--all", action="store_true", help="all three seeds at all three densities")
    args = ap.parse_args()
    if args.all:
        args.seeds, args.levels = list(SEEDS), list(LEVELS)
    import torch
    from stable_baselines3 import PPO
    import dr_nets                                      # noqa: F401  the policy file names its network classes
    import dr_policies as P
    import dr_world as W
    torch.set_num_threads(1)
    start = time.perf_counter()
    model = PPO.load(HERE / "checkpoints" / "flight" / "learned_policy.zip", device="cpu")
    known = json.loads((HERE / "expected" / "fly_demo.json").read_text(encoding="utf-8"))["flights"]
    print(f"{'storey':<12}{'planner':<10}{'viewed':>10}{'coverage':>10}{'path (m)':>10}{'refused':>9}{'time (s)':>10}"
          "  recorded flight")
    rows = []
    for level in args.levels:
        for seed in args.seeds:
            storey = W.make_storey(seed, level)
            for planner in ("learned", "greedy"):
                t = time.perf_counter()
                r = P.run_e2e(storey, model, None, True, arm=ARM) if planner == "learned" else P.run_greedy(storey)
                t = time.perf_counter() - t
                e = known[f"{planner}/{level}/{seed}"]
                same = all(r[k] == e[k] for k in ("columns_viewed", "columns_reachable", "path_m", "refused", "steps"))
                rows.append((planner, r["columns_viewed"] / r["columns_reachable"], r["path_m"], same))
                print(f"{level + ' ' + str(seed):<12}{planner:<10}{r['columns_viewed']:>6} /{r['columns_reachable']:>2}"
                      f"{rows[-1][1]:>10.3f}{r['path_m']:>10.2f}{r['refused']:>9}{t:>10.1f}  "
                      + ("same" if same else f"differs: {e['columns_viewed']} viewed, {e['path_m']} m"), flush=True)
    print()
    for planner in ("learned", "greedy"):
        sel = [r for r in rows if r[0] == planner]
        print(f"{planner}: mean coverage {sum(r[1] for r in sel) / len(sel):.3f}, mean path "
              f"{sum(r[2] for r in sel) / len(sel):.1f} m, {len(sel)} flights")
    print(f"{sum(r[3] for r in rows)} of {len(rows)} flights equal the recorded ones, "
          f"{time.perf_counter() - start:.0f} s in all")


if __name__ == "__main__":
    main()
