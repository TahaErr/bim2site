"""label_source_kat1.py -- CMP 728: the development agent labels against the user's labels on Kat_1 (Section 24, D42 c3).

POST HOC, DESCRIPTIVE. Not part of the reported results. The numbers describe labels that a language model made
for the doctoral work, so the user was not to see them before a later blind labelling. Kat_1
only; nothing on Kat_2 is read into the result.
For the 50 Kat_1 columns of the user's pass-1 file it counts the agent label of each column (five values, or none),
the agreement share, and the same restricted to the columns the frozen scorer scored (final_kat1_noise.json).
Both label files are read with score.py's own reader.

    python -B scripts/cmp728/label_source_kat1.py --out work/out/cmp728/analysis/label_source_kat1.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import score as S  # noqa: E402

P = ROOT / "work" / "out" / "cmp728"
UL = P / "labels" / "user_kat1" / "user_labels_pass1.json"
DL = P / "labels" / "dev_agent_labels.json"
SCORED = P / "scores" / "final_kat1_noise.json"


def sha(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tally(keys, user, agent) -> dict:
    counts = Counter(agent.get(k, "no_agent_label") for k in keys)
    agree = sum(agent.get(k) == user[k] for k in keys)
    return {"n_columns": len(keys), "agent_label_counts": dict(sorted(counts.items())),
            "agreement": agree, "agreement_share": agree / len(keys) if keys else None}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Agent labels against the user's labels on Kat_1 (D42 c3).")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    user = S.read_labels(UL, 1)
    agent = S.read_labels(DL, 1)
    if not agent.development_only:
        raise SystemExit(f"{DL}: expected the development agent labels")
    u = {k: v for k, v in user.by_column.items() if k[0] == "Kat_1"}
    a = {k: v for k, v in agent.by_column.items() if k[0] == "Kat_1"}
    scored_doc = json.loads(SCORED.read_text(encoding="utf-8"))
    scored = sorted((f, c) for f, c, _ in scored_doc["data"]["scored_column_table"] if f == "Kat_1")
    result = {
        "what": "POST HOC, DESCRIPTIVE (protocol Section 24, D42 c3). Not to be shown to the user before "
                "a later blind labelling.",
        "show_to_user": False,
        "user_labels": {"path": UL.relative_to(ROOT).as_posix(), "sha256": sha(UL),
                        "label_counts": dict(Counter(u.values()))},
        "agent_labels": {"path": DL.relative_to(ROOT).as_posix(), "sha256": sha(DL), "labeler": agent.labeler},
        "all_user_columns": tally(sorted(u), u, a),
        "scored_columns": tally([k for k in scored if k in u], u, a),
        "agent_columns_not_in_user_file": len(set(a) - set(u)),
        "script_sha256": sha(Path(__file__)),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix(out.suffix + ".tmp")
    tmp.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, out)
    print("wrote", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
