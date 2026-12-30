#!/usr/bin/env bash
# reproduce.sh -- CMP 728 reproduction kit: the one-command verification and the documented from-scratch pipeline.
# Written 2026-11-29 for work/out/cmp728/package/. Run from Git Bash on the project machine.
#
# Note for this copy: the script needs the private project folder, so it does not run here. It is kept because its
# full mode lists every step of the first-site study with all flags. The command for this package is reproduce.sh in
# the top folder. The script was written before the upper storey (Kat_2) was labelled. That storey was scored later
# with run_final_kat2.sh, and the report has both storeys.
#
#   bash scripts/cmp728/reproduce.sh [verify]              default; CPU only, about a minute; writes only a new folder
#                                                          work/out/cmp728/verify/repro_<timestamp>/
#   bash scripts/cmp728/reproduce.sh full                  print the complete pipeline, in order, every flag explicit
#   bash scripts/cmp728/reproduce.sh full --yes            run it; refused in a tree that already holds the frozen
#        [--from=N] [--reference=DIR]                      outputs (use a fresh copy); --from resumes at step N;
#                                                          --reference compares the new outputs with DIR's freeze lists
# Environment: PYTHON (default: python, the Anaconda 3.13 interpreter on the Git Bash PATH), BRUSH (the Brush v0.3.0
# binary; default brush_app on the PATH).
#
# verify
#   1. every work/out/cmp728/freeze/*.sha256 list with sha256sum -c. Expected: every line OK except ONE line of
#      step1_code.sha256, scripts/cmp728/twin_eval.py, which gained a path flag for the clean twins (protocol
#      Section 18). That failure is checked too: the original bytes kept at
#      work/out/cmp728/dev/twin_v2_build/orig_scripts/twin_eval.py must match the step-1 line, and the current file
#      the sha256 that Section 18 registered.
#   2. the sha256 that the protocol registered for every script, queue and record added or changed after freeze
#      step 1, the sha256 of the freeze lists themselves where the protocol gives one, and the files cited in
#      work/out/cmp728/package/env/seeds_and_configs.md (its sha256sum block).
#   3. the frozen scorer (score.py, sha256 29301e55...) re-run exactly as work/out/cmp728/run_final_kat1.sh runs it for
#      the Kat_1 final test with the user's labels: the registered runs (noise = primary, zero = sensitivity), the
#      registered secondary runs with the decision restricted to formwork / concrete, and the descriptive
#      twin-fidelity runs of the other three twin versions. The development-label runs on Kat_1 (devkat1_*) and
#      label_source_kat1.py are not part of the reported results and are not re-run.
#   4. scripts/cmp728/final_kat1_summary.py --out into the same folder (it re-derives the false-alarm shares from the
#      frozen predictions; the registered values it copies are read from work/out/cmp728/scores/).
#   5. every number of every re-run file compared with its counterpart work/out/cmp728/scores/final_kat1_*.json or
#      work/out/cmp728/analysis/final_kat1_summary.json (exact equality; written_at, environment and path fields
#      ignored), and each markdown summary byte for byte. One PASS or FAIL line per check; exit status 1 if any FAIL.
#   Nothing in work/out/cmp728/scores/, analysis/ or any other existing folder is written.
#
# full
#   Prints the pipeline from the code freeze through the simulator, the robot tours, the real crops, the features, the
#   heads, the VLM, the four twin versions, the development scoring, the blind labels and the Kat_1 final test. Each
#   step names what it needs: CPU, GPU, OLLAMA (qwen2.5vl:7b on the local Ollama), BRUSH, FFMPEG, HUMAN (the user's
#   blind labelling), and the private site data, which is not redistributable: [frames] the walk frames
#   work/frames/Kat_1d|Kat_2d; [sfm] the COLMAP models and cameras work/sfm/K2A_<fc>_gate_a/; [poses] the registered
#   R0 poses (work/out/q7/acc3/register/.../R0/poses.csv), the view table work/out/main_finding/views/views.json and
#   the W6 item list work/out/w6_columns/zoom/items.json; [bim] the BIM-derived plan files
#   work/out/q7/k2acc/register/sheet_k13.json, work/out/q7/acc3/s4r/plan_k3.json, work/out/q7/acc3/protocol/
#   declared_S4a.json; [phd] the PhD helpers scripts/syn_render.py, scripts/p0_common.py and the agent labels
#   work/out/demo_vlm/data/t3.json. GPU steps (DINOv2 features, twin renders, Brush) and Ollama answers are not
#   guaranteed to be bit-identical on another machine or driver; the CPU steps are deterministic.
set -u

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
cd "$ROOT" || exit 2
PY=${PYTHON:-python}
V=work/out/cmp728
export KMP_DUPLICATE_LIB_OK=TRUE PYTHONIOENCODING=utf-8

SCORE_SHA=29301e55d9a903122eeff262bf2786d60da9977230364d2c690ec3ff8a0bba8b
UL=$V/labels/user_kat1/user_labels_pass1.json
DL=$V/labels/dev_agent_labels.json
DLN=$V/labels/dev_agent_labels_nomixed.json
MAN=$V/real/crops_manifest.csv
TOURS=$V/real/tours_score.json
SIMSUM=$V/models/sim_summary.json

usage() {
  sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
}

pass() { echo "PASS  $*"; }
fail() { echo "FAIL  $*"; }

check_sha() {  # $1 expected sha256, $2 path, $3 where it is registered
  if [ ! -f "$2" ]; then fail "$2: missing (registered in $3)"; return; fi
  local got
  got=$(sha256sum "$2" | cut -c1-64)
  if [ "$got" = "$1" ]; then pass "$2: sha256 ${1:0:16}... as registered in $3"
  else fail "$2: sha256 ${got:0:16}..., but $3 registered ${1:0:16}..."; fi
}

# ===================================================================================================== verify mode
rescore() {  # $1 output name; the rest: the score.py arguments that differ between the runs (as in run_final_kat1.sh)
  local name=$1; shift
  CUDA_VISIBLE_DEVICES=-1 "$PY" -B scripts/cmp728/score.py "$@" --manifest $MAN --tours $TOURS --sim-summary $SIMSUM \
      --floors Kat_1 --out "$OUT/$name.json" > "$OUT/score_$name.log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then echo "ran   score.py $* --floors Kat_1 -> $name.json"
  else fail "score.py for $name: exit $rc (log $OUT/score_$name.log)"; fi
}

verify_body() {
  echo "CMP 728 reproduce.sh verify, $(date '+%F %T %z')"
  echo "project root : $ROOT"
  echo "output       : $OUT (new folder; scores/ and analysis/ are not written)"
  echo "python       : $(CUDA_VISIBLE_DEVICES=-1 "$PY" -B -c 'import sys, numpy; print(sys.executable, sys.version.split()[0], "numpy", numpy.__version__)' 2>&1)"
  echo "sha256sum    : $(sha256sum --version 2>/dev/null | head -n 1)"

  local REPRO=0
  if [ -f $V/REPRODUCTION_TREE ]; then
    REPRO=1
    echo "tree         : a reproduction tree made by 'full --yes' ($V/REPRODUCTION_TREE): its freeze lists were written by"
    echo "               that run, so no step-1 failure is expected and the hashes the protocol registered for outputs"
    echo "               under $V/ are skipped; the code hashes are still checked"
  fi

  echo
  echo "== 1. freeze records: every work/out/cmp728/freeze/*.sha256 =="
  local f name n_lines res n_ok failed expected n_exp
  for f in $V/freeze/*.sha256; do
    name=$(basename "$f")
    n_lines=$(grep -c '^[0-9a-f]\{64\} ' "$f")
    res=$(sha256sum -c "$f" 2>/dev/null)
    n_ok=$(printf '%s\n' "$res" | grep -c ': OK$')
    failed=$(printf '%s\n' "$res" | grep -v ': OK$' | sed -n 's/: FAILED.*$//p' | sort | tr '\n' ' ' | sed 's/ $//')
    expected=""; n_exp=0
    if [ "$name" = step1_code.sha256 ] && [ $REPRO -eq 0 ]; then expected="scripts/cmp728/twin_eval.py"; n_exp=1; fi
    if [ "$failed" = "$expected" ] && [ "$n_ok" -eq $((n_lines - n_exp)) ]; then
      if [ -n "$expected" ]; then
        pass "$name: $n_ok of $n_lines lines OK; the one failing line is the expected one, $expected"
      else
        pass "$name: $n_ok of $n_lines lines OK"
      fi
    else
      fail "$name: $n_ok of $n_lines lines OK; failed: ${failed:-none}; expected to fail: ${expected:-none}"
    fi
  done
  if [ $REPRO -eq 0 ]; then
    echo "      why step1_code fails on twin_eval.py (protocol Section 18): a path flag was added for the clean twins;"
    check_sha 8a34cffe25ff392823392495488c1c3f120f108471b8c8da7e0c58e0ac06a16d \
        $V/dev/twin_v2_build/orig_scripts/twin_eval.py "freeze/step1_code.sha256 (the original bytes, kept aside)"
  fi
  check_sha 3208e0f0dc6e0668920b1b88aa3e39bd83f39e5144fd1f578c5871d689f59a75 scripts/cmp728/twin_eval.py \
      "protocol Section 18 (the current file)"

  echo
  echo "== 2. sha256 registered in the protocol for files added or changed after freeze step 1 =="
  local h p sec
  while read -r h p sec; do
    [ -z "$h" ] && continue
    if [ $REPRO -eq 1 ] && [ "${p#work/out/cmp728/}" != "$p" ]; then
      echo "SKIP  $p: written anew by the reproduction run"
      continue
    fi
    check_sha "$h" "$p" "protocol $sec"
  done <<'REGISTERED'
31c4d5b540d10e543b25544e8396ec525da9e8199c39cb3c3a70dc51c7d3f187 work/out/cmp728/freeze/step1_code.sha256 Section 6
f647077ef98d71252f064a12f856591128e19785f01a54c28255f97039727704 work/out/cmp728/freeze/step3_models.sha256 Section 9
e80bbb018bc7f745da5979a3280a072178b5f62fd401b2d9690ddbcd367757a1 work/out/cmp728/freeze/step4_real.sha256 Section 9
f31b8ba543cd1e8d7fbb94bc9ecab46b9c31926fbc19c4b7dcfc422e749e42cb work/out/cmp728/freeze/step5_preds.sha256 Section 9
6f19e81e54e031646d554300a46a8bb2b704a8b7e686bc160a95d374117b59bb scripts/cmp728/tour_video.py Section 7
7b6ad4803afd68d38f964d989371d6fb27885de79b23b56e3a7eded8c851adea scripts/cmp728/tours_for_score.py Section 10
34ef45d3d1556d01305d3c598e642ab090fb20aecc4504c33e11ab1c5c19aabe work/out/cmp728/real/tours_score.json Section 10
8f733aa132a8414d14c9f7ce58d9e68d9b4e1c2e4e2b48ab66060f4c90eba24f scripts/cmp728/restrict_classes.py Section 11
96b282437e0b22811b88214ed1c15138e2b928233f478b49f640d5d596a67191 scripts/cmp728/robot_stats.py Section 13
a20d440c9c5576dae2771cf7095d1c0f8d0cfd779a409b06be6f2e8cbcc1df08 scripts/cmp728/twin_diag.py Section 18
d02dcfc73e7b1ba9441b757a5c165de3a9e84a0f3966e3e41c8277c8d6496786 scripts/cmp728/predict_twin.py Section 18
8309177db3d5c5a746bfb3cc87e9c3d7785bb4a4e054ae1b40c08fb110b61129 scripts/cmp728/twin_feature_gap.py Section 18
52d6bbbd58ca0ecaccb407ab0f16f64b1fa1fd80bf1cdab60f531e8b62a91c4a scripts/cmp728/twin_clean.py Section 18
6c7db4eabe92d7b2e5fd659374fad47d87262148f72183acfe3820615d81e9e7 scripts/cmp728/test_twin_clean.py Section 18
5033655236d1ee3155244020a52f8fca1cfddd6db904e75fded162029ce60e50 work/out/cmp728/run_twins_v2.sh Section 18
01d67329728cb809b4fbe0a9b506913a52070b16ead8548912c4a66d4317856d work/out/cmp728/run_twin_v2_eval.sh Section 18
66fda947bd73b7afc1eac708be8541b7032d4314f1eaceaadf411126a211be52 scripts/cmp728/twin_ablation.py Section 20
c1f0afc2bc6eeea56ce1ce64c33f0c5455fca533cd57d7ad01af10eb77b6fc56 scripts/cmp728/test_twin_ablation.py Section 20
9c15a3c1750b0968ec8befc9c28c2b553aeb8d1139d57062793ca0efe00013a3 work/out/cmp728/run_twins_v1f.sh Section 20
9d1492c2d51c0fc7a078ff9373525d1914d87aac71ca045f094fb5b9dacb2434 work/out/cmp728/run_twin_v1f_eval.sh Section 20
538ac5e846c12c77425b471c8b2475bbe6ed931ad0078be4c002438da4e588c3 scripts/cmp728/twin_compare.py Section 20
2ca80b1c6e356e1ff330e7bdc819119a0dc5697a3c3ca8df4cc724d2ed601698 scripts/cmp728/twin_ablation_rep.py Section 21
9481d6350f9f5a7d67b7adb4f977fc1e8168b0d9c07fd71c912c01603a0989c6 work/out/cmp728/run_twins_v1f_s2.sh Section 21
7415f545e0927730c465185789ad68e7fcb2f585c54a4ac83538bff8e7e8432f work/out/cmp728/run_twin_v1f_s2_eval.sh Section 21
f3232de2095f67e94d729af17e509dc6f9827b17f6e84778237ea8858b9b1181 work/out/cmp728/analysis/twin_compare.json Section 22
fb07288a3cf48393c7f2236ee9929ef14c2a939fd0c1c8a58fa98e01244455f1 scripts/cmp728/make_report.py Section 23
465f9eee9609664fe195d31f2f24e4eeb74978f340110db1b2f19b36e49223f2 scripts/cmp728/plot_results.py Section 23
cf6625f23bd49f862ab14158b73c3064e6f05533e9e55673d995d0a2bf8c0a63 work/out/cmp728/report/sabah_raporu.html Section 23
77d72988a3ca8de1249f10062c87bb697a27aa16ddf4db7ce12a885684f61998 work/out/cmp728/report/metin.json Section 23
31ac45bfefac40c796214bf8d6c7f5b471830a74bba9f9dc0685b565ec02e715 work/out/cmp728/run_final_kat1.sh Section 24
80f59b75401d69684b95abfb313f6d43d30f2b5679755576a737c8c26ca44ccc scripts/cmp728/final_kat1_summary.py Section 24
39c328febf912a42ac130c8e1d44fc644fee6755b677b3382b155d3a615e1b46 scripts/cmp728/label_source_kat1.py Section 24
REGISTERED

  local SC=$V/package/env/seeds_and_configs.md
  if [ -f "$SC" ] && [ $REPRO -eq 0 ]; then
    local sums n_s n_sok
    sums=$(sed -n '/^```sha256$/,/^```$/p' "$SC" | sed '1d;$d')
    n_s=$(printf '%s\n' "$sums" | grep -c '^[0-9a-f]\{64\}  ')
    n_sok=$(printf '%s\n' "$sums" | sha256sum -c 2>/dev/null | grep -c ': OK$')
    if [ "$n_s" -gt 0 ] && [ "$n_sok" -eq "$n_s" ]; then
      pass "$SC: all $n_s files it cites for the seeds and configurations still have the recorded sha256"
    else
      fail "$SC: $n_sok of $n_s cited files match their recorded sha256"
    fi
  else
    echo "SKIP  $SC: absent, or written for another tree"
  fi

  echo
  echo "== 3. the frozen scorer, re-run as run_final_kat1.sh runs it (Kat_1 final test, the user's labels) =="
  local sc v tw
  sc=$(sha256sum scripts/cmp728/score.py | cut -c1-64)
  if [ "$sc" != "$SCORE_SHA" ]; then
    fail "scripts/cmp728/score.py is not the frozen scorer (sha256 ${sc:0:16}...); nothing is re-scored"
  else
    for v in noise zero; do
      rescore final_kat1_$v --variant $v --preds-dir $V/preds/$v --labels $UL --twin-preds-dir $V/preds_twin/$v
      rescore final_kat1_restricted_$v --variant $v --preds-dir $V/preds_restricted/$v --labels $UL
      for tw in v2 v1f v1f_s2; do
        rescore final_kat1_twin_${tw}_$v --variant $v --preds-dir $V/preds/$v --labels $UL --twin-preds-dir $V/preds_twin_$tw/$v
      done
    done
    echo "      not re-run: devkat1_{noise,zero} and label_source_kat1 (development agent labels on Kat_1, not part of"
    echo "      the reported results)"
  fi

  echo
  echo "== 4. the descriptive summary (final_kat1_summary.py) =="
  if CUDA_VISIBLE_DEVICES=-1 "$PY" -B scripts/cmp728/final_kat1_summary.py --help 2>/dev/null | grep -q -- '--out'; then
    CUDA_VISIBLE_DEVICES=-1 "$PY" -B scripts/cmp728/final_kat1_summary.py --out "$OUT/final_kat1_summary.json" \
        > "$OUT/final_kat1_summary.log" 2>&1
    local rc=$?
    if [ $rc -eq 0 ]; then echo "ran   final_kat1_summary.py --out $OUT/final_kat1_summary.json"
    else fail "final_kat1_summary.py: exit $rc (log $OUT/final_kat1_summary.log)"; fi
  else
    echo "SKIP  final_kat1_summary.py has no --out option; not re-run"
  fi

  echo
  echo "== 5. every number compared with the stored results =="
  CUDA_VISIBLE_DEVICES=-1 "$PY" -B - "$OUT" "$V" <<'PYCOMPARE'
import json, math, sys
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path

out, v = Path(sys.argv[1]), Path(sys.argv[2])
IGNORED = {"written_at", "environment", "path"}  # time stamp, interpreter versions, file paths (their sha256 stay)
RECIPES = {f"final_kat1_{s}{x}" for x in ("noise", "zero") for s in ("", "restricted_", "twin_v2_", "twin_v1f_", "twin_v1f_s2_")}


def compare(a, b, where, st):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            if k in IGNORED:
                st["ignored"] += 1
            elif k not in a:
                st["diffs"].append(f"{where}.{k}: missing in the re-run")
            elif k not in b:
                st["diffs"].append(f"{where}.{k}: not in the stored file")
            else:
                compare(a[k], b[k], f"{where}.{k}", st)
    elif isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            st["diffs"].append(f"{where}: {len(a)} items in the re-run, {len(b)} stored")
        for i, (x, y) in enumerate(zip(a, b)):
            compare(x, y, f"{where}[{i}]", st)
    else:
        num = lambda z: isinstance(z, (int, float)) and not isinstance(z, bool)
        if num(a) and num(b):
            st["numbers"] += 1
            same = type(a) is type(b) and (a == b or (isinstance(a, float) and math.isnan(a) and math.isnan(b)))
            if not same:
                st["diffs"].append(f"{where}: {a!r} (re-run) vs {b!r} (stored)")
        else:
            st["other"] += 1
            if type(a) is not type(b) or a != b:
                st["diffs"].append(f"{where}: {str(a)[:60]!r} (re-run) vs {str(b)[:60]!r} (stored)")


def check(new, ref, md_new=None, md_ref=None):
    label = new.name
    if not new.is_file():
        print(f"FAIL  {label}: the re-run file does not exist")
        return None
    if not ref.is_file():
        print(f"FAIL  {label}: the stored file {ref.as_posix()} does not exist")
        return None
    st = {"numbers": 0, "other": 0, "ignored": 0, "diffs": []}
    a, b = json.loads(new.read_text(encoding="utf-8")), json.loads(ref.read_text(encoding="utf-8"))
    compare(a, b, "", st)
    md = ""
    if md_new is not None:
        if md_new.is_file() and md_ref.is_file() and md_new.read_bytes() == md_ref.read_bytes():
            md = "; markdown identical"
        else:
            st["diffs"].append(f"{md_new.name}: markdown differs or is missing")
    if st["diffs"]:
        print(f"FAIL  {label} vs {ref.as_posix()}: {len(st['diffs'])} differences; first: " + " | ".join(st["diffs"][:3]))
    else:
        print(f"PASS  {label} = {ref.as_posix()}: {st['numbers']} numbers and {st['other']} other values equal "
              f"({st['ignored']} time, environment and path fields ignored){md}")
    return a


docs = {}
# the ten final_kat1_*.json results by name; scores/ is not listed, so the held-back devkat1_* files are never touched
for name in sorted(RECIPES):
    ref = v / "scores" / f"{name}.json"
    docs[name] = check(out / f"{name}.json", ref, out / f"{name}.md", ref.with_suffix(".md"))
if (out / "final_kat1_summary.json").is_file():
    check(out / "final_kat1_summary.json", v / "analysis" / "final_kat1_summary.json")


def r3(x):
    return str(Decimal(repr(x)).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)) if isinstance(x, (int, float)) else "n/a"


print()
print("      re-run values (Kat_1, 50 columns, 150 crops per variant; one class present, so macro-F1 = concrete F1):")
for var in ("noise", "zero"):
    d, r = docs.get(f"final_kat1_{var}"), docs.get(f"final_kat1_restricted_{var}")
    if not d:
        continue
    cells = []
    for m in ("plain", "appearance", "clutter", "vlm_qwen25vl7b", "constant_concrete"):
        rec = d["models"].get(m, {})
        ci = rec.get("ci95") or [None, None]
        cells.append(f"{m} {r3(rec.get('macro_f1'))} [{r3(ci[0])}, {r3(ci[1])}]")
    print(f"      {var:5s} macro-F1: " + "; ".join(cells))
    h1, h2 = d["hypotheses"]["H1"], d["hypotheses"]["H2"]
    g = h1.get("gap_ci95_sim_fixed") or [None, None]
    print(f"      {var:5s} H1 {h1['verdict']} (gap {r3(h1.get('gap'))} [{r3(g[0])}, {r3(g[1])}]); H2 {h2['verdict']}")
    if r:
        cells = [f"{m} {r3(r['models'].get(m, {}).get('macro_f1'))}" for m in ("plain", "appearance", "clutter")]
        print(f"      {var:5s} restricted to formwork / concrete: " + "; ".join(cells))
PYCOMPARE
}

mode_verify() {
  command -v sha256sum > /dev/null || { echo "sha256sum not found: run this from Git Bash"; exit 2; }
  command -v "$PY" > /dev/null || { echo "python not found (set PYTHON)"; exit 2; }
  OUT=$V/verify/repro_$(date +%Y%m%dT%H%M%S)
  if [ -e "$OUT" ]; then echo "$OUT already exists; run again in a second"; exit 2; fi
  mkdir -p "$OUT" || exit 2
  verify_body 2>&1 | tee "$OUT/verify.log"
  local np nf ns
  np=$(grep -c '^PASS' "$OUT/verify.log")
  nf=$(grep -c '^FAIL' "$OUT/verify.log")
  ns=$(grep -c '^SKIP' "$OUT/verify.log")
  {
    echo
    if [ "$nf" -eq 0 ]; then echo "VERIFY PASSED: $np checks passed, 0 failed, $ns skipped. Log: $OUT/verify.log"
    else echo "VERIFY FAILED: $nf checks failed, $np passed, $ns skipped. Log: $OUT/verify.log"; fi
  } | tee -a "$OUT/verify.log"
  [ "$nf" -eq 0 ]
}

# ======================================================================================================= full mode
RUN=0; FROM=1; NSTEP=0; FLOG=""
stage() {
  if [ "$RUN" -eq 0 ]; then printf '\n=== %s ===\n' "$1"; else echo "=== $1"; fi
}
st() {  # st "<needs>" "<what>" "<command>"; tag HELD = printed only, HUMAN = checked, not run
  NSTEP=$((NSTEP + 1))
  local needs=$1 what=$2 cmd=$3 n
  n=$(printf '%02d' "$NSTEP")
  if [ "$RUN" -eq 0 ]; then
    printf '[%s] %s\n     needs: %s\n     $ %s\n' "$n" "$what" "$needs" "$cmd"
    return 0
  fi
  if [ "$NSTEP" -lt "$FROM" ]; then echo "[$n] skipped (--from=$FROM)"; return 0; fi
  case "$needs" in
    HELD*) echo "[$n] held back, not run: $what"; echo "step $n held $(date '+%F %T')" >> "$FLOG/stamps"; return 0 ;;
  esac
  echo "[$n] $what"
  echo "step $n begin $(date '+%F %T')" >> "$FLOG/stamps"
  ( eval "$cmd" ) > "$FLOG/step_$n.log" 2>&1
  local rc=$?
  echo "step $n exit=$rc $(date '+%F %T')" >> "$FLOG/stamps"
  if [ $rc -ne 0 ]; then
    echo "stopped at step $n (exit $rc); log: $FLOG/step_$n.log; resume with: bash scripts/cmp728/reproduce.sh full --yes --from=$n"
    exit 1
  fi
}

plan() {
  local B=${BRUSH:-brush_app}
  local W; W=$(cygpath -m "$ROOT" 2>/dev/null || printf '%s' "$ROOT")
  local CPU="CUDA_VISIBLE_DEVICES=-1"
  local FEAT="--device cuda --batch-size 64 --num-workers 8 --precision fp32"
  local BFLAGS="--total-steps 30000 --max-resolution 1280 --max-splats 3000000 --eval-split-every 20 --eval-every 30000 --eval-save-to-disk --export-every 30000"
  local OLL="--host http://127.0.0.1:11434"
  local LG=${FLOG:-work/out/cmp728/verify/full_<timestamp>}
  local v fc lab LF tw

  stage "A. environment and freeze step 1 (code)"
  st "CPU" "record the environment of this run" \
     "python -B scripts/cmp728/env_report.py --out-dir $V/package/env"
  st "CPU; [bim]" "freeze step 1: sha256 of the course code, CONTRACTS.md and the BIM column list, before any data" \
     "mkdir -p $V/freeze && sha256sum scripts/cmp728/{croprule,cut_real,dev_labels,domain_gap,features,gs_render,make_label_page,real_frames,robot,score,sim_dataset,sim_render,site_geom,test_gs_render,test_label_page,test_model,test_real_frames,test_robot,test_score,test_sim_render,test_tours,test_vlm_baseline,tours,train_head,twin_eval,twin_holdout,twin_prep,vlm_baseline}.py scripts/cmp728/CONTRACTS.md work/out/q7/k2acc/register/sheet_k13.json > $V/freeze/step1_code.sha256"
  st "CPU; [bim]" "floor geometry summary from the BIM (site/geometry.json and plan figures)" \
     "python -B scripts/cmp728/site_geom.py summary"
  st "CPU; [poses] [sfm] [bim]" "check the shared crop rule against the stored P0 windows" \
     "python -B scripts/cmp728/croprule.py check"

  stage "B. simulator (exact-label BIM renderer, three randomization arms)"
  st "CPU, 14 worker processes (about 27 min); [bim] [phd]" "30,000 pose-matched samples x 3 arms, seed 20261128, P0 view rule" \
     "python -B scripts/cmp728/sim_dataset.py --view-rule p0 --n 30000 --workers 14 --contact-sheets"
  st "CPU" "freeze step 2: the simulator datasets, before any training" \
     "( date '+# freeze step 2 (simulator datasets), written %F %T %z, before any training'; sha256sum $V/sim/poses.csv $V/sim/plain/manifest.csv $V/sim/appearance/manifest.csv $V/sim/clutter/manifest.csv $V/sim/dataset.json $V/sim/run_config.json ) > $V/freeze/step2_sim.sha256"

  stage "C. robot tours on the BIM, real test views and real crops"
  st "CPU; [bim] [poses]" "unicycle robot: A* + line of sight + pure pursuit; 3 tours per floor (tour seeds 0, 1, 2)" \
     "python -B scripts/cmp728/tours.py run --out $V/real --floors Kat_1,Kat_2 --tours 0,1,2"
  st "CPU; [frames] [sfm] [poses]" "cut the real crops (P0 rule), variants noise (primary) and zero (sensitivity)" \
     "python -B scripts/cmp728/cut_real.py"
  st "CPU" "tour statuses in the scorer's --tours format (format bridge only)" \
     "python -B scripts/cmp728/tours_for_score.py"
  st "CPU; [bim]" "kinematic compliance of the six logged tours" \
     "python -B scripts/cmp728/robot_stats.py"
  st "CPU; FFMPEG; [bim]" "plan-view video of tour 0 on Kat_1 (BIM geometry and robot state only)" \
     "python -B scripts/cmp728/tour_video.py --floor 1d --tour 0 --speedup 20"
  st "CPU; [phd]" "development labels from the PhD's agent labels (development only, never the course test)" \
     "python -B scripts/cmp728/dev_labels.py"

  stage "D. VLM baseline on the real crops (local Ollama; no other GPU job may run)"
  for v in noise zero; do
    st "OLLAMA (0.40.16, qwen2.5vl:7b digest 5ced39df...), GPU" "qwen2.5vl:7b zero-shot on the $v crops (temperature 0, seed 20261011)" \
       "python -B scripts/cmp728/vlm_baseline.py --manifest $MAN --variant $v $OLL --out-root $V --gpu-allow llama-server.exe"
  done
  st "CPU" "hash the VLM predictions before any scoring" \
     "( date '+# written %F %T %z, before any scoring'; sha256sum $V/preds/noise/vlm_qwen25vl7b_seed0.csv $V/preds/zero/vlm_qwen25vl7b_seed0.csv $V/vlm/run_noise.json $V/vlm/run_zero.json $V/vlm/calls.jsonl ) > $V/freeze/vlm_preds.sha256"

  stage "E. Gaussian-splatting twin v1 (Brush v0.3.0)"
  st "CPU; [frames]" "hold out every robot test frame and every frame within 1.0 s of it" \
     "$CPU python -B scripts/cmp728/twin_holdout.py"
  for fc in 1d 2d; do
    st "CPU; [sfm] [frames]" "Brush training set of $fc (COLMAP text, 600,000 points, seed 20261128)" \
       "$CPU python -B scripts/cmp728/twin_prep.py make --floor $fc --out $V/twin/data_$fc --holdout $V/twin/holdout_$fc.txt --max-points 600000"
    st "GPU; BRUSH (v0.3.0, sha256 37e46cbf...)" "train the $fc twin, 30,000 steps, seed 0" \
       "mkdir -p $V/twin/run_$fc && \"$B\" \"$W/$V/twin/data_$fc\" $BFLAGS --export-path \"$W/$V/twin/run_$fc\" --seed 0"
  done
  st "GPU; [frames] [sfm]" "render the v1 twins (default root work/out/cmp728/twin) at the real crop windows; frame PSNR, 20 dB gate" \
     "python -B scripts/cmp728/twin_eval.py run --step 30000"
  st "CPU" "gated v1 twin manifest (twin_clean.py writes it byte-identical to the original; it may not write inside twin/)" \
     "$CPU python -B scripts/cmp728/twin_clean.py gated --twin-root $V/twin --out $LG/twin_manifest_gated_v1.csv && cp $LG/twin_manifest_gated_v1.csv $V/twin/twin_manifest_gated.csv"
  for v in noise zero; do
    st "GPU" "DINOv2 features of the v1 twin crops ($v)" \
       "python -B scripts/cmp728/features.py --set twin_$v --list $V/twin/twin_manifest.csv --ids-col crop_id --path-col twin_crop_path --filter variant=$v $FEAT"
  done
  for v in noise zero; do
    st "OLLAMA, GPU" "VLM on the gated v1 twin crops ($v)" \
       "python -B scripts/cmp728/vlm_baseline.py --manifest $V/twin/twin_manifest_gated.csv --variant $v $OLL --out-root $V/twin_vlm --gpu-allow llama-server.exe"
  done
  st "CPU" "hash the twin VLM predictions and the twin features" \
     "( date '+# written %F %T %z, before any scoring'; sha256sum $V/twin/twin_manifest.csv $V/twin/twin_manifest_gated.csv $V/twin_vlm/preds/noise/vlm_qwen25vl7b_seed0.csv $V/twin_vlm/preds/zero/vlm_qwen25vl7b_seed0.csv $V/twin_vlm/vlm/run_noise.json $V/twin_vlm/vlm/run_zero.json $V/features/twin_noise.npz $V/features/twin_zero.npz ) > $V/freeze/twin_vlm_preds.sha256"

  stage "F. frozen DINOv2 ViT-S/14 features of the simulator and real crops"
  for v in sim_plain sim_appearance sim_clutter real_noise real_zero; do
    st "GPU (CUDA, fp32, TF32 off); DINOv2 weights in the local hub cache" "features of the set $v (CLS + mean patch, 768-d, input 392x518)" \
       "python -B scripts/cmp728/features.py --set $v $FEAT"
  done
  st "CPU" "freeze step 2b: the simulator and real features, before any training" \
     "( date '+# freeze step 2b (simulator features), written %F %T %z, before any training'; sha256sum $V/features/sim_plain.npz $V/features/sim_appearance.npz $V/features/sim_clutter.npz $V/features/real_noise.npz $V/features/real_zero.npz ) > $V/freeze/step2b_features.sha256"

  stage "G. MLP heads (CPU, deterministic), predictions and the prediction freeze"
  st "CPU" "train 3 arms x seeds 0, 1, 2 (MLP 768-256-3, AdamW, 20 epochs, best simulator-validation macro-F1)" \
     "$CPU python -B scripts/cmp728/train_head.py train-all"
  st "CPU" "freeze step 3: the heads, before any scoring" \
     "( date '+# freeze step 3 (training), written %F %T %z, before any scoring'; sha256sum $V/models/{appearance,clutter,plain}_seed{0,1,2}.pt $V/models/{appearance,clutter,plain}_seed{0,1,2}.json $V/models/sim_summary.json ) > $V/freeze/step3_models.sha256"
  st "CPU" "predictions on the real crops of both variants and the simulator cross-arm matrix" \
     "$CPU python -B scripts/cmp728/train_head.py predict-all"
  st "CPU" "the frozen heads on the gated v1 twin crops, then the twin VLM answers beside them" \
     "$CPU python -B scripts/cmp728/predict_twin.py --variant both --twin-root $V/twin --features-prefix twin --out-dir $V/preds_twin && cp $V/twin_vlm/preds/noise/vlm_qwen25vl7b_seed0.csv $V/preds_twin/noise/ && cp $V/twin_vlm/preds/zero/vlm_qwen25vl7b_seed0.csv $V/preds_twin/zero/"
  st "CPU" "freeze step 4: the real crops" \
     "( date '+# freeze step 4 (real crops), written %F %T %z, before any scoring'; sha256sum $V/real/crops_manifest.csv $V/real/selection.csv $V/real/tours.json $V/real/crops_flags.csv ) > $V/freeze/step4_real.sha256"
  st "CPU" "freeze step 5: every prediction, before any scoring" \
     "( date '+# freeze step 5 (all predictions), written %F %T %z, before any scoring'; sha256sum $V/preds/noise/* $V/preds/zero/* $V/preds_twin/noise/* $V/preds_twin/zero/* $V/preds_sim/matrix.json ) > $V/freeze/step5_preds.sha256"

  stage "H. development scoring on the PhD's agent labels (both floors pooled; never the course test) and analyses"
  for v in noise zero; do
    for lab in all nomixed; do
      if [ $lab = all ]; then LF=$DL; else LF=$DLN; fi
      st "CPU" "development score, $v crops, $lab columns" \
         "$CPU python -B scripts/cmp728/score.py --variant $v --manifest $MAN --preds-dir $V/preds/$v --labels $LF --tours $TOURS --sim-summary $SIMSUM --twin-preds-dir $V/preds_twin/$v --out $V/scores/dev_${v}_${lab}.json"
    done
  done
  st "CPU" "post hoc: the heads' decision restricted to formwork / concrete (from the frozen probabilities)" \
     "$CPU python -B scripts/cmp728/restrict_classes.py"
  for v in noise zero; do
    for lab in all nomixed; do
      if [ $lab = all ]; then LF=$DL; else LF=$DLN; fi
      st "CPU" "post hoc development score, restricted decision, $v crops, $lab columns" \
         "$CPU python -B scripts/cmp728/score.py --variant $v --manifest $MAN --preds-dir $V/preds_restricted/$v --labels $LF --tours $TOURS --sim-summary $SIMSUM --out $V/scores/posthoc_restricted_${v}_${lab}.json"
    done
  done
  st "CPU" "label-free sim-to-real domain gap per arm in DINOv2 space (exploratory)" \
     "$CPU python -B scripts/cmp728/domain_gap.py"
  st "GPU; [frames]" "why twin views pass or fail the PSNR gate (v1), with the matched-resolution renders" \
     "python -B scripts/cmp728/twin_diag.py --matched-res"
  st "CPU" "paired real-twin feature gap (v1)" \
     "$CPU python -B scripts/cmp728/twin_feature_gap.py"

  for tw in v2 v1f v1f_s2; do
    local R=$V/twin_$tw
    case $tw in
      v2) stage "I. clean twin v2: exact holdout, initial cloud re-triangulated from kept frames only"
          st "CPU; [sfm] [frames]" "exact holdout (integer hundredths of a second, +-1.00 s)" \
             "$CPU python -B scripts/cmp728/twin_clean.py holdout" ;;
      v1f) stage "J. ablation twin v1f: the original (leaky) cloud with the v2 filters, the v2 training frames" ;;
      v1f_s2) stage "K. replicate twin v1f_s2: v1f with the 600,000-point draw seed 20261129" ;;
    esac
    for fc in 1d 2d; do
      case $tw in
        v2) st "CPU; [sfm] [frames]" "v2 training set of $fc" "$CPU python -B scripts/cmp728/twin_clean.py prep --floor $fc"
            st "CPU; [frames]" "check the v2 training set of $fc against its prep.json" "$CPU python -B scripts/cmp728/twin_clean.py verify --floor $fc" ;;
        v1f) st "CPU; [sfm] [frames]" "v1f training set of $fc" "$CPU python -B scripts/cmp728/twin_ablation.py prep --floor $fc"
             st "CPU; [frames]" "check the v1f training set of $fc" "$CPU python -B scripts/cmp728/twin_ablation.py verify --floor $fc" ;;
        v1f_s2) st "CPU; [sfm] [frames]" "v1f_s2 training set of $fc (draw seed 20261129)" \
                   "$CPU python -B scripts/cmp728/twin_ablation_rep.py prep --floor $fc --seed 20261129 --root $R"
                st "CPU; [frames]" "check the v1f_s2 training set of $fc" "$CPU python -B scripts/cmp728/twin_ablation_rep.py verify --floor $fc --root $R" ;;
      esac
      st "GPU; BRUSH (v0.3.0)" "train the $tw twin of $fc with the v1 flags" \
         "mkdir -p $R/run_$fc && \"$B\" \"$W/$R/data_$fc\" $BFLAGS --export-path \"$W/$R/run_$fc\" --seed 0"
    done
    st "GPU; [frames] [sfm]" "render the $tw twins at the real crop windows; frame PSNR and the 20 dB gate" \
       "python -B scripts/cmp728/twin_eval.py run --twin-root $R"
    st "CPU" "gated $tw twin manifest" "$CPU python -B scripts/cmp728/twin_clean.py gated --twin-root $R"
    for v in noise zero; do
      st "GPU" "DINOv2 features of the $tw twin crops ($v)" \
         "python -B scripts/cmp728/features.py --set twin_${tw}_$v --list $R/twin_manifest.csv --ids-col crop_id --path-col twin_crop_path --filter variant=$v $FEAT"
    done
    st "CPU" "the frozen heads on the gated $tw twin crops" \
       "$CPU python -B scripts/cmp728/predict_twin.py --twin-root $R --features-prefix twin_$tw --out-dir $V/preds_twin_$tw"
    for v in noise zero; do
      st "OLLAMA, GPU" "VLM on the gated $tw twin crops ($v), copied beside the heads' predictions" \
         "python -B scripts/cmp728/vlm_baseline.py --manifest $R/twin_manifest_gated.csv --variant $v $OLL --out-root $V/twin_${tw}_vlm --gpu-allow llama-server.exe --gpu-allow ksdeui.exe && cp $V/twin_${tw}_vlm/preds/$v/vlm_qwen25vl7b_seed0.csv $V/preds_twin_$tw/$v/"
    done
    st "CPU" "hash every $tw twin prediction before any scoring" \
       "( date '+# twin $tw predictions, written %F %T %z, before any scoring'; sha256sum $R/twin_manifest.csv $R/twin_manifest_gated.csv $V/features/twin_${tw}_noise.npz $V/features/twin_${tw}_zero.npz $V/preds_twin_$tw/noise/* $V/preds_twin_$tw/zero/* $V/twin_${tw}_vlm/vlm/run_noise.json $V/twin_${tw}_vlm/vlm/run_zero.json ) > $V/freeze/twin_${tw}_preds.sha256"
    for v in noise zero; do
      for lab in all nomixed; do
        if [ $lab = all ]; then LF=$DL; else LF=$DLN; fi
        st "CPU" "development twin fidelity with the $tw twins, $v crops, $lab columns" \
           "$CPU python -B scripts/cmp728/score.py --variant $v --manifest $MAN --preds-dir $V/preds/$v --labels $LF --tours $TOURS --sim-summary $SIMSUM --twin-preds-dir $V/preds_twin_$tw/$v --out $V/scores/twin_${tw}_dev_${v}_${lab}.json"
      done
    done
    st "GPU; [frames]" "PSNR diagnosis of the $tw twins at matched resolution" \
       "python -B scripts/cmp728/twin_diag.py --twin-root $R --out $V/analysis/twin_${tw}_diag.json --matched-res"
    st "CPU" "paired real-twin feature gap of the $tw twins" \
       "$CPU python -B scripts/cmp728/twin_feature_gap.py --gated $R/twin_manifest_gated.csv --twin-features twin_${tw}_noise --out $V/analysis/twin_${tw}_feature_gap.json"
  done
  st "CPU" "v1 / v1f / v1f_s2 / v2 side by side with the registered draw-variation rule" \
     "$CPU python -B scripts/cmp728/twin_compare.py"

  stage "L. the user's blind labels and the Kat_1 final test (Kat_2 was scored later)"
  st "CPU" "the blind label page for Kat_1 (no prediction on it; Kat_2 stays blocked)" \
     "python -B scripts/cmp728/make_label_page.py --manifest $MAN --floors Kat_1 --out $V/labels/etiket_sayfasi_kat1.html --seed 0"
  st "HUMAN" "the user labels every Kat_1 column blind (python -B scripts/cmp728/serve_label_page.py --port 8780) and exports $UL" \
     "test -s $UL || { echo 'no user labels: label the page (or copy the published labels file) to $UL, then resume with --from'; exit 3; }"
  st "CPU" "hash the user's labels, the page and the script that served it, before any scoring with them" \
     "( date '+# user Kat_1 pass-1 labels, written %F %T %z, before any scoring with them'; sha256sum $UL $V/labels/etiket_sayfasi_kat1.html scripts/cmp728/serve_label_page.py ) > $V/freeze/user_labels_kat1.sha256"
  for v in noise zero; do
    st "CPU" "registered final test, $v crops (with the v1 twin-fidelity secondary)" \
       "$CPU python -B scripts/cmp728/score.py --variant $v --preds-dir $V/preds/$v --labels $UL --twin-preds-dir $V/preds_twin/$v --manifest $MAN --tours $TOURS --sim-summary $SIMSUM --floors Kat_1 --out $V/scores/final_kat1_$v.json"
    st "CPU" "registered secondary: decision restricted to formwork / concrete, $v crops" \
       "$CPU python -B scripts/cmp728/score.py --variant $v --preds-dir $V/preds_restricted/$v --labels $UL --manifest $MAN --tours $TOURS --sim-summary $SIMSUM --floors Kat_1 --out $V/scores/final_kat1_restricted_$v.json"
    for tw in v2 v1f v1f_s2; do
      st "CPU" "descriptive: twin fidelity of the $tw twins with the user's labels, $v crops" \
         "$CPU python -B scripts/cmp728/score.py --variant $v --preds-dir $V/preds/$v --labels $UL --twin-preds-dir $V/preds_twin_$tw/$v --manifest $MAN --tours $TOURS --sim-summary $SIMSUM --floors Kat_1 --out $V/scores/final_kat1_twin_${tw}_$v.json"
    done
    st "HELD (development agent labels on Kat_1; not among the reported results)" "development labels on Kat_1, $v crops" \
       "$CPU python -B scripts/cmp728/score.py --variant $v --preds-dir $V/preds/$v --labels $DL --twin-preds-dir $V/preds_twin/$v --manifest $MAN --tours $TOURS --sim-summary $SIMSUM --floors Kat_1 --out $V/scores/devkat1_$v.json"
  done
  st "CPU" "descriptive: false-alarm shares with intervals and the predicted classes of the false alarms" \
     "$CPU python -B scripts/cmp728/final_kat1_summary.py --out $V/analysis/final_kat1_summary.json"
  st "HELD (development agent labels; not part of the reported results)" "label-source comparison on Kat_1" \
     "$CPU python -B scripts/cmp728/label_source_kat1.py --out $V/analysis/label_source_kat1.json"

  stage "M. presentation and the final check"
  st "CPU" "chart of the development macro-F1 (report/sonuc_grafigi.png)" "python -B scripts/cmp728/plot_results.py"
  st "CPU" "the Turkish morning report page built from the result files (report/sabah_raporu.html)" "python -B scripts/cmp728/make_report.py"
  st "CPU" "re-score from the frozen predictions and compare every number" "bash scripts/cmp728/reproduce.sh verify"
}

mode_full() {
  if [ "$RUN" -eq 0 ]; then
    echo "CMP 728 full pipeline (dry run: nothing is executed). Run with --yes in a FRESH copy of the project that holds"
    echo "scripts/ and the private input data but no work/out/cmp728/ outputs. Every step: needs, purpose, command."
    echo "needs: CPU | GPU | OLLAMA | BRUSH | FFMPEG | HUMAN | HELD (printed, never run by --yes) and the private data"
    echo "[frames] [sfm] [poses] [bim] [phd] listed in the header of this script."
    plan
    echo
    echo "Not part of this list: the Kat_2 final test (made later with run_final_kat2.sh) and the"
    echo "context-masking experiment of protocol Section 26 (registered; neither frozen nor run when this kit was written)."
    return 0
  fi
  local ts; ts=$(date +%Y%m%dT%H%M%S)
  if [ "$FROM" -eq 1 ]; then
    if [ -e $V/freeze ] || [ -e $V/sim ] || [ -e $V/scores ]; then
      echo "refused: $V already holds pipeline outputs (freeze/, sim/ or scores/). The scripts write to fixed paths under"
      echo "$V, so a full run here would write over the frozen record. Copy scripts/ and the input data into a fresh"
      echo "folder (README, 'From-scratch reproduction') and run there."
      exit 2
    fi
    mkdir -p $V/verify || exit 2
    echo "fresh reproduction tree, started $(date '+%F %T %z')" > $V/REPRODUCTION_TREE
  elif [ ! -f $V/REPRODUCTION_TREE ]; then
    echo "refused: --from=$FROM needs a tree started by 'full --yes' ($V/REPRODUCTION_TREE is missing)"
    exit 2
  fi
  FLOG=$V/verify/full_$ts
  mkdir -p "$FLOG" || exit 2
  echo "full run, logs in $FLOG (one step_NN.log per step, stamps in $FLOG/stamps)"
  plan
  if [ -n "$REF" ]; then
    echo "=== comparison with the reference freeze lists in $REF"
    local f res n_ok n_all
    for f in "$REF"/$V/freeze/*.sha256; do
      res=$(sha256sum -c "$f" 2>/dev/null)
      n_ok=$(printf '%s\n' "$res" | grep -c ': OK$')
      n_all=$(grep -c '^[0-9a-f]\{64\} ' "$f")
      echo "$(basename "$f"): $n_ok of $n_all files byte-identical to the reference"
    done
    echo "(expected differences: index.json files and sidecars record the script versions and times of their run;"
    echo " GPU features, twin renders, Brush exports and Ollama answers may differ in the last bits on other hardware)"
  fi
}

# ============================================================================================================= main
MODE=verify; YES=0; REF=""
for a in "$@"; do
  case "$a" in
    verify|full) MODE=$a ;;
    --yes) YES=1 ;;
    --from=*) FROM=${a#--from=} ;;
    --reference=*) REF=${a#--reference=} ;;
    -h|--help|help) usage; exit 0 ;;
    *) echo "unknown argument: $a"; usage; exit 2 ;;
  esac
done
case "$FROM" in ''|*[!0-9]*) echo "--from needs a step number"; exit 2 ;; esac
if [ "$MODE" = verify ]; then
  if [ "$YES" -eq 1 ] || [ -n "$REF" ] || [ "$FROM" -ne 1 ]; then echo "--yes, --from and --reference belong to 'full'"; exit 2; fi
  mode_verify
  exit $?
fi
RUN=$YES
mode_full
