"""Real test of the first-round models on the second site's 11 Nov 2026 visit (chosen by the user
on 18 Dec 2026, with 600 crops). Claude never opens a frame or a crop of this test; only the user labels it.

  detect   site_final column boxes (conf 0.1, imgsz 1280, as the November session) on every frame of the 7 clips
  select   600 frames evenly spaced in time (clip, then time) among the frames with a box of conf >= 0.5 and
           height >= 300 px (the November crop rule), at least 3 s apart within a clip, the 600 November demo-train
           frames left out; storey 3 gets min(200, its frames), storeys 2 and 1 share the rest; the frame's most
           confident such box; then a seeded shuffle (seed 0) gives the codes T0001..T0600
  crops    the P0 window of the box (cmp728/croprule.window_of with the box as the item, the sim crops' rule),
           clipped to the frame and written as JPEG q95 like arm_train's crops
  predict  p(kalipta) of the 10 first-round models of one family (dino, jepa or vlm; seed 0, 1,003 frames) on
           every crop; no label is read
  page     the user's labelling page at http://127.0.0.1:8795 (dokulmus, kalipta, belirsiz, hatali) -> answers.jsonl
  score    after all 600 answers: accuracy, balanced accuracy, recall per class, per storey; threshold 0.5 on
           p(kalipta); only dokulmus and kalipta answers are scored

  python -B scripts/samedata/realtest.py detect|select|crops|page|score
  python -B scripts/samedata/realtest.py predict --family dino|vlm     (jepa: python -I -B)
Outputs in work/out/samedata/realtest/ are never overwritten.
"""
import argparse
import json
import math
import os
import random
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))

FRAMES = os.path.join(REPO, "work", "frames")
CLIPS = ("S2K1a", "S2K1t", "S2K1w", "S2K2t", "S2K2w", "S2K3t", "S2K3w")
OUT = os.environ.get("REALTEST_OUT") or os.path.join(REPO, "work", "out", "samedata", "realtest")
# REALTEST_OUT: a BIM test folder (realtest_loc.py select, bim_s<storey>) for predict, page and score
DEMO = os.path.join(REPO, "work", "out", "saha2", "crops", "select.json")
WEIGHTS = os.path.join(REPO, "work", "runs", "site_final", "weights", "best.pt")
CONF, IMGSZ = 0.1, 1280
MIN_CONF, MIN_H, PER_STOREY, SEED, MIN_GAP = 0.5, 300, 200, 0, 3.0
JPEG_QUALITY, PLAN, MODEL = 95, "pool1213", "seed0_f1003"
LABELS = ("dokulmus", "kalipta", "filiz", "belirsiz", "hatali")   # filiz added 18 Dec (three classes)
HEAD_SUFFIX = os.environ.get("REALTEST_HEAD_SUFFIX", "")   # "_elem": the element-only heads (realtest_elem.py)
PORT, THRESH = 8795, 0.5


def storey_of(name: str) -> int:
    return int(name[3])


def tsec(name: str) -> float:
    return float(name.rsplit("_t", 1)[1][:-5])


def sha1(path: str) -> str:
    import hashlib
    return hashlib.sha1(open(path, "rb").read()).hexdigest()


def load(name: str):
    return json.load(open(os.path.join(OUT, name), encoding="utf-8"))


def write_new(name: str, obj) -> str:
    path = os.path.join(OUT, name)
    os.makedirs(OUT, exist_ok=True)
    with open(path, "xb") as fh:
        fh.write((json.dumps(obj, indent=1, ensure_ascii=False) + "\n").encode("utf-8"))
    return path


def cmd_detect() -> None:
    from ultralytics import YOLO
    if os.path.exists(os.path.join(OUT, "det.json")):
        raise SystemExit("det.json exists")
    yolo, det, t0 = YOLO(WEIGHTS), {}, time.time()
    for clip in CLIPS:
        names = sorted(n for n in os.listdir(os.path.join(FRAMES, clip)) if n.endswith(".jpg"))
        for s in range(0, len(names), 32):
            chunk = names[s:s + 32]
            res = yolo.predict([os.path.join(FRAMES, clip, n) for n in chunk], imgsz=IMGSZ, conf=CONF, device=0,
                               verbose=False)
            for n, r in zip(chunk, res):
                det[n] = [[round(v, 1) for v in b] + [round(float(c), 3)]
                          for b, c in zip(r.boxes.xyxy.tolist(), r.boxes.conf.tolist())]
        print(f"{clip}: {len(names)} frames, {time.time() - t0:.0f} s", flush=True)
    path = write_new("det.json", {"what": "site_final column boxes on every frame of the 11 Nov clips",
                                  "weights_sha1": sha1(WEIGHTS), "conf": CONF, "imgsz": IMGSZ,
                                  "made": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "det": det})
    print(f"detect: {len(det)} frames, {sum(len(b) for b in det.values())} boxes, {time.time() - t0:.0f} s, {path}")


def cmd_select() -> None:
    det = load("det.json")["det"]
    demo = {v["frame"] for v in json.load(open(DEMO, encoding="utf-8"))["crops"].values()}
    picks, counts, thin = [], {}, {}
    for storey in (1, 2, 3):
        cand = []
        for n, boxes in det.items():
            if storey_of(n) != storey or n in demo:
                continue
            good = [b for b in boxes if b[4] >= MIN_CONF and (b[3] - b[1]) >= MIN_H]
            if good:
                cand.append((n, max(good, key=lambda b: b[4])))
        cand.sort(key=lambda x: (x[0].split("_")[0], tsec(x[0])))
        kept = []
        for c in cand:   # at least MIN_GAP s after the last kept frame of the same clip
            if not kept or kept[-1][0].split("_")[0] != c[0].split("_")[0] or tsec(c[0]) - tsec(kept[-1][0]) >= MIN_GAP:
                kept.append(c)
        counts[storey], thin[storey] = len(cand), kept
    quota = {3: min(PER_STOREY, len(thin[3]))}
    quota[2] = (3 * PER_STOREY - quota[3]) // 2
    quota[1] = 3 * PER_STOREY - quota[3] - quota[2]
    for storey in (1, 2, 3):
        kept, k = thin[storey], quota[storey]
        if len(kept) < k:
            raise SystemExit(f"storey {storey}: only {len(kept)} frames {MIN_GAP} s apart")
        idx = [min(len(kept) - 1, int(round((j + 0.5) * len(kept) / k - 0.5))) for j in range(k)]
        picks += [{"storey": storey, "clip": kept[i][0].split("_")[0], "frame": kept[i][0], "box": kept[i][1]}
                  for i in idx]
    random.Random(SEED).shuffle(picks)
    crops = {f"T{i + 1:04d}": p for i, p in enumerate(picks)}
    path = write_new("select.json", {"what": "600 test frames, one column box each", "seed": SEED,
                                     "min_gap_s": MIN_GAP, "quota": quota,
                                     "candidates": counts, "demo_frames_left_out": len(demo), "crops": crops})
    print(f"select: {len(crops)} crops; candidate frames per storey {counts}; {path}")


def cmd_crops() -> None:
    import cv2
    sys.path.insert(0, os.path.join(os.path.dirname(HERE), "cmp728"))
    import croprule as CR
    sel = load("select.json")["crops"]
    if os.path.exists(os.path.join(OUT, "rows.json")):
        raise SystemExit("rows.json exists")
    d = os.path.join(OUT, "crops")
    os.makedirs(d, exist_ok=True)
    rows = []
    for code, v in sel.items():
        img = cv2.imread(os.path.join(FRAMES, v["clip"], v["frame"]), cv2.IMREAD_COLOR)
        h, w = img.shape[:2]
        x0, y0, x1, y1 = v["box"][:4]
        win = CR.window_of([[x0, y0], [x0, y1]], [[x1, y0], [x1, y1]], w, h)
        a0, b0, a1, b1 = max(0, win[0]), max(0, win[1]), min(w, win[2]), min(h, win[3])
        ok, buf = cv2.imencode(".jpg", img[b0:b1, a0:a1], [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        if not ok:
            raise SystemExit(f"JPEG encode failed for {code}")
        path = os.path.join(d, code + ".jpg")
        with open(path, "xb") as fh:
            fh.write(buf.tobytes())
        rows.append({"code": code, **v, "window": win, "frame_wh": [w, h], "path": path.replace("\\", "/")})
    path = write_new("rows.json", {"format": "realtest-rows/1", "jpeg_quality": JPEG_QUALITY, "rows": rows})
    print(f"crops: {len(rows)} written; {path}")


def cmd_predict(family: str) -> None:
    import numpy as np
    import arm_train as A
    if family == "vlm" and HEAD_SUFFIX:
        raise SystemExit("no VLM of a head variant")
    name = f"pred_{family}{HEAD_SUFFIX}.json"
    if os.path.exists(os.path.join(OUT, name)):
        raise SystemExit(f"{name} exists")
    rows = load("rows.json")["rows"]
    paths = [r["path"] for r in rows]
    pred, t0 = {}, time.time()
    if family == "vlm":
        import torch
        import p2_lora as L
        proc = L.load_processor()
        for arm in A.ARMS:
            model = L.load_for_predict(os.path.join(A.arm_dir(PLAN, arm), "models", MODEL))
            p = L.predict_paths(model, proc, paths)
            pred[arm] = {r["code"]: round(p[r["path"]], 6) for r in rows}
            del model
            torch.cuda.empty_cache()
            print(f"vlm {arm}: {time.time() - t0:.0f} s", flush=True)
    else:
        import joblib
        import p2_head as H
        if family == "dino":
            X = H.embed(H.load_dino(), paths)
        else:
            import arm_heads as AH
            X = AH.embed_jepa(paths)
        if not np.isfinite(X).all():
            raise SystemExit(f"{family}: features that are not finite")
        for arm in A.ARMS:
            head = os.path.join(A.arm_dir(PLAN, arm), "heads", f"{family}_{MODEL}{HEAD_SUFFIX}", "head.joblib")
            clf = joblib.load(head)
            pred[arm] = {r["code"]: round(float(v), 6) for r, v in zip(rows, H.p_formwork(clf, X))}
    path = write_new(name, {"family": family, "model": MODEL + HEAD_SUFFIX,
                            "what": "p(kalipta) per arm and crop",
                            "seconds": round(time.time() - t0, 1), "pred": pred})
    print(f"predict {family}: {len(pred)} models x {len(rows)} crops, {time.time() - t0:.0f} s, {path}")


PAGE = """<!doctype html><html lang="tr"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Test etiketleri</title><style>
body{font:16px system-ui,sans-serif;margin:0;background:#f3f4f1;color:#1d2321}
main{max-width:1100px;margin:auto;padding:12px}#top{display:flex;justify-content:space-between;margin-bottom:8px}
#view{display:flex;gap:12px;flex-wrap:wrap}#crop{max-height:70vh;max-width:100%;border:1px solid #888}
#ctx{position:relative;flex:1;min-width:300px;align-self:flex-start}#ctx img{width:100%;display:block}
#ctx svg{position:absolute;inset:0;width:100%;height:100%}
#btns{display:grid;grid-template-columns:repeat(5,1fr);gap:8px;margin-top:10px}
button{font:inherit;padding:14px 6px;border:1px solid #556;border-radius:6px;background:#fff;cursor:pointer}
button.on{background:#1f5f8b;color:#fff}#nav{margin-top:8px;display:flex;gap:8px}#nav button{padding:8px 14px}
</style></head><body><main><div id="top"><b id="code"></b><span id="prog"></span></div>
<div id="view"><img id="crop" alt="kesit"><div id="ctx"><img id="frame" alt="kare">
<svg viewBox="0 0 1920 1080" preserveAspectRatio="none"><rect id="win" fill="none" stroke="#ffd400"
stroke-width="6"/><rect id="box" fill="none" stroke="#00c8ff" stroke-width="3"/></svg></div></div>
<p>Mavi kutudaki eleman (kolon ya da perde) hangi durumda? Sarı kutu, soldaki kesitin alındığı bölge.</p>
<div id="btns"><button data-l="dokulmus">1 Dökülmüş</button><button data-l="kalipta">2 Kalıpta</button>
<button data-l="filiz">3 Filiz</button>
<button data-l="belirsiz">4 Belirsiz</button><button data-l="hatali">5 Pencere hatalı</button></div>
<div id="nav"><button id="prev">Geri</button><button id="next">İleri</button><button id="todo">İlk boş</button>
</div></main><script>
let S=null,i=0;
async function init(){S=await (await fetch('/state')).json();i=S.rows.findIndex(r=>!S.answers[r.code]);
if(i<0)i=0;show();}
function rect(el,b){el.setAttribute('x',b[0]);el.setAttribute('y',b[1]);el.setAttribute('width',b[2]-b[0]);
el.setAttribute('height',b[3]-b[1]);}
function show(){const r=S.rows[i];document.getElementById('code').textContent=r.code;
document.getElementById('crop').src='/crop/'+r.code;document.getElementById('frame').src='/frame/'+r.code;
document.querySelector('#ctx svg').setAttribute('viewBox','0 0 '+r.frame_wh[0]+' '+r.frame_wh[1]);
rect(document.getElementById('win'),[Math.max(0,r.window[0]),Math.max(0,r.window[1]),
Math.min(r.frame_wh[0],r.window[2]),Math.min(r.frame_wh[1],r.window[3])]);
rect(document.getElementById('box'),[Math.max(0,r.box[0]),Math.max(0,r.box[1]),
Math.min(r.frame_wh[0],r.box[2]),Math.min(r.frame_wh[1],r.box[3])]);
const n=Object.keys(S.answers).length;document.getElementById('prog').textContent=(i+1)+' / '+S.rows.length+
'  (yanıtlanan '+n+')';document.querySelectorAll('#btns button').forEach(b=>b.classList.toggle('on',
S.answers[r.code]===b.dataset.l));}
async function answer(l){const r=S.rows[i];await fetch('/answer',{method:'POST',headers:{'Content-Type':
'application/json'},body:JSON.stringify({code:r.code,label:l})});S.answers[r.code]=l;
if(i<S.rows.length-1)i++;show();}
document.querySelectorAll('#btns button').forEach(b=>b.onclick=()=>answer(b.dataset.l));
document.getElementById('prev').onclick=()=>{if(i>0)i--;show();};
document.getElementById('next').onclick=()=>{if(i<S.rows.length-1)i++;show();};
document.getElementById('todo').onclick=()=>{const k=S.rows.findIndex(r=>!S.answers[r.code]);if(k>=0){i=k;show();}};
document.addEventListener('keydown',e=>{const m={'1':'dokulmus','2':'kalipta','3':'filiz','4':'belirsiz','5':'hatali'};
if(m[e.key])answer(m[e.key]);if(e.key==='ArrowLeft'&&i>0){i--;show();}
if(e.key==='ArrowRight'&&i<S.rows.length-1){i++;show();}});init();
</script></body></html>"""


def answers() -> dict:
    path, last = os.path.join(OUT, "answers.jsonl"), {}
    if os.path.exists(path):
        for line in open(path, encoding="utf-8"):
            if line.strip():
                a = json.loads(line)
                last[a["code"]] = a["label"]
    return last


def cmd_page(host: str = "127.0.0.1") -> None:
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    rows = load("rows.json")["rows"]
    by = {r["code"]: r for r in rows}
    slim = [{k: r[k] for k in ("code", "box", "window", "frame_wh")} for r in rows]

    class Handler(BaseHTTPRequestHandler):
        def send(self, code, body, ctype):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            parts = self.path.strip("/").split("/")
            if self.path == "/":
                self.send(200, PAGE.encode("utf-8"), "text/html; charset=utf-8")
            elif self.path == "/state":
                self.send(200, json.dumps({"rows": slim, "answers": answers()}).encode(), "application/json")
            elif len(parts) == 2 and parts[0] in ("crop", "frame") and parts[1] in by:
                r = by[parts[1]]
                p = r["path"] if parts[0] == "crop" else os.path.join(FRAMES, r["clip"], r["frame"])
                self.send(200, open(p, "rb").read(), "image/jpeg")
            else:
                self.send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/answer":
                return self.send(404, b"not found", "text/plain")
            a = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if a.get("code") not in by or a.get("label") not in LABELS:
                return self.send(400, b"bad answer", "text/plain")
            line = {"code": a["code"], "label": a["label"], "t": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
            with open(os.path.join(OUT, "answers.jsonl"), "ab") as fh:
                fh.write((json.dumps(line) + "\n").encode("utf-8"))
            self.send(200, b"ok", "text/plain")

        def log_message(self, *args):
            pass

    print(f"page: http://{host}:{PORT} ({len(rows)} crops, {len(answers())} answered)", flush=True)
    ThreadingHTTPServer((host, PORT), Handler).serve_forever()


def wilson(k: int, n: int, z: float = 1.96) -> list:
    if n == 0:
        return [None, None]
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [round(c - h, 4), round(c + h, 4)]


def metrics(y: list, yhat: list) -> dict:
    n, k = len(y), sum(int(a == b) for a, b in zip(y, yhat))
    pos = [b for a, b in zip(y, yhat) if a == 1]
    neg = [b for a, b in zip(y, yhat) if a == 0]
    rk = sum(pos) / len(pos) if pos else None
    rd = sum(1 - b for b in neg) / len(neg) if neg else None
    bal = (rk + rd) / 2 if pos and neg else None
    return {"n": n, "correct": k, "accuracy": round(k / n, 4) if n else None, "accuracy_ci": wilson(k, n),
            "recall_kalipta": rk, "recall_dokulmus": rd, "balanced_accuracy": bal}


def boot_bal(y: list, yhat: list, reps: int = 2000) -> list:
    rng, n, vals = random.Random(SEED), len(y), []
    for _ in range(reps):
        idx = [rng.randrange(n) for _ in range(n)]
        b = metrics([y[j] for j in idx], [yhat[j] for j in idx])["balanced_accuracy"]
        if b is not None:
            vals.append(b)
    vals.sort()
    return [round(vals[int(0.025 * len(vals))], 4), round(vals[int(0.975 * len(vals)) - 1], 4)]


def cmd_score() -> None:
    rows = load("rows.json")["rows"]
    ans = answers()
    if len(ans) < len(rows):
        raise SystemExit(f"{len(ans)} of {len(rows)} crops answered")
    counts = {lab: sum(v == lab for v in ans.values()) for lab in LABELS}
    scored = [r for r in rows if ans[r["code"]] in ("dokulmus", "kalipta")]
    y = [int(ans[r["code"]] == "kalipta") for r in scored]
    table = {"always_dokulmus": {**metrics(y, [0] * len(y))}}
    for family in ("vlm", "dino", "jepa"):
        pred = load(f"pred_{family}.json")["pred"]
        for arm, p in pred.items():
            yhat = [int(p[r["code"]] >= THRESH) for r in scored]
            m = metrics(y, yhat)
            m["balanced_accuracy_ci"] = boot_bal(y, yhat)
            m["accuracy_by_storey"] = {s: metrics([a for a, r in zip(y, scored) if r["storey"] == s],
                                                  [b for b, r in zip(yhat, scored) if r["storey"] == s])["accuracy"]
                                       for s in (1, 2, 3)}
            table[f"{family}/{arm}"] = m
    path = write_new("score.json", {"answers": counts, "scored": len(y), "kalipta": sum(y), "threshold": THRESH,
                                    "models": table})
    print(f"score: {len(y)} scored crops ({sum(y)} kalipta), answers {counts}; {path}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cmd", choices=("detect", "select", "crops", "predict", "page", "score"))
    ap.add_argument("--family", choices=("dino", "jepa", "vlm"))
    ap.add_argument("--host", default="127.0.0.1", help="page: the address to listen on")
    a = ap.parse_args(argv)
    if a.cmd == "predict":
        if not a.family:
            ap.error("predict needs --family")
        cmd_predict(a.family)
    elif a.cmd == "page":
        cmd_page(a.host)
    else:
        {"detect": cmd_detect, "select": cmd_select, "crops": cmd_crops, "page": cmd_page, "score": cmd_score}[a.cmd]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
