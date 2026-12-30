"""env_report.py -- CMP 728: the environment of the course pipeline, recorded without installing or calling anything.

NEW file, written 2026-11-29 for the reproduction kit (work/out/cmp728/package/). It changes no pipeline file and no
result: it only reads, hashes and queries versions. Nothing is installed, downloaded or sent anywhere; Ollama is NOT
contacted (its version and model digest are taken from the VLM run logs); the GPU is only queried with nvidia-smi;
the version probe runs in a separate Python process with CUDA hidden (CUDA_VISIBLE_DEVICES=-1).

What it records
  OS          platform string, Windows edition and build, CPU name and logical cores, physical memory.
  Python      the interpreter running this script (sys.executable, version, build, prefix), the `python` first on
              PATH (the one the run scripts call from Git Bash), and every interpreter or library version that the
              pipeline's own outputs recorded (sim/run_config.json, features/*.json, models/*.json,
              scores/final_kat1_*.json, the VLM run logs), each compared with the current environment.
  Packages    every top-level module imported by scripts/cmp728/*.py: an ast scan of every import statement,
              including those inside functions and tests, minus the standard library and the course's own modules.
              Each module is mapped to its installed distribution and version (importlib.metadata); the module's
              own __version__ comes from the probe process, together with torch's CUDA, cuDNN and build settings.
              The two PhD helpers that the course code loads by file path (scripts/syn_render.py, scripts/p0_common.py)
              are scanned too; they add no package.
  GPU         nvidia-smi --query-gpu (name, driver, memory, compute capability, bus id, VBIOS) and the CUDA version
              in its header line; the process table of nvidia-smi is not kept.
  DINOv2      the hub folder and checkpoint that features.py names (read from its source with ast, not imported):
              path, size, sha256, and whether they equal the hashes recorded in every features/*.json.
  Brush       the binary named in work/out/cmp728/run_twins*.sh: path, size, sha256 against the queue stamps; the
              release archive's recorded and recomputed sha256; the version string compiled into the binary (its
              command-line metadata), the CHANGELOG.md heading, and what logs/brush_*.log hold (Brush wrote nothing
              to them: all are empty, so the version cannot come from there); the training flags of every queue.
  Ollama      version, model, model digest, prompt sha256, options and config sha256 from every VLM run log
              (work/out/cmp728/vlm/run_*.json and work/out/cmp728/twin*_vlm/vlm/run_*.json). Prediction counts in
              those logs are not read into the report.
  LaTeX       pdflatex --version (MiKTeX); also ffmpeg -version (tour_video.py) and sha256sum --version (reproduce.sh).
  Code        sha256 of every scripts/cmp728/*.py, of the other files in that folder and of the run_*.sh queues.

Outputs (UTF-8, atomic: <path>.tmp then os.replace), under --out-dir (default work/out/cmp728/package/env):
  environment.json         everything above, machine readable
  environment.txt          the same, human readable
  requirements-cmp728.txt  pinned versions of the imported third-party packages only (pip format)

CLI: python -B scripts/cmp728/env_report.py [--out-dir DIR]
"""
from __future__ import annotations

import argparse
import ast
import csv
import ctypes
import glob
import hashlib
import importlib.metadata as md
import importlib.util
import io
import json
import os
import platform
import re
import shlex
import shutil
import subprocess
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
P = ROOT / "work" / "out" / "cmp728"
DEFAULT_OUT = P / "package" / "env"
PATH_LOADED_HELPERS = [ROOT / "scripts" / "syn_render.py", ROOT / "scripts" / "p0_common.py"]
DINO_HUB_FILES = ["hubconf.py", "dinov2/models/vision_transformer.py", "dinov2/layers/attention.py"]
TIMEOUT = 120

# The probe runs in its own interpreter so that importing torch (OpenMP, CUDA libraries) cannot disturb this process.
PROBE = r'''
import importlib, json, re, sys
out = {"modules": {}, "torch": {}}
for name in json.loads(sys.argv[1]):
    try:
        mod = importlib.import_module(name)
        out["modules"][name] = {"ok": True, "version": str(getattr(mod, "__version__", "") or ""),
                                "file": getattr(mod, "__file__", None)}
    except Exception as exc:
        out["modules"][name] = {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}
try:
    import torch
    cfg = torch.__config__.show()
    build = dict(re.findall(r"\b([A-Z_]+)=([^,\n]+)", cfg))
    cudnn_int = torch.backends.cudnn.version() if torch.backends.cudnn.is_available() else None
    out["torch"] = {"version": torch.__version__, "cuda_build": torch.version.cuda, "cudnn_int": cudnn_int,
                    "git_version": torch.version.git_version, "cuda_available_in_probe": torch.cuda.is_available(),
                    "num_threads": torch.get_num_threads(),
                    "build": {k: build[k] for k in ("TORCH_VERSION", "CUDA_VERSION", "CUDNN_VERSION", "BLAS_INFO",
                                                     "LAPACK_INFO", "USE_CUDA", "USE_CUDNN", "USE_MKL") if k in build},
                    "cpu_capability": (re.search(r"CPU capability usage: (\S+)", cfg) or [None, None])[1]}
except Exception as exc:
    out["torch"] = {"error": "%s: %s" % (type(exc).__name__, exc)}
print("PROBE_JSON " + json.dumps(out))
'''


# ----------------------------------------------------------------------------------------------------------- helpers
def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path) -> str:
    path = Path(path)
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def file_record(path: Path) -> dict:
    path = Path(path)
    if not path.is_file():
        return {"path": rel(path), "exists": False}
    return {"path": rel(path), "exists": True, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def child_env() -> dict:
    env = dict(os.environ)
    env.update({"CUDA_VISIBLE_DEVICES": "-1", "KMP_DUPLICATE_LIB_OK": "TRUE", "PYTHONIOENCODING": "utf-8"})
    return env


def run(cmd: list, timeout: int = TIMEOUT, cwd=None) -> dict:
    """Run one local command (no shell); stdout/stderr decoded as UTF-8 with replacement."""
    try:
        cp = subprocess.run(cmd, capture_output=True, timeout=timeout, env=child_env(), cwd=cwd,
                            stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired) as exc:
        return {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
    return {"ok": cp.returncode == 0, "returncode": cp.returncode,
            "stdout": cp.stdout.decode("utf-8", "replace"), "stderr": cp.stderr.decode("utf-8", "replace")}


def first_line(text: str) -> str:
    for line in text.splitlines():
        if line.strip():
            return line.strip()
    return ""


def load_json(path: Path):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def gitbash_to_windows(p: str) -> str:
    """'/c/Users/...' (Git Bash) -> 'C:/Users/...'; other paths unchanged."""
    m = re.match(r"^/([a-zA-Z])/(.*)$", p)
    return f"{m.group(1).upper()}:/{m.group(2)}" if m else p


def os_string(o: dict) -> str:
    """'Windows 11 Professional 25H2 (build 10.0.26200.1234)'. The registry ProductName is not used: Windows 11 keeps
    'Windows 10 ...' there; platform.release() reads the build number instead."""
    if o.get("system") != "Windows":
        return o.get("platform", "")
    build = o.get("windows_build", o.get("version", ""))
    ubr = o.get("registry_UBR")
    edition = {"Professional": "Pro", "Core": "Home"}.get(o.get("win32_edition") or "", o.get("win32_edition") or "")
    return (f"Windows {o.get('release', '')} {edition} {o.get('registry_DisplayVersion') or ''} "
            f"(build {build}{'.' + str(ubr) if ubr is not None else ''})").replace("  ", " ")


def atomic_write(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        f.write(text)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------------------------------------- sections
def os_section() -> dict:
    out = {"platform": platform.platform(), "system": platform.system(), "release": platform.release(),
           "version": platform.version(), "machine": platform.machine(), "processor": platform.processor(),
           "logical_cpus": os.cpu_count()}
    if sys.platform == "win32":
        out["win32_ver"] = list(platform.win32_ver())
        out["win32_edition"] = platform.win32_edition()
        try:
            wv = sys.getwindowsversion()
            out["windows_build"] = f"{wv.major}.{wv.minor}.{wv.build}"
        except AttributeError:
            pass
        try:
            import winreg
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as k:
                out["cpu_name"] = str(winreg.QueryValueEx(k, "ProcessorNameString")[0]).strip()
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"SOFTWARE\Microsoft\Windows NT\CurrentVersion") as k:
                for name in ("ProductName", "DisplayVersion", "CurrentBuild", "UBR"):
                    try:
                        out[f"registry_{name}"] = winreg.QueryValueEx(k, name)[0]
                    except OSError:
                        pass
                out["registry_ProductName_note"] = ("Windows 11 keeps 'Windows 10 ...' in this registry value; the OS "
                                                    "name used in the reports comes from platform.release()")
        except OSError:
            pass
        try:
            class MemStatus(ctypes.Structure):
                _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                            ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                            ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                            ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                            ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
            ms = MemStatus()
            ms.dwLength = ctypes.sizeof(MemStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):
                out["physical_memory_gib"] = round(ms.ullTotalPhys / 2 ** 30, 1)
        except (AttributeError, OSError):
            pass
    return out


def python_section() -> dict:
    out = {"executable": sys.executable, "version": platform.python_version(), "sys_version": sys.version,
           "implementation": platform.python_implementation(), "compiler": platform.python_compiler(),
           "prefix": sys.prefix, "is_conda": (Path(sys.prefix) / "conda-meta").is_dir(),
           "conda_default_env": os.environ.get("CONDA_DEFAULT_ENV")}
    on_path = shutil.which("python")
    out["python_on_path"] = on_path
    if on_path:
        r = run([on_path, "-B", "-c", "import sys, json; print(json.dumps([sys.executable, sys.version]))"])
        try:
            exe, ver = json.loads(first_line(r.get("stdout", "")))
            out["python_on_path_executable"], out["python_on_path_version"] = exe, ver
            out["python_on_path_is_this_interpreter"] = os.path.normcase(os.path.abspath(exe)) == \
                os.path.normcase(os.path.abspath(sys.executable))
        except (ValueError, TypeError):
            out["python_on_path_error"] = r.get("error") or r.get("stderr", "")[:300]
    out["used_for_the_runs"] = ("the `python` first on the Git Bash PATH, called by the run_*.sh queues and by hand "
                                "(CONTRACTS.md: Python 3.13, Anaconda); its version as recorded by the outputs is "
                                "compared with this environment under 'recorded_versions'")
    return out


def scan_imports(files) -> dict:
    mods = defaultdict(set)
    for f in files:
        tree = ast.parse(Path(f).read_text(encoding="utf-8"), filename=str(f))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    mods[a.name.split(".")[0]].add(Path(f).name)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                mods[node.module.split(".")[0]].add(Path(f).name)
    return mods


def packages_section() -> tuple[dict, dict]:
    course_files = sorted((ROOT / "scripts" / "cmp728").glob("*.py"))
    local = {f.stem for f in course_files}
    std = set(sys.stdlib_module_names)
    course = scan_imports(course_files)
    helpers = scan_imports([f for f in PATH_LOADED_HELPERS if f.is_file()])
    third = sorted(m for m in course if m not in std and m not in local)
    helper_third = sorted(m for m in helpers if m not in std and m not in local)
    probe_mods = sorted(set(third) | set(helper_third))
    cmd = [sys.executable, "-B"] + (["-P"] if sys.version_info >= (3, 11) else []) + ["-c", PROBE, json.dumps(probe_mods)]
    probe_cwd = Path(os.environ.get("TEMP", str(DEFAULT_OUT)))
    if not probe_cwd.is_dir():
        probe_cwd = Path.home()
    r = run(cmd, timeout=600, cwd=str(probe_cwd))
    probe = {}
    for line in r.get("stdout", "").splitlines():
        if line.startswith("PROBE_JSON "):
            probe = json.loads(line[len("PROBE_JSON "):])
    dists = md.packages_distributions()
    packages = {}
    for m in third:
        ds = sorted(set(dists.get(m, [])))
        rec = {"distributions": [{"name": d, "version": md.version(d)} for d in ds],
               "imported_by": sorted(course[m]),
               "module_version": probe.get("modules", {}).get(m, {}).get("version"),
               "import_ok": probe.get("modules", {}).get(m, {}).get("ok")}
        if not ds:
            rec["note"] = "no installed distribution provides this module"
        elif len(ds) > 1:
            rec["note"] = "more than one installed distribution provides this module"
        if m == "pytest":
            rec["role"] = "tests only"
        if m == "yaml":
            rec["role"] = "optional: score.py imports it only when a YAML --config is given (never in this project)"
        packages[m] = rec
    torch_info = dict(probe.get("torch", {}))
    ci = torch_info.get("cudnn_int")
    if isinstance(ci, int):
        torch_info["cudnn"] = (f"{ci // 10000}.{(ci % 10000) // 100}.{ci % 100}" if ci >= 90000 else
                               f"{ci // 1000}.{(ci % 1000) // 100}.{ci % 100}")
    meta = {"course_files_scanned": len(course_files),
            "stdlib_modules_imported": sorted(m for m in course if m in std),
            "course_modules_imported": sorted(m for m in course if m in local),
            "path_loaded_helpers": [{"file": rel(f), "third_party_imports": sorted(m for m in scan_imports([f])
                                                                                  if m not in std and m not in local)}
                                    for f in PATH_LOADED_HELPERS if f.is_file()],
            "probe_ok": bool(probe), "probe_returncode": r.get("returncode"),
            "probe_error": None if probe else (r.get("error") or r.get("stderr", "")[-800:]),
            "optional_package_installed": {"xformers": importlib.util.find_spec("xformers") is not None},
            "notes": ["xformers is not installed: the DINOv2 hub code falls back to torch's "
                      "scaled_dot_product_attention (features.py docstring)",
                      "llvmlite (numba's JIT backend) is a dependency, not an import: version " +
                      (md.version("llvmlite") if dists.get("llvmlite") else "not installed")]}
    return packages, {"torch": torch_info, "meta": meta}


def gpu_section() -> dict:
    exe = shutil.which("nvidia-smi")
    out = {"nvidia_smi": exe}
    if not exe:
        out["note"] = "nvidia-smi not found"
        return out
    fields = ["name", "driver_version", "memory.total", "compute_cap", "pci.bus_id", "vbios_version"]
    r = run([exe, f"--query-gpu={','.join(fields)}", "--format=csv,noheader"], timeout=60)
    gpus = []
    if r.get("ok"):
        for row in csv.reader(io.StringIO(r["stdout"])):
            if row:
                gpus.append({k: v.strip() for k, v in zip(fields, row)})
    else:
        out["query_error"] = r.get("error") or r.get("stderr", "")[:300]
    out["gpus"] = gpus
    h = run([exe], timeout=60)
    head = h.get("stdout", "")
    m = re.search(r"CUDA(?: UMD)? Version:\s*([0-9.]+)", head)
    out["cuda_version_of_the_driver"] = m.group(1) if m else None
    m = re.search(r"NVIDIA-SMI\s+([0-9.]+)", head)
    out["nvidia_smi_version"] = m.group(1) if m else None
    out["note"] = ("queried only (no compute); the CUDA version in the nvidia-smi header is the driver's; torch "
                   "carries its own CUDA runtime (see torch.cuda_build)")
    return out


def module_constants(path: Path, names) -> dict:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    found = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            for t in node.targets:
                if isinstance(t, ast.Name) and t.id in names:
                    found[t.id] = node.value.value
    return found


def dinov2_section() -> dict:
    const = module_constants(HERE / "features.py", {"HUB_DIR", "CHECKPOINT", "PREPROC_VERSION"})
    hub = Path(const.get("HUB_DIR", ""))
    ckpt = Path(const.get("CHECKPOINT", ""))
    out = {"source_of_paths": "scripts/cmp728/features.py constants HUB_DIR and CHECKPOINT (read with ast)",
           "model": "dinov2_vits14, torch.hub.load(HUB_DIR, source='local', pretrained=False) + strict state_dict",
           "preprocessing_version": const.get("PREPROC_VERSION"),
           "hub_dir": hub.as_posix(), "hub_dir_exists": hub.is_dir(),
           "checkpoint": file_record(ckpt) | {"path": ckpt.as_posix()},
           "hub_files": {name: (file_record(hub / name) | {"path": (hub / name).as_posix()}) for name in DINO_HUB_FILES}}
    current = {"checkpoint": out["checkpoint"].get("sha256")}
    current.update({f"hub:{n}": out["hub_files"][n].get("sha256") for n in DINO_HUB_FILES})
    used = []
    for f in sorted((P / "features").glob("*.json")):
        meta = load_json(f) or {}
        rec = meta.get("sha256", {})
        checks = {k: (rec.get(k) == v) for k, v in current.items() if k in rec}
        used.append({"file": rel(f), "set": meta.get("set"), "device": meta.get("device"),
                     "precision": meta.get("precision"), "torch": meta.get("versions", {}).get("torch"),
                     "recorded_checkpoint_sha256": rec.get("checkpoint"),
                     "all_recorded_hashes_equal_current": bool(checks) and all(checks.values())})
    out["feature_files"] = used
    out["every_feature_file_matches"] = bool(used) and all(u["all_recorded_hashes_equal_current"] for u in used)
    return out


def brush_section() -> dict:
    queues = sorted(P.glob("run_twins*.sh"))
    paths, flags = set(), {}
    for q in queues:
        text = q.read_text(encoding="utf-8")
        for m in re.finditer(r'^BRUSH="([^"]+)"', text, re.M):
            paths.add(m.group(1))
        block = re.search(r'^\s*"\$BRUSH"\s+("[^"]*".*?)\s*>\s*"\$L/brush', text, re.S | re.M)
        if block:
            cmd = block.group(1).replace("\\\n", " ")
            toks = shlex.split(cmd)
            flags[rel(q)] = {"data_path": toks[0] if toks else None,
                             "flags": " ".join(t if not t.startswith("C:/") else "<path>" for t in toks[1:])}
    out = {"queues": [file_record(q) for q in queues], "binary_paths_in_queues": sorted(paths),
           "training_flags_per_queue": flags}
    stamps = {}
    for st in sorted((P / "logs").glob("*queue.stamps")):
        for line in st.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^([0-9a-f]{64}) \*(.*brush_app\.exe)\s*$", line)
            if m:
                stamps.setdefault(m.group(1), []).append(rel(st))
    out["sha256_recorded_in_queue_stamps"] = stamps
    binaries = []
    for p in sorted(paths):
        exe = Path(gitbash_to_windows(p))
        rec = file_record(exe) | {"path": exe.as_posix()}
        if rec.get("exists"):
            data = exe.read_bytes()
            m = re.search(rb"(\d+\.\d+\.\d+)Brush - universal splats", data)
            rec["version_compiled_in"] = m.group(1).decode() if m else None
            rec["version_source"] = ("the CLI metadata string '<version>Brush - universal splats' inside the binary "
                                     "(read as bytes; the binary was not run)")
            rec["matches_queue_stamps"] = rec["sha256"] in stamps
            folder = exe.parent.parent
            rec["install_folder"] = folder.name
            log = exe.parent / "CHANGELOG.md"
            if log.is_file():
                head = re.search(r"^##\s+(\S+)", log.read_text(encoding="utf-8", errors="replace"), re.M)
                rec["changelog_first_release_heading"] = head.group(1) if head else None
            for z in sorted(folder.glob("*.zip")):
                zrec = file_record(z) | {"path": z.as_posix()}
                side = folder / "brush.zip.sha256"
                if side.is_file():
                    zrec["recorded_sha256"] = side.read_text(encoding="utf-8").split()[0]
                    zrec["matches_recorded"] = zrec["recorded_sha256"] == zrec.get("sha256")
                rec.setdefault("release_archives", []).append(zrec)
        binaries.append(rec)
    out["binaries"] = binaries
    logs = []
    for lg in sorted((P / "logs").glob("brush_*.log")):
        text = lg.read_text(encoding="utf-8", errors="replace")
        m = re.search(r"(?i)brush\D{0,40}(\d+\.\d+\.\d+)", text)
        logs.append({"file": rel(lg), "bytes": lg.stat().st_size, "version_string": m.group(1) if m else None})
    out["logs"] = logs
    out["logs_note"] = ("all brush_*.log files are empty (Brush wrote nothing to stdout or stderr), so they hold no "
                        "version string" if logs and all(x["bytes"] == 0 for x in logs) else
                        "see 'logs' for the version string found in each log")
    out["protocol"] = "Brush v0.3.0 (Apache-2.0, prebuilt Windows binary) instead of LichtFeld Studio: Sections 1, 16"
    return out


def vlm_section() -> dict:
    files = sorted(set(glob.glob(str(P / "vlm" / "run_*.json")) + glob.glob(str(P / "twin*vlm" / "vlm" / "run_*.json"))))
    keep = ("ollama_version", "model", "model_digest", "prompt_sha256", "config_sha256", "options_first",
            "options_retries", "keep_alive", "host", "variant", "started", "finished", "script_sha256", "python")
    runs = []
    for f in files:
        if f.endswith(".history.jsonl"):
            continue
        d = load_json(Path(f)) or {}
        runs.append({"file": rel(f), "sha256": sha256_file(Path(f))} | {k: d.get(k) for k in keep})
    uniq = {k: sorted({json.dumps(r.get(k), sort_keys=True) for r in runs})
            for k in ("ollama_version", "model", "model_digest", "prompt_sha256", "config_sha256", "options_first")}
    return {"runs": runs, "distinct_values": {k: [json.loads(v) for v in vs] for k, vs in uniq.items()},
            "note": "taken from the run logs only; Ollama was not contacted by this script"}


def tools_section() -> dict:
    out = {}
    for name, args in (("pdflatex", ["--version"]), ("ffmpeg", ["-version"]), ("sha256sum", ["--version"])):
        exe = shutil.which(name)
        rec = {"path": exe}
        if exe:
            r = run([exe] + args, timeout=60)
            rec["version_line"] = first_line(r.get("stdout", "") or r.get("stderr", ""))
        out[name] = rec
    m = re.search(r"\(MiKTeX ([0-9.]+)\)", out["pdflatex"].get("version_line", "") or "")
    out["miktex_version"] = m.group(1) if m else None
    out["ffmpeg"]["used_by"] = "scripts/cmp728/tour_video.py (shutil.which('ffmpeg'))"
    out["sha256sum"]["used_by"] = "scripts/cmp728/reproduce.sh and the run_*.sh queues (GNU coreutils, Git Bash)"
    return out


def code_section() -> dict:
    folder = ROOT / "scripts" / "cmp728"
    py = {f.name: sha256_file(f) for f in sorted(folder.glob("*.py"))}
    other = {f.name: sha256_file(f) for f in sorted(folder.iterdir()) if f.is_file() and f.suffix != ".py"}
    queues = {f.name: sha256_file(f) for f in sorted(P.glob("run_*.sh"))}
    return {"scripts_cmp728_py": py, "scripts_cmp728_other": other, "work_out_cmp728_run_sh": queues}


def recorded_versions(packages: dict, torch_info: dict) -> list:
    """Versions the pipeline's own outputs recorded, against this environment."""
    cur = {"python": platform.python_version(), "python_full": sys.version, "torch": torch_info.get("version")}
    for m, rec in packages.items():
        cur[m] = rec.get("module_version")
    rows = []

    def add(src: Path, field: str, recorded, current_key: str):
        current = cur.get(current_key)
        rows.append({"file": rel(src), "field": field, "recorded": recorded, "current": current,
                     "equal": recorded == current})

    rc = load_json(P / "sim" / "run_config.json") or {}
    for k, v in (rc.get("versions") or {}).items():
        add(P / "sim" / "run_config.json", f"versions.{k}", v, "python_full" if k == "python" else k)
    for f in [P / "features" / "sim_plain.json", P / "features" / "real_noise.json"]:
        d = load_json(f) or {}
        for k, v in (d.get("versions") or {}).items():
            add(f, f"versions.{k}", v, k)
    d = load_json(P / "models" / "plain_seed0.json") or {}
    for k, v in (d.get("versions") or {}).items():
        add(P / "models" / "plain_seed0.json", f"versions.{k}", v, k)
    for f in [P / "scores" / "final_kat1_noise.json"]:
        d = load_json(f) or {}
        for k, v in (d.get("environment") or {}).items():
            add(f, f"environment.{k}", v, k)
    d = load_json(P / "vlm" / "run_noise.json") or {}
    if "python" in d:
        add(P / "vlm" / "run_noise.json", "python", d["python"], "python")
    return rows


# ---------------------------------------------------------------------------------------------------------- outputs
def requirements_text(env: dict) -> str:
    lines = ["# CMP 728 course pipeline: pinned versions of the third-party packages imported by scripts/cmp728/*.py",
             f"# (and nothing else). Written by scripts/cmp728/env_report.py on {env['written_at']} from the",
             f"# environment that ran the pipeline: Python {env['python']['version']} "
             f"({'Anaconda' if 'Anaconda' in env['python']['sys_version'] else platform.python_implementation()}), "
             f"{os_string(env['os'])}.",
             "# torch is the CUDA 12.8 build (local version +cu128); pip finds it on the PyTorch wheel index:",
             "#   pip install -r requirements-cmp728.txt --extra-index-url https://download.pytorch.org/whl/cu128",
             "# Not pip packages: Brush v0.3.0 (twins), Ollama with qwen2.5vl:7b (VLM baseline), ffmpeg (tour video);",
             "# see environment.txt for their versions and hashes."]
    pins = []
    for m, rec in env["packages"].items():
        for d in rec["distributions"]:
            note = ""
            if m == "pytest":
                note = "  # tests only"
            elif m == "yaml":
                note = "  # optional: only for a YAML --config of score.py"
            pins.append((d["name"].lower(), f"{d['name']}=={d['version']}{note}"))
    lines += [p for _, p in sorted(pins)]
    return "\n".join(lines) + "\n"


def text_report(env: dict) -> str:
    L = []

    def h(title):
        L.append("")
        L.append(title)
        L.append("-" * len(title))

    def kv(k, v):
        L.append(f"  {k:<34} {v}")

    L.append("CMP 728 course pipeline: environment report")
    L.append("=" * 44)
    kv("written", env["written_at"])
    kv("by", f"{env['script']} (sha256 {env['script_sha256'][:16]}...)")
    kv("project root", env["project_root"])
    o = env["os"]
    h("Operating system and machine")
    kv("OS", os_string(o))
    kv("platform", o["platform"])
    kv("CPU", f"{o.get('cpu_name', o['processor'])}, {o['logical_cpus']} logical cores")
    if "physical_memory_gib" in o:
        kv("memory", f"{o['physical_memory_gib']} GiB")
    p = env["python"]
    h("Python")
    kv("this interpreter", p["executable"])
    kv("version", p["sys_version"].replace("\n", " "))
    kv("python on PATH", f"{p.get('python_on_path')} (same interpreter: {p.get('python_on_path_is_this_interpreter')})")
    kv("conda", f"{p['is_conda']} (prefix {p['prefix']})")
    h("Third-party packages imported by scripts/cmp728/*.py")
    for m, rec in env["packages"].items():
        ds = ", ".join(f"{d['name']}=={d['version']}" for d in rec["distributions"]) or "NOT INSTALLED"
        extra = f" [{rec['role']}]" if rec.get("role") else ""
        n = len(rec["imported_by"])
        kv(m, f"{ds}  (module {rec.get('module_version')}; imported by {n} file{'s' if n != 1 else ''}){extra}")
    for note in env["packages_meta"]["notes"]:
        L.append(f"  note: {note}")
    t = env["torch"]
    h("torch, CUDA, cuDNN, GPU")
    kv("torch", t.get("version"))
    kv("CUDA runtime of the torch build", t.get("cuda_build"))
    kv("cuDNN", f"{t.get('cudnn')} (torch.backends.cudnn.version() = {t.get('cudnn_int')})")
    kv("torch build settings", ", ".join(f"{k}={v}" for k, v in (t.get("build") or {}).items()))
    g = env["gpu"]
    for i, gpu in enumerate(g.get("gpus", [])):
        kv(f"GPU {i}", f"{gpu.get('name')}, {gpu.get('memory.total')}, compute capability {gpu.get('compute_cap')}, "
                       f"driver {gpu.get('driver_version')}")
    kv("CUDA version of the driver", g.get("cuda_version_of_the_driver"))
    d = env["dinov2"]
    h("DINOv2 ViT-S/14 (features.py)")
    kv("hub folder", d["hub_dir"])
    c = d["checkpoint"]
    kv("weights", f"{c['path']}")
    kv("weights size / sha256", f"{c.get('bytes')} bytes / {c.get('sha256')}")
    for name, rec in d["hub_files"].items():
        kv(f"hub {name}", rec.get("sha256"))
    kv("equal to every features/*.json", d["every_feature_file_matches"])
    b = env["brush"]
    h("Brush (Gaussian-splatting twins)")
    for rec in b["binaries"]:
        kv("binary", rec["path"])
        kv("size / sha256", f"{rec.get('bytes')} bytes / {rec.get('sha256')}")
        kv("equal to the queue stamps", rec.get("matches_queue_stamps"))
        kv("version compiled into the binary", rec.get("version_compiled_in"))
        kv("CHANGELOG first heading", rec.get("changelog_first_release_heading"))
        for z in rec.get("release_archives", []):
            kv("release archive", f"{Path(z['path']).name}, sha256 {z.get('sha256')} "
                                  f"(recorded {str(z.get('recorded_sha256'))[:16]}..., equal: {z.get('matches_recorded')})")
    kv("logs/brush_*.log", b["logs_note"])
    for q, f in b["training_flags_per_queue"].items():
        kv(f"flags ({Path(q).name})", f["flags"])
    v = env["ollama_vlm"]["distinct_values"]
    h("Ollama and the VLM (from the run logs; Ollama was not called)")
    kv("Ollama version", ", ".join(map(str, v["ollama_version"])))
    kv("model", ", ".join(map(str, v["model"])))
    kv("model digest", ", ".join(map(str, v["model_digest"])))
    kv("prompt sha256", ", ".join(map(str, v["prompt_sha256"])))
    kv("config sha256", ", ".join(map(str, v["config_sha256"])))
    kv("options (first attempt)", ", ".join(json.dumps(x) for x in v["options_first"]))
    kv("run logs read", len(env["ollama_vlm"]["runs"]))
    tl = env["tools"]
    h("Other tools")
    kv("pdflatex", f"{tl['pdflatex'].get('version_line')} ({tl['pdflatex'].get('path')})")
    kv("MiKTeX", tl.get("miktex_version"))
    kv("ffmpeg", f"{tl['ffmpeg'].get('version_line')} ({tl['ffmpeg'].get('path')})")
    kv("sha256sum", tl["sha256sum"].get("version_line"))
    h("Versions recorded by the pipeline's outputs, against this environment")
    for r in env["recorded_versions"]:
        rv = str(r["recorded"]).split(" |")[0]
        kv(f"{Path(r['file']).name}: {r['field']}", f"{rv}  ->  {'same' if r['equal'] else 'DIFFERENT: ' + str(r['current'])}")
    h("sha256 of scripts/cmp728/*.py")
    for name, s in env["code"]["scripts_cmp728_py"].items():
        L.append(f"  {s}  {name}")
    h("sha256 of the other files in scripts/cmp728 and of work/out/cmp728/run_*.sh")
    for name, s in env["code"]["scripts_cmp728_other"].items():
        L.append(f"  {s}  scripts/cmp728/{name}")
    for name, s in env["code"]["work_out_cmp728_run_sh"].items():
        L.append(f"  {s}  work/out/cmp728/{name}")
    L.append("")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Record the CMP 728 environment (no install, no Ollama call).")
    ap.add_argument("--out-dir", default=str(DEFAULT_OUT))
    args = ap.parse_args(argv)
    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir
    packages, extra = packages_section()
    env = {"what": "CMP 728 course pipeline: environment record (env_report.py); nothing installed, Ollama not called",
           "written_at": datetime.now().astimezone().isoformat(timespec="seconds"),
           "script": rel(Path(__file__)), "script_sha256": sha256_file(Path(__file__)),
           "project_root": str(ROOT),
           "os": os_section(), "python": python_section(), "packages": packages,
           "packages_meta": extra["meta"], "torch": extra["torch"], "gpu": gpu_section(),
           "dinov2": dinov2_section(), "brush": brush_section(), "ollama_vlm": vlm_section(),
           "tools": tools_section(), "code": code_section()}
    env["recorded_versions"] = recorded_versions(packages, extra["torch"])
    env["recorded_versions_all_equal"] = all(r["equal"] for r in env["recorded_versions"])
    atomic_write(out_dir / "environment.json", json.dumps(env, indent=1, ensure_ascii=False) + "\n")
    atomic_write(out_dir / "environment.txt", text_report(env))
    atomic_write(out_dir / "requirements-cmp728.txt", requirements_text(env))
    print(f"wrote {rel(out_dir / 'environment.json')}, environment.txt and requirements-cmp728.txt")
    print(f"python {env['python']['version']}; {len(packages)} third-party packages; torch {extra['torch'].get('version')} "
          f"(CUDA {extra['torch'].get('cuda_build')}, cuDNN {extra['torch'].get('cudnn')}); "
          f"recorded versions equal: {env['recorded_versions_all_equal']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
