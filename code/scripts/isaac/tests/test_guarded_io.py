"""M2 Task 1: every file access of the scripts/isaac modules passes the guard of its kind (an AST scan).

The scan parses every module scripts/isaac/*.py except paths.py, which holds the guards and the guarded helpers, and
the M0 scripts smoke_cube.py and ros2_bridge_check.py, whose records stand. The openers open, io.open, gzip.open,
tarfile.open, zipfile.ZipFile and PIL.Image.open read or write by their mode, which they take at position 1 or under
the keyword mode. A read takes as its path argument a direct call of paths.check_allowed or paths.check_writable: an
opener in a read mode, numpy.load, numpy.fromfile, cv2.imread, os.listdir, os.scandir, os.walk, glob.glob,
Usd.Stage.Open, Sdf.Layer.FindOrOpen, open_stage, and os.open with flags that write nothing. A write takes a direct
call of paths.check_writable: an opener in a w, a, x or + mode (a mode that is not a literal counts as one),
numpy.save, numpy.savez, numpy.savez_compressed, ndarray.tofile, cv2.imwrite, os.makedirs, os.mkdir, os.open with
other flags, USD's Export and CreateNew, both paths of os.rename and os.replace, and every path argument of the shutil
calls other than shutil.rmtree (their positional arguments and their path keywords). os.remove, os.unlink, os.rmdir,
os.removedirs, os.renames, shutil.rmtree, the Save of a USD stage or layer, a stage's SaveSessionLayers and Kit's
save_stage and save_as_stage are findings whatever their arguments, since the scripts never delete a file or a folder
and never save a stage. A path argument counts where it is given positionally (for shutil also under a path keyword),
and a path checked on an earlier line does not count. An in-memory argument, io.BytesIO(...) or a name that the module
binds to one and to nothing else, is not a path. pathlib's methods hold their path in the object, where no guard call
can stand, so each one is a finding: read_bytes and read_text as reads, write_bytes, write_text, mkdir, touch and
rename as writes, open as either by its mode, and unlink and rmdir as forbidden calls. Path.replace is not scanned,
since str.replace shares its name. The one named exception is render_frames.isaac_release's read of the installed
isaacsim package's VERSION file, which lies outside the places of the guards.
"""
from __future__ import annotations

import ast
import glob
import os

from conftest import ISAAC_DIR

LEFT_OUT = ("paths.py", "smoke_cube.py", "ros2_bridge_check.py")
READ, WRITE, FORBIDDEN = "read", "write", "forbidden"
GUARDS = {READ: {"paths.check_allowed", "paths.check_writable"}, WRITE: {"paths.check_writable"}}
# (file, function, access, rule): render_frames.isaac_release's read of isaacsim's VERSION file
EXCEPTIONS = {("render_frames.py", "isaac_release", "open", READ)}
# the calls by their dotted names once the imports are resolved, with the rule of their first argument
CALLS = {"numpy.load": READ, "numpy.fromfile": READ, "cv2.imread": READ, "os.listdir": READ, "os.scandir": READ,
         "os.walk": READ, "glob.glob": READ, "pxr.Usd.Stage.Open": READ, "pxr.Sdf.Layer.FindOrOpen": READ,
         "numpy.save": WRITE, "numpy.savez": WRITE, "numpy.savez_compressed": WRITE, "cv2.imwrite": WRITE,
         "os.makedirs": WRITE, "os.mkdir": WRITE, "pxr.Usd.Stage.CreateNew": WRITE, "pxr.Sdf.Layer.CreateNew": WRITE,
         "os.remove": FORBIDDEN, "os.unlink": FORBIDDEN, "os.rmdir": FORBIDDEN, "os.removedirs": FORBIDDEN,
         "os.renames": FORBIDDEN, "shutil.rmtree": FORBIDDEN}
# the openers: a read or a write by the mode, at position 1 or under the keyword mode
OPENS = ("open", "io.open", "gzip.open", "tarfile.open", "zipfile.ZipFile", "PIL.Image.open")
RENAMES = ("os.rename", "os.replace")          # a write of both paths
# methods by name on any object: isaacsim's open_stage, ndarray.tofile, USD's Export, the Save of a stage or layer, a
# stage's SaveSessionLayers and Kit's save_stage and save_as_stage
METHODS = {"open_stage": READ, "tofile": WRITE, "Export": WRITE, "Save": FORBIDDEN, "SaveSessionLayers": FORBIDDEN,
           "save_stage": FORBIDDEN, "save_as_stage": FORBIDDEN}
# pathlib.Path's methods, on a value; Path.open reads or writes by its mode. Path.replace stays out, since str.replace
# shares its name and a str's replace would count as a write.
PATH_METHODS = {"open": None, "read_bytes": READ, "read_text": READ, "write_bytes": WRITE, "write_text": WRITE,
                "unlink": FORBIDDEN, "rmdir": FORBIDDEN, "mkdir": WRITE, "touch": WRITE, "rename": WRITE}
SHUTIL_PATHS = ("src", "dst", "path", "base_name", "root_dir", "base_dir", "filename", "extract_dir")  # keywords
READ_ONLY_FLAGS = ("O_RDONLY", "O_BINARY", "O_NOINHERIT", "O_CLOEXEC")      # os.open flags that write nothing
HIDDEN = object()                              # an argument that *args or **kwargs may hold
MODULES = ("camera.py", "compare.py", "encode.py", "frame_ref.py", "inset.py", "isaac_app.py", "labels.py",
           "render_frames.py", "scene_pkg.py", "scene_usd.py")      # M1's modules, each one scanned


def imported_names(tree: ast.AST) -> dict:
    """{local name: dotted name} of every import in tree, those inside functions included: `import numpy as np` gives
    np: numpy, `from pxr import Usd` gives Usd: pxr.Usd, and `import carb.settings` gives carb: carb."""
    names = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.asname:
                    names[alias.asname] = alias.name
                else:                                  # `import a.b` binds a
                    top = alias.name.split(".")[0]
                    names[top] = top
        elif isinstance(node, ast.ImportFrom) and node.module:
            for alias in node.names:
                names[alias.asname or alias.name] = f"{node.module}.{alias.name}"
    return names


def dotted(node: ast.AST, names: dict) -> str | None:
    """The dotted name of a Name or of an attribute chain that starts at a Name, its first part resolved through
    names; None when the chain starts at anything else (a call, a subscript)."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    parts.append(names.get(node.id, node.id))
    return ".".join(reversed(parts))


def argument(call: ast.Call, index: int, keyword: str):
    """The argument of call at position index or under keyword: None when call gives neither, HIDDEN when call passes
    *args or **kwargs, which may hold it."""
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(k.arg is None for k in call.keywords):
        return HIDDEN
    if index < len(call.args):
        return call.args[index]
    return next((k.value for k in call.keywords if k.arg == keyword), None)


def open_rule(mode) -> str:
    """READ for open's default mode and for a literal mode without w, a, x and +; WRITE for any other mode."""
    if mode is None:
        return READ
    literal = isinstance(mode, ast.Constant) and isinstance(mode.value, str)
    return READ if literal and not set(mode.value) & set("wax+") else WRITE


def flags_rule(flags) -> str:
    """READ when os.open's flags join only flags of READ_ONLY_FLAGS with |, as os.O_RDONLY | os.O_BINARY does; WRITE
    for any other flags."""
    def read_only(node) -> bool:
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.BitOr):
            return read_only(node.left) and read_only(node.right)
        return isinstance(node, ast.Attribute) and node.attr in READ_ONLY_FLAGS

    return READ if isinstance(flags, ast.AST) and read_only(flags) else WRITE


def access(call: ast.Call, names: dict) -> tuple | None:
    """(the file access that call makes, its rule, the arguments that hold its paths), or None for any other call.
    The access is named by its dotted name, by the method's name (METHODS) or as "Path.<method>". A path argument that
    call does not give positionally is None, and so is the path of a pathlib method, which is its object."""
    func = call.func
    name = dotted(func, names)
    first = call.args[:1] or [None]
    if name in OPENS:
        return name, open_rule(argument(call, 1, "mode")), first
    if name == "os.open":
        return name, flags_rule(argument(call, 1, "flags")), first
    if name in RENAMES:
        return name, WRITE, (call.args + [None, None])[:2]
    if name in CALLS:                          # before shutil's rule, so that shutil.rmtree stays forbidden
        return name, CALLS[name], first
    if (name or "").startswith("shutil."):
        given = call.args + [k.value for k in call.keywords if k.arg is None or k.arg in SHUTIL_PATHS]
        return name, WRITE, given or [None]
    last = name.rsplit(".", 1)[-1] if name else getattr(func, "attr", None)
    if last in METHODS:
        return last, METHODS[last], first
    if isinstance(func, ast.Attribute) and func.attr in PATH_METHODS and not (
            isinstance(func.value, ast.Name) and func.value.id in names):     # a module's function, not a Path's
        return "Path." + func.attr, PATH_METHODS[func.attr] or open_rule(argument(call, 0, "mode")), [None]
    return None


def in_memory(node, names: dict, buffers: set) -> bool:
    """True for a direct call of io.BytesIO and for a name in buffers."""
    return ((isinstance(node, ast.Call) and dotted(node.func, names) == "io.BytesIO")
            or (isinstance(node, ast.Name) and node.id in buffers))


def buffer_names(tree: ast.AST, names: dict) -> set:
    """The names that the module binds to a new io.BytesIO and to nothing else: each binding of the name anywhere in
    the module is `name = io.BytesIO(...)` or `with io.BytesIO(...) as name`. A name that is also bound in any other way
    (another assignment, an argument, a loop, an import, a def, an except clause, a global statement) is left out."""
    kept = set()                               # the Name nodes that bind a new io.BytesIO
    for node in ast.walk(tree):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and in_memory(node.value, names, set())):
            kept.add(node.targets[0])
        elif (isinstance(node, ast.withitem) and isinstance(node.optional_vars, ast.Name)
              and in_memory(node.context_expr, names, set())):
            kept.add(node.optional_vars)
    buffers, other = set(), set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and not isinstance(node.ctx, ast.Load):
            (buffers if node in kept else other).add(node.id)
        elif isinstance(node, ast.alias):
            other.add((node.asname or node.name).split(".")[0])
        elif isinstance(node, ast.arg):
            other.add(node.arg)
        elif isinstance(node, (ast.Global, ast.Nonlocal)):
            other.update(node.names)
        elif isinstance(getattr(node, "name", None), str):        # def, class, except, match and type parameter names
            other.add(node.name)
        elif isinstance(getattr(node, "rest", None), str):        # the **rest of a mapping pattern
            other.add(node.rest)
    return buffers - other


def obeys(rule: str, args: list, names: dict, buffers: set) -> bool:
    """True when each path argument in args is in memory or a direct call of a guard that rule accepts (GUARDS);
    False for a forbidden call, whatever its arguments."""
    if rule == FORBIDDEN:
        return False
    return all(in_memory(arg, names, buffers)
               or (isinstance(arg, ast.Call) and dotted(arg.func, names) in GUARDS[rule]) for arg in args)


def scan(source: str, filename: str) -> tuple[list, list]:
    """(the file accesses of source that break their rule, as "file:line access (rule)", the ones among them that
    EXCEPTIONS allows, as (file, function, access, rule)), in source order; the function is the innermost def around
    the call."""
    tree = ast.parse(source, filename)
    names = imported_names(tree)
    buffers = buffer_names(tree, names)
    broken, allowed = [], []

    def visit(node, function):
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.Call):
                found = access(child, names)
                if found is not None and not obeys(found[1], found[2], names, buffers):
                    key = (filename, function, found[0], found[1])
                    if key in EXCEPTIONS:
                        allowed.append(key)
                    else:
                        broken.append(f"{filename}:{child.lineno} {found[0]} ({found[1]})")
            visit(child, child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function)

    visit(tree, None)
    return broken, allowed


def test_no_unguarded_io():
    # AST scan of scripts/isaac/*.py except paths.py, smoke_cube.py and ros2_bridge_check.py: every read (the module
    # docstring lists the calls) takes as its path argument a direct call of paths.check_allowed or
    # paths.check_writable, every write a direct call of paths.check_writable, and no call deletes a file or saves a
    # stage. The one named exception is render_frames.isaac_release's read of isaacsim's VERSION file (ruling R26),
    # pinned by file, function and rule. The failure lists file:line of each other call.
    scanned, broken, allowed = [], [], []
    for path in sorted(glob.glob(os.path.join(ISAAC_DIR, "*.py"))):
        name = os.path.basename(path)
        if name in LEFT_OUT:
            continue
        with open(path, encoding="utf-8") as f:
            found, excepted = scan(f.read(), name)
        scanned.append(name)
        broken += found
        allowed += excepted
    assert set(MODULES) <= set(scanned)
    assert broken == [], ("file accesses that break their rule (a read takes a direct paths.check_allowed or "
                          "paths.check_writable call, a write a direct paths.check_writable call, and no call deletes "
                          "a file or saves a stage):\n" + "\n".join(broken))
    assert allowed == [("render_frames.py", "isaac_release", "open", READ)]


# Beyond the brief's list: the scan itself finds each kind of access under its rule, accepts only a direct call of a
# guard of that rule, resolves the imports (inside functions too), keeps in-memory buffers apart from paths and allows
# the exception in its file, its function and its rule only.

# Each call given no guard, the read guard and the write guard ({} and {0} stand for the path argument): a read takes
# either guard, a write the write guard only, and a deletion neither.
READS = [("open({})", "open"), ('open({}, "rb")', "open"), ('io.open({}, "r")', "io.open"),
         ("gzip.open({})", "gzip.open"), ("tarfile.open({})", "tarfile.open"),
         ("zipfile.ZipFile({})", "zipfile.ZipFile"), ("Image.open({})", "PIL.Image.open"),
         ("np.load({})", "numpy.load"), ("np.fromfile({}, np.uint8)", "numpy.fromfile"),
         ("cv2.imread({})", "cv2.imread"), ("os.listdir({})", "os.listdir"), ("os.scandir({})", "os.scandir"),
         ("os.walk({})", "os.walk"), ("glob.glob({})", "glob.glob"), ("Usd.Stage.Open({})", "pxr.Usd.Stage.Open"),
         ("Sdf.Layer.FindOrOpen({})", "pxr.Sdf.Layer.FindOrOpen"), ("stage_utils.open_stage({})", "open_stage"),
         ("os.open({}, os.O_RDONLY | os.O_BINARY)", "os.open")]
WRITES = [('open({}, "w")', "open"), ('open({}, "ab")', "open"), ('open({}, "xb")', "open"), ('open({}, "r+")', "open"),
          ('open({}, mode="w")', "open"), ("open({}, mode)", "open"), ('io.open({}, "wb")', "io.open"),
          ('gzip.open({}, "wb")', "gzip.open"), ('tarfile.open({}, "w:gz")', "tarfile.open"),
          ('zipfile.ZipFile({}, "w")', "zipfile.ZipFile"),
          ("np.save({}, a)", "numpy.save"), ("np.savez({}, a=a)", "numpy.savez"),
          ("np.savez_compressed({}, a=a)", "numpy.savez_compressed"), ("a.tofile({})", "tofile"),
          ("cv2.imwrite({}, a)", "cv2.imwrite"), ("os.makedirs({}, exist_ok=True)", "os.makedirs"),
          ("os.mkdir({})", "os.mkdir"), ("os.open({}, os.O_WRONLY | os.O_CREAT)", "os.open"),
          ("os.open({}, os.O_RDONLY | os.O_CREAT)", "os.open"), ("os.open({}, flags)", "os.open"),
          ("stage.GetRootLayer().Export({})", "Export"), ("Usd.Stage.CreateNew({})", "pxr.Usd.Stage.CreateNew"),
          ("Sdf.Layer.CreateNew({})", "pxr.Sdf.Layer.CreateNew"), ("os.rename({0}, {0})", "os.rename"),
          ("os.replace({0}, {0})", "os.replace"), ("shutil.copy({0}, {0})", "shutil.copy"),
          ("shutil.move({0}, dst={0})", "shutil.move")]
DELETIONS = [("os.remove({})", "os.remove"), ("os.unlink({})", "os.unlink"), ("os.rmdir({})", "os.rmdir"),
             ("os.removedirs({})", "os.removedirs"), ("os.renames({0}, {0})", "os.renames"),
             ("shutil.rmtree({})", "shutil.rmtree")]
GIVEN = ("p", "paths.check_allowed(p)", "paths.check_writable(p)")


def guard_matrix() -> list:
    """(the line, what the scan reports for it or None) for each call of READS, WRITES and DELETIONS given each
    argument of GIVEN."""
    cases = []
    for calls, rule, passing in ((READS, READ, GIVEN[1:]), (WRITES, WRITE, GIVEN[2:]), (DELETIONS, FORBIDDEN, ())):
        for call, name in calls:
            cases += [(call.format(arg), None if arg in passing else f"{name} ({rule})") for arg in GIVEN]
    return cases


OTHER_CASES = [
    # no path argument at all, and a mode that **kwargs may hold
    ("os.listdir()", "os.listdir (read)"),
    ("open(paths.check_allowed(p), **flags)", "open (write)"),
    # both paths of a rename and every path argument of shutil take the write guard; other keywords are not paths
    ("os.rename(paths.check_writable(p), q)", "os.rename (write)"),
    ("os.replace(paths.check_allowed(p), paths.check_writable(q))", "os.replace (write)"),
    ("shutil.copy(paths.check_allowed(p), p)", "shutil.copy (write)"),
    ("shutil.copy(paths.check_writable(p), q)", "shutil.copy (write)"),
    ("shutil.copy(paths.check_allowed(p), paths.check_writable(q))", "shutil.copy (write)"),
    ("shutil.copytree(paths.check_writable(p), paths.check_writable(q), dirs_exist_ok=False)", None),
    # a stage's or a layer's Save, a stage's SaveSessionLayers, Kit's stage saves, and a deletion of anything
    ("stage.Save()", "Save (forbidden)"),
    ("layer.Save()", "Save (forbidden)"),
    ("stage.GetRootLayer().Save()", "Save (forbidden)"),
    ("stage.SaveSessionLayers()", "SaveSessionLayers (forbidden)"),
    ("stage_utils.save_stage(p)", "save_stage (forbidden)"),
    ("stage_utils.save_as_stage(p)", "save_as_stage (forbidden)"),
    ("os.remove(io.BytesIO())", "os.remove (forbidden)"),
    # pathlib's methods: the path is the object, so a guard call as the argument does not count
    ("path.open()", "Path.open (read)"),
    ('path.open("wb")', "Path.open (write)"),
    ("path.read_bytes()", "Path.read_bytes (read)"),
    ("path.read_text()", "Path.read_text (read)"),
    ("path.write_bytes(paths.check_writable(p))", "Path.write_bytes (write)"),
    ('path.write_text("")', "Path.write_text (write)"),
    ("path.unlink()", "Path.unlink (forbidden)"),
    ("path.rmdir()", "Path.rmdir (forbidden)"),
    ("path.mkdir(parents=True)", "Path.mkdir (write)"),
    ("path.touch()", "Path.touch (write)"),
    ("path.rename(q)", "Path.rename (write)"),
    ('"a".replace("a", "b")', None),                    # str.replace, whose name Path.replace shares, is not scanned
    # in memory: io.BytesIO(...) and a name that the module binds to one and to nothing else
    ("np.save(io.BytesIO(), a)", None),
    ('np.load(BytesIO(b""))', None),
    ("buf = io.BytesIO()", None),
    ("np.save(buf, a)", None),
    ("np.load(buf)", None),
    ("with io.BytesIO() as mem: np.savez(mem, a=a)", None),
    ("twice = io.BytesIO()", None),
    ("twice = p", None),
    ("np.save(twice, a)", "numpy.save (write)"),
    ("shared = io.BytesIO()", None),
    ("np.save(shared, a)", "numpy.save (write)"),          # shared is a parameter of shared_is_a_path_here
    # a path checked on an earlier line, a guard under another module name and the helpers of paths
    ("checked = paths.check_writable(p)", None),
    ("np.save(checked, a)", "numpy.save (write)"),
    ("np.save(P.check_writable(p), a)", None),
    ('paths.read_bytes(p), paths.read_json(p), paths.write_new(p, b""), paths.make_folder(p)', None),
    ("paths.load_npy(p), paths.load_npz(p), paths.npy_bytes(a), paths.npz_bytes(a=a)", None),
    ('os.path.join(p, "x"), os.path.exists(p), stage.GetRootLayer().ExportToString(), Usd.Stage.CreateInMemory()',
     None),
]
CASES = guard_matrix() + OTHER_CASES
HEAD = '''
import glob, gzip, io, os, shutil, tarfile, zipfile
import cv2
import numpy as np
from io import BytesIO
from PIL import Image
from pxr import Sdf, Usd
import paths
import paths as P


def calls(p, q, a, stage, layer, path, mode, flags):
    import isaacsim.core.experimental.utils.stage as stage_utils
'''
TAIL = '''

def shared_is_a_path_here(shared, a):
    np.save(shared, a)


def isaac_release(p):
    open(p)
    open(p, "w")
'''
SNIPPET = HEAD + "".join(f"    {line}\n" for line, _ in CASES) + TAIL
SHARED = ("np.save(shared, a)", "numpy.save (write)")
RELEASE_READ = ("open(p)", "open (read)")
RELEASE_WRITE = ('open(p, "w")', "open (write)")


def findings(filename: str) -> tuple[list, list]:
    """(the scan's findings in SNIPPET under filename as (the line, "access (rule)"), the exceptions it allows)."""
    broken, allowed = scan(SNIPPET, filename)
    lines = SNIPPET.splitlines()
    found = [(lines[int(entry.split(":")[1].split()[0]) - 1].strip(), entry.split(" ", 1)[1]) for entry in broken]
    return found, allowed


def test_the_scan_finds_each_kind_of_file_access():
    expected = [(line, report) for line, report in CASES if report]
    found, allowed = findings("snippet.py")
    assert found == expected + [SHARED, RELEASE_READ, RELEASE_WRITE]
    assert allowed == []
    found, allowed = findings("render_frames.py")       # the exception: its file, its function and its read only
    assert found == expected + [SHARED, RELEASE_WRITE]
    assert allowed == [("render_frames.py", "isaac_release", "open", READ)]
