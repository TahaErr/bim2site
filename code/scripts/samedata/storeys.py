"""The storey table of a shared plan: format samedata-storeys/1 (M5 plan Task 18).

The table keeps the storey of every frame's camera and of every instance that a plan's draws hold, so that the
labels of the three simulators can be split by storey later (the user's night leave of 13 Dec 2026: generate all the
data first, keep storey information with the labels and decide training and test later). It is written once, as
work/out/samedata/plans/<name>.storeys.json beside the plan, in LF bytes (paths.json_bytes: json.dumps with indent 1
and a newline, the form of plan.plan_bytes), and it is never rewritten.

The table is a JSON object with exactly these keys, in this order:
- format "samedata-storeys/1";
- plan_sha256: the sha256 of the plan's bytes (plan.plan_bytes), which the plan's .sha256 file holds;
- frames: {frame key: camera_storey} of every frame of the plan, in the plan's order (null for drone poses);
- draws: {draw key: {instance value: storey}} of every draw of the plan, in the plan's order. An instance value is a
  value of inst.png (instance id + 1) written as a string; the values come in ascending order, each with its storey
  index, an integer, or null where its source gives no integer storey (no instance of the base scene does).

The instance values of a draw are those that the 2.5-D copy draws for it (scene25d.build), with the storeys that the
browser's own instance records give them (meta.json's instances):
- the body of an element that states.body_drawn keeps: the element's storey in scene.json, 0 to 6 in the base scene
  (storey 6 holds the roof's slab and beams, which have no storey record);
- the parts of a column or wall (parts.draw_parts' vertical) and the ceiling plywood under a slab or beam (its deck):
  their host's storey, so that the plywood of a formwork_deck storey k takes storey k + 1, the storey of the slab or
  beam that it forms;
- a page prop: the storey that it stands on (the props of clutter.page_layout, from parts.prop_layout of that
  storey);
- a site item of clutter.page_layout (the generator's call, without a vehicle disc, as scene25d.build makes it): the
  item's storey; the props of a prop field take their field's storey.
The ground and the sky (value 0) are absent. The draw's effective states come from scene25d.effective, which stops
(ValueError) on a draw whose storey records are not the port's; nothing is written then.

Interface:
    storey_table(plan) -> dict; draw_storeys(pkg, draw) -> dict[int, int | None]; table_bytes(table) -> bytes;
    table_path(plan_name) -> str; write_table(plan_name) -> str; main(argv) -> int:

    PYTHONIOENCODING=utf-8 python -B scripts/samedata/storeys.py --plan <name>

write_table takes a plain plan name only (ValueError otherwise, before anything is read), refuses an existing table
(FileExistsError, before the plan is read) and creates the file with mode "xb" (plan.write_new). plan.PLANS_DIR is
read at call time (the tests point it at pytest's tmp_path). The module imports the 2.5-D copy's scene25d and Isaac's
engine-free ports (clutter, parts, paths, states) and copies none of them.
"""
from __future__ import annotations

import argparse
import json
import numbers
import os
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _folder in (_HERE, os.path.join(_HERE, "sim25d")):
    if _folder not in sys.path:
        sys.path.append(_folder)

import plan  # noqa: E402  (it puts scripts/isaac on sys.path)
import scene25d  # noqa: E402
import clutter  # noqa: E402
import parts  # noqa: E402
import paths  # noqa: E402
import states  # noqa: E402

FORMAT = "samedata-storeys/1"
TABLE_KEYS = ("format", "plan_sha256", "frames", "draws")
SUFFIX = ".storeys.json"


def _storey(value) -> int | None:
    """A storey as the table holds it: value as an int when it is an integer (not a bool), else None."""
    return int(value) if isinstance(value, numbers.Integral) and not isinstance(value, bool) else None


def draw_storeys(pkg, draw: dict) -> dict[int, int | None]:
    """{instance value: storey} of a plan draw record in the scene package pkg (module docstring), in ascending order
    of value. ValueError from scene25d.effective for a draw whose storey records are not the port's, when the page's
    props are not those of parts.draw_parts or the clutter ids do not start after them (as scene25d.build checks), and
    when one value would take two storeys."""
    eff = scene25d.effective(pkg, draw)
    els = pkg.elements
    out: dict[int, int | None] = {}

    def put(value: int, storey) -> None:
        storey = _storey(storey)
        if out.setdefault(value, storey) != storey:
            raise ValueError(f"draw {draw['key']}: instance value {value} lies on storey {out[value]} and {storey}")

    for el in els:
        if el.count > 0 and states.body_drawn(el, eff):
            put(el.id + 1, el.storey)
    drawn = parts.draw_parts(pkg, eff)
    for host, vp in drawn.vertical.items():
        if vp.boxes or vp.bars:
            put(host + 1, els[host].storey)
    for host, items in drawn.deck.items():
        if items:
            put(host + 1, els[host].storey)
    page = clutter.page_layout(pkg, eff, draw["scene_draw"])
    if [prop for _, prop in page.props] != list(drawn.props):
        raise ValueError(f"draw {draw['key']}: the page's props are not those of parts.draw_parts")
    if page.first_id != len(els) + len(drawn.props):
        raise ValueError(f"draw {draw['key']}: the clutter ids start at {page.first_id}, not after the "
                         f"{len(drawn.props)} page props")
    for k, prop in page.props:
        put(prop.id + 1, k)
    for it in page.layout.items:
        for ident in scene25d.clutter_part_ids(it, page.field_prop_ids):
            put(ident + 1, it["storey"])
    return dict(sorted(out.items()))


def storey_table(plan_: dict) -> dict:
    """The storey table of plan_ (plan.read_plan or plan.build_plan; plan.check_plan first), as the module docstring
    gives it."""
    plan.check_plan(plan_)
    pkg = scene25d.load_package()
    frames = {f["key"]: f["camera_storey"] for f in plan_["frames"]}
    draws = {d["key"]: {str(value): storey for value, storey in draw_storeys(pkg, d).items()}
             for d in plan_["draws"]}
    return dict(zip(TABLE_KEYS, (FORMAT, plan.sha256(plan.plan_bytes(plan_)), frames, draws)))


def table_bytes(table: dict) -> bytes:
    """The bytes of a table file: paths.json_bytes (json.dumps with indent 1, no NaN, and a newline; utf-8, LF)."""
    return paths.json_bytes(table)


def table_path(plan_name: str) -> str:
    """plan.PLANS_DIR/<plan_name>.storeys.json, PLANS_DIR read at call time; ValueError for a name that is not
    plain."""
    if not paths.is_plain(plan_name):
        raise ValueError(f"{plan_name!r} is not a plain plan name (letters, digits, '_' and '-')")
    return os.path.join(plan.PLANS_DIR, plan_name + SUFFIX)


def write_table(plan_name: str) -> str:
    """Write the storey table of the plan plan_name (plan.read_plan of the plain name) as table_path(plan_name) and
    return that path. ValueError for a name that is not plain and FileExistsError for an existing table, both before
    the plan is read; the file is created with mode "xb" (plan.write_new), so a table that appears meanwhile is not
    overwritten either."""
    path = table_path(plan_name)
    if os.path.lexists(path):
        raise FileExistsError(f"{path} exists; a storey table is written once and never rewritten")
    data = table_bytes(storey_table(plan.read_plan(plan_name)))
    plan.write_new(path, data)
    return path


def main(argv: list[str] | None = None) -> int:
    """Write the storey table of --plan and print its path and counts; 0 when it is written."""
    ap = argparse.ArgumentParser(description="Write the storey table of a shared plan beside it.")
    ap.add_argument("--plan", required=True, help="a plan name in work/out/samedata/plans (a plain name)")
    args = ap.parse_args(argv)
    path = write_table(args.plan)
    with open(path, "rb") as f:
        table = json.loads(f.read().decode("utf-8"))
    values = sum(len(v) for v in table["draws"].values())
    print(f"{paths.shown(path)}: {len(table['frames'])} frames, {len(table['draws'])} draws, {values} instance "
          f"values; plan sha256 {table['plan_sha256']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
