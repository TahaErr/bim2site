"""M3 Task 10: the realistic look's texture bake (pbr_bake.py): colour maps per record and wear level, packed and normal
maps per family and wear level, written as PNG files with their index pbr.json."""
import os

import cv2
import numpy as np
import pytest

import paths
import pbr
import pbr_bake as B
from conftest import import_closure

SMALL = ("paint", "skin")                      # families of 512 px for the written bakes


def keys_of(family) -> list:
    return [k for k, r in pbr.RECORDS.items() if r.family == family]


def within(a, b, rel, floor) -> bool:
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return bool(np.all(np.abs(a - b) <= np.maximum(rel * np.abs(b), floor)))


def test_families_cover_the_records():
    # FAMILIES has every family name pbr gives a record, with a tile and a size; a family's records share its metallic
    assert set(B.FAMILIES) == set(pbr.FAMILY_NAMES) and B.WEAR == ("v0", "v1", "v2") and B.PBR_SEED == 20261208
    for key, rec in pbr.RECORDS.items():
        assert rec.metallic == B.FAMILIES[rec.family].metallic, key
    porous = {f for f, fam in B.FAMILIES.items() if fam.porous}
    assert porous == {"concrete", "masonry", "timber", "plywood_raw", "soil", "sand", "paper"}
    assert (B.FAMILIES["slab_dirt"].tile_m, B.FAMILIES["slab_dirt"].n) == (12.0, 4096)


def test_bake_deterministic(tmp_path):
    # two bakes of a family into tmp folders give equal bytes
    a, b = tmp_path / "a", tmp_path / "b"
    B.write_bake(str(a), families=("paint",))
    B.write_bake(str(b), families=("paint",))
    names = sorted(os.listdir(a))
    assert names == sorted(os.listdir(b)) and len(names) == 3 * (len(keys_of("paint")) + 2) + 1
    for name in names:
        assert (a / name).read_bytes() == (b / name).read_bytes(), name


def test_colour_means():
    # every record's v0 colour mean within 2 % of its colour or 0.002, whichever is larger; slab_dirt's unsoiled base
    # layer, soil False, in place of its v0
    for key, rec in pbr.RECORDS.items():
        colour = B.bake_colour(key, "v0", soil=rec.family != "slab_dirt")
        assert colour.dtype == np.float32 and colour.shape == (B.FAMILIES[rec.family].n,) * 2 + (3,), key
        assert within(colour.reshape(-1, 3).mean(axis=0, dtype=np.float64), rec.colour, 0.02, 0.002), key
        assert colour.min() >= 0.0 and colour.max() <= 1.0, key


def test_packed_scale():
    # mean r x scale equals the record's roughness within 0.01; g, b and a scale 1
    for family in B.FAMILIES:
        for wear in B.WEAR:
            mean_r = float(B.bake_packed(family, wear)[..., 0].mean(dtype=np.float64))
            for key in keys_of(family):
                scale = B.packed_scale(key, wear)
                assert abs(mean_r * scale[0] - pbr.RECORDS[key].roughness) <= 0.01, (key, wear)
                assert tuple(scale[1:]) == (1.0, 1.0, 1.0)


def test_metal_and_wear():
    # metallic 1.0 over a metal's v0, 0.0 over a dielectric's v0, 1.0 on the bare-steel chips of a paint's v2, and for
    # every record the mean of its family's v0 packed blue channel equals its metallic within 0.01
    for family, fam in B.FAMILIES.items():
        blue = B.bake_packed(family, "v0")[..., 2]
        assert np.all(blue == fam.metallic), family
    chips = B.bake_masks("paint", "v2")["chips_steel"]
    assert chips.any() and np.all(B.bake_packed("paint", "v2")[..., 2][chips] == 1.0)
    for key, rec in pbr.RECORDS.items():
        assert abs(float(B.bake_packed(rec.family, "v0")[..., 2].mean(dtype=np.float64)) - rec.metallic) <= 0.01, key


def test_damp_patches():
    # inside the damp mask, bake_colour(key, "v2") equals lerp(dry, wet_albedo(dry), w) of bake_colour(key, "v2",
    # wet=False) within 3 % or 0.002; no damp pixel in a fabric, skin or floor dirt (slab_dirt) map
    for key in ("concrete_aged", "brick", "timber_fresh", "plywood_raw", "soil_dry", "sand", "paper_white"):
        family = pbr.RECORDS[key].family
        w = B.bake_masks(family, "v2")["wet"]
        inside = w > 0
        assert inside.mean() > 0.01, key
        wet, dry = B.bake_colour(key, "v2"), B.bake_colour(key, "v2", wet=False)
        expect = dry + (pbr.wet_albedo(dry.astype(np.float64)) - dry) * w[..., None]
        assert within(wet[inside], expect[inside], 0.03, 0.002), key
        assert np.array_equal(wet[~inside], dry[~inside]), key
    for family in ("fabric", "skin", "slab_dirt"):
        assert not B.bake_masks(family, "v2")["wet"].any(), family
        for key in keys_of(family):
            assert np.array_equal(B.bake_colour(key, "v2"), B.bake_colour(key, "v2", wet=False)), key


def test_masks_coincide():
    # for every record of a family with chips, the bare-steel chip pixels of its v2 colour map are exactly the pixels
    # where the family's v2 packed map has metallic 1; no family has a film any more (the late round of 8 Dec), so
    # every packed map's clearcoat (g) and coat roughness (a) are 0
    packed = B.bake_packed("paint", "v2")
    for key in keys_of("paint"):
        bare = np.all(np.abs(B.bake_colour(key, "v2") - np.array(B.BARE_STEEL, np.float32)) < 1e-6, axis=-1)
        assert bare.any() and np.array_equal(bare, packed[..., 2] == 1.0), key
    for family in B.FAMILIES:
        for wear in B.WEAR:
            packed = B.bake_packed(family, wear)
            assert not packed[..., 1].any() and not packed[..., 3].any(), (family, wear)


def test_floor_dirt_dust_and_stains():
    # the floor dirt (slab_dirt, whole slabs, soffits included) lays oil, cement paste and dust only: each over its
    # share of the level's soiled area (COVERAGE), no mud, no damp patch, no film; the split's shares sum to 1
    split = B.COVERAGE["soiling_split"]
    assert set(split) == {"oil", "cement", "dust"} and sum(split.values()) == pytest.approx(1.0)
    assert "puddles" not in B.COVERAGE
    for wear, share in B.COVERAGE["soiling"].items():
        m = B.bake_masks("slab_dirt", wear)
        assert "mud" not in m and "films" not in m and not m["wet"].any() and not m["stains"].any(), wear
        for name in ("oil", "cement", "dust"):
            assert (m[name] > 0).mean() == pytest.approx(share * split[name], abs=0.002), (wear, name)


def test_dust_colour():
    # the v1 pixels of dust coverage at least 0.9 lie within 0.01 of pbr.DUST
    for family in B.FAMILIES:
        dust = B.bake_masks(family, "v1")["dust"] >= 0.9
        assert dust.any(), family
        colour = B.bake_colour(keys_of(family)[0], "v1")
        assert np.all(np.abs(colour[dust] - np.array(pbr.DUST, np.float32)) <= 0.01), family


def test_normals_unit():
    for family in B.FAMILIES:
        for wear in B.WEAR:
            normal = B.bake_normal(family, wear)
            assert normal.dtype == np.float32 and normal.shape[-1] == 3
            assert np.allclose(np.linalg.norm(normal, axis=-1), 1.0, atol=1e-5) and normal[..., 2].min() > 0


def test_tileable():
    # the jump across the wrap seam is no larger than the largest jump between neighbouring columns (rows likewise),
    # a jump between two columns being their mean absolute difference: a per-pixel maximum would fail one periodic map
    # in n by chance, the seam being one of its n neighbouring pairs
    maps = [B.bake_colour(keys_of(f)[0], w) for f, w in (("concrete", "v2"), ("timber", "v1"), ("paint", "v2"),
                                                          ("fabric", "v0"), ("slab_dirt", "v2"))]
    maps += [B.bake_packed(f, "v2") for f in ("concrete", "paint", "slab_dirt")]
    maps += [B.bake_normal(f, "v2") for f in ("timber", "galvanised_new", "aluminium")]
    for m in maps:
        for axis in (0, 1):
            other = tuple(a for a in range(m.ndim) if a != axis)
            inner = np.abs(np.diff(m, axis=axis)).mean(axis=other, dtype=np.float64).max()
            seam = np.abs(np.take(m, 0, axis=axis) - np.take(m, -1, axis=axis)).mean(dtype=np.float64)
            assert seam <= inner


def test_index_and_spaces(tmp_path):
    # pbr.json: colour maps "sRGB", packed and normal "raw"; one entry per record, family and wear level of the bake;
    # the records, the REALISTIC map, the scales, the coverage and the code hashes of the import closure
    out = tmp_path / "pbr"
    index = B.write_bake(str(out), families=SMALL)
    assert paths.read_json(str(out / "pbr.json")) == index and index["seed"] == B.PBR_SEED
    expect = {(k, w, "colour") for f in SMALL for k in keys_of(f) for w in B.WEAR}
    expect |= {(f, w, kind) for f in SMALL for w in B.WEAR for kind in ("packed", "normal")}
    assert {(s["name"], s["wear"], s["kind"]) for s in index["sets"]} == expect and len(index["sets"]) == len(expect)
    for s in index["sets"]:
        assert s["colour_space"] == ("sRGB" if s["kind"] == "colour" else "raw")
        family = pbr.RECORDS[s["name"]].family if s["kind"] == "colour" else s["name"]
        assert (s["tile_m"], s["n"]) == (B.FAMILIES[family].tile_m, B.FAMILIES[family].n)
        if s["kind"] == "colour" and s["wear"] == "v0":
            assert within(s["mean_linear"], pbr.RECORDS[s["name"]].colour, 0.02, 0.004), s["name"]
    assert index["records"] == {k: {**r._asdict(), "colour": list(r.colour), "nonvisual": [r.nonvisual[0],
                                    r.nonvisual[1], list(r.nonvisual[2])], "sources": [list(s) for s in r.sources]}
                                for k, r in pbr.RECORDS.items()}
    assert index["realistic"] == pbr.REALISTIC and index["coverage"] == B.COVERAGE
    assert index["scales"] == {k: {w: list(B.packed_scale(k, w)) for w in B.WEAR} for f in SMALL for k in keys_of(f)}
    assert set(B.CODE_FILES) == import_closure("pbr_bake.py") and index["code"] == paths.code_hashes(*B.CODE_FILES)
    assert set(index["versions"]) == {"python", "numpy", "cv2"}


def test_png_channels(tmp_path):
    # each written PNG, decoded with cv2 and turned back, equals its baked array, and pbr.json's sha256_rgba is that
    # array's
    out = tmp_path / "pbr"
    index = B.write_bake(str(out), families=("skin",))
    for s in index["sets"]:
        if s["kind"] == "colour":
            expect = B.rgba_of("colour", B.bake_colour(s["name"], s["wear"]))
        elif s["kind"] == "packed":
            expect = B.rgba_of("packed", B.bake_packed(s["name"], s["wear"]))
        else:
            expect = B.rgba_of("normal", B.bake_normal(s["name"], s["wear"]))
        decoded = cv2.cvtColor(cv2.imread(str(out / s["png"]), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        assert decoded.dtype == np.uint8 and np.array_equal(decoded, expect), s["png"]
        assert s["sha256_rgba"] == paths.sha256(expect.tobytes())
        assert s["sha256_png"] == paths.sha256((out / s["png"]).read_bytes())


def test_refuses_existing_out(tmp_path, capsys):
    out = tmp_path / "pbr"
    out.mkdir()
    with pytest.raises(SystemExit) as stop:
        B.main(["--out", str(out)])
    assert "rename" in str(stop.value) and os.listdir(out) == []
    B.main(["--out", str(tmp_path / "small"), "--families", "skin"])
    assert capsys.readouterr().out.strip() == (f"baked {3 * (len(keys_of('skin')) + 2)} maps of "
                                              f"{len(keys_of('skin'))} materials and 1 families")
