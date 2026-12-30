"""M3 Task 9: the realistic look's material table (pbr.py), its sources and the browser look of the site mats."""
import math
import re

import clutter
import jsnum
import look
import pbr
import site_extra

STAGE_KEYS = {"concrete", "beam", "slab", "soil", "film", "raw", "timber", "steel", "rebar", "slab_dirt_0",
              "slab_dirt_1", "slab_dirt_2", "inner", "base", "head", *(f"clamp_{k}" for k in range(5)),
              *(f"outer_{k}" for k in range(4))}
# Isaac Sim 6.2's non-visual names (isaacsim.core.experimental.materials data/specifications base.csv, coating.csv and
# attribute.csv; materials.md section 2.4)
BASES = {"none", "aluminum", "steel", "oxidized_steel", "iron", "oxidized_iron", "silver", "brass", "bronze",
         "oxidized_Bronze_Patina", "tin", "plastic", "fiberglass", "carbon_fiber", "vinyl", "plexiglass", "pvc",
         "nylon", "polyester", "clear_glass", "frosted_glass", "one_way_mirror", "mirror", "ceramic_glass", "asphalt",
         "concrete", "leaf_grass", "dead_leaf_grass", "rubber", "wood", "bark", "cardboard", "paper", "fabric", "skin",
         "fur_hair", "leather", "marble", "brick", "stone", "gravel", "dirt", "mud", "water", "salt_water", "snow",
         "ice", "calibration_lambertian"}
COATINGS = {"none", "paint", "clearcoat", "paint_clearcoat"}
ATTRIBUTES = {"emissive", "retroreflective", "single_sided", "visually_transparent"}
# Task 10's families (the plan's Task 10 text; the earlier task owns the names, pre-flight row 37)
FAMILIES = {"concrete", "slab", "slab_dirt", "soil", "film", "plywood_raw", "timber", "paint", "galvanised_new",
            "galvanised_aged", "aluminium", "rust", "plastic", "rubber", "fabric", "skin", "paper", "masonry", "rubble",
            "sand"}
SOURCE_KEYS = {"spectraldb", "physicallybased", "lbnl_concrete", "lagarde_2011", "lagarde_2013", "lekner_dorf_1988",
               "twomey_1986", "lobell_asner_2002", "jensen_1999", "hsu_wong_1995", "blinn_1982", "openpbr", "iso_20471",
               "cfr_655", "mutcd_2009", "scotchlite_8910", "ral_classic", "kraft_us8114486", "plywood_datasheets",
               "isaac_nonvisual", "rtx_distilling", "lbnl_heat_island", "usd_preview_surface"}


def rec(key):
    return pbr.RECORDS[pbr.REALISTIC[key]]


def test_every_stage_key_has_a_record():
    keys = set(clutter.MATS) | set(site_extra.ADDED_MATS) | STAGE_KEYS
    assert keys <= set(pbr.REALISTIC) and set(pbr.REALISTIC.values()) <= set(pbr.RECORDS)
    assert set(clutter.MATS) | set(site_extra.ADDED_MATS) == set(pbr.BROWSER_SITE)


def test_record_ranges():
    # colours in [0, 0.96] (RAL 1003's red channel is 0.952, materials.md section 6); a metal has metallic 1.0 and
    # every F0 channel >= 0.5, any other metallic 0.0; roughness and clearcoat roughness in [0, 1]; ior in [1.3, 1.6];
    # status M or D names at least one source; a record of status M names the measured object in its note; status E
    # says "estimate"; every source key is in SOURCES, and every SOURCES entry names how it was read (primary,
    # secondary or summary); non-visual names are Isaac Sim 6.2's (materials.md section 2.4)
    assert set(pbr.FAMILY_NAMES) == FAMILIES and set(pbr.SOURCES) == SOURCE_KEYS
    for key, r in pbr.RECORDS.items():
        assert r.key == key and r.status in ("M", "D", "E") and r.family in FAMILIES, key
        assert len(r.colour) == 3 and all(0.0 <= c <= 0.96 for c in r.colour), key
        assert r.metallic in (0.0, 1.0) and (r.metallic == 0.0 or min(r.colour) >= 0.5), key
        assert 0.0 <= r.roughness <= 1.0 and 0.0 <= r.clearcoat <= 1.0 and 0.0 <= r.clearcoat_roughness <= 1.0, key
        assert 1.3 <= r.ior <= 1.6, key
        assert r.status == "E" or r.sources, key
        assert r.status != "M" or "measured on " in r.note, key
        assert r.status != "D" or "derived from " in r.note, key
        assert r.status != "E" or "estimate" in r.note, key
        assert all(source in pbr.SOURCES and isinstance(rows, str) for source, rows in r.sources), key
        base, coating, attributes = r.nonvisual
        assert base in BASES and coating in COATINGS and set(attributes) <= ATTRIBUTES, key
    for key, text in pbr.SOURCES.items():
        assert re.search(r"read: (primary|secondary|summary)\b", text) and "https://" in text, key
    assert "2009" in pbr.SOURCES["mutcd_2009"] and "11th edition" in pbr.SOURCES["mutcd_2009"]
    assert "December 2023" in pbr.SOURCES["mutcd_2009"]
    for key in ("iso_20471", "ral_classic"):
        assert "read: secondary" in pbr.SOURCES[key], key
    for key in ("scotchlite_8910", "kraft_us8114486", "lbnl_heat_island"):
        assert "read: summary" in pbr.SOURCES[key], key


def test_named_values():
    assert rec("worker_vest").colour == (0.950, 0.076, 0.005)
    assert rec("worker_vest_yellow").colour == (0.650, 0.855, 0.0)
    assert rec("cone_orange").colour == (0.950, 0.104, 0.0)
    assert rec("concrete").colour == (0.353, 0.318, 0.254)
    assert rec("debris_dark").colour == (0.183, 0.163, 0.125)
    for key in ("worker_vest_band", "retro_white", "barricade_orange"):
        assert "retroreflective" in rec(key).nonvisual[2]


def test_realistic_mapping():
    # the brief's assignments: the formed concrete for concrete and beam; galvanised steel new for the inner tubes and
    # aged for steel, the plates and the galvanised clamp and tube; the stand-ins of another kind and the standard
    # colours are status D. The late round of 8 Dec: whole slabs (no floor_top subsets) read the trowelled slab, the
    # dirt levels slab_soiled, the trowelled slab's colour and roughness under the bake's dust and stains, and the
    # trafficked slab stays as its row's copy that no stage reads
    assert pbr.REALISTIC["concrete"] == pbr.REALISTIC["beam"] == "concrete_aged"
    assert pbr.REALISTIC["slab"] == "slab_trowelled" and "slab_top" not in pbr.REALISTIC
    assert rec("slab").colour == (0.314, 0.291, 0.237)
    assert pbr.REALISTIC["slab_dirt_0"] == pbr.REALISTIC["slab_dirt_1"] == pbr.REALISTIC["slab_dirt_2"] == "slab_soiled"
    soiled = rec("slab_dirt_0")
    assert (soiled.colour, soiled.roughness, soiled.family, soiled.status) == ((0.314, 0.291, 0.237), 0.75,
                                                                              "slab_dirt", "D")
    assert soiled.note.startswith("derived from the trowelled slab") and soiled.sources
    assert pbr.RECORDS["slab_trafficked"].colour == (0.226, 0.209, 0.170)
    assert "slab_trafficked" not in pbr.REALISTIC.values()
    assert rec("inner").metallic == 1.0 and rec("inner").colour == (0.808, 0.844, 0.865)
    galv = {pbr.REALISTIC[k] for k in ("steel", "steel_galv", "clamp_2", "outer_2", "base", "head")}
    assert len(galv) == 1 and rec("steel").colour == (0.204, 0.222, 0.219) and rec("steel").metallic == 0.0
    assert rec("rebar").colour == (0.181, 0.057, 0.017) and rec("rebar").nonvisual[0] == "oxidized_steel"
    assert rec("aluminium").metallic == 1.0 and rec("aluminium").colour == (0.916, 0.923, 0.924)
    for key in ("worker_shirt_olive", "worker_shirt", "plywood_raw", "pallet", "reel_wood", "aluminium", "steel_blue",
                "helmet_red", "barrier_white", "fibreglass_yellow", "worker_vest", "cone_orange"):
        assert rec(key).status == "D", key
    for key in ("concrete", "slab", "timber", "skin", "skin_dark", "rubber", "block_brick", "worker_trousers"):
        assert rec(key).status == "M", key
    assert rec("worker_shirt_olive").colour == (0.212, 0.255, 0.112)
    assert [rec(k).colour for k in ("skin_light", "skin", "skin_tan", "skin_dark")] == [
        (0.577, 0.363, 0.263), (0.494, 0.270, 0.187), (0.382, 0.196, 0.111), (0.065, 0.038, 0.028)]
    for key in ("skin", "skin_dark"):
        assert rec(key).roughness == 0.5 and rec(key).ior == 1.4
    for key in ("worker_trousers", "worker_shirt_denim", "worker_shirt_brown", "worker_trousers_black"):
        assert 0.85 <= rec(key).roughness <= 0.9, key
    assert rec("pet_bottle").colour == (0.55, 0.60, 0.60) and rec("pet_bottle").nonvisual[2] == ()


def test_wet_albedo():
    for rho, factor in ((0.05, 0.53), (0.10, 0.54), (0.20, 0.57), (0.30, 0.60), (0.40, 0.64), (0.50, 0.67),
                        (0.70, 0.77)):
        assert abs(pbr.wet_albedo(rho) / rho - factor) < 0.01


def test_fresnel_and_damp():
    # F0 of ior 1.5 is 0.04; an SCI reading loses F0 and is renormalised; Lagarde's damp rule leaves a dry or
    # non-porous surface as it is and scales a fully wet, fully porous one by 0.6
    assert math.isclose(pbr.f0(1.5), 0.04) and math.isclose(pbr.f0(1.333), (0.333 / 2.333) ** 2)
    assert math.isclose(pbr.diffuse_from_sci(0.5, 1.5), (0.5 - 0.04) / 0.96)
    assert pbr.damp_roughness(0.8, 0.0, 1.0) == 0.8 and pbr.damp_roughness(0.8, 1.0, 0.0) == 0.8
    assert math.isclose(pbr.damp_roughness(0.8, 1.0, 1.0), 0.48)
    assert math.isclose(pbr.damp_roughness(0.8, 0.5, 0.5), 0.8 * (1 - 0.4 * 0.25))
    assert pbr.DUST == (0.45, 0.43, 0.38)


def test_browser_site_look():
    assert pbr.BROWSER_SITE["helmet_red"] == ("flat", look.hex_linear(0xcc261f), 0.55, 0.0)
    assert pbr.BROWSER_SITE["rubber"][2] == 0.88 and pbr.BROWSER_SITE["steel_blue"][0:2] == ("textured", "steel")
    white = (1.0, 1.0, 1.0)
    assert pbr.BROWSER_SITE["timber"] == ("textured", "timber", white, 0.0)
    assert pbr.BROWSER_SITE["plywood_film"] == ("textured", "film", white, 0.0)
    assert pbr.BROWSER_SITE["plywood_raw"] == ("textured", "raw", white, 0.0)
    assert pbr.BROWSER_SITE["rebar"] == ("textured", "rebar", white, 0.12)
    for key in clutter.MATS:
        c = look.hex_linear(int(clutter.MAT_COLORS[key][1:], 16))
        if key.startswith("steel_"):
            assert pbr.BROWSER_SITE[key] == ("textured", "steel", c, 0.08), key
        elif key not in ("timber", "plywood_film", "plywood_raw", "rebar"):
            shiny = re.search("helmet|plastic|vest", key) is not None
            assert pbr.BROWSER_SITE[key] == ("flat", c, 0.55 if shiny else 0.88, 0.0), key
    for key, stand_in in site_extra.ADDED_MATS.items():
        assert pbr.BROWSER_SITE[key] == pbr.BROWSER_SITE[stand_in], key


def test_wear_of():
    # values 0 to 2, deterministic, one per item, and each of the three occurs over 300 item ids
    seen = [pbr.wear_of(20261129, 1, i) for i in range(300)]
    assert set(seen) == {0, 1, 2} and seen == [pbr.wear_of(20261129, 1, i) for i in range(300)]
    root = jsnum.seed_for(jsnum.seed_for(20261129, "site_look"), 1)
    assert seen[:20] == [jsnum.integer(jsnum.mulberry32(jsnum.seed_for(root, i)), 0, 3) for i in range(20)]
    assert seen != [pbr.wear_of(20261129, 2, i) for i in range(300)]


def test_derived_values():
    # the derived records follow from their sources: the wet ones by wet_albedo of their dry records, the fresh
    # concrete as 0.76 of the aged walls, the dark rubble by the browser's debris_dark to debris ratio, and the
    # fluorescent cone orange as the hue of 23 CFR 655's fluorescent orange box centroid at a largest channel of 0.95
    for wet, dry in (("concrete_wet", "concrete_aged"), ("slab_wet", "slab_trowelled"), ("mud_wet", "soil_dry")):
        assert pbr.RECORDS[wet].colour == tuple(round(pbr.wet_albedo(c), 3) for c in pbr.RECORDS[dry].colour), wet
    assert pbr.RECORDS["concrete_fresh"].colour == tuple(round(0.76 * c, 3) for c in rec("concrete").colour)
    ratio = [d / b for d, b in zip(look.hex_linear(int(clutter.MAT_COLORS["debris_dark"][1:], 16)),
                                   look.hex_linear(int(clutter.MAT_COLORS["debris"][1:], 16)))]
    assert rec("debris_dark").colour == tuple(round(c * f, 3) for c, f in zip(rec("debris").colour, ratio))
    box = ((0.583, 0.416), (0.535, 0.400), (0.595, 0.351), (0.645, 0.355))
    x, y = sum(b[0] for b in box) / 4, sum(b[1] for b in box) / 4
    xyz = (x / y, 1.0, (1 - x - y) / y)
    m = ((3.2406, -1.5372, -0.4986), (-0.9689, 1.8758, 0.0415), (0.0557, -0.2040, 1.0570))
    linear = [sum(a * b for a, b in zip(row, xyz)) for row in m]
    scaled = [max(0.0, 0.95 * c / max(linear)) for c in linear]
    assert all(abs(a - b) <= 1e-3 for a, b in zip(rec("cone_orange").colour, scaled))
    assert abs(0.95 / max(linear) - 0.276) <= 1e-3
