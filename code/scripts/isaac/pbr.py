"""The realistic look's material table: one record per material, with its colour, its UsdPreviewSurface inputs, its
Isaac Sim non-visual names, its texture family, its status and its sources (M3 Task 9), from the M3 materials recon
(materials.md sections 4 to 6 and 9).

Interface (M3 Task 9):
- Pbr(key, colour, roughness, metallic, ior, clearcoat, clearcoat_roughness, family, nonvisual, status, sources,
  note): colour is linear sRGB (D65), the diffuse albedo or, for a metal (metallic 1.0), its F0; roughness and
  clearcoat_roughness the UsdPreviewSurface inputs (GGX alpha their square in RTX); family the texture recipe of
  Task 10 (FAMILY_NAMES); nonvisual (base, coating, attributes) as Isaac Sim 6.2 names them; status "M" (measured on
  the same kind of material), "D" (derived: from a measured object of another kind that stands in for it, from a
  standard colour assumed for the item, or by a published model) or "E" (estimate); sources ((SOURCES key, rows),
  ...); note names the measured object (status M, "measured on ..."), the object or standard it is derived from
  ("derived from ...") or says "estimate".
- SOURCES {key: citation, URL and how its values were read}, RECORDS {key: Pbr}, REALISTIC {stage or site material
  key: record key}, BROWSER_SITE {site material key: its browser look}, FAMILY_NAMES, DUST.
- f0(ior), diffuse_from_sci(rho, ior), wet_albedo(rho, p=0.475, r1=0.02), damp_roughness(roughness, wet, porosity),
  wear_of(scene_seed, clutter_seed, item_id).
SpectralDB rows are used as given: whether they include the specular reflection stays open (PARITY.md gives the bound
per record). Retroreflective bands, tape and sheeting are a diffuse daytime colour with the non-visual attribute
retroreflective; bottles and wrappers are opaque; skin (roughness 0.5, ior 1.4) and cloth (0.85 to 0.9) have no
subsurface or sheen. The module reads and writes no file and imports clutter, jsnum, look and site_extra.
"""
from __future__ import annotations

import re
from typing import NamedTuple

import clutter
import jsnum
import look
import site_extra


class Pbr(NamedTuple):
    key: str
    colour: tuple
    roughness: float
    metallic: float
    ior: float
    clearcoat: float
    clearcoat_roughness: float
    family: str
    nonvisual: tuple
    status: str
    sources: tuple
    note: str


FAMILY_NAMES = ("concrete", "slab", "slab_dirt", "soil", "film", "plywood_raw", "timber", "paint", "galvanised_new",
                "galvanised_aged", "aluminium", "rust", "plastic", "rubber", "fabric", "skin", "paper", "masonry",
                "rubble", "sand")
DUST = (0.45, 0.43, 0.38)                      # cement and concrete dust (an estimate, materials.md section 4.7)
WHITE = (1.0, 1.0, 1.0)

SOURCES = {
    "spectraldb": "J. A. Jakubiec, Spectral Materials Database (University of Toronto), https://spectraldb.com/ ; "
                  "method https://spectraldb.com/about.html ; data https://github.com/C38C/SpectralDB "
                  "(spectraldb.csv); Jakubiec, Data-driven selection of typical opaque material reflectances for "
                  "lighting simulation, LEUKOS 2022, https://doi.org/10.1080/15502724.2022.2100788 ; linear sRGB per "
                  "row, specular reflection included or not unknown; read: primary",
    "physicallybased": "Physically Based database (CC0), https://physicallybased.info/ ; API "
                       "https://api.physicallybased.info/v2/materials ; "
                       "https://github.com/AntonPalmqvist/physically-based-api ; colours in linear sRGB; read: primary",
    "lbnl_concrete": "R. Levinson and H. Akbari, Effects of composition and exposure on the solar reflectance of "
                     "Portland cement concrete, LBNL-48334 (2001), "
                     "https://digital.library.unt.edu/ark:/67531/metadc737346/ ; Cement and Concrete Research 32 "
                     "(2002) 1679-1698, https://heatisland.lbl.gov/publications/effects-composition-and-exposure ; solar "
                     "reflectance, used for changes only; read: primary",
    "lagarde_2011": "S. Lagarde, Feeding a physically based shading model (2011), "
                    "https://seblagarde.wordpress.com/2011/08/17/feeding-a-physical-based-lighting-mode/ ; "
                    "read: primary",
    "lagarde_2013": "S. Lagarde, Water drop 3b, physically based wet surfaces (2013), "
                    "https://seblagarde.wordpress.com/2013/04/14/water-drop-3b-physically-based-wet-surfaces/ ; "
                    "read: primary",
    "lekner_dorf_1988": "J. Lekner and M. C. Dorf, Why some things are darker when wet, Applied Optics 27(7) 1278-1280 "
                        "(1988), https://fermatslibrary.com/s/why-some-things-are-darker-when-wet ; read: primary",
    "twomey_1986": "S. A. Twomey, C. F. Bohren and J. L. Mergenthaler, Reflectance and albedo differences between wet "
                   "and dry surfaces, Applied Optics 25(3) 431 (1986), "
                   "https://opg.optica.org/abstract.cfm?URI=ao-25-3-431 ; read: primary",
    "lobell_asner_2002": "D. B. Lobell and G. P. Asner, Moisture effects on soil reflectance, Soil Science Society of "
                         "America Journal (2002), https://doi.org/10.2136/sssaj2002.7220 ; read: primary",
    "jensen_1999": "H. W. Jensen, J. Legakis and J. Dorsey, Rendering of wet materials (1999), "
                   "https://groups.csail.mit.edu/graphics/pubs/wet_materials_egwr99.pdf ; read: primary",
    "hsu_wong_1995": "S. Hsu and T. Wong, Simulating dust accumulation, IEEE CG&A 15(1) 18-22 (1995), doi "
                     "10.1109/38.364957, https://ttwong12.github.io/papers/dust/dust.pdf ; read: primary",
    "blinn_1982": "J. F. Blinn, Light reflection functions for simulation of clouds and dusty surfaces, SIGGRAPH 1982, "
                  "https://www.microsoft.com/en-us/research/publication/"
                  "light-reflection-function-for-simulation-of-clouds-and-dusty-surfaces/ ; read: primary",
    "openpbr": "OpenPBR Surface specification v1.1.2, https://academysoftwarefoundation.github.io/OpenPBR/ ; "
               "read: primary",
    "iso_20471": "EN 471 and EN ISO 20471 colour boxes and least luminance factors, as stated in US patent 8236064 B2, "
                 "https://patents.google.com/patent/US8236064B2/en ; read: secondary (the standard through the patent)",
    "cfr_655": "23 CFR 655 Subpart F, appendix (FHWA colour specifications for retroreflective sign materials, D65, "
               "45/0, 2 deg), https://www.law.cornell.edu/cfr/text/23/appendix-to_subpart_F_of_part_655 ; "
               "read: primary",
    "mutcd_2009": "Manual on Uniform Traffic Control Devices, 2009 edition, Part 6F (sections 6F.63, 6F.64 and 6F.68), "
                  "https://mutcd.fhwa.dot.gov/htm/2009/part6/part6f.htm ; the 11th edition of December 2023 replaced "
                  "the 2009 edition; read: primary",
    "scotchlite_8910": "3M Scotchlite Reflective Material 8910 (R_A 500 initial, 330 listed, daytime colour silver), "
                       "https://www.3m.com/3M/en_US/p/d/b00012425/ ; ISO 20471's 330 table and ANSI/ISEA 107 from "
                       "https://www.3m.co.uk/3M/en_GB/scotchlite-uk/resources/standards/ ; read: summary (search "
                       "results; the data sheet refused the fetch)",
    "ral_classic": "RAL Classic colours with CIE L*a*b* and LRV, https://en.wikipedia.org/wiki/List_of_RAL_colours ; "
                   "read: secondary (the Wikipedia list; its illuminant is not stated, D65 assumed)",
    "kraft_us8114486": "Kraft liner L* 61.94 and b* 10.55, US patent 8114486, "
                       "https://image-ppubs.uspto.gov/dirsearch-public/print/downloadPdf/8114486 ; read: summary "
                       "(search results)",
    "plywood_datasheets": "Film-faced plywood datasheets (dark brown phenolic film of 120 to 220 g/m^2, no "
                          "reflectance): https://www.specifiedby.com/latvijas-finieris/riga-tex/"
                          "latvijas-finieris_riga-tex_techspec_24_rigatex-en.pdf and "
                          "https://koskisen.fi/en/downloads/koskidecor-phenol ; read: primary",
    "isaac_nonvisual": "Isaac Sim 6.2, RTX Sensor Non-Visual Materials, "
                       "https://docs.isaacsim.omniverse.nvidia.com/6.2.0/sensors/isaacsim_sensors_rtx_materials.html ; "
                       "SimReady table https://nvidia.github.io/simready-foundation/latest/capabilities/"
                       "nonvisual_sensors/nonvisual_materials/nonvisual_attributes_table.html ; names as the installed "
                       "base.csv, coating.csv and attribute.csv give them; read: primary",
    "rtx_distilling": "RTX MDL distilling on by default in Real-Time (Kit 106.0), "
                      "https://docs-prod.omniverse.nvidia.com/materials-and-rendering/latest/"
                      "rtx-renderer-release-notes/106_0.html ; the OpenPBR Surface template in Kit 110.0, "
                      "https://docs.omniverse.nvidia.com/materials-and-rendering/latest/materials_release-notes.html ; "
                      "Isaac Sim 6.2.0 on Kit 110.4.0, "
                      "https://docs.isaacsim.omniverse.nvidia.com/6.2.0/overview/release_notes.html ; read: primary "
                      "(the last two from search summaries)",
    "lbnl_heat_island": "LBNL Heat Island Group, cool pavements (new cement concrete solar reflectance 30 to 50 %), "
                        "https://heatisland.lbl.gov/node/21 ; read: summary (a search summary)",
    "usd_preview_surface": "UsdPreviewSurface specification, https://openusd.org/release/spec_usdpreviewsurface.html "
                           "; RTX's UsdPreviewSurface.mdl in Isaac Sim 6.2 (kit/mdl/rtx); read: primary",
}


def _browser_linear(rgb_hex: int) -> tuple:
    """A browser colour linearised, to 3 decimals (the colour of an estimate without one of its own)."""
    return tuple(round(c, 3) for c in look.hex_linear(rgb_hex))


def _mat_hex(key: str) -> int:
    return int(clutter.MAT_COLORS[key][1:], 16)


def _rec(key, colour, roughness, family, nonvisual, status, sources, note, metallic=0.0, ior=1.5, clearcoat=0.0,
         clearcoat_roughness=0.01) -> Pbr:
    return Pbr(key, tuple(float(c) for c in colour), roughness, metallic, ior, clearcoat, clearcoat_roughness, family,
               nonvisual, status, tuple(sources), note)


CONCRETE, WOOD, STEEL_PAINT = ("concrete", "none", ()), ("wood", "none", ()), ("steel", "paint", ())
PLASTIC, FABRIC, SKIN = ("plastic", "none", ()), ("fabric", "none", ()), ("skin", "none", ())
RETRO = ("retroreflective",)
SDB, PB, RAL = "spectraldb", "physicallybased", "ral_classic"


def _ral(key, colour, ral, roughness, family, nonvisual, what):
    return _rec(key, colour, roughness, family, nonvisual, "D", [(RAL, ral)],
                f"derived from RAL {ral}, the standard colour assumed for {what}")


_RECORDS = [
    # concrete and masonry
    _rec("concrete_aged", (0.353, 0.318, 0.254), 0.85, "concrete", CONCRETE, "M",
         [(SDB, "01139, 01141, 01157, 01159, 01160, 01161")],
         "measured on six formed, aged exterior concrete walls in Toronto (their mean, Y 0.32, range 0.26 to 0.43); "
         "the roughness an estimate (class 0.3, so at least 0.55)"),
    _rec("concrete_fresh", (0.268, 0.242, 0.193), 0.85, "concrete", CONCRETE, "D", [("lbnl_concrete", "")],
         "derived from the aged walls times 0.76, LBNL's hydration rise of 0.08 in solar reflectance on a 0.33 base; "
         "the roughness an estimate"),
    _rec("concrete_wet", (0.218, 0.193, 0.149), 0.5, "concrete", ("concrete", "clearcoat", ()), "D",
         [("lekner_dorf_1988", ""), ("lbnl_concrete", ""), ("lagarde_2013", "")],
         "derived from the aged walls by Angstrom's model as Lekner and Dorf extend it (p 0.475); LBNL measured a "
         "mean fall of 0.23 in solar reflectance when wet; the base roughness an estimate; ior 1.333 of the water "
         "film, which the base shares", ior=1.333, clearcoat=1.0, clearcoat_roughness=0.05),
    _rec("slab_trowelled", (0.314, 0.291, 0.237), 0.75, "slab", CONCRETE, "M", [(SDB, "01198, 01223")],
         "measured on two indoor concrete floors (their mean, Y 0.29); the roughness an estimate"),
    _rec("slab_trafficked", (0.226, 0.209, 0.170), 0.8, "slab_dirt", CONCRETE, "D", [(SDB, "18 rows, 00644 to 01053")],
         "derived from the trowelled slab scaled to the median Y 0.21 of 18 exterior horizontal concrete rows "
         "(curbs, pavements, sidewalks and exterior floors); the roughness an estimate"),
    _rec("slab_soiled", (0.314, 0.291, 0.237), 0.75, "slab_dirt", CONCRETE, "D", [(SDB, "01198, 01223")],
         "derived from the trowelled slab: its colour and roughness, under the floor dirt's dust and stains that the "
         "bake lays (oil, cement paste and dust; no mud and no water film), with no trafficked darkening, so that a "
         "soffit keeps the slab's colour (the late round of 8 Dec, whole slabs); the roughness an estimate"),
    _rec("slab_wet", (0.190, 0.174, 0.137), 0.45, "slab", ("concrete", "clearcoat", ()), "D",
         [("lekner_dorf_1988", ""), ("lagarde_2013", "")],
         "derived from the trowelled slab by Angstrom's model (p 0.475); the base roughness an estimate; ior 1.333 of "
         "the water film", ior=1.333, clearcoat=1.0, clearcoat_roughness=0.05),
    _rec("jersey_barrier", (0.312, 0.252, 0.158), 0.85, "concrete", CONCRETE, "M", [(SDB, "01042")],
         "measured on a concrete jersey barrier (Y 0.262); the roughness an estimate"),
    _rec("block_grey", (0.252, 0.236, 0.190), 0.9, "masonry", CONCRETE, "M", [(SDB, "01043")],
         "measured on a concrete block barrier (Y 0.237); the roughness an estimate"),
    _rec("block_aerated", (0.711, 0.711, 0.656), 0.95, "masonry", CONCRETE, "E", [],
         "estimate: the browser's palette colour linearised, no measurement of aerated concrete found"),
    _rec("block_pumice", (0.448, 0.420, 0.342), 0.95, "masonry", CONCRETE, "E", [],
         "estimate: the browser's palette colour linearised, no measurement of pumice blocks found"),
    _rec("brick", (0.262, 0.095, 0.061), 1.0, "masonry", ("brick", "none", ()), "M",
         [(PB, "Brick"), (SDB, "00115, 00929, 01153")],
         "measured on clay brick with a spectrophotometer (Physically Based); SpectralDB's red bricks lie at Y 0.10 to "
         "0.18"),
    _rec("rubble_fresh", (0.40, 0.37, 0.30), 0.9, "rubble", CONCRETE, "E", [(SDB, "01199")],
         "estimate between the aged walls and the indoor concrete support 01199: a fresh fracture is lighter than a "
         "weathered face"),
    _rec("rubble_dark", (0.183, 0.163, 0.125), 0.9, "rubble", CONCRETE, "E", [],
         "estimate: the fresh rubble times the browser's per-channel linear ratio of debris_dark to debris (0.456, "
         "0.442, 0.416)"),
    # wood
    _rec("plywood_film_brown", (0.11, 0.045, 0.02), 0.40, "film", ("wood", "clearcoat", ()), "E",
         [("plywood_datasheets", ""), (SDB, "00709")],
         "estimate: no reflectance published for the dark brown phenolic film; between the browser's brown and a dark "
         "reddish wood (SpectralDB 00709); a used film lies near 0.6 of it with cement paste stains"),
    _rec("plywood_film_red", _browser_linear(_mat_hex("plywood_film_red")), 0.40, "film", ("wood", "clearcoat", ()),
         "E", [], "estimate: the browser's red film colour linearised, no measurement"),
    _rec("plywood_film_black", (0.025, 0.025, 0.025), 0.40, "film", ("wood", "clearcoat", ()), "E",
         [("plywood_datasheets", "")], "estimate: a black phenolic film at 0.025, no measurement"),
    _rec("plywood_film_green", _browser_linear(_mat_hex("plywood_film_green")), 0.40, "film",
         ("wood", "clearcoat", ()), "E", [], "estimate: the browser's green film colour linearised, no measurement"),
    _rec("plywood_raw", (0.635, 0.479, 0.275), 0.7, "plywood_raw", WOOD, "D", [(SDB, "01176, 01178")],
         "derived from an unpainted wooden door in Toronto (01176, Y 0.53), standing in for the pale face of "
         "birch-type plywood (species not stated); a light wood floor (01178) agrees; the roughness an estimate "
         "(class 0.2, so at least 0.45)"),
    _rec("timber_fresh", (0.525, 0.325, 0.136), 0.75, "timber", WOOD, "M", [(SDB, "00432")],
         "measured on fresh pine (Y 0.354); the roughness an estimate"),
    _rec("timber_weathered", (0.117, 0.104, 0.076), 0.85, "timber", WOOD, "D", [(SDB, "00122, 00119")],
         "derived from a wooden telephone pole (00122, Y 0.105), standing in for pallet and reel wood; aged redwood "
         "(00119) agrees; the roughness an estimate"),
    # metals and paint
    _rec("rust", (0.181, 0.057, 0.017), 1.0, "rust", ("oxidized_steel", "none", ()), "M", [(PB, "Rust")],
         "measured on rust with a spectrophotometer (Physically Based); the browser's fully rusted rebar tone matches "
         "it"),
    _rec("mill_scale", (0.032, 0.030, 0.027), 0.55, "rust", ("oxidized_steel", "none", ()), "E", [],
         "estimate: the browser's bare-bar tone, no measurement of mill scale found"),
    _ral("paint_ral_5005", (0.0, 0.086, 0.242), "5005", 0.30, "paint", STEEL_PAINT,
         "blue painted steel (its red channel -0.028 clipped to 0); the roughness of new paint 0.30 (worn 0.5), "
         "estimates"),
    _ral("paint_ral_3020", (0.499, 0.013, 0.006), "3020", 0.30, "paint", STEEL_PAINT,
         "red painted steel; the roughness of new paint 0.30 (worn 0.5), estimates"),
    _ral("paint_ral_1003", (0.952, 0.393, 0.0), "1003", 0.30, "paint", STEEL_PAINT,
         "yellow painted steel; the roughness of new paint 0.30 (worn 0.5), estimates"),
    _ral("paint_ral_2004", (0.766, 0.085, 0.001), "2004", 0.30, "paint", STEEL_PAINT,
         "orange painted steel; the roughness of new paint 0.30 (worn 0.5), estimates"),
    _ral("paint_ral_6029", (0.0, 0.159, 0.046), "6029", 0.30, "paint", STEEL_PAINT,
         "green painted steel; the roughness of new paint 0.30 (worn 0.5), estimates"),
    _rec("paint_dark", _browser_linear(_mat_hex("steel_dark")), 0.45, "paint", STEEL_PAINT, "E", [(SDB, "")],
         "estimate: the browser's dark steel colour linearised; the roughness of SpectralDB's painted metal rows "
         "(class 0.2)"),
    _rec("paint_dark_clamp", _browser_linear(look.CLAMP_COLORS[0]), 0.45, "paint", STEEL_PAINT, "E", [],
         "estimate: the browser's dark clamp colour linearised"),
    _rec("paint_grey", _browser_linear(_mat_hex("steel_grey")), 0.45, "paint", STEEL_PAINT, "E", [],
         "estimate: the browser's grey steel colour linearised"),
    _rec("paint_oxide_red", _browser_linear(look.CLAMP_COLORS[1]), 0.45, "paint", STEEL_PAINT, "E", [],
         "estimate: the browser's oxide red clamp colour linearised"),
    _rec("galv_new", (0.808, 0.844, 0.865), 0.35, "galvanised_new", ("steel", "none", ()), "M", [(PB, "Zinc")],
         "measured on zinc: its F0 from its refractive index (Physically Based); the roughness an estimate",
         metallic=1.0),
    _rec("galv_aged", (0.204, 0.222, 0.219), 0.6, "galvanised_aged", ("steel", "none", ()), "M", [(SDB, "00130")],
         "measured on aged galvanised steel (Y 0.221, specularity 0.0057): the zinc patina behaves as a matte "
         "dielectric; the roughness an estimate (class 0.2)"),
    _rec("aluminium", (0.916, 0.923, 0.924), 0.45, "aluminium", ("aluminum", "none", ()), "D",
         [(PB, "Aluminium"), (SDB, "00971")],
         "derived from pure aluminium's F0 (its refractive index, Physically Based), standing in for mill-finish "
         "ladder rails; a matte anodised mullion (00971) totals 0.71; the roughness an estimate", metallic=1.0),
    _rec("aluminium_can", (0.916, 0.923, 0.924), 0.25, "aluminium", ("aluminum", "none", ()), "D", [(PB, "Aluminium")],
         "derived from pure aluminium's F0, standing in for can ends; a printed body would take its own colours under "
         "a clear coat, without brands; the roughness an estimate", metallic=1.0),
    # plastics, traffic and safety items
    _ral("fibreglass_yellow", (0.952, 0.393, 0.0), "1003", 0.4, "plastic", ("fiberglass", "none", ()),
         "yellow fibreglass ladder rails; the roughness an estimate"),
    _rec("plastic_black", (0.025, 0.025, 0.025), 0.45, "plastic", PLASTIC, "E", [(PB, "Tire, Toner")],
         "estimate between Physically Based tire (0.023) and toner (0.05); ior 1.492 of polypropylene", ior=1.492),
    _rec("plastic_orange", (0.766, 0.085, 0.001), 0.40, "plastic", PLASTIC, "D", [(RAL, "2004"), (PB, "")],
         "derived from RAL 2004, the standard colour assumed for orange plastic; ior 1.492 of polypropylene; the "
         "roughness an estimate", ior=1.492),
    _rec("cone_fl_orange", (0.950, 0.104, 0.0), 0.40, "plastic", ("pvc", "none", ()), "D",
         [("cfr_655", "fluorescent orange"), (PB, "")],
         "derived from 23 CFR 655's fluorescent orange colour box: the hue of its centroid at a largest channel of "
         "0.95, Y 0.276 against the box's least 0.25 (materials.md's (0.950, 0.134, 0.025) lies in the plain orange "
         "box, not the fluorescent one); ior 1.542 of PVC; the roughness an estimate", ior=1.542),
    _rec("cone_orange", (0.694, 0.101, 0.0), 0.40, "plastic", ("pvc", "none", ()), "D", [("cfr_655", "orange")],
         "derived from the centroid of 23 CFR 655's orange colour box at Y 0.22; ior 1.542 of PVC; the roughness an "
         "estimate", ior=1.542),
    _rec("sheeting_orange", (0.694, 0.101, 0.0), 0.2, "plastic", ("plastic", "none", RETRO), "D",
         [("cfr_655", "orange"), ("mutcd_2009", "6F.68")],
         "derived from the centroid of 23 CFR 655's orange colour box at Y 0.22, the barricade's orange "
         "retroreflective sheeting (MUTCD 2009 section 6F.68); a smooth sealed film, the roughness an estimate; "
         "retroreflection only as the non-visual attribute"),
    _rec("sheeting_white", (0.345, 0.356, 0.301), 0.2, "plastic", ("plastic", "none", RETRO), "D",
         [("cfr_655", "white"), ("mutcd_2009", "6F.63, 6F.64")],
         "derived from 23 CFR 655's white sheeting at a daytime Y of 0.35 (its least is 0.27); a smooth sealed film "
         "(MUTCD 2009 section 6F.63), the roughness an estimate; retroreflection only as the non-visual attribute"),
    _ral("barrier_red", (0.499, 0.013, 0.006), "3020", 0.45, "plastic", PLASTIC,
         "red barrier plastic; the roughness an estimate"),
    _ral("barrier_white", (0.881, 0.875, 0.821), "9016", 0.45, "plastic", PLASTIC,
         "white barrier plastic, new (weathered about 0.75 of it); the roughness an estimate"),
    # PPE and clothing
    _rec("vest_yellow", (0.650, 0.855, 0.0), 0.85, "fabric", ("polyester", "none", ()), "D", [("iso_20471", "")],
         "derived from the centroid of ISO 20471's fluorescent yellow colour box at Y 0.75 (its least is 0.70), in "
         "gamut; the roughness an estimate"),
    _rec("vest_orange", (0.950, 0.076, 0.005), 0.85, "fabric", ("polyester", "none", ()), "D", [("iso_20471", "")],
         "derived from the centroid of ISO 20471's fluorescent orange-red colour box, its hue kept at a largest "
         "channel of 0.95, Y 0.257: the standard's least of 0.40 needs fluorescence (a deliberate difference); the "
         "roughness an estimate"),
    _rec("tape_silver", (0.35, 0.36, 0.36), 0.5, "fabric", ("polyester", "none", RETRO), "E",
         [("scotchlite_8910", ""), ("cfr_655", "white")],
         "estimate: a daytime silver grey near Y 0.35 (white sheeting's least is 0.27); 3M 8910 lists R_A 500 against "
         "the 330 required; retroreflection only as the non-visual attribute"),
    _rec("denim", (0.067, 0.075, 0.107), 0.9, "fabric", FABRIC, "M", [(SDB, "00470, 00360, 00390")],
         "measured on denim (00470); dark jeans (00360) and faded jeans (00390) span (0.051, 0.076, 0.127) to "
         "(0.191, 0.247, 0.343); the roughness an estimate"),
    _rec("navy_cotton", (0.024, 0.034, 0.073), 0.9, "fabric", FABRIC, "M", [(SDB, "00374")],
         "measured on dark blue cotton sweat pants; the roughness an estimate"),
    _rec("light_grey_cotton", (0.338, 0.336, 0.345), 0.9, "fabric", FABRIC, "M", [(SDB, "00484")],
         "measured on light grey cotton; the roughness an estimate"),
    _rec("dark_grey_fabric", (0.060, 0.058, 0.055), 0.9, "fabric", FABRIC, "D", [(SDB, "00753")],
         "derived from a dark grey sofa fabric, standing in for dark grey workwear; the roughness an estimate"),
    _rec("brown_fabric", (0.309, 0.191, 0.092), 0.9, "fabric", FABRIC, "M", [(SDB, "00479, 00476")],
         "measured on brown fabric (00479); dark brown fabric (00476) reads (0.181, 0.132, 0.093); the roughness an "
         "estimate"),
    _rec("olive_fabric", (0.212, 0.255, 0.112), 0.9, "fabric", FABRIC, "D", [(SDB, "00555")],
         "derived from an olive-like cubicle fabric, standing in for olive workwear; the roughness an estimate"),
    _rec("black_workwear", (0.02, 0.02, 0.022), 0.9, "fabric", FABRIC, "E", [],
         "estimate: no row of black workwear found"),
    # skin (no subsurface)
    _rec("skin_light", (0.577, 0.363, 0.263), 0.5, "skin", SKIN, "M", [(SDB, "00403"), (PB, "Skin")],
         "measured on light skin (Y 0.41); ior 1.4 (Physically Based, F0 0.028)", ior=1.4),
    _rec("skin_medium", (0.494, 0.270, 0.187), 0.5, "skin", SKIN, "M", [(SDB, "00400"), (PB, "Skin")],
         "measured on medium skin (Y 0.32); ior 1.4", ior=1.4),
    _rec("skin_tan", (0.382, 0.196, 0.111), 0.5, "skin", SKIN, "M", [(SDB, "00398"), (PB, "Skin")],
         "measured on tan skin (Y 0.24); ior 1.4", ior=1.4),
    _rec("skin_brown", (0.283, 0.148, 0.079), 0.5, "skin", SKIN, "M", [(SDB, "00396"), (PB, "Skin V")],
         "measured on brown skin (Y 0.18), equal to Physically Based Skin V; ior 1.4", ior=1.4),
    _rec("skin_dark", (0.065, 0.038, 0.028), 0.5, "skin", SKIN, "M", [(SDB, "00414"), (PB, "Skin VI")],
         "measured on dark skin (Y 0.045); Physically Based Skin VI reads (0.09, 0.05, 0.02); ior 1.4", ior=1.4),
    # helmets (HDPE or ABS)
    *(_ral(f"helmet_{name}", colour, ral, 0.30, "plastic", PLASTIC,
           f"a {name} helmet (HDPE or ABS, ior 1.5); the roughness new 0.30 (scuffed 0.45), estimates")
      for name, colour, ral in (("white", (0.881, 0.875, 0.821), "9016"), ("yellow", (0.933, 0.463, 0.0), "1023"),
                                ("orange", (0.732, 0.086, 0.002), "2009"), ("blue", (0.0, 0.202, 0.432), "5015"),
                                ("red", (0.499, 0.013, 0.006), "3020"), ("green", (0.0, 0.159, 0.046), "6029"))),
    _rec("rubber", (0.023, 0.023, 0.023), 0.7, "rubber", ("rubber", "none", ()), "M", [(PB, "Tire")],
         "measured on tyre rubber (Physically Based), for tyres and boots"),
    # ground, dirt, paper and litter
    _rec("soil_dry", (0.20, 0.16, 0.11), 0.95, "soil", ("dirt", "none", ()), "D",
         [("lagarde_2011", ""), (SDB, "00464")],
         "derived from bare soil's broadband albedo of 0.17 (Lagarde 2011) with the hue of sand (00464); no visible "
         "measurement of a dry mineral site soil found; the roughness an estimate"),
    _rec("mud_wet", (0.114, 0.089, 0.060), 0.5, "soil", ("mud", "none", ()), "D",
         [("lekner_dorf_1988", ""), ("lobell_asner_2002", ""), (SDB, "00340")],
         "derived from the dry soil by Angstrom's model (p 0.475); saturated mud tends towards (0.042, 0.029, 0.021) "
         "(00340); ior 1.333 of water; the base roughness an estimate", ior=1.333, clearcoat=1.0,
         clearcoat_roughness=0.15),
    _rec("sand", (0.44, 0.386, 0.231), 1.0, "sand", ("dirt", "none", ()), "M", [(PB, "Sand"), (SDB, "00464")],
         "measured on sand (Physically Based); SpectralDB's sand (00464) reads (0.435, 0.341, 0.197)"),
    _rec("gravel_dark", (0.057, 0.057, 0.049), 0.9, "sand", ("gravel", "none", ()), "M", [(SDB, "01041")],
         "measured on dark gravel; the roughness an estimate"),
    _rec("dust", DUST, 1.0, "soil", ("dirt", "none", ()), "E", [],
         "estimate: no measurement of grey cement powder found; fine powders lie above the concrete they come from"),
    _rec("paper_white", (0.794, 0.834, 0.884), 0.8, "paper", ("paper", "none", ()), "M", [(PB, "Office Paper")],
         "measured on office paper (Physically Based; optical brighteners)"),
    _rec("kraft", (0.36, 0.29, 0.23), 0.85, "paper", ("paper", "none", ()), "D", [("kraft_us8114486", "")],
         "derived from a kraft liner's L* 61.94 and b* 10.55 (US 8114486), a* assumed 2.5, for kraft sacks and "
         "cardboard; the roughness an estimate"),
    _rec("sack_white", (0.70, 0.69, 0.64), 0.85, "paper", ("paper", "none", ()), "E", [],
         "estimate: white sack paper"),
    _rec("sack_red", _browser_linear(_mat_hex("bag_red")), 0.85, "paper", ("paper", "none", ()), "E", [],
         "estimate: a red-printed sack, the browser's red bag colour linearised"),
    _rec("pet_bottle", (0.55, 0.60, 0.60), 0.05, "plastic", PLASTIC, "E", [(PB, "PET")],
         "estimate: the opaque stand-in of a clear PET bottle (transmission is not drawn in M3); ior 1.575 of PET",
         ior=1.575),
]
RECORDS: dict[str, Pbr] = {r.key: r for r in _RECORDS}
if len(RECORDS) != len(_RECORDS):
    raise ValueError("pbr: a record key occurs twice")

REALISTIC: dict[str, str] = {
    # the stage's sets and parts
    "concrete": "concrete_aged", "beam": "concrete_aged", "slab": "slab_trowelled",
    "soil": "soil_dry", "film": "plywood_film_brown", "raw": "plywood_raw", "timber": "timber_fresh",
    "steel": "galv_aged", "rebar": "rust", **{f"slab_dirt_{k}": "slab_soiled" for k in range(3)},
    "clamp_0": "paint_dark_clamp", "clamp_1": "paint_oxide_red", "clamp_2": "galv_aged", "outer_2": "galv_aged",
    "base": "galv_aged", "head": "galv_aged", "clamp_3": "paint_ral_1003", "outer_3": "paint_ral_1003",
    "clamp_4": "paint_ral_5005", "outer_0": "paint_ral_5005", "outer_1": "paint_ral_3020", "inner": "galv_new",
    # the site mats
    "pallet": "timber_weathered", "reel_wood": "timber_weathered", "plywood_film": "plywood_film_brown",
    "plywood_film_red": "plywood_film_red", "plywood_film_black": "plywood_film_black",
    "plywood_film_green": "plywood_film_green", "plywood_raw": "plywood_raw", "steel_yellow": "paint_ral_1003",
    "steel_orange": "paint_ral_2004", "steel_red": "paint_ral_3020", "steel_blue": "paint_ral_5005",
    "steel_green": "paint_ral_6029", "steel_grey": "paint_grey", "steel_dark": "paint_dark", "steel_galv": "galv_aged",
    "block_aerated": "block_aerated", "block_pumice": "block_pumice", "block_brick": "brick",
    "block_grey": "block_grey", "bag_kraft": "kraft", "bag_cement": "sack_white", "bag_white": "sack_white",
    "bag_red": "sack_red", "worker_trousers": "navy_cotton", "worker_shirt_navy": "navy_cotton",
    "worker_trousers_grey": "dark_grey_fabric", "worker_shirt": "dark_grey_fabric",
    "worker_trousers_black": "black_workwear", "worker_trousers_denim": "denim", "worker_shirt_denim": "denim",
    "worker_shirt_brown": "brown_fabric", "worker_shirt_olive": "olive_fabric", "worker_vest": "vest_orange",
    "worker_vest_yellow": "vest_yellow", "worker_vest_band": "tape_silver", "skin_light": "skin_light",
    "skin": "skin_medium", "skin_tan": "skin_tan", "skin_dark": "skin_dark",
    **{f"helmet_{name}": f"helmet_{name}" for name in ("white", "yellow", "orange", "blue", "red", "green")},
    "debris": "rubble_fresh", "debris_dark": "rubble_dark", "sand": "sand", "plastic_black": "plastic_black",
    "plastic_orange": "plastic_orange", "rubber": "rubber",
    # the added kinds' mats
    "aluminium": "aluminium", "fibreglass_yellow": "fibreglass_yellow", "barrier_red": "barrier_red",
    "barrier_white": "barrier_white", "barricade_orange": "sheeting_orange", "cone_orange": "cone_fl_orange",
    "retro_white": "sheeting_white", "paper_white": "paper_white", "pet_bottle": "pet_bottle",
}


def _browser_site(key: str) -> tuple:
    """app.js clutterMaterial of a MATS key: ("textured", set, multiplier, metalness) or ("flat", colour, roughness,
    metalness), the colour MAT_COLORS linearised."""
    c = look.hex_linear(_mat_hex(key))
    textured = {"timber": "timber", "plywood_film": "film", "plywood_raw": "raw"}
    if key in textured:
        return ("textured", textured[key], WHITE, 0.0)
    if key == "rebar":
        return ("textured", "rebar", WHITE, 0.12)
    if key.startswith("steel_"):
        return ("textured", "steel", c, 0.08)
    return ("flat", c, 0.55 if re.search("helmet|plastic|vest", key) else 0.88, 0.0)


BROWSER_SITE: dict[str, tuple] = {key: _browser_site(key) for key in clutter.MATS}
BROWSER_SITE.update({key: BROWSER_SITE[stand_in] for key, stand_in in site_extra.ADDED_MATS.items()})


def f0(ior: float) -> float:
    """The reflectance at normal incidence of a dielectric of refractive index ior, ((1 - ior) / (1 + ior))^2."""
    return ((1 - ior) / (1 + ior)) ** 2


def diffuse_from_sci(rho: float, ior: float) -> float:
    """The diffuse colour of a reading rho that includes the specular reflection: (rho - F0) / (1 - F0)."""
    f = f0(ior)
    return (rho - f) / (1 - f)


def wet_albedo(rho: float, p: float = 0.475, r1: float = 0.02) -> float:
    """The diffuse albedo under a water film (Angstrom's model as Lekner and Dorf extend it): (1 - r1) rho (1 - p) /
    (1 - p rho), p the share of light totally reflected back under the film and r1 water's reflectance."""
    return (1 - r1) * rho * (1 - p) / (1 - p * rho)


def damp_roughness(roughness: float, wet: float, porosity: float) -> float:
    """Lagarde's rule for a damp surface (2013): gloss = lerp(1, gloss, lerp(1, factor, 0.5 wet)) with factor =
    lerp(1, 0.2, porosity) and gloss = 1 - roughness, so the roughness times lerp(1, factor, 0.5 wet)."""
    factor = 1 + (0.2 - 1) * porosity
    return roughness * (1 + (factor - 1) * 0.5 * wet)


def wear_of(scene_seed, clutter_seed, item_id) -> int:
    """The wear level 0, 1 or 2 of an item, shared by all its keys (an item ages as a whole):
    integer(mulberry32(seed_for(seed_for(seed_for(scene_seed, "site_look"), clutter_seed), item_id)), 0, 3)."""
    root = jsnum.seed_for(jsnum.seed_for(scene_seed, "site_look"), clutter_seed)
    return jsnum.integer(jsnum.mulberry32(jsnum.seed_for(root, item_id)), 0, 3)
