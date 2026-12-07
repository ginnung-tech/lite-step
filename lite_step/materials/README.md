# Adding a material to the registry

The registry lives in [`dk.py`](dk.py) as a dict of `key -> MaterialDef`. This
file is the checklist for adding one.

> **Scope.** This is about extending the *shipped registry* — product data that
> every model can select by key. Defining a one-off material inline in a
> model's `output.py` is a different thing; see "Before you add one at all"
> below, and the agent-facing skill for inline materials.

A material answers **four independent questions**, and the commonest mistake is
answering one of them in another's slot. (A fifth, optional one, what PICTURE it
shows, has its own section: [Surface](#surface--the-picture-optional).)

| field | question | vocabulary |
| --- | --- | --- |
| `geometry.form` | how is it MODELLED? | `mass · sheet · member · bar · membrane · fill · cavity` |
| `category` | what FAMILY of stuff is it? | `concrete · masonry · timber · metal · insulation · glass · board · membrane · aggregate · ceramic · cavity` |
| `function` | what ROLE does it play in a buildup? | `LoadBearing · Insulation · Finish · Membrane · …` |
| `treatments` | what does ONE OF IT look like? | `mass · section · unit` |

They are genuinely orthogonal. A brick is `mass` / `masonry` / `LoadBearing` as
murværk and `mass` / `masonry` / `Finish` as a veneer — same family, same form,
different role. A clay tile is a `sheet` product whose `section` treatment is a
curved wave.

`category` and `function` land on **different IFC attributes** —
`IfcMaterial.Category` and `IfcMaterialLayer.Category` respectively. Merging
them looks harmless and breaks both consumers at once.

## The five rules

1. **One source per dimension.** A number lives in exactly one place. Stock
   lists, formats and thicknesses go in `geometry`; a `unit` treatment's
   `module_mm` is left `None` so it derives from `cover_width_mm` /
   `format_mm`. Restating a dimension is how the two copies drift.
2. **`category` is a published interface.** It becomes `IfcMaterial.Category`
   and every 2D drawing tool hatches on it. Tools canonicalise a class name
   with `re.sub("[^0-9a-zA-Z]+", "", name)` — which strips separators and does
   **not** lowercase — so the vocabulary is lowercase and separator-free.
   Adding a family means adding it to `MaterialCategory` (dk.py) **and** to
   `CATEGORY_HATCH` in [`../draft/stylesheet.py`](../draft/stylesheet.py); a
   family with no hatch mapping fails its test.
3. **`draft` only when the product differs from its family.** Hatching follows
   `category` automatically. Add `Draft(hatch=…, line_weight_mm=…, cut_rgb=…)`
   only for a product that must read differently from its siblings in section.
4. **Absence of material is still a material.** A ventilation gap is
   `Cavity_Ventilated`, not an authored flag — that keeps a buildup uniform
   (every entry a `Material`) and one-source. `form="cavity"` emits no solid.
5. **Psets are SI and honest.** Density kg/m³, λ W/(m·K), strength N/mm² (MPa),
   capacity J/(kg·K). Floats are legal here — the strict int-mm gate is a
   geometry gate. GWP is A1–A3 per EN 15804+A2; mark generic benchmarks
   `DataSource: "generic"` and replace with product EPDs at detail stage.
   Timber GWP is **fossil-only** — biogenic carbon is reported separately and
   never netted out.
   Simulations read their physics from here and nowhere else (the `materials`
   export of `tools/sim`): emissivity is `Pset_MaterialOptical.ThermalIrEmissivityFront`
   (and `Back`); how a material burns is `DK_Burning` (`FuelFormula`,
   `EffectiveHeatOfCombustion` in J/kg, `CharYield`, `SootYield`, `COYield`,
   `DataSource`). Add them with their source; a value you cannot source stays
   out — a solver then says it is missing instead of using a guess.

## Minimum viable entry

```python
"Zinc_Titanium_EN988": MaterialDef(
    category="metal",            # family  → IfcMaterial.Category (2D hatch key)
    function="Finish",           # role    → IfcMaterialLayer.Category
    psets={
        "Pset_MaterialCommon": {"MassDensity": 7200},
        "DK_EPD": {"GWP_A1A3_kgCO2e_per_m3": 24000, "DataSource": "generic"},
    },
    render=Render(rgb="#8C8F91", alpha=1.0, finish="metallic"),
    geometry=SheetGeometry(form="sheet", thicknesses_mm=[1],
                           min_bend_radius_mm=2),
)
```

A `member` must **say** what its stock is, including saying it has none:
`stock_profiles_mm=[]` is the explicit made-to-order declaration (ironmongery is
turned or cast to the product, so there is no stock list to check against).
Leaving every stock field `None` stays an error, so a forgotten catalog fails
loudly instead of shipping an unconstrained member.

## Treatments — optional, and additive

`geometry` records product FACTS; `treatments` records what one of the thing
looks like. An entry with no `treatments` behaves exactly as it always has.

```python
treatments={
  "tile": SectionTreatment(kind="section", profile=[(0,0), (300,0), (150,40)]),
}
```

Profile points are int mm and the outline is implicitly closed — do **not**
repeat the first point (a repeated closing point is a zero-length edge, and it
is rejected at construction rather than surviving into a sweep).

Which treatment a model uses is a **skill** decision, never a compiler one. The
compiler emits what it was asked for and never inspects LOD.

## Surface — the picture, optional

`surface` says which texture a material shows, how large one repeat of the
image is in the real world, how it repeats, and which way it lies by default.
The compile writes it to `<ifc stem>.surfaces.json` beside the IFC (contract
`surfaces` 1.1; written as 1.0 when no material uses `vary`) and copies the texture files it names to `textures/<slug>/`;
nothing goes into the IFC. Without a `surface` the material shows `render`'s
flat colour.

```python
surface=Surface(asset="red_brick", size_mm=(1400, 1400), grain="u"),
```

| field | meaning |
| --- | --- |
| `asset` | the texture's slug: the file name before `_diff_` |
| `source` | `"polyhaven"` (default) or `"file"` |
| `size_mm` | real size of ONE image repeat, `(u, v)`, integer mm |
| `units_in_image` | `(columns, rows)` of the product's module the image shows |
| `grain` | the image axis its grain or courses run along: `"u"`, `"v"`, `"none"` |
| `repeat` | `Repeat(kind=…)`: `plain`, `row_offset` (with `fraction=(1, 2)`), `random_offset`, `stochastic`, `per_unit` |
| `lay` | `"auto"` (default), `"axis"`, `"run"`, `"fall"`, `"span"`, `"world"` |
| `maps` | the map files that exist: `diff` (required), `nor_gl`, `arm`, `disp` |
| `vary` | `Vary(offset=…, flip=…)`: each element shows the image somewhere else; axes `"none"`, `"u"`, `"v"`, `"uv"` |

**One source for the size.** Give `size_mm`, or give `units_in_image` and let
the size follow the material's own geometry facts (`u = columns ×
module_length_mm`, `v = rows × module_height_mm ÷ courses_per_module`), so a
brick picture keeps the module its joints are modelled on. Both together is a
construction error; `units_in_image` on a material without those facts is one
too, and names them. With neither, the compile warns and the material renders
flat.

**`grain` meets `lay`.** The image axis named by `grain` is laid along the
element's u. `lay="auto"` picks by form and place: `axis` for `member` and
`bar` (along the sweep path), `run` for `mass` and `sheet` in a wall, `fall`
for anything in a roof, `span` in a slab, and `world` for `fill`, cast-in-place
concrete and every `grain="none"` material. A model overrides it on one element
with `Material(key=…, lay=…)`.

A freeform `Mesh` (a log, a carved beam) has no axis the compiler can read, so
it states one: `Material(key="Timber_Log_Pine", lay=Lay(path_mm=[…]))`, two or
more points in the mesh's own coordinates. The grain follows that polyline round
every bend and the length along it is the arc length; `examples/05_log_cabin.py`
states each log's cambered centreline. A mesh's `color=` wins its appearance
only: the registry material is still associated, with its Psets and its lay.

**Hiding the repeat.** Three tools, which combine:

- `vary=Vary(offset="uv", flip="uv")` gives each element its own offset and mirror
  of the image, chosen from `sha256("<GlobalId>|<material>")`: neighbouring logs
  never show the same knot at the same place, and two builds give the same
  picture. It is baked into the UVs, so every consumer draws it alike. Name only
  the axes the image allows: a coursed image moves along its courses
  (`offset="u"`, `flip="u"`) and keeps its bed joints where the lay puts them.
  `per_unit` is the older offset-only form; the two do not combine.
- `repeat=Repeat(kind="row_offset", fraction=(1, 2))` moves each row of image
  repeats (`floor(V)`) along U by `fraction × row`: running bond from an image of
  one course, or, on an image that holds its own bond, a shift of whole bricks
  that hides the image's square (`Brick_Red_DK`: six bricks a course, so half an
  image is three bricks and the bond runs on across the band's edge).
- `repeat=Repeat(kind="stochastic")` asks the consumer to sample without a
  period (the native engine's hex tiling; Blender tiles plainly and says so).
  With a `grain` the cells slide only along it.

`Timber_Log_Pine` uses `vary` and `stochastic`; `Brick_Red_DK` uses `vary` and
`row_offset`. Both also name `maps=("diff", "nor_gl", "arm")`: their normal and
`arm` maps ship in `../assets/textures` (Poly Haven's own 1k files; sizes and
checks in that folder's `NOTICE.md`). A `maps` entry with no file is a compile
warning and that map is left out; the colour still applies.

`texture="red_brick_diff_1k.jpg"` is the older spelling and still reads: alone
it becomes `Surface(asset="red_brick")`, which has no size.

The nine textures in [`../assets/textures`](../assets/textures) ship with
Lite-STEP. Their provenance is in that folder's `NOTICE.md` and, for the
sidecar, in [`../surfaces/bundled.py`](../surfaces/bundled.py); a test holds
the two together, so a new bundled texture goes into both.

## Before you add one at all

`material="SomeUnknownKey"` already works — it emits a plain named
`IfcMaterial` and a compile warning. That is the open-vocabulary escape hatch,
and it is the right move for a genuine one-off.

What it costs you: no Psets, no LCA, no render colour, no dimension validation,
no 2D hatch. Add a registry entry when the material will recur, or when any of
those five matter.

## Verify

```bash
pytest lite_step/tests/test_treatments_and_draft.py lite_step/tests/test_materials.py
pytest lite_step/tests/test_surfaces.py        # when the entry has a surface
```

The family/hatch coverage and canonicalisation checks fail on a malformed
vocabulary before anything reaches a drawing. Then compile any model and check
the emitted attribute directly:

```bash
grep -o "IFCMATERIAL('<YourKey>'[^)]*)" output.ifc
# → IFCMATERIAL('Zinc_Titanium_EN988',$,'metal')
```

A `$` in the third slot means `category` is missing and the material will not
hatch in any drawing.
