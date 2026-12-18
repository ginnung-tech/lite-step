# Texture Assets Notice & Provenance

All texture maps included in `lite_step/assets/textures/` are sourced from [Poly Haven](https://polyhaven.com/) and are dedicated to the public domain under the [Creative Commons CC0 1.0 Universal Public Domain Dedication](https://creativecommons.org/publicdomain/zero/1.0/).

These assets are distributed in Lite-STEP at 1024×1024 resolution (Lanczos downscaled from the upstream 4K sources) to provide crisp PBR viewport presentation while keeping repository and bundle size lightweight (~2 MB of colour maps).

The first two textures to ship their normal map (`_nor_gl_`, OpenGL convention) and their `arm` map (ambient occlusion, roughness, metalness in R, G, B) were the log cabin's `wood_floor_worn` and `red_brick`. These four files are Poly Haven's own 1k JPEGs, byte for byte (md5 checked against Poly Haven's API on 2026-12-04; licence CC0 1.0 checked on https://polyhaven.com/license the same day):

| Local Filename | Bytes | Real size of one repeat (Poly Haven) |
| :--- | ---: | :--- |
| `wood_floor_worn_nor_gl_1k.jpg` | 636603 | 2000 × 2000 mm |
| `wood_floor_worn_arm_1k.jpg` | 671349 | 2000 × 2000 mm |
| `red_brick_nor_gl_1k.jpg` | 1052038 | 1400 × 1400 mm |
| `red_brick_arm_1k.jpg` | 701031 | 1400 × 1400 mm |

Additional Poly Haven 1k JPEGs checked against the API MD5 on 2026-12-18.
Use the same UVs as the corresponding colour asset below. The unchanged Poly Haven
gravel_concrete_me_arm_1k.png is named gravel_concrete_arm_1k.png locally.
Its red and green channels match the separate 1k AO and Rough PNGs exactly,
with zero metalness in blue.

Packaging decision, 2026-12-18. Include these 10,898,348 additional bytes
so every built-in material renders consistently on offline machines, including
the Blender and Datum workflows. This supersedes fetching companion maps on
first use. Only used textures are staged alongside the model. A project lock
can still supply another resolution.

| Local Filename | Bytes |
| :--- | ---: |
| `coated_pine_02_nor_gl_1k.jpg` | 472487 |
| `coated_pine_02_arm_1k.jpg` | 302858 |
| `wooden_floor_02_nor_gl_1k.jpg` | 434460 |
| `wooden_floor_02_arm_1k.jpg` | 575240 |
| `worn_tile_floor_nor_gl_1k.jpg` | 555083 |
| `worn_tile_floor_arm_1k.jpg` | 889614 |
| `blue_metal_plate_nor_gl_1k.jpg` | 238025 |
| `blue_metal_plate_arm_1k.jpg` | 419910 |
| `rusty_metal_04_nor_gl_1k.jpg` | 896980 |
| `rusty_metal_04_arm_1k.jpg` | 787679 |
| `clean_pebbles_nor_gl_1k.jpg` | 1417930 |
| `clean_pebbles_arm_1k.jpg` | 993133 |
| `gravel_concrete_nor_gl_1k.jpg` | 1238896 |
| `gravel_concrete_arm_1k.png` | 1676053 |


---

## Asset Provenance & Attribution

| Local Filename | Poly Haven Asset Slug | Upstream Source URL | Original Author / Provider | Lite-STEP Material Mapping |
| :--- | :--- | :--- | :--- | :--- |
| `red_brick_diff_1k.jpg` | `red_brick` | https://polyhaven.com/a/red_brick | Rob Tuytel | `Brick_Red_DK` (Masonry walls) |
| `worn_tile_floor_diff_1k.jpg` | `worn_tile_floor` | https://polyhaven.com/a/worn_tile_floor | Rob Tuytel | `ClayTile_Black_Engobed` (Tiled clay roof) |
| `wooden_floor_02_diff_1k.jpg` | `wooden_floor_02` | https://polyhaven.com/a/wooden_floor_02 | Rob Tuytel | `Timber_C24` (Timber members/panels) |
| `coated_pine_02_diff_1k.jpg` | `coated_pine_02` | https://polyhaven.com/a/coated_pine_02 | Dimitrios Savva & Rico Cilliers | `Glulam_GL24h`, `Glulam_GL28h` (Roof beams & rafters) |
| `gravel_concrete_diff_1k.jpg` | `gravel_concrete` | https://polyhaven.com/a/gravel_concrete | Rob Tuytel | `Concrete_C30-37`, `Concrete_C25-30` (Slabs & foundation) |
| `clean_pebbles_diff_1k.jpg` | `clean_pebbles` | https://polyhaven.com/a/clean_pebbles | Rob Tuytel | `Gravel_16-32` (Drainage gravel & stenkant) |
| `blue_metal_plate_diff_1k.jpg` | `blue_metal_plate` | https://polyhaven.com/a/blue_metal_plate | Rob Tuytel | `Steel_S250GD_Z275`, `Zinc_Titanium_EN988`, `Steel_Stainless_304` |
| `rusty_metal_04_diff_1k.jpg` | `rusty_metal_04` | https://polyhaven.com/a/rusty_metal_04 | Rob Tuytel | `Steel_B500B` (Reinforcement bars) |
| `wood_floor_worn_diff_1k.jpg` | `wood_floor_worn` | https://polyhaven.com/a/wood_floor_worn | Dimitrios Savva | `Timber_Log_Pine` (Peeled round logs; Poly Haven's own 1k file) |

---

## License Terms (CC0 1.0)

> The person who associated a work with this deed has dedicated the work to the public domain by waiving all of his or her rights to the work worldwide under copyright law, including all related and neighboring rights, to the extent allowed by law.
> 
> You can copy, modify, distribute and perform the work, even for commercial purposes, all without asking permission.
