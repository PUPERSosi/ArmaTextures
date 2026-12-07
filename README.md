# Arma Textures

Blender add-on that shows Arma 3 textures on imported P3D models. It reads `.paa` directly, parses `.rvmat` and builds the shader nodes for you, so Material Preview looks right without converting anything by hand.

Works with materials created by [Arma 3 Object Builder](https://github.com/MrClock8163/Arma3ObjectBuilder) and [ArmA Toolbox](https://github.com/AlwarrenSidh/ArmAToolbox).

## Features

- Reads PAA/PAC: DXT1, DXT2–5, ARGB4444, ARGB1555, ARGB8888, AI88 (LZO/LZSS compressed mips included)
- Reads RVMAT, both text and binarized
- `_co` / `_ca` → Base Color (+ Alpha), `_nohq` → Normal Map, `_smdi` → Specular / Roughness, `_as` → optional AO multiply
- Procedural textures like `#(argb,8,8,3)color(...)`
- `diffuse[]` and `emmisive[]` from the rvmat
- Uses source TGA/PNG next to the PAA if there is one
- Auto mode: materials get textured right after import
- On/off switch in the viewport header to flip between textured and plain grey
- File → Import → Arma PAA to open a `.paa` in the Image Editor

## Install

1. Download `arma_textures.zip` from [Releases](https://github.com/PUPERSosi/ArmaTextures/releases).
2. Blender → Edit → Preferences → Add-ons → Install from Disk → pick the zip.
3. Enable **Arma Textures** and set your data root (default `P:\`).

Blender 3.6 or newer. Tested on 5.x.

## Usage

Import a P3D as usual. With Auto on, textures show up by themselves. Otherwise click **Arma Tex** in the 3D viewport header → **Load for selected**.

Options in the header popover:

| Option | What it does |
|---|---|
| Auto / Safe | Texture new materials automatically. Safe skips materials you already set up by hand |
| Max texture size | Uses a smaller mip for big textures. 0 = full size |
| Flip green | For DirectX-style normal maps |
| `_as → color` | Multiplies ambient shadow into the color |
| `_ca alpha` | Uses texture/rvmat alpha |

Decoded PAAs are cached as PNG in your temp folder (can be changed in preferences). **Clear PAA cache** wipes it.

If something isn't found, the Blender system console prints `[ArmaTex] <material>: ...` with the missing path.

## License

GPL-3.0-or-later. See [LICENSE](LICENSE).
