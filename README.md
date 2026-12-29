# Living Skin

Skin retouching for **Forge, reForge and Forge Classic (Neo)**. Living Skin detects visible skin across the face and body, then adjusts blemishes, uneven colour, fine texture and creases while aiming to preserve natural boundaries, tonal variation and the light and shade that give skin its shape. Delicate areas can be included and are treated more lightly.

![Before / after](reference.jpg)

<img src="docs/panel.webp" width="560" alt="The Living Skin panel with the Soft Beauty preset">

## Install

Install the extension through your WebUI's extension manager or copy this folder into `extensions/`, then restart. The included installer checks for `facexlib` and installs it if it is missing. Detection models are downloaded on first use into `models/LivingSkin` (about 80 MB in total).

## What it does

| Control group | Purpose |
|---|---|
| **Skin detection** | Finds faces and separates people from the background, then looks for skin across the detected person. **Skin match** broadens or narrows the search; **Show skin mask** previews the detected regions. |
| **Tone and blemishes** | **Even skin** reduces spots and blotches. **Even colour** reduces redness and uneven colour. **Soften lines** lifts pronounced creases without trying to erase them. **Skin warmth** shifts the skin's colour warmer (healthier) or cooler (paler) at the same brightness. |
| **Texture** | **Pores** controls the existing fine texture; **Add texture** and **Texture size** can restore fine relief to overly smooth generated skin. |
| **Natural variation** | **Natural pigmentation** adds restrained tonal variation and freckles. **Glow** adds a subtle sheen to lit skin. **Reduce shine** takes oily hot spots from flash or sweat down to a soft highlight. **Brows & lashes** adds definition when a face is present. |

The retouch separates changes by scale, similar in spirit to frequency separation. It aims to even colour and surface detail without flattening the underlying form. Skin detection is not infallible: skin-coloured clothing, difficult shadows or unusual lighting can affect the mask, so inspect the preview when the result matters.

## Body regions

Open **Body regions** to treat each part of the body differently: **Face**, **Neck**, **Arms & hands**, **Torso**, **Legs** and **Intimate**. Each region has **Strength**, **Smoothing** (times Even skin, Even colour and Soften lines), **Extra texture** (added to Add texture, against the plastic look of generated skin) and **Pores shift**. At the defaults every region gets the same retouch, so nothing changes until you move a region slider.

- Face and neck come from the face parser that is already used. Arms, legs and torso are told apart by a body-part model, [SegFormer B2 clothes parsing](https://huggingface.co/mattmdjaga/segformer_b2_clothes) (about 110 MB), downloaded from Hugging Face on first use, and only when arms or legs are set differently from the torso. Its weights are under the [NVIDIA SegFormer licence](https://github.com/NVlabs/SegFormer/blob/master/LICENSE) (non-commercial).
- **Intimate** is the delicate skin below the face (nipples, genitals), found by colour, so it needs **Include delicate skin**. **Keep own colour** decides how much it keeps its own colour when Even colour works on the skin around it.
- **Show skin mask** then also adds a region map: face red, neck orange, arms green, torso blue, legs purple, intimate yellow.

## Any skin colour

The default skin search learns the colour from the person's own face, so it works across human skin tones. Blue, green, grey or monochrome skin (aliens, fantasy, body paint, black-and-white pictures) breaks its human colour rules. Tick **Any skin colour** to find skin by body shape instead: the body-part model marks bare face, arms, legs and torso, and the figure's own colour fills in what it misses. Hair and clothes stay out whatever their colour. In this mode only the lips count as delicate skin.

## Presets

| Preset | Starting point |
|---|---|
| **Natural** | Light blemish and colour correction while keeping existing texture. |
| **Clean Even Tone** | More even-looking colour with texture retained. |
| **Soft Beauty** | Softer lines and a gentle glow, without deliberately removing all pores. |
| **Editorial Detail** | More visible texture and definition for close-ups. |
| **Real Skin Restore** | Adds fine relief and tonal variation to plastic-smooth skin. |
| **Mature Skin** | Light correction while retaining age and character. |
| **Body Skin** | A whole-body starting point with modest texture and pigmentation. |
| **Sun-Kissed** | Warm tonal variation, freckles and a light sheen. |
| **Matte Studio** | Studio-clean skin with oily shine brought down to a soft highlight. |
| **Flash Fix** | For on-camera flash: hot spots, redness and a pale cast eased. |
| **Freckled** | A natural scatter of freckles and fine texture, tone mostly left alone. |
| **Rugged Texture** | Crisp, weathered texture for character faces; lines kept, shine reduced. |
| **Glass Skin** | Very even, luminous skin with pores eased but still present. |
| **Dewy Glow** | Fresh, slightly warm skin with a dewy sheen on the lit planes. |
| **Warm Healthy** | Warms grey or sallow skin to a healthier colour, lightly evened. |
| **Cool Porcelain** | Pale, cool and very even, for fair high-key portraits. |

Presets are starting points, not fixed filters. Select one from the carousel and adjust **Overall strength** or individual controls to suit the image. **Reset** returns to the defaults, which use Natural settings. Presets do not change the skin-detection options.

## Workflow

For a multi-stage image-finishing workflow, Living Skin fits after basic correction and before simulated lens effects or final grading:

1. [Auto Color Corrector](https://github.com/sca-285/sd-forge-auto-color-corrector) for basic colour and exposure correction.
2. **Living Skin** for skin retouching.
3. [Optical Realism](https://github.com/sca-285/sd-forge-optical-realism) for lens and optical effects.
4. [Digital Mastering](https://github.com/sca-285/sd-webui-digital-mastering) for finishing and grading.

This order is a suggestion, not a requirement. You can use Living Skin on its own.

## Extras tab

The same panel, presets and sliders are also in **Extras**, for pictures that are
already made: a single image, a batch or a folder. Tick any combination of this
extension and Auto Color Corrector, Optical Realism and Digital Mastering there;
whatever the click order, they run after the upscalers and face restorers as Auto
Color Corrector, Living Skin, Optical Realism, Digital Mastering. The two panels are
separate: ticking one in Extras changes nothing in txt2img. The settings used are
written to the picture's `postprocessing` PNG info. A picture that already carries
Living Skin in its PNG info gets a warning, since Extras would apply it a second
time.

**Settings > Postprocessing** can change the order or hide the panel from Extras.

## Generation info and X/Y/Z plot

- Settings that differ from the defaults are stored in PNG generation information and can be restored through the WebUI's **Send to / Paste** workflow.
- The X/Y/Z plot axes are grouped under `[LS]`: Preset, Overall strength, Even skin, Even colour, Soften lines, Skin warmth, Pores, Add texture, Natural pigmentation, Glow, Reduce shine, Brows & lashes, Skin match, and each region's Strength and Extra texture. A plot cell that sets one of these values enables the retouch for that cell.
- Added texture and pigmentation follow the image seed, so they can be reproduced with the same seed and settings.

## VRAM

Before it touches the GPU, the extension checks how much VRAM is really free.
If Forge has filled it with the checkpoint (large models, low-VRAM mode), Forge
is asked to unload models first, as it does itself before the VAE; if there is
still not enough room, the retouch runs on the CPU. On Windows this avoids the
driver spilling into system RAM, where post-processing slows to a crawl and
seems stuck at 99-100 %. The console says where it ran and how long it took.

## Credits and licence

- [facexlib](https://github.com/xinntao/facexlib) (MIT) provides face detection, face parsing and person matting. Model notices are listed in `NOTICE.md`.
- Preset icons and the reference image use photographs from the Open Images dataset under CC BY 2.0. Photographer credits are in `preset_icons/CREDITS.md` and on the reference image. The lettering uses Bebas Neue under the SIL Open Font License 1.1.

This extension is released under the MIT License. See `LICENSE`.
