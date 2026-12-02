# HUD laboratory data

This directory is local-only and is excluded from Git by the repository .gitignore.

## Where to put new screenshots

Put untouched screenshots in:
- reference/original/

Do not crop, resize, annotate, recompress or rename the original file after adding it. Keep the original resolution and format whenever possible.

If you want to provide a crop as well, put the crop in:
- reference/cropped/

Put annotated copies (arrows, labels, marked boundaries) in:
- reference/annotated/

## How to describe each screenshot

For each new image, send a short note in chat with:
1. Exact filename.
2. Game state: normal gameplay, taking damage, healing, ES recharge, mana use, etc.
3. Approximate HP / ES / Mana percentages, if known.
4. What changed compared with another image.
5. Whether the image is a full-screen capture or a crop, and display resolution if known.

Suggested filename convention:
scene_01_full.png
scene_02_hp_50_es_100.png
scene_03_es_recharge.png

Names are suggestions only; descriptive notes in chat are more important.

## Capture recommendations

- Prefer PNG or BMP over JPEG to preserve exact pixels.
- Capture at native game/display resolution.
- Include the whole HUD bar and a small margin around it; avoid tight crops that cut off the frame or track ends.
- For transparency/compositing questions, provide two or more states where the underlying HP fill differs but ES is present.
- Do not edit the original capture. If you need to mark it, create a separate annotated copy.
