# shirt-recolor

Interactive clothing color-changing tool built as a **Digital Image Processing & Analysis (DIPA)** course project. It combines a pretrained semantic segmentation backbone (**DeepLabV3-ResNet101**) with classical image-processing techniques (**median filtering**, **seeded fixed-range flood fill**, and **CIELAB / HSV color-space transformations**) inside a **Streamlit** UI.

This was built primarily as a learning-focused exploration of traditional image-processing pipelines and color spaces rather than a production retouching tool — the goal was to understand where fully automatic segmentation breaks down and how perceptual color spaces behave on dark, white, and patterned fabrics.

## How It Works

![Pipeline Architecture](docs/architecture.png)

1. **Person Segmentation (`src/segmentation.py`)**: Runs pretrained `DeepLabV3-ResNet101` (VOC class `15` = person) lazily cached in memory to create a hard outer mask so region growing cannot leak into the background.
2. **Interactive Shirt Isolation (`src/segmentation.py`)**: Applies a `5×5` median blur to smooth fabric micro-texture, then runs fixed-range OpenCV `floodFill` from user-clicked foreground seeds (red dots) while treating both the outside of the person mask and user-clicked background barrier seeds (blue dots) as hard walls.
3. **Color-Space Recoloring (`src/color_transformer.py`)**:
   - **CIELAB (Direct, Default)**: Replaces the `a*` and `b*` chromaticity channels with the target hex color while preserving fabric folds and shadows via lightness-variation transfer (`L' = clip(L_target + (L_orig - mean(L_orig)), 0, 255)`). Works on white, gray, and black shirts where hue-only methods fail.
   - **HSV (Hue Shift)**: Shifts only the `H` channel while keeping original `S` and `V` intact. Best suited for already-saturated colored garments.

## Project Structure

```text
.
├── streamlit_app.py          # Interactive click-to-seed Streamlit UI
├── src/
│   ├── segmentation.py       # DeepLabV3 person mask + seeded flood-fill refinement
│   └── color_transformer.py  # CIELAB lightness-preserving transfer & HSV hue shift
├── test_segmentation.ipynb   # Early Colab GPU prototyping notebook
├── docs/                     # Pipeline diagram and sample comparison visuals
└── requirements.txt
```

## Running Locally

```bash
pip install -r requirements.txt
streamlit run streamlit_app.py
```

1. Upload a portrait image in the sidebar.
2. Click on the shirt in **Shirt Seed** mode (red dots) and optionally place **Background Barrier** dots (blue dots) on skin, collars, or straps.
3. Adjust the **Similarity Threshold** slider to control how far region growing expands into shadows/highlights.
4. Pick a target hex color and choose **CIELAB** (recommended for white/black/gray shirts) or **HSV**, then click **Generate Result**.

## Visual Results

### 4-Stage Pipeline Progression (Dark T-Shirt → `#FF0000`)

![4-Stage Pipeline](docs/pipeline_stages.png)

### Why CIELAB Beats HSV on Grayscale / White Fabrics

Because a white shirt has near-zero chroma (`mean S ≈ 3.7 / 255`), shifting the HSV hue channel produces almost no visible change. Transferring target `(a*, b*)` in CIELAB while preserving per-pixel lightness offsets (`ΔL`) recolors the shirt cleanly while retaining fabric creases and lighting (`L`-channel correlation `> 0.99`).

![CIELAB vs HSV Comparison](docs/cielab_vs_hsv.png)

## Known Limitations & What I Learned

- **Fully automatic torso heuristics leak easily**: Early iterations tried GrabCut and connected-component heuristics, which frequently bled into dark hair, shadows, or pants. Moving to user-guided fixed-range region growing bounded by the DeepLabV3 person mask traded a few clicks for much better boundary control.
- **Patterned or multi-colored shirts**: Fixed-range flood fill assumes relatively uniform base fabric color; stripes or loud graphics require multiple foreground seeds or a dedicated garment-parsing model (e.g., SCHP / SegFormer trained on LIP/ATR).
- **Hard binary mask edges**: Compositing directly with a binary mask can leave slight aliasing along high-contrast edges; adding light feathering or guided-filter alpha matting would be the next natural improvement.
