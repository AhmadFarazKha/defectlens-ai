# Examples

- `../outputs/heatmap_<type>.png` — detector heatmap + localisation boxes for
  one test tile of each defect type (scratch, dent, stain, crack,
  missing_hole, extra_hole) and one normal tile. Synthetic data.
- `../outputs/tile_<type>.png` — the raw synthetic tiles behind those heatmaps.
- Score your own image: `python -m defectlens predict path/to/tile.png`
  (reference model is fit on synthetic normal tiles — recalibrate on real
  line images before any production use).
