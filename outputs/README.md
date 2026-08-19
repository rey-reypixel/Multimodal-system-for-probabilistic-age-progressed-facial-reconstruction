# Run outputs

Archived results from `age_progression_pipeline.ipynb`. Every run writes a
timestamped set of files so runs never overwrite each other and before/after
comparisons stay possible.

## File naming

Each run is keyed by `RUN_ID` (`YYYYMMDD-HHMMSS`):

| File | Contents |
|---|---|
| `{RUN_ID}_inputs.png` | Reference photos given to the model (synthetic smoke test) |
| `{RUN_ID}_conditions.csv` | Every conditioning value used, with the variable it came from |
| `{RUN_ID}_prediction{1..4}.png` | Full-resolution generated faces |
| `{RUN_ID}_predictions_grid.png` | Labeled 2×2 grid |
| `{RUN_ID}_realfamily_*` | Same, for real-family (TSKinFace) runs |

## Provenance and important caveats

**All `prediction*.png` files are AI-generated. They are not photographs of any
real person and must never be presented as such.** They are probabilistic
renderings produced by Stable Diffusion 1.5 conditioned on ArcFace embeddings.

**`*_realfamily_inputs.png` files contain real photographs** of identifiable
individuals from the [TSKinFace](https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/TSKinFace.html)
dataset (Nanjing University of Aeronautics and Astronautics). TSKinFace is
distributed for academic research use, and its maintainer asks that the dataset
not be redistributed — anyone needing it should obtain it from the official page
directly rather than from this repository.

**`*_realfamily_prediction*.png` are synthetic faces derived from and intended to
resemble those real individuals**, including a minor. They exist as research
evidence that the heritability-blending stage functions, not as identification
material about any actual person.

**No accuracy claim is supported by these images.** TSKinFace photographs a family
at a single point in time, so there is no ground truth for what any child actually
looked like years later. These runs demonstrate that the pipeline responds to its
inputs — not that its predictions are correct. Accuracy measurement against
held-out FG-NET cross-age pairs is still outstanding.

If you are a rights holder or a depicted individual and want an image removed from
this repository, please open an issue.
