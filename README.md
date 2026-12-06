# Multimodal system for probabilistic age-progressed facial reconstruction

Given a child's photo, optional mother and father photos, a target age and
demographic details, the pipeline generates several plausible age-progressed
faces. It is built on Stable Diffusion 1.5 with IP-Adapter-FaceID, using ArcFace
embeddings from insightface.

## Where things stand

| Phase | Status |
|---|---|
| 1. Environment and models | Done, verified on GPU |
| 1.5. Datasets | Done (CACD is partial: 8k of 163k images) |
| 2. Conditioning pipeline, Stages A-G | Built. Stage D verified on real families |
| 3. Gradio UI | Not started |
| 4. Evaluation (FID, SSIM, FG-NET) | Not started |

**Known limitation:** the system does not age-progress yet. The fusion MLP in
Stage E is untrained, so Stage B's age gap has no effect on the output. Any
benchmark numbers in the notes are projected, not measured.

## Start here

1. Read [progress.txt](progress.txt) for what was built and what broke.
2. Read [research.txt](research.txt) for the research notes and open questions.
3. Open [age_progression_pipeline.ipynb](age_progression_pipeline.ipynb) and run
   it top to bottom.

## Setup

Install torch first, matching your CUDA build (see the comment at the top of
`requirements.txt`), then:

```bash
pip install -r requirements.txt
pip install pandas gdown
python download_datasets.py
```

`download_datasets.py` re-fetches the datasets from their public sources, so
nothing large needs to be copied between machines. Use `--only utkface` to fetch
a single dataset, and `--data-root PATH` to choose where the data goes.
KinFaceW cannot be automated; the script prints instructions for it.

See [dataset.txt](dataset.txt) for what each dataset is used for.

## What is in this repo

| Path | What it is |
|---|---|
| `age_progression_pipeline.ipynb` | The pipeline, Stages A-G, plus tests |
| `download_datasets.py` | Standalone dataset downloader |
| `experiments/` | Embedding ablation and ethnicity comparison scripts |
| `outputs/` | Archived run results (see `outputs/README.md`) |
| `dataset.txt` | The five datasets and their roles |
| `mvp.md` | Reminder: build an MVP for patent examination |
| `progress.txt`, `research.txt`, `what_why.txt` | Build log, research, plain-language explanation |
| `data/` | Downloaded datasets (not committed) |

## Next steps

1. Train the Stage E fusion MLP on paired same-person, different-age data
   (FG-NET, CACD) so the age gap has a real effect.
2. Fix text prompts overriding the evidence in the photos (progress.txt, Problem 10).
3. Re-run the FMD-1 family with the correct ethnicity as a sanity check.
4. Backfill the full CACD dataset.
5. Build the Gradio UI.
6. Run FID and SSIM against held-out FG-NET.
7. Build the MVP for patent examination (see `mvp.md`).

## Responsible use

Generated faces are AI renderings, not photographs of real people, and must
never be presented as such. Some files in `outputs/` contain real photographs
from TSKinFace; see `outputs/README.md` for provenance and the dataset
maintainer's redistribution terms.

## License

[Business Source License 1.1](LICENSE) — source-available, **not** open source.

Free for non-production use: personal projects, evaluation, research, and teaching.
**Any production or commercial use requires a paid commercial license.**
On **2030-08-19** this version converts automatically to Apache License 2.0.

Commercial and production licensing: **mahashreyaa@gmail.com**
