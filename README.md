# Multimodal system for probabilistic age-progressed facial reconstruction

A generative AI system for missing-child cases. Give it a child's photo,
optional photos of the parents (including their childhood photos), the child's
age, how long they've been missing, and any medical conditions that affect
growth. It returns **four** possible faces of the child today, not one
confident guess. Nobody can know the exact face, and a confident wrong face
could mislead a search.

The MVP implements the claims of our published patent (Form 2) as working
code. It is built on Stable Diffusion (SDXL + IP-Adapter-FaceID-PlusV2; SD 1.5
+ IP-Adapter-FaceID as the baseline) with ArcFace face embeddings from
insightface, and runs on a free Google Colab T4 GPU.

## Where things stand

| Phase | What | Status |
|---|---|---|
| 0 | Patent read, stack and data chosen | ✅ Done |
| 1 | Patent logic in plain numpy (`mvp/core.py`) | ✅ Done, recalibrated with real numbers |
| 2 | ArcFace face embeddings (`mvp/faces.py`) | ✅ Passed every check on Colab |
| 3 | Face generation (Stable Diffusion + IP-Adapter) | ✅ 244 faces across white, Black, South Asian and East Asian children |
| 4 | Four-output loop + medical growth | ✅ Four genuinely different outputs per case |
| 5 | Gradio app | ✅ Ran with the real models on Colab, live demo recorded |
| 6 | Evaluation on FG-NET | 🟡 Run; results and caveats in [`understanding_the_results.md`](understanding_the_results.md) |
| 7 | Guardrails | 🟡 Merged: audit log, invisible watermark, input checks, medical scrubbing, retention (190 tests pass) |

## How it works

- **Null detection:** missing photos, medical info or demographics become a
  flagged empty input, never a crash or a faked value.
- **Attention fusion:** weighs each input (face, parents, medical,
  demographics, time) dynamically instead of with fixed weights.
- **Heritability weighting:** the parent who looks more like the child counts
  for more.
- **Medical growth adjustment:** conditions like growth hormone deficiency
  slow the ageing applied.
- **Four scenarios:** each varies parent weights, the medical modifier and the
  seed, and the same seed always gives the same four.
- **Photos over words:** a typed ethnicity can't override what the child's and
  parents' photos show, and stated skin tone is an input.
- **Calibrated confidence:** below its confidence cut-off the system says
  "unknown" instead of guessing.

## Start here

1. [`what_we_did_&_why.md`](what_we_did_&_why.md): the build log, phase by phase.
2. [`set_up.md`](set_up.md): get it running after you clone it.
3. [`mvp/APP.md`](mvp/APP.md): the demo app, on your laptop or on Colab.
4. [`understanding_the_results.md`](understanding_the_results.md): what every number means.
5. [`bug_debug.md`](bug_debug.md): everything that broke and how we fixed it.
6. [`dataset.md`](dataset.md): the datasets, their links and their rules.

## Quick start (laptop, no GPU)

Rehearsal mode runs the real pipeline logic with drawn placeholder faces:

```bash
python3 -m venv .venv
.venv/bin/pip install -r mvp/requirements.txt
.venv/bin/python mvp/app.py
```

Open http://127.0.0.1:7860. For the real models, use
[`mvp/phase5_app.ipynb`](mvp/phase5_app.ipynb) on Colab.

## What is in this repo

| Path | What it is |
|---|---|
| `mvp/` | The MVP: core logic, faces, generators, guardrails, Gradio app, phase notebooks, tests |
| `mvp/results/` | Run results |
| `prior trials/` | The earlier notebook pipeline, experiments and notes, kept for reference |
| `*.md` | Build log, setup, results, bugs and datasets |

## Project files

Patent forms, datasets, reports and other multimodal project material:
[Google Drive folder](https://drive.google.com/drive/u/0/folders/1VtaQNPXWhPMbmobFI1yhAMsZWBt4_ZG6)

## Patent

- **Filed:** Indian complete specification (Form 2), 8 April 2026,
  *Multimodal System for Probabilistic Age-Progressed Facial Reconstruction*.
- **Applicant:** Graphic Era (Deemed to be University).
- **Examination:** Indian examination is not automatic. It starts only after a
  request for examination (Form 18, or Form 18A for expedited) is filed, and
  that request must be filed within 48 months of the filing date or the
  application is treated as withdrawn.
- **"Published" is not "granted":** every application is published in the
  Patent Journal, usually 18 months after filing, with no examination. A grant
  comes only after examination and replies to any objections.
- **Status:** check it on the
  [IP India status search](https://iprsearch.ipindia.gov.in/).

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
