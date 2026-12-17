# Datasets

Everything about the data: what we use, what we skipped, where it comes
from, what's inside, and the rules attached to it.

**TL;DR:** the MVP uses three datasets: **FG-NET**, **TSKinFace** and
**UTKFace**. None of them get committed to this repo, ever. They live in
your Google Drive (free Colab, what we use) and get unzipped inside the
runtime. The notebook can also read them from a private Cloud Storage bucket
(Colab Enterprise), but we're not using that.


What the numbers mean: [`understanding_the_results.md`](understanding_the_results.md).

---

## Quick map

| Dataset | Used in MVP? | What it gives us | Where it's used |
|---|---|---|---|
| [FG-NET](#1-fg-net) | ✅ | Same people at different ages | Phase 2 identity check, later the aging eval |
| [TSKinFace](#2-tskinface) | ✅ | Real father + mother + child sets | Phase 2 kinship check, parent blending, missing-parent test |
| [UTKFace](#3-utkface) | ✅ | Faces labelled with age, gender, ethnicity | Phase 2 ethnicity guesser for the "dropdown vs photo" warning; Phase 3 test set (and maybe training set) for the output ethnicity check |
| [CACD](#4-cacd) | ❌ | Celebrities across ~10 years | Only if we train the fusion step later |
| [AgeDB](#5-agedb) | ❌ | Manually checked ages, same people over time | Only for training / published eval |
| [FIW](#6-fiw-families-in-the-wild) | ❌ | ~1,000 families, big | Overlaps TSKinFace for our needs |
| [KinFaceW](#7-kinfacew-iii) | ❌ | Parent–child pairs (no full trios) | Used in `prior trials/`, not needed now |
| [ITWCC](#8-itwcc) | ❌ | Child celebrities over time (cited in our patent) | No public access found |

**Why only three?** The MVP runs pretrained models and doesn't train
anything, so it only needs data to *test* on: an answer key for aging
(FG-NET), real families (TSKinFace), and labels for the warning (UTKFace).

---

## Where the zips go

Put the three zips in one folder:

```
age-progression-data/
├── FGNET.zip            (46 MB)
├── TSKinFace_Data.zip   (151 MB)
└── UTKFace.zip          (121 MB, after our cleanup)
```

- **Free Colab (what we use):** the folder is `MyDrive/age-progression-data/`,
  and results go to `phase2_cache/` next to it.
- **Colab Enterprise (tried, dropped):** that folder lives in a Cloud Storage bucket
  in your Google Cloud project, e.g. `gs://<your-bucket>/age-progression-data/`.
  The bucket must stay **private** (public access prevention on). TSKinFace
  and UTKFace can't be redistributed, so a public bucket would break their
  terms. Results go to `.../age-progression-data/phase2_cache/` in the bucket.

Either way, the notebook unzips to `/content/data/` on the runtime's local
disk, which is much faster.

---

## 1. FG-NET

| | |
|---|---|
| **Download** | http://yanweifu.github.io/FG_NET_data/FGNET.zip |
| **Docs page** | http://www.eecs.qmul.ac.uk/~yf300/FG_NET_data/ |
| **Mirrors** (if the above dies) | [HyperAI](https://hyper.ai/en/datasets/18097), catalogue entry at [TIB](https://service.tib.eu/ldmservice/dataset/fg-net-dataset) |
| **Size** | 1,002 photos of 82 people, ages 0–69 |
| **Access** | Direct download, no sign-up |
| **Terms** | Research use. The original FG-NET site is gone, so check terms before anything public |

**What's in the zip**
- `FGNET/images/` holds the photos. The name *is* the label: `078A11.JPG` =
  person **078**, **A**ge **11**. A trailing letter (`078A11a.JPG`) means
  another photo at the same age.
- `FGNET/points/` holds 68 hand-placed face landmarks per photo (`.pts`).
- `FGNET/Data_files/` holds feature files from the original research (`.dat`). We
  don't use these.
- `__MACOSX/` is junk from whoever zipped it on a Mac. Our parser skips it.

**What it measured for us (run 1):** same-person similarity falls from
**0.60** (0–4 years apart) to **0.50** (5–9) to **0.38** (10+). That curve
now sets how much the child's own photo is trusted at a given gap.

**Why we use it:** it's the only dataset here where we know what a kid
*actually* looked like years later. That makes it the answer key for "did
the aging look right?". Keep it held out: never train on it.

**Parsed by:** `faces.fgnet_index()`. Verified on the real zip: 82 people,
1,002 photos.

---

## 2. TSKinFace

| | |
|---|---|
| **Official page** | https://parnec.nuaa.edu.cn/_upload/tpl/02/db/731/template731/pages/xtan/TSKinFace.html |
| **Data (Google Drive, linked from the official page)** | https://drive.google.com/file/d/183JKdn_Ofl3l7L8MJ-xsVIMM2MGzvWfO/view |
| **Direct download of the same file** | https://drive.usercontent.google.com/download?id=183JKdn_Ofl3l7L8MJ-xsVIMM2MGzvWfO&export=download&authuser=0 |
| **Paper** | Qin, Tan & Chen, *Tri-Subject Kinship Verification: Understanding the Core of A Family*, IEEE Trans. Multimedia, 2015. [arXiv 1501.02555](https://arxiv.org/pdf/1501.02555) |
| **Size** | 787 family photos → 1,015 father/mother/child sets, 2,589 people |
| **Access** | Direct download |
| **Terms** | ⚠️ **Non-commercial research only. Do not redistribute: no copies to others, no posting any image online.** Cite the paper if used |

**What's in the zip (`TSKinFace_Data/`)**
- `TSKinFace_cropped/{FMD,FMS,FMSD}/` holds per-person face crops, **64×64**.
  Named `{group}-{family}-{role}.jpg`, e.g. `FMD-1-F.jpg` (father),
  `FMD-1-M.jpg` (mother), `FMD-1-D.jpg` (daughter).
  - FMD = father-mother-daughter (274 families)
  - FMS = father-mother-son (285)
  - FMSD = father-mother-son-daughter (228), which gives two sets each
- `TSKinFace_source/` holds the original whole-family photos (with background).
- `ReadMe.txt` holds the terms of use and description.

Diversity per the authors: 674 Asian sets and 341 non-Asian sets. So **don't**
assume every family is Asian. `prior trials/` made exactly that mistake (see
`bug_debug.md`).

**Why we use it:** real parent + kid sets. It's the only way to test parent
blending and the missing-parent path on real faces.

**Big limitation:** each family is photographed once, at one moment. There's
no "what did this kid look like later?", so it can't measure aging accuracy.
That's FG-NET's job.

**Second limitation (found in Phase 2):** most of the "children" are grown
up. In run 1, 254 of 300 sampled children (85%) were read as 17 or older.
For anything kid-specific (like the Phase 3 demo), use only the families
listed in `mvp/results/phase 2/run2_phase2_demo_families.csv` (44 of 300),
whose child reads as under 17.

**What it measured for us (run 1):** a child's best ArcFace similarity to
their own parent averages **0.169** vs **0.051** for a stranger's parent
(kinship AUC 0.878). These two numbers now calibrate the attention in
`core.py`.

**Third limitation (found in Phase 3):** at 64×64, a child's age is hard to
read, for models *and* people. The age model read a 1-year-old as 3, so
Phase 3 run 2 used ages set by eye. Even that can miss: FMSD-101-D was set
to 10 but probably looks older (`bug_debug.md` T). When an age matters,
check the full family photo in `TSKinFace_source/`, not the crop.

**Parsed by:** `faces.tskinface_families()`. Verified on the real zip: 1,015
sets, which matches the paper exactly.

**Separate download we don't need:** `TSKinFace_SIFT.zip` (112 MB) holds
precomputed SIFT features (an old, pre-deep-learning face descriptor) as
MATLAB files. We use ArcFace instead, so you can delete it.

---

## 3. UTKFace

| | |
|---|---|
| **Where we got it** | Kaggle: https://www.kaggle.com/datasets/jangedoo/utkface-new/data |
| **Official page** | https://susanqq.github.io/UTKFace (its original download link is dead) |
| **Other mirror** | Hugging Face `py97/UTKFace-Cropped` (used in `prior trials/`) |
| **Size** | 23,708 photos, ages 0–116 (23,705 usable, see below) |
| **Access** | Kaggle account needed |
| **Terms** | Non-commercial research only |

**What's in the zip:** `UTKFace/` holds aligned, cropped faces, 200×200. The name
is the label: `[age]_[gender]_[race]_[timestamp].jpg.chip.jpg`
- gender: `0` = male, `1` = female
- race: `0` White, `1` Black, `2` Asian, `3` Indian, `4` Others

**How we map race to our vocabulary** (`faces.UTK_RACE`): White → white,
Black → black, Asian → east asian, Indian → south asian, Others → other.
These labels are coarse, and they come from the dataset authors, not from us.

**We cleaned the zip.** The Kaggle download had every image **four times**:
two identical `UTKFace/` folders and two `crop_part1/` folders, which are a
byte-for-byte subset of `UTKFace/`. We checked checksums before deleting,
kept a single `UTKFace/`, and went from 347 MB to 121 MB with zero images
lost.

**3 files are skipped by our parser** because their names are missing a
label field (e.g. `61_3_20170109150557335.jpg.chip.jpg`, no gender).

**Detection is hard on it:** the crops are tight, so in run 1, 52% of
images found no face with the 2-step detector. With the 5-step retry ladder
in run 2, only 41 of 23,705 failed (0.17%), evenly across age, gender and
ethnicity. Most faces needed 60% padding.

**What it measured for us (run 2):** ethnicity is 84% guessable from the
face (without "other"), but insightface's gender guess is close to a coin
flip for young kids (41% wrong for ages 0–5). So the warning guard is quiet
for children.

**Why we use it:** it's the only one of the three with ethnicity labels.
It's used for three things, and the guesser never writes the prompt:
1. the "stated ethnicity disagrees with the photo" warning (Phase 2)
2. training the CLIP output-ethnicity check (Phase 3, bug R)
3. **input children for Phase 3 run 2b** (bug V): kids aged 2–6 with real
   age and ethnicity labels, so we can test white, Black and South Asian
   kids without guessing either. Their aged faces stay on Drive, like
   TSKinFace's; file names only go in the repo.

**Labels aren't always right:** the run 2b pick sheet had an elderly man
labelled "5, black", and some photos carry stock-photo watermarks. Pick
inputs by eye, never by label alone.

**Parsed by:** `faces.utkface_index()`.

---

## Not used in the MVP (kept for reference)

### 4. CACD
- **Page:** https://bcsiriuschen.github.io/CARC
- 163,446 photos of 2,000 celebrities, 2004–2013.
- Age labels are rough (from photo year minus birth year), and there are
  some duplicates and mislabels.
- `prior trials/` only got 8,000 images via Hugging Face `34data/CACD`,
  because the Google Drive original hit a download quota.
- **Would be for:** training the fusion step on same-person, different-age
  pairs.

### 5. AgeDB
- **Page:** https://ibug.doc.ic.ac.uk/resources/agedb/
- **Paper:** [Moschoglou et al., CVPR Workshops 2017](https://openaccess.thecvf.com/content_cvpr_2017_workshops/w33/html/Moschoglou_AgeDB_The_First_CVPR_2017_paper.html)
- 16,488 photos of 568 people per the paper (some third-party summaries list a smaller subset), ages manually checked.
- **Access:** the zip is password-protected; you email the author for the
  password. Non-commercial, no redistribution.
- **Would be for:** a cleaner cross-age eval than CACD.

### 6. FIW (Families in the Wild)
- **Page:** https://fulab.sites.northeastern.edu/fiw-download
- Also loadable via the [FiftyOne dataset zoo](https://docs.voxel51.com/dataset_zoo/datasets/fiw.html)
- **Paper:** [arXiv 1604.02182](https://arxiv.org/abs/1604.02182)
- ~26,000 photos, ~5,000 people, ~1,000 families.
- **Access:** registration form. Non-commercial research only.
- **Would be for:** more families, if TSKinFace isn't enough.

### 7. KinFaceW-I/II
- **Original site:** http://www.kinfacew.com (down)
- `prior trials/` recovered the files from the Wayback Machine:
  `https://web.archive.org/web/2017/http://www.kinfacew.com/dataset/KinFaceW-I.rar`
  (and `-II.rar`).
- Parent–child **pairs** only, no full trios, so TSKinFace covers it better.

### 8. ITWCC
- Child celebrities photographed over time, from MSU's biometrics group.
- Cited in our patent's background section.
- We found **no public download**. You'd have to email the authors.

---

## Models (not data, but same kind of rules)

| Model | Used for | Licence |
|---|---|---|
| insightface `buffalo_l` (ArcFace, detector, age/gender) | face fingerprints, detection, scoring | non-commercial research only |
| Stable Diffusion 1.5 | image generation | CreativeML OpenRAIL-M (use restrictions apply) |
| IP-Adapter-FaceID (`h94/IP-Adapter-FaceID`) | feeding the face into SD | non-commercial research only (built on insightface) |
| SDXL base 1.0 (`stabilityai/stable-diffusion-xl-base-1.0`) | image generation (from run 2) | CreativeML OpenRAIL++-M (use restrictions apply) |
| SDXL fp16 VAE fix (`madebyollin/sdxl-vae-fp16-fix`) | decoding SDXL images without black-image glitches in fp16 | MIT |
| IP-Adapter-FaceID-PlusV2 SDXL (same `h94` repo) | feeding the face into SDXL | non-commercial research only (built on insightface) |
| CLIP ViT-H-14 (`laion/CLIP-ViT-H-14-laion2B-s32B-b79K`) | PlusV2's look at the child's face crop | MIT |
| SD1.5 safety checker | checking every SDXL output too (SDXL has none) | as SD1.5 |
| CLIP ViT-L/14 (`openai/clip-vit-large-patch14`) | checking the ethnicity of generated faces (bug R): zero-shot, or a small probe trained on UTKFace | MIT |

Fine for a university MVP. A commercial version would need different face
models.

---

## Demo "cases": our three research datasets, not real missing children

**Decided 17 Dec 2026:** no real missing-children dataset. The demo's
"cases" come from the three datasets we already use: FG-NET, TSKinFace and
UTKFace. Each is used under the same three conditions:

1. **Closed academic demo only:** shown to academics and researchers, for
   academic purposes.
2. **Case IDs, never names:** e.g. `FGNET-012`, `FMD-49-D`, a UTKFace file
   name. None of these datasets names anyone anyway.
3. **Never posted online:** no photos or generated faces on GitHub, slides
   shared publicly, or social media. They stay on Drive.

**Best fit for a "missing child" demo: FG-NET.** It has the same person as
a child *and* years later, so the demo can treat the child photo as the
last known photo, generate the four estimates, then reveal the real later
photo. That's exactly the patent's use case, without involving a real
family. TSKinFace adds the parents; UTKFace adds ethnicities FG-NET lacks.

**Why not real cases:** real missing children are identifiable, their
families haven't agreed, and a confident wrong face could mislead a search.
That needs a data agreement and ethics approval, which is beyond the MVP.

**Every output still carries** the "AI estimate, not a photograph" label
and the invisible watermark (Phase 7).

---

## House rules for all of this data

1. **Never commit images to the repo.** `.gitignore` already blocks `data/`,
   `*.png`, `*.jpg` and `*.jpeg`.
2. **Never push notebook outputs that show dataset faces.** In
   `phase2_embeddings.ipynb`, the "Look at one family" cell shows real
   TSKinFace photos. Clear its output before pushing.
3. **Never commit the caches** (`.pkl` embeddings, `.joblib` classifier).
   They're derived from restricted data and they're big.
4. **Numbers are fine to commit:** `phase2_summary.json` and the
   conditioning CSV hold only stats and family IDs.
5. **Non-commercial only.** Every dataset here, *and* the ArcFace weights,
   are research-only. A commercial version of this needs different data and
   a different face model.
6. **Testing and tuning use research datasets only**, never real missing or
   at-risk children.
7. **No real missing-children cases.** The demo's cases come from FG-NET,
   TSKinFace and UTKFace, shown only in the closed academic demo, by case
   ID, never posted online (see below).
8. **Generated faces are never committed or posted.** They're saved on
   Drive, labelled as AI estimates inside the file.
