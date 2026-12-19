# What we did & why

A running log of the MVP build, written so future-us (or a patent examiner, or
a teammate who just joined) can follow along without decoding a notebook.

**Companion docs:**
- [`dataset.md`](dataset.md): every dataset, its links, what's inside, the rules
- [`bug_debug.md`](bug_debug.md): everything that broke and how we dealt with it
- [`understanding_the_results.md`](understanding_the_results.md): what every number means, in plain words
- [`set_up.md`](set_up.md): how to get it running after you clone it

### Where we're at

| Phase | What | Status |
|---|---|---|
| 0 | Read the patent, pick the stack, pick the data | ✅ Done |
| 1 | The brain: patent logic in plain numpy (`mvp/core.py`) | ✅ Done; recalibrated with real Phase 2 numbers |
| 2 | The eyes: ArcFace face embeddings (`mvp/faces.py` + Colab notebook) | ✅ Done: run 2 on Colab passed every check |
| 3 | Actually generating faces (Stable Diffusion + IP-Adapter) | ✅ Runs 2 and 2b passed every check (244 faces; white, Black, South Asian, East Asian). W fixed. Fix-check 2 (17 Dec): adult negative now default (Y mostly fixed); stated skin tone fixes X's darkening and is now an app input |
| 4 | Four-output loop (claims 10, 12) + medical growth test | ✅ Run 18 Dec (68 faces, all the same child). Four outputs genuinely different, mostly from the seed; medical wiring works but the effect is too small to see; skin tone still off (X) |
| 5 | Gradio app | ✅ Ran with the real models on a Colab T4 (14 Dec 2026), live demo done |
| 6 | Evaluation (FG-NET, four vs one, attention vs fixed, context) | 🟡 Run 18 Dec, plus 6b. The old photo beats our faces. Dropping the attention's extra growth easing matches fixed 0.6 and still ages; a higher lock scores better but stops ageing (rejected by eye) |
| 7 | Guardrails | 🟡 Merged into `main` (16 Dec): audit log, invisible watermark, input checks, medical scrubbing, retention; 190 tests pass. Not yet run on Colab |

---

## The vibe check: what this thing is supposed to do

You give it a photo of a missing kid, maybe photos of the parents, and some
facts: how old the kid was, how long they've been missing, any medical stuff
that affects growth. It hands back **four** possible versions of what that kid
might look like now. Not one confident guess: four, because nobody actually
knows, and pretending otherwise would be lying.

That's literally what our patent (Form 2, published) describes, so the MVP's
job is simple to say and annoying to do: **make every part of the patent
actually exist as working code.**

---

## Step zero: actually reading the patent

Before writing a line of code we read the whole filing: Form 1
(application), Form 2 (the full spec, 12 claims, abstract), Form 5
(inventors), Form 26 (agent authorisation, notarised), and the four
figures. Why bother? The MVP's whole point is to prove the patent's claims
work, and you can't prove claims you haven't read.

What we got out of it:
- **The checklist.** Every module number in the claims (300, 310a, 410,
  420, 430, 440, 450…) became something the code has to do. That's why
  the code comments cite module numbers.
- **A few paperwork inconsistencies,** like drawing sheet counts that don't
  match and a reference number (340) that's never defined. Nothing that
  blocks the MVP; they're listed in `bug_debug.md` in case there's ever an
  amendment.

---

## Housekeeping first: `prior trials/`

There was already a bunch of earlier work in this repo: a full notebook
pipeline, dataset downloaders, experiments, run outputs, and really good notes
on what broke. We moved all of it (except the README, LICENSE and
`.gitignore`) into `prior trials/` so the MVP gets a clean start.

To be clear, it's not trash. That folder taught us two things the hard way, and
we built the new code around both:

1. **The age gap did nothing.** The old pipeline calculated "this kid is 8
   years older now" perfectly and then... ignored it. The face signal was so
   strong it pinned the output to the kid's current age.
2. **One word beat three photos.** Typing the wrong ethnicity in a dropdown
   overrode the actual photos of the child and both parents. For a
   missing-child tool that's genuinely dangerous: a confident, wrong face is
   worse than no face.

The old datasets are still listed in `prior trials/dataset.txt`, and the
downloader still works.

---

## Phase 0: deciding stuff before writing stuff

- **Where it runs:** Google Colab GPU. No one has to own a fancy machine.
- **What it's built on:** Stable Diffusion 1.5 + IP-Adapter-FaceID, plus
  ArcFace face embeddings. All pretrained, so we're not training a model from
  scratch for an MVP.
- **What "done" means:** every input works, four genuinely different outputs
  come back, and nothing crashes if a parent photo is missing.
- **Test data:** we first listed six research datasets, then cut it to the
  three an untrained MVP actually needs (more on that below, and everything
  in [`dataset.md`](dataset.md)). Plus consenting team members' own
  childhood + now photos if we can get them. Never real missing-children
  photos.

---

## Phase 1: the brain, minus the GPU

Everything in `mvp/core.py`. It's plain numpy, so it runs and gets tested on a
laptop in under a second. We did this part first because it's the logic the
patent actually claims, and it's way easier to get right without a 4GB model
loading every time you change a line.

### First pass: what we built

| Patent bit | What the code does | Why it's like this |
|---|---|---|
| Null detection (300) | Missing or broken input → zero vector + a "not here" flag | So a missing parent photo doesn't crash anything or get faked |
| Medical warping (310a) | Elapsed years × a medical modifier (e.g. growth hormone deficiency → 0.85) | A kid with delayed growth shouldn't be aged like every other kid |
| Heritability weighting (430) | The parent who looks more like the kid gets more say | Cheap stand-in for "dominant traits" until we have data to learn it |
| Attention fusion (420) | Blends the kid's face with the parents' | Patent says inputs should be weighted dynamically, not fixed |
| Probabilistic output (450) | Four scenarios, each nudging parent weights, the medical modifier and the seed | Four outputs that actually differ, and the same seed always gives the same four |

6 tests, all passing.

### Then we checked it against the patent. Honestly? Gaps.

We went claim by claim and the first pass came up short:

- **Demographics, medical and time weren't in the "conditioning
  representation".** Claim 1 says they get combined with the face features. We
  were only blending faces and planning to shove the rest into a text prompt.
- **Null detection only covered photos.** No handling for missing medical info
  or demographics.
- **The attention only weighed kid vs parents.** Claim 7 says *each* modality
  gets weighted: face, medical, demographic, time.
- **No slot for parents' childhood photos,** even though Fig. 4 literally
  shows them. They're the most useful photos we could have, since they show
  how the parents looked at the age we're predicting.
- **Claim 6 says CNN-based feature extraction.** Our original plan used CLIP,
  which is a transformer, not a CNN. Switching to ArcFace fixes that, and it's
  better at identity anyway. That lands in Phase 2 because it needs a GPU.

### Second pass: closing the gaps

**1. Context gets its own vector.** Age, biologically adjusted time, target
age, medical modifier, ethnicity and gender are packed into a 19-number vector,
with presence flags for each one. Unknown ethnicity or gender stays
*unknown*. We don't guess.

**2. Non-photo inputs get null-detected too.** No medical info → modifier 1.0
and flagged as absent. No demographics → "unknown". The one hard requirement
is age + elapsed time, because without those there's literally nothing to
progress.

**3. Four-way attention: kid, parents, parents-as-kids, context.** Each gets a
score:
- the **kid's** face matters most for short gaps and fades for long ones
- **parents** score by how much they resemble the kid
- **parents' childhood photos** get a bonus when the target age is still young
- **context** gets louder the bigger the (medically adjusted) gap is

Missing inputs are just removed from the vote, not zeroed in.

**4. Context's share controls how tightly identity is locked.** This is the
actual fix for "the age gap did nothing". The face-vs-context balance from
the attention sets the IP-Adapter strength. Short gap, face wins, identity
stays tight. Long gap, context wins, identity loosens so the face can actually
age. Real numbers from the tests:

| Years missing | Face lock (IP-Adapter scale) | Context weight |
|---|---|---|
| 1 | 0.71 | 0.20 |
| 5 | 0.67 | 0.29 |
| 10 | 0.61 | 0.42 |
| 20 | 0.49 | 0.69 |

Why not just jam everything into one big vector like the patent text kind of
implies? Because `prior trials/` already found that the face channel only
understands 512-number ArcFace vectors, and feeding it anything else breaks
it. So faces go where faces go, context goes where context goes, and the
attention decides how much each one counts. Same idea as the patent, just
routed so it actually works.

**5. The "one word beats three photos" guard.** If the stated ethnicity or
gender disagrees with what a model predicts from the kid's photo, we throw a
loud warning instead of quietly going with the dropdown. The photo-based
prediction itself comes in Phase 2. The check is ready for it.

**6. Every output says what went into it.** Each result carries which inputs
were present, which were missing and *why* ("not provided" vs "photo was
there but unusable"), plus any warnings, like a medical condition we don't
have a modifier for.

14 tests now, all passing. That includes one that literally checks "a longer
gap → looser identity", so prior-trials' biggest bug can't sneak back in.

---

## Stuff we're being upfront about

- **The medical numbers are made up.** 0.85, 1.15, etc. are placeholders, not
  medicine. They need real growth-research numbers before anyone relies on
  them. `prior trials/research.txt` has a Down syndrome paper to start from.
  The full plan, and what it needs, is in "Medical conditions: now vs at
  scale" (Phase 3 section).
- **The "dominant parent" logic is a proxy.** "Which parent looks more like the
  kid" is not genetics. It's the best we can do without kinship training data.
- **The attention scores are hand-tuned, not learned.** They're sensible
  defaults, not trained weights.
- **None of this has touched a real image yet.** The tests use random vectors
  standing in for faces. Phase 2 is where it meets actual photos.
- **Licensing:** every research dataset we use, and the ArcFace weights, are
  non-commercial. Fine for an academic MVP. A product would need different
  ones.

---

## Datasets: what we actually need (spoiler: three)

Full details, every link and the usage rules are in [`dataset.md`](dataset.md).

We first listed about six datasets. Then we asked the real question: what does
an MVP that *doesn't train a model* need? Turns out, not much.

| Dataset | Job | Status |
|---|---|---|
| **FG-NET** | Same people photographed at different ages. Our only "answer key" for aging | ✅ 82 people, 1,002 photos |
| **TSKinFace** | Real dad + mom + kid sets. The only way to test parent blending on real faces | ✅ 1,015 sets, matching what the authors publish |
| **UTKFace** | Has ethnicity labels, so it trains the photo side of the "dropdown vs photo" warning | ✅ 23,705 usable photos |

CACD, AgeDB, FIW and KinFaceW only matter if we later want to *train* things
or publish accuracy numbers. Not for the MVP.

**The UTKFace zip was quietly 4× bloated.** The Kaggle download had every
image twice, plus a second folder that turned out to be a byte-for-byte
subset of the first. We checked file checksums before deleting anything (not
just names), kept one copy, and went from 347 MB to 121 MB with zero images
lost. The one file we dropped had a broken name with a missing label, so it
was useless anyway.

---

## Phase 2: real faces in, numbers out

Phase 1 was the brain. Phase 2 gives it eyes: turning actual photos into
the 512-number "face fingerprints" the brain works with. Code is in
`mvp/faces.py`; the thing you run is `mvp/phase2_embeddings.ipynb` on Colab.

### What we built and why

**ArcFace as the feature extractor.** It's a CNN (ResNet-50), which is
literally what claim 6 says, and it's what the image generator in Phase 3
already speaks. Two birds, one stone.

**A three-step "find the face" fallback.** TSKinFace faces are 64×64 crops
with zero background, and face detectors hate that. `prior trials/` already
figured out the fix, so we kept it:
1. try detecting as-is
2. if that fails, upscale and pad the edges, then try again
3. if *that* fails, treat the whole image as a face, and slap a "degraded"
   warning on it

Every result says which step it came from. If a lot of faces land on step 3,
we know the fingerprints are shaky.

**Caching.** Colab disconnects whenever it feels like it. Embeddings get
saved to Drive as they're made, so a disconnect means "resume", not "start
over".

**The photo-based ethnicity guess.** This is the other half of the
"dropdown vs photo" warning from Phase 1. A simple classifier trained on
UTKFace. Three ground rules, on purpose:
- it **only triggers a warning**. It never writes the prompt and never
  overrides the photos
- below 60% confidence it says "unknown" and stays quiet
- it refuses to guess from a degraded (step 3) face

Real talk: guessing ethnicity from a face is a sensitive thing to build.
That's why it's boxed in this tightly. Its only job is to catch a human typo
that could send a search looking for the wrong-looking kid.

### What the notebook proves (once you run it)

1. **FG-NET:** does ArcFace recognise the same person years later? We also
   split it by age gap, because a kid at 3 vs 13 is the hard case, and that's
   literally the problem this project exists for.
2. **TSKinFace:** are kids closer to their *own* parents than to random
   parents? If not, the heritability weighting has nothing to work with.
3. **Phase 1 on real faces:** every family goes through
   `core.build_conditioning` twice, once with both parents and once with the
   dad removed. The notebook hard-fails if a missing parent ever gets weight.
4. **The guard:** it recreates the prior-trials bug (wrong ethnicity typed)
   and shows the warning firing.

### How to run it (and what to push after)

We run on **free Colab with Google Drive** (`STORAGE = "drive"`, the
default):
1. Put `FGNET.zip`, `TSKinFace_Data.zip` and `UTKFace.zip` in
   `MyDrive/age-progression-data/`.
2. Add the read-only GitHub token to Colab's Secrets panel (key icon) as
   `GITHUB_TOKEN`, and switch on **Notebook access** for it. If the notebook
   can't read it, it stops with a message saying exactly that.
3. Runtime → T4 GPU, then Run all. Allow Drive access when asked.
4. Download the notebook **from the Colab tab you ran it in**
   (File → Download → .ipynb). A fresh copy from GitHub has no outputs.

We tried **Colab Enterprise** (Google Cloud) for run 2, for steadier GPUs.
Importing the notebook kept failing, probably a project setup issue (APIs or
billing), so we went back to free Colab. The notebook still has a Cloud
Storage mode if we ever retry it:

**Colab Enterprise (`STORAGE = "gcs"`, not in use):**
1. Put the three zips in a **private** Cloud Storage bucket, under
   `age-progression-data/`, and set `GCS_DIR` in the notebook's first cell.
2. Import `mvp/phase2_embeddings.ipynb`, connect to a GPU runtime, Run all.
3. When asked, paste the read-only GitHub token into the hidden prompt. It
   clones the code and isn't saved in the notebook. (Drive mounting and the
   Colab Secrets panel are free-Colab features, so the notebook doesn't rely
   on them here.)
4. The cache is copied to the bucket after every big step, so a dead runtime
   loses almost nothing. Stop the runtime when done; it costs money while on.

After either: download the notebook with outputs plus the four CSV/JSON
files from `phase2_cache/`. Numbers only: no `.pkl`, no `.joblib`, no images.
From run 2 the notebook shows no dataset photos, so it's safe to push as-is.

### Run 1 on Colab: the receipts

First real GPU run (T4, 9 Dec 2026). Full results are in
`mvp/results/phase 2/`, the files starting `run1_`: the summary JSON, the
per-family CSV and the notebook with outputs.

**What held up:**

| Check | Result | In plain words |
|---|---|---|
| FG-NET identity | AUC 0.984 for all ages, 0.975 for ages 0–17 | ArcFace picks the right person ~97–98% of the time, even in childhood |
| Looking like yourself over time | 0.60 at 0–4 yrs apart, 0.50 at 5–9, 0.38 at 10+ | The longer the gap, the less a kid still looks like their photo. That's literally the problem the patent solves, now measured |
| Family signal (TSKinFace) | Kinship AUC 0.878: own parents 0.169, a stranger's parents 0.051 | Kids genuinely look more like their own parents, so heritability has something real to work with |
| Tiny 64×64 crops | 850 of 856 faces found; only 3 needed the degraded fallback | The detection fix works |
| Missing parent | Father got weight 0 in all 300 families | Null detection works on real faces |
| Parent weighting | Mum's weight ranged 0.04–0.97 | It adapts per family |
| The guard | Typing "white" for a kid the photo reads as East Asian → warning | The prior-trials bug now gets caught |

**What didn't (the three weak spots):**
1. **52% of UTKFace found no face.** Its crops are tight, and one padding
   amount wasn't enough. That left only 2,886 images to train the guard.
2. **The ethnicity guesser was 66% accurate,** and "other" was 25% precise.
   Not good enough for something that raises warnings.
3. **The attention barely moved.** Parents got ~0.15 and the face lock
   ~0.61 for *every* family. Partly because every family got the same
   10-year gap, but mostly because a typical family similarity (0.17) looked
   tiny next to the child's fixed score, so parents could never win.

**Plus a surprise:** 254 of 300 TSKinFace "children" (85%) were read as
adults. TSKinFace has lots of grown-up kids of public figures, and the age
model is shaky on tiny crops anyway.

### Round 2: fixing the weak spots

The rule for every fix: use numbers we *measured*, not numbers we guessed.

**1. A 5-step "find the face" ladder.** As-is → 30% padding → 60% → 100% →
a smaller detector window (320 instead of 640, which suits faces that fill
the frame). Each face still records which step found it. Faces that failed
in run 1 get retried automatically from the cache; successes are kept. The
notebook now breaks detection failures down **by age, gender and ethnicity,
before vs after**, so we'd see it if the detector fails some groups more than
others (which would also skew the guard).

**2. A guard that only speaks when it's sure.** Overall accuracy was the
wrong target. For a warning, what matters is how often it's wrong when it
fires. So:
- **"Other" is out.** It's a catch-all and can't be predicted. It's never
  trained on or predicted, and never triggers a warning.
- **It picks its own confidence cut-off:** the lowest one where confident
  guesses are wrong ≤ 5% of the time, with at least 20 guesses as evidence.
  If none qualifies, the ethnicity warning switches itself off.
- **It's checked by age band** (0–5, 6–11, 12–17, 18+) and only warns from
  the age where it's trustworthy. Same for gender. Face models are often
  worse on kids, and kids are this app's whole input.
- **It uses the age the user typed,** not the model's guess.
- It trains on all 23,705 UTKFace images, with balanced classes.

Heads-up: in run 1 the gender model was 91% right, which is 9% wrong. That's
above the 5% bar, so **gender warnings may switch themselves off** in run 2.
That's the system working as designed, not a bug.

**3. Attention calibrated on real numbers.**
- **Parent score:** a parent's similarity to the kid is rescaled so that a
  stranger's level (0.051) = 0, a typical parent (0.169) = 1, and a strong
  resemblance = up to 2. Parents who actually look like the kid finally get
  weight.
- **Child score:** follows the measured FG-NET curve of how fast people stop
  looking like themselves (trust 1.0 at 1 year, 0.71 at 10, 0.29 at 20),
  instead of a made-up formula.
- These numbers live in `core.Calibration` and are re-measured on every
  notebook run.

What it does now (laptop, synthetic faces):

| Parents look… | Parent attention |
|---|---|
| like strangers | ~0.10 |
| like a typical family | ~0.24 |
| strongly like the kid | ~0.45 |

The face lock goes from ~0.75 at a 1-year gap to ~0.45 at 20 years.

The notebook now gives every family its own random 2–20 year gap, and it
**fails loudly** unless four checks pass: missing father = 0 weight; face
lock spans > 0.15; longer gap → looser lock; parent attention actually
varies between families.

**4. TSKinFace kids who are actually kids.** The notebook saves the list of
families whose child reads as under 17, for the Phase 3 demo. The model's age
guess is never treated as a real age.

**5. No dataset photos in the notebook anymore.** The "look at one family"
cell shows numbers only, so the notebook is safe to push with its outputs.

### Run 2 on Colab: did the fixes work?

Free Colab, T4, 9 Dec 2026. Files starting `run2_` in `mvp/results/phase 2/`.
37/37 tests passed on the GPU box too.

**1. Finding faces: fixed.**

| | Run 1 | Run 2 |
|---|---|---|
| UTKFace images used | 6,000 | all 23,705 |
| No face found | 52% | **0.17%** (41 images) |
| Worst group | n/a | ages 0–5: 0.4% |

Before the fix, the youngest kids were the worst off (83% failed for ages
0–5). Now every age, gender and ethnicity group is under 0.5%. Most faces
needed the 60% padding step, which is why one padding amount wasn't enough.

**2. The warning guard: much better, and honest about kids.**
- Ethnicity accuracy went from 66% to **84%** (without "other", on all of
  UTKFace).
- It picked a confidence cut-off of **0.8**. Above that, it's wrong 4.5% of
  the time and speaks up on about half of faces. Below it, it says "unknown".
- **Ethnicity warnings only fire from age 18.** Ages 0–5 (4.1% wrong) and
  6–11 (1.1%) met the bar, but 12–17 didn't (7.6% wrong). The rule needs
  every band from the starting age up to pass, so it starts at 18. That
  band had only 66 confident guesses (5 wrong), so it's thin evidence. See
  `bug_debug.md`, finding I.
- **Gender warnings are off.** The gender model is wrong 41% of the time for
  ages 0–5, 37% for 6–11, 27% for 12–17, and even 6.4% for adults. Close to
  a coin flip for little kids, so it's right to stay quiet.
- The Problem 10 demo still fires: typing "east asian" for a face the
  guard reads as Black gives the warning.

**3. Attention: it moves now.** All four checks passed:

| Check | Run 1 | Run 2 |
|---|---|---|
| Missing father gets 0 weight | ✅ | ✅ |
| Face lock range across families | 0.014 | **0.33** |
| Longer gap → looser face lock | not tested (same gap for all) | **corr −0.96** |
| Parent attention varies (std) | 0.012 | **0.107** |

One family, gap swept from 1 to 20 years: child attention goes 0.71 → 0.09,
context 0.15 → 0.84, face lock 0.73 → 0.42. The handover from "trust the
photo" to "trust the age model" is now real, and it follows the measured
FG-NET curve.

**4. Kids who are actually kids:** 44 of 300 TSKinFace families have a
child who reads as under 17. That list (`run2_phase2_demo_families.csv`)
is what Phase 3 demos with.

**For Phase 3 to watch:** at a 20-year gap the child's own photo only gets
~9% attention, so the face blend leans heavily on the parents. That's the
patent's idea, but it may lose too much identity in the actual images.
Phase 3 will show whether the curve needs a floor.

### Where it stands, honestly

- Phase 2 is done. Every weak spot from run 1 is fixed and measured on a GPU.
- Each round-2 change was checked twice: by laptop tests first (one caught
  the cache bug, `bug_debug.md` E), then by run 2.
- Two judgement calls are open, both conservative: ethnicity warnings start
  at 18, and gender warnings are off.
- The calibration numbers in `core.py` match run 2 exactly (same data, same
  seed), so nothing needs re-tuning.

---

## Phase 3: from numbers to an actual face

Phase 2 ended with numbers: a blended face fingerprint, attention weights and
a face-lock strength. Phase 3 turns them into an image. First piece:
`mvp/generate.py` (patent module 440, claim 9).

### What we built and why

**The generator: Stable Diffusion 1.5 + IP-Adapter-FaceID.**
- FaceID takes a 512-number ArcFace fingerprint as its face input. That's
  exactly what Phase 2 produces, so nothing needs translating.
- It runs on a free Colab T4 in half precision, with the DDIM sampler (the
  most stable setting in prior trials).
- An optional companion LoRA from the FaceID authors usually holds identity
  tighter. We'll test with and without it, not assume.

**The face-lock strength comes from the attention.** Prior trials hardcoded
0.6, which is why the age gap did nothing there (Problem 11). Now a short
gap locks the face tight and a long gap loosens it so the face can age.
Phase 2 showed that range is 0.42–0.75 on real families.

**The text prompt is deliberately boring:**
`"plain frontal headshot photo of an 8-year-old South Asian girl, one person,
centered, facing camera, neutral expression, even lighting, plain grey
backdrop, natural skin, sharp focus"`.
Each choice fixes something prior trials ran into:
- **The age in it is the *appearance* age**, already adjusted for medical
  conditions (e.g. growth-hormone deficiency makes it younger). The
  condition itself is never named; the age carries it.
- **Gender and ethnicity only if the user typed them.** The photo-based
  guard's guess never gets in, and "unknown" stays out of the prompt so the
  face fingerprint carries it.
- **No slashed labels:** "White/Caucasian" produced ~60-year-olds from an
  "18 year old" prompt.
- **No document words:** "passport photo" gave pictures *of* passports.
- **Length is checked:** CLIP silently ignores anything past 77 tokens.
- Grammar handled: "an 8-year-old", "an 11-year-old", "a baby girl", "a
  14-year-old teenage boy".

**Safety and honesty built in from the start:**
- Stable Diffusion's built-in filter for inappropriate images **stays on**.
  This system makes faces of children; a flagged image counts as a failed
  generation, never something to bypass.
- **Every saved image is labelled** *"AI-generated age-progression estimate.
  Not a photograph of a real person at this age."* The label lives inside
  the PNG and in a JSON file next to it, along with every setting used. An
  early start on Phase 7's guardrails: a generated face must never pass for
  a real photo.
- Files are timestamped and never overwrite each other. Tags are case IDs
  only, never a child's name.

**Every output gets scored, not just looked at.** ArcFace (the same encoder as
Phase 2) checks:
- whether there's a proper face at all
- how similar it is to the input child, compared with how similar a *real*
  person stays after that many years (the FG-NET curve)
- resemblance to each parent
- the face model's age guess (shaky on kids: a sanity check only)

Then a verdict:
- `identity lost`: no more like the child than a parent is
- `not aged`: way more similar than a real person would be after that gap
- `ok`

ArcFace is age-blind, so `ok` means "plausibly the same kid", not "right
age". The age guess and human eyes check that part.

### The notebook (`mvp/phase3_generation.ipynb`)

**What it runs:**
- **10 TSKinFace families**, picked from Phase 2's under-17 list. It reuses
  Phase 2's saved fingerprints and calibration, so nothing is re-encoded.
- **Each family at 4 gaps** (2, 8, 14 and 20 years), **three ways**, all with
  the same random seed so the comparison is fair:
  - **attention (ours):** the patent's attention sets the face lock
  - **fixed 0.6:** the prior-trials way. If ours doesn't beat it, the
    attention isn't earning its place.
  - **no parents:** the child's photo alone. If the parents don't show up
    in the face, heritability isn't working.
- **Optionally, "ours" again with FaceID's LoRA**, to see if it holds
  identity better. That's 160 faces in total, about 10–15 minutes on a T4.

**What comes out:**
- Every face is scored and gets a verdict.
- Five checks print PASS or FAIL:
  - a proper face in at least 95% of outputs
  - the face looks less like the child as the gap grows
  - identity is kept at gaps up to 8 years
  - our face lock changes long-gap faces more than fixed 0.6
  - parents show up in the face

  Unlike Phase 2, a FAIL doesn't stop the notebook: Phase 3 is where we
  learn what to tune.
- It also answers the open question from Phase 2: whether 20-year gaps
  need a minimum trust in the child's photo.

**Privacy:**
- **No faces are displayed in the notebook.** Faces generated from TSKinFace
  kids are derived from restricted data. They go to
  `MyDrive/age-progression-data/phase3_outputs/<run>/` only, with one
  **contact sheet** per family (input child + every variant × gap) for
  eyeballing.
- So the notebook can be pushed with its outputs; only the numbers
  (`phase3_summary.json`, `phase3_scores*.csv`) come back to the repo.

**How to run it:** same as Phase 2.
1. Free Colab, T4 GPU, same Drive folder and `GITHUB_TOKEN` secret.
2. Open the notebook from GitHub and click Run all. Phase 2's
   `phase2_cache/` must be in Drive.

### Where it stands

- 21 new laptop tests (58 total) cover the prompt, the embedding layout,
  saving with labels, and scoring.
- The whole notebook was dry-run on the real TSKinFace zip with fake
  stand-ins for ArcFace and Stable Diffusion. All 24 cells run, 160 labelled
  images and 10 contact sheets get saved, and a safety-filtered image is
  counted as a failure. The fake numbers prove nothing about quality; that's
  what the Colab run is for.
- **Real missing-children cases for the uni demo:** planned for 2–3 cases,
  for academic use. *Update 17 Dec: decided against real cases. The demo
  uses FG-NET, TSKinFace and UTKFace instead (FG-NET's later photos make
  the "reveal" possible); see `dataset.md`.*

### Run 1 on Colab: first real faces

10 Dec 2026, free Colab, T4. 160 faces in about 15 minutes. All the numbers
and what they mean are in `understanding_the_results.md` (Phase 3); files in
`mvp/results/phase 3/`.

**Worked:**
- **The attention matters in real images.** At short gaps it holds the face
  tighter than prior trials' fixed 0.6. At 20 years it lets go, and the face
  changes noticeably more (similarity 0.36 vs 0.50). The age gap finally
  does something visible.
- **Identity is kept up to 8 years:** no output lost the child.
- **Parents show up:** outputs resemble the best-matching parent at 0.24 vs
  0.10 without parents.
- **The safety filter never fired:** 0 of 160.

**Didn't:**
- **20-year gaps:** 4 of 10 outputs had no detectable face, with our face
  lock and with fixed 0.6 alike. Cause unknown until we look at the images.
- **Young ages look too old,** going by the face model's guess: asked 8.5,
  guessed 14.8. The guess itself may be the problem.
- **Our own scoring rule:** the "not aged" verdict misfired, calling faces
  unaged just for keeping strong identity.
- **The LoRA comparison** was the same model twice, because diffusers
  already loads FaceID's LoRA.

**What the contact sheets showed:**
- **The 20-year failures were framing.** The faces are drawn so close up
  that the chin and forehead fall outside the image.
- **The age problem is mostly the face model's age guess** (it even misread
  a toddler's input photo as 13). The images mostly show the right age.
- **Ethnicity drift:** with no ethnicity stated, the faces drift to white.
  That's the most important fix, since the patent's context modality exists
  to prevent exactly this.

**Run 2 fixes:**
- head-and-shoulders framing
- current ages set by eye, plus age negatives for targets under 18
- ethnicity from the parents when not stated
- an identity-only verdict
- no LoRA comparison

### Round 2: fixes, and a bigger model

**Why switch models at all?** Every big problem in run 1 is a known SD1.5
weakness:
- it whitewashes faces when no ethnicity is given
- it draws "headshots" too tight
- it draws teens too old

The fixes below work around those weaknesses, but a stronger generator has
fewer of them to begin with. We now have paid Colab compute (100 units), so
we can afford one.

**The choice: SDXL + IP-Adapter-FaceID-PlusV2.**
- **It's the smallest change.**
  - It takes the same 512-number ArcFace fingerprint and has the same
    "face lock" knob, so the patent's attention plugs in unchanged.
  - Everything from Phases 1–2 carries over: calibration, attention, guard.
- **It's a better generator:** SDXL draws at 1024px, follows prompts
  better, and is more realistic.
- **PlusV2 also looks at the face itself.** It uses an aligned crop of the
  child's face (through a CLIP image model) for face *structure*. We tie how
  much structure it keeps to the same attention: trust the old photo less,
  keep less of its structure.
- **We ruled out the alternatives:**
  - InstantID keeps the child's face *shape* (it fights ageing).
  - FLUX + PuLID is overkill for an MVP.
  - Arc2Face can't take instructions about age or ethnicity.

**Why this is good for the patent story:** the attention is the invention,
not the image model. The same attention working on two different generators
shows exactly that. SD1.5 stays in the code as the baseline
(`make_generator("sd15")`).

**What else changed (all from run 1's findings, `bug_debug.md` K–N):**
- **Ethnicity:** stated first, else both parents' confident guesses if they
  agree, else nothing. Never the child's photo.
- **Framing:** head and shoulders instead of "headshot".
- **Ages:**
  - test children's current ages are set by eye
  - no adult features for under-18 targets
  - no age error reported for kids
- **Verdict:** identity only (`kept` / `lost`).
- **Safety:** SDXL has no safety filter of its own, so SD1.5's filter now
  checks SDXL's outputs. Same rule: a flagged image comes back black and
  counts as a failure.
- **Dropped:** the LoRA comparison.

**The pilot (`mvp/phase3_pilot_sdxl.ipynb`):**
- 4 families we've already looked at, including the two that drifted
- 4 gaps, with SD1.5 and SDXL side by side: 32 faces
- about 15 minutes on an L4, most of it downloading the models the first
  time

If SDXL clearly wins (on the numbers and on the contact sheets), it becomes
the default for the rest of the MVP.

**Pilot result (12 Dec, on a T4 after L4s were unavailable):**
- **SDXL won.** It draws realistic, properly framed portraits; 32 of 32
  faces were found.
- **Ethnicity drift is gone** on both models, once the ethnicity was
  stated.
- **Identity was kept** in every face.
- **Speed:** SDXL takes 34.5 s per face on a T4 (SD1.5: 5.3 s).
- **Two new issues:**
  - Toddlers don't visibly age until adulthood (bug S).
  - Our automatic ethnicity check misreads SDXL faces (bug R).
- **Getting it running on a T4** took three fixes, now documented in
  `resource_constrained_ml_engineering.md`: a RAM crash, no L4 available,
  and a diffusers API change.

**Fixing bug S (13 Dec, after the mentor demo):** the toddlers who never
aged. The reason makes sense once you see it: SDXL's PlusV2 adapter copies
the child's face *structure* from the crop, and a 2-year-old's structure is
literally "toddler". We were holding it at 0.8–0.9 just because the gap was
short. Two changes:
- **Structure now drops with how much the face has to grow,** measured in
  log-age and capped at 18. 2 → 10 is a huge change, 20 → 28 is none, so
  adults are untouched.
- **The "no adult features" negatives now only apply to teens.** School-age
  targets get "no baby, no toddler" instead.

`mvp/phase3_retest_bugS.ipynb` checks it on the same 4 families (16 faces,
about 10 min on a T4), with before/after contact sheets.

**Re-test result:** a real improvement, but not a full fix.
- FMD-106-D's 17-year-old finally looks 17.
- FMSD-146-S's 16-year-old went from looking 4 to looking about 10.
- His 10-year-old still looks about 5.
- Identity held in every face.
- The crop's structure is already at its floor for those faces, so the
  remaining pull toward "toddler" comes from the FaceID identity embedding
  itself. That's the next thing to tune.

**Part 2: easing the identity a little, for kids only.** For child targets
with a lot of growing to do, the FaceID strength now gets a gentle "growth
prior" on top of the attention's face lock. The attention's value is still
recorded; the eased one is saved next to it. Adult targets are untouched,
because they already looked right.

**Result:** the toddler boy's 10-year-old went from looking 5 to looking
about 8, and his 16-year-old from about 10 to about 14. Identity held in
every face. So bug S is done for the MVP.

Side lesson: one run made 16 faces with *old* code, because the notebook
was updated but the code wasn't pushed yet. The notebook now refuses to
run if the code it cloned is older than it is.

**Bug R: checking ethnicity on generated faces.** Our ethnicity guesser
learned from small, real UTKFace photos, and it gets confused by SDXL's
glossy studio portraits. It called two clearly East Asian men "black". We
don't swap it out blindly. Instead, `phase3_ethcheck.ipynb` puts three
candidates through the same test on real photos *and* on generated faces
whose ethnicity we know:
- the old recipe
- CLIP zero-shot ("does this look more like 'an East Asian person' or
  'a white person'?")
- a small classifier on CLIP's image features

Only a checker that's rarely wrong on both gets to score outputs. If none
is, we say so and keep checking by eye. The guesser for real photos
(parents, warnings) stays as it is, because it's fine at that job.

**Result:** the old checker was basically guessing on generated faces (26%
right; it called most of them "black"). CLIP zero-shot was perfect on
generated faces but tripped on real ones. The **CLIP probe** passed both:
94% on real photos and 80/80 on generated ones, with its confident guesses
wrong at most 5% of the time. It's now the output check. All 48 test
portraits were checked by eye first, to make sure SDXL drew what was asked.

### Run 2 on SDXL: the full test (13 Dec 2026, T4)

Everything from the pilot and the two bug fixes, on all 10 families from
run 1. Three variants (ours / fixed 0.6 / no parents) × 4 gaps = 120 faces,
about 34 s each, around 70 minutes in total. Current ages and ethnicity were
set by eye this time, not guessed by a model.

**All 7 checks passed:**
- a proper face in 100% of outputs
- identity kept in 120/120
- looks less like the child as the gap grows (0.58 at 2 years → 0.34 at 20)
- our face lock lets long gaps change the face more than fixed 0.6 (0.34
  vs 0.39)
- the parents actually show up (best-parent similarity 0.21 vs 0.09
  without them)
- ethnicity kept on all 17 adult outputs the CLIP probe could judge

**The bit that matters for the patent:** with the fixed 0.6 setting (what
prior trials used), **3 of the 10 kids get stuck young**. Their 15–16-year-olds
look about 9–10, and one 22-year-old still has toddler cheeks. With our
attention-set face lock, none of them get stuck that badly. Same seed, same
prompts; the only difference is how hard we hold on to the child's face.
That part holds up.

**Then we looked at full size, and it's less rosy.** That first read came
from the 256 px contact sheets. Opened properly:
- **Young targets still read young:** FMSD-146-S's "4" looks 1–2, his "10"
  looks about 6. His 16 is fine.
- **The input's expression is copied to every age:** a scowling toddler
  photo gives a scowling teen and a scowling man.
- **Glitches:** a patchy, half-bald hairline (FMD-49-D at 10, in *both*
  variants, because they share a seed), glassy over-dark doll eyes, a
  toddler face with adult eyes and smile lines, moody orange lighting.
- **Why:** TSKinFace crops are 64×64, so the face embedding carries almost
  no detail and SDXL invents the rest; FaceID copies the expression along
  with identity; one seed per face means one bad draw lands everywhere;
  and ArcFace only checks identity, never "does this look right".
  (`bug_debug.md` U.)

**And the bigger gap: every family was East Asian.** Run 1 picked 10
families at random from the 44 with young kids. TSKinFace is about
two-thirds Asian, the young-kid families lean further that way, and we kept
the same 10 for run 2. So run 2 says nothing about white, Black or South
Asian kids, which is exactly where run 1's whitewashing (bug N) showed up.
"Ethnicity kept 17/17" is East Asian only. (`bug_debug.md` V.)

**Honest bits:**
- One family (FMSD-101-D) looks about 18 at "12". Its input photo already
  looks older than the 10 we set by eye, so the age is probably the
  problem, not the model (`bug_debug.md` T).
- Outputs still look more like the child than real people do after 20
  years (0.34 vs 0.18 on the real-life curve). It's safer to stay close
  than to drift off, but it means long-gap faces are conservative guesses.
- The age-guessing model still reads every kid as years older (it said
  ~10 for 5–6-year-olds), so the ages above come from looking.
- Two faces came out black-and-white. Cosmetic, same as before.

**Run 2b (notebook ready: `mvp/phase3_run2b.ipynb`):**
- **New negative prompt:** frowning, scowling, crying, patchy hair, bald
  patch, glassy eyes, monochrome. Room was made by dropping words SDXL never
  needed, so the teen version is still 75 of CLIP's 77 tokens. Black-and-white
  outputs are now flagged automatically (colour saturation).
- **Other ethnicities, two ways:**
  - TSKinFace families whose *parents* both read as white, Black or South
    Asian on the CLIP check (94% on real adults). It's a shortlist; the
    final call is by eye. This tests the path with parents.
  - UTKFace kids aged 2–6: **real** age and ethnicity labels and 200×200
    photos instead of 64×64. No parents, but no guessing either.
- **Two seeds** for our method, so a glitch can be told apart from a
  pattern. Fixed 0.6 stays as the comparison on the TSKinFace families.
- **Redo** of FMSD-146-S and FMD-49-D with the same seed as run 2, to see
  what the new negatives change.
- Contact sheets at 384 px, and this time every face gets a full-size look
  before anything is called done.

### Run 2b: the results (13 Dec 2026, T4)

124 faces: 5 TSKinFace families (3 white, 2 Black), 7 UTKFace kids (white,
Black, South Asian), and a redo of run 2's two worst. **All 12 checks
passed**, and this time every face was looked at properly.

**What went right:**
- **No whitewashing in any group.** Every adult face the checker could
  judge kept the asked ethnicity, and they look right.
- **Identity kept in 123/124** (the one miss is a safety-filter false
  alarm that came back black).
- **The new negatives worked:** run 2's scowl, doll eyes and bald patch
  are gone in the same-seed redo.
- **Attention vs fixed, again:** fixed 0.6 got 3 of 5 families stuck
  looking 10–13 at "16–17"; ours didn't. That's 6 of 15 across both runs.
  It's the clearest evidence for the patent's attention so far.
- **Two seeds agree** on age and look, so what we see is the method.

**What the review caught:**
- **Bug Y:** the growth easing switched off at 18, so two kids looked 12–18
  as adults. Fixed in code: the easing now holds steady past 18.
- **Bug W:** a seam down the middle of some faces, from decoding the image
  in tiles on the T4. Fixed: decode whole, tiles only if memory runs out.
- **Bug X (open):** South Asian kids and one Black boy aged into darker
  skin than their photo. The ethnicity check only asks "which group", so it
  can't see this. Next: a skin-tone measurement as a check.
- Small: a hat copied from an input photo, one safety-filter false alarm.

**Honest limits:** small numbers, no South Asian family with parents
(TSKinFace has none), the automatic ethnicity check covers adults only.

### Do we need a better model? (13 Dec 2026)

Short answer: **not yet.** Most of run 2's weirdness isn't SDXL's fault, so
swapping the model first would spend GPU time without learning why.

**Why a bigger or newer model alone won't fix it:**
- **The input is the bottleneck.** TSKinFace crops are 64×64. No model can
  recover eye or skin detail that isn't in the photo; it invents it. Run 2b
  tests this directly: UTKFace kids are 200×200. If they come out clearly
  better, the input was the problem.
- **The copied scowl comes from our setup, not the base model.** PlusV2's
  structure branch takes a crop of the child's photo, and that crop carries
  the expression. Lowering structure strength, or plain FaceID without the
  crop, is a knob we already have.
- **Stronger identity tools fight ageing.** Published comparisons found
  InstantID and PhotoMaker kept the same facial details when the prompt
  asked for a different age ([2403.17008](https://arxiv.org/html/2403.17008v1)),
  and InstantID tends to paste the reference face. A stronger identity
  adapter would likely make the "stuck young" problem worse. That's exactly
  what our growth-aware face lock (bug S) is for.

**What we'd try, cheapest first:**
1. **Run 2b** (input vs model).
2. **A photorealistic SDXL fine-tune** (e.g. RealVisXL) in place of SDXL
   base: same pipeline, same T4, could fix doll eyes and CG skin. Check its
   licence first (should inherit SDXL's OpenRAIL++).
3. **A small adapter A/B on 4 cases:** PlusV2 as now vs plain FaceID (no
   crop) vs PuLID. PuLID with care: one paper found its outputs look CG-like
   with odd lighting ([2504.14202](https://arxiv.org/pdf/2504.14202)).
   About 30 GPU-minutes.
4. **Dedicated ageing models as Phase 6 baselines, not replacements:**
   [Cradle2Cane](https://arxiv.org/html/2506.20977v2) (two-pass, SDXL-Turbo),
   [FaceTT](https://arxiv.org/abs/2602.22819) (CVPR 2026) and
   [AgeBooth](https://arxiv.org/html/2510.05715v1). They age a single photo;
   none uses parents or a per-modality attention, which is what the patent
   is about, and none targets children. As baselines they make our
   evaluation stronger.

**Skipped: FLUX.** Too big for a T4, non-commercial licence, and a
paid-GPU bill for an uncertain gain.

### Medical conditions: now vs at scale

**Two kinds of conditions, and they need different things:**

| Kind | Examples | What it changes | MVP today |
|---|---|---|---|
| **Growth** | growth hormone deficiency, malnutrition, hypothyroidism, precocious puberty | how *fast* the child ages | ✅ built: a speed-of-ageing number |
| **Appearance** | Down syndrome, repaired cleft lip, craniofacial syndromes, birthmarks, scars | what the face *looks like*, at every age | ❌ a limitation, explained below |

Some are both: Down syndrome slows growth a bit *and* its facial features
stay into adulthood.

**What works today (module 310a, claim 5):** a condition multiplies the
missing years by a speed number (growth hormone deficiency 0.85, so a
4-year-old missing 10 years is drawn as 12.5, not 14). It also raises the
context's attention weight, the four scenarios vary it a little, and an
unknown condition triggers a warning. The prompt never names the
condition; the age carries it.

**The limitation, honestly:**
- **The numbers are placeholders**, not clinical values.
- **Appearance isn't modelled.** For a child with Down syndrome, the face
  matters more than the growth speed: if the output smooths those features
  away, it shows the searchers the wrong face. And the risk is real, because
  two things push toward smoothing: our own bug S fix loosens the hold on
  the child's face over long gaps, and SDXL drifts toward "typical" faces.
- **We can't validate any of it.** None of our three datasets has a single
  labelled child with a medical condition, so even a fix couldn't be shown
  to work.

**Why it's designed to work at scale, not bolted on later:** the
architecture already has the slots. The context encoder (patent module 15
→ 420) carries a medical channel into the attention; the warping step
(310a) takes a per-condition number; the scenarios (450) already vary it.
Nothing about the method changes, only what fills those slots:
1. **Growth:** the placeholder table becomes per-condition, per-age
   values from clinical growth research (condition-specific growth charts
   exist for e.g. Down syndrome, Turner syndrome and achondroplasia), not
   one number per condition.
2. **Appearance:** a second channel next to growth. Two parts:
   - *keep the features*: for appearance conditions, the face lock and
     structure floors stay higher, so the child's own features carry
     through every age instead of fading (we can build this part now);
   - *age them correctly*: a small condition-aware adapter (e.g. a LoRA)
     trained on consented longitudinal photos, so features age the way they
     really do, not the way SDXL imagines.
3. **A check that the features survive:** a condition-feature score (a
   classifier trained on clinical photos) next to identity, so "same
   person" and "condition features kept" are both measured, plus expert
   review.

**What we need to get there:**

| Need | What exactly | Why | Where it comes from |
|---|---|---|---|
| Clinical growth data | per-condition growth / maturation curves by age | to replace the placeholder numbers | published paediatric growth research |
| Condition-labelled face photos | children with each condition, ideally **the same child at several ages** | to train the appearance adapter and to test it | clinical genetics databases (registration + approval), hospital partners |
| Ethics approval and consent | institutional ethics committee, parental consent, data protection (India's DPDP Act 2023 needs verifiable parental consent for children's data) | photos of children with medical conditions are about the most sensitive data there is | the university, with clinical partners |
| Clinical collaborators | paediatric endocrinologists, clinical geneticists | to set the numbers, judge the outputs, and catch stereotyped drawings | mentor / university hospital network |
| Evaluation protocol | before/after photo pairs; identity + condition-feature + expert scores; a recognition test (can people still find the person?) | to prove it, not just show it | designed with the clinicians |
| Compute | a few GPU-days for the adapter and the classifier | modest, once the data exists | university GPUs or paid cloud |
| Safeguards | outputs labelled as estimates, condition never named without consent, bias review across ethnicities | stigma and stereotyping are real risks | Phase 7 guardrails, extended |

**How the machine learning would work at scale.** It follows the
patent's own pipeline (Form 2, Fig. 4: 300 → 310a → 410 → 420 → 430 → 440 →
450), module by module, so scaling up fills the claimed modules instead of
adding new ones. ✅ = built today, 🔧 = built, gets extended, 🆕 = new,
needs the clinical data.

1. **Acquisition and null detection (300; claims 1, 4, 11).** ✅ Inputs:
   child (11), mother (12), father (13), medical and developmental
   information (14), demographics (15), time (16). Conditions come
   *confirmed by a clinician*, never guessed from the face. ✅ Anything
   missing, a parent's photo or the medical information, becomes a zero
   placeholder and the pipeline carries on (no condition = modifier 1.0).
2. **Temporal and medical warping (310a; claim 5).** ✅ Today: the medical
   modifier × the chronological time interval = the biologically adjusted
   time. 🔧 At scale it's still exactly that (a modifier applied to the
   interval, as claim 5 says), but the modifier's values come from the
   condition's clinical growth charts, per age, instead of one placeholder
   number. The chart's spread (e.g. 25th to 75th percentile) gives a range
   of modifiers, which step 7 uses.
3. **Feature extraction (410; claim 6: parallel CNN pipelines, child and
   each parent processed independently).**
   - ✅ **Identity:** ArcFace, a CNN, turns each face into 512 numbers that
     mean "who this is", stable across age, light and expression. One
     pipeline per person (child, mother, father).
   - 🆕 **Condition features:** a second CNN pipeline, trained on
     clinician-labelled photos, that reads the geometric and morphological
     pattern of a condition (410's "structural facial features, including
     geometric and morphological attributes"). It outputs a feature vector
     plus "how strongly is condition X present". Run on the child's photo;
     used again in step 8 to check the features survived. Not a diagnosis
     tool: the diagnosis comes from the clinician.
4. **Multimodal integration and attention-guided fusion (420; claims 1,
   7).** ✅ Combines the face features with demographics and the adjusted
   time into the conditioning representation, and the attention weighs each
   modality (child, parents, context). 🔧 At scale the condition features
   join as one more weighted input. For a condition that changes how the
   face looks, the attention gives them more weight and sets minimum
   strengths for the child's face, so the generator can't smooth those
   features away over long gaps.
5. **Heritability-aware weighting (430; claim 8).** ✅ Weighs mother vs
   father by which parent the child resembles more. 🔧 At scale it also
   knows which conditions are inherited: for a non-inherited one (e.g. most
   Down syndrome), the condition features come only from the child, and the
   parents still contribute family resemblance; for an inherited one, an
   affected parent's later photos also show how those features aged.
6. **Generative facial progression (440; claim 9: GAN, conditional model
   or diffusion).** ✅ A diffusion model (SDXL) draws the face from the
   conditioning representation: identity via FaceID, plus the child's face
   shape via a structure branch. 🆕 Plus a small condition adapter (a LoRA)
   whose strength the attention sets, trained on consented photos of
   children with the condition, **the same child at two ages** where
   possible, against three goals at once: a realistic face (the usual
   diffusion loss), the same person (ArcFace vs the real later photo), and
   the condition's features kept (the step 3 encoder). That's what teaches
   it how features *age*, instead of SDXL's guess.
7. **Probabilistic outputs (310c, 450; claims 10, 12).** ✅ Claim 10:
   vary *latent variables* and *parental weights*. The latent variable is
   the starting noise of the diffusion model, fixed by a **seed**: same
   inputs + same seed = the exact same face every time, so any output can
   be reproduced and audited (important for forensic use); a different
   seed is a different plausible face. Each of the four outputs (201–204)
   is a seed plus nudged parent weights. 🔧 Claim 12, "different
   developmental scenarios", at scale: the four also take different growth
   modifiers from step 2's range (slower, typical, faster) and different
   adapter strengths, so they span what's *medically* plausible, not just
   random variety.
8. **Checks on every output.** ✅ identity (ArcFace), ethnicity (the CLIP
   check), black-and-white flag. 🆕 condition features kept (step 3's
   encoder: output vs input); ages judged by clinicians, plus an age model
   calibrated on that population; an expert review for stereotyping.
9. **Display and secure storage (Fig. 1, 78).** 🔧 Outputs labelled as AI
   estimates (✅ today); at scale, encrypted storage and access control,
   since medical data makes these the most sensitive records in the system.
10. **Proving it (Phase 6, at scale).** 🆕 Children whose real later
    photos are held back: is the real later face closer to our outputs than
    to strangers'? Does the best of four beat one output? Blind expert
    ratings. Each with and without the condition channel, so its effect is
    measured, not assumed.

**Where the clinical side comes in:** clinicians confirm the diagnosis
labels the encoder learns from, supply and check the growth curves, review
outputs for stereotyping, and set what "good enough" means. Without them,
the ML parts above can be built but not trusted.

**What the MVP will show meanwhile:** the growth part on generated faces
(same child, same seed: no condition vs growth hormone deficiency vs
precocious puberty; the first should look younger and the last older, with
identity kept), in Phase 4. The appearance part stays documented as future
work with a concrete plan, which is more credible than drawing a syndrome
we can't check.

### Prior art we know about (and why it matters)

Not legal advice; the examiner and the patent agent decide. But we should
know the neighbours:
- **Child age progression for missing children, without parents:** Deb,
  Aggarwal & Jain (MSU) age the face *features* rather than drawing a face
  ([2003.08788](https://arxiv.org/pdf/2003.08788)); ChildGAN ages and
  rejuvenates child faces by age and gender
  ([ScienceDirect](https://www.sciencedirect.com/science/article/abs/pii/S0031320322002424)).
- **Child + parents → aged face:** a cGAN paper uses the child's and both
  parents' photos and heritable features to make aged candidates
  ([ResearchGate](https://www.researchgate.net/publication/354402566_Facial_Age_Progression_using_Conditional_Generative_Adversarial_Network_with_Heritable_Visual_Features)).
  **This is the closest one.** "Use the parents" on its own is not new.
- **Predicting a child's face from parents** (not ageing):
  ChildPredictor ([2204.09962](https://arxiv.org/pdf/2204.09962)).

So the patent's distinct ground is the **combination** in its claims: a
per-modality attention that weighs child photo, each parent and context
(claim 7), context like medical conditions and ethnicity, and several
probabilistic outputs instead of one face. The MVP's job is to show those
parts *do something measurable*. Run 2 already has one: with a fixed face
lock, 3 of 10 kids got stuck young; with the attention-set lock, none did.

---

## Phase 5: the first real demo (14 Dec 2026)

Had about an hour to get a working demo. The app was already built
(`mvp/app.py`, `mvp/backend.py`), so this was about running it for real.

**What happened:**
- Ran `mvp/phase5_app.ipynb` on a free T4 with the real models. Four faces
  per case, about 2 min a case, each scored ("kept", similarity next to the
  real-life curve), with the attention split and face lock shown.
- Demo inputs: dataset photos uploaded by hand from a local folder
  (`demo_inputs/` next to the dataset zips, outside the repo), picked from
  cases that aged well in run 2b: 4 TSKinFace families with parents, 2
  UTKFace kids without, and 2 FG-NET people whose real later photo can be
  shown next to the estimate. Closed, on-screen academic demo only;
  nothing sent or posted.
- Four Colab snags on the way (images not showing inside the notebook,
  re-loading the models ran out of GPU memory, port in use, a password
  that didn't match). All four are now handled in the notebook; details in
  `bug_debug.md` and `mvp/APP.md`.

**Then:** `mvp/phase5_app.ipynb` was cut down to the 7 cells needed to run
the app (no tests, no repeated loading, password link by default), and
`mvp/requirements.txt` was added for the laptop rehearsal. A teammate who
clones the repo needs repo access and their own token; your Drive is
optional.

**Also updated:** the Industrial Interaction Report (a Word file, not in the
repo) now covers runs 2 and 2b, bugs R to Y, the fix-checks and the demo,
with the claims table moved to six of seven modules verified.

## Git & repo state

- All MVP work is on **`main`**. The `mvp-phase1` branch was merged in
  (PR #3, through Phase 3's notebook) and deleted.
- From here on we **push straight to `main`**, and both notebooks clone
  `main` by default (`BRANCH = "main"` in their first cell).
- Rule: **commit locally freely, push only when asked.**
- `resource_constrained_ml_engineering.md` collects the compute and
  infrastructure problems (and their workarounds) in a CV-ready form. Update
  it when something new breaks and gets fixed.
- The README still links to files that now live in `prior trials/`, so those
  links are broken. We left the README alone on purpose; it needs a rewrite
  once the MVP is further along anyway.

---

## What's next

- **Phase 7, merged 16 Dec.** The guardrails branch is in `main`: an
  authorised-use tick box, a tamper-evident audit log (hashes only, never
  photos, names or conditions), an invisible watermark on every saved image,
  a refusal when the child's photo has no face, warnings for small or
  multi-face photos, medical conditions kept out of every file and image, and
  outputs deleted after a set time. Full list in `mvp/APP.md` ("Guardrails").
  One merge conflict (both sides added fields to `faces.FaceResult`): kept
  both. Still to do: run the app on Colab with the guardrails on, and the
  bias check across ethnicities.
- **Phase 3 leftovers:** fix-check 2 ran on 17 Dec. Y: the adult negative
  is now on by default. X: a family-stated skin tone works (ethnicity kept,
  no darkening with age), and the app now has an optional "skin tone (as the
  family describes it)" field next to ethnicity. Then FMSD-101-D's age (T), bug P (one confident parent + one
  "unknown"), and the face-only black-and-white check (AH).
- **Phase 4: done (18 Dec).** 68 faces, 8 of 9 checks. The four outputs are
  genuinely different and all the same child, but most of the variety comes
  from the seed; the scenario settings add a small, visible nudge (scenario
  4 looks younger). Leaning on the mother makes the face look a bit more
  like her. The medical modifier reaches the generator and moves the target
  age the right way, but ±1.2 years is too small to see. Found along the
  way: teens drawn too young (Y), one grey face (AH), the stated skin tone
  losing to the ethnicity word (X), and a check that only read its own
  inputs (AI, fixed). Full write-up in `understanding_the_results.md`.
- **Phase 5:** fold the final Y and X fixes into the app once fix-check 2
  settles them.
- **Phase 6: run 18 Dec, and it's a reality check.** On 20 FG-NET people,
  the real childhood photo matched the real later photo better (0.36) than
  any generated face (0.18–0.23). A fixed 0.6 face lock beat our attention
  in 19 of 20, and the best of four outputs only caught up with it. Stated
  gender made no clear difference once 4 wrong gender labels were set aside.
  What it means and what's next:
  - **The attention is calibrated to the wrong target.** It sets the lock so
    the face changes by as much as real faces change over the gap. SDXL
    uses that room for a generic change, so the face drifts away from the
    person. Next: calibrate the lock on FG-NET against the *real later
    photos* (a sweep of lock strengths on half the people, tested on the
    other half). That's still the patent's attention (claim 7), just
    learned from the right signal.
  - **Gender by hand for FG-NET** (bug AJ): the face model misread 4 of 7
    women from old scans.
  - **Unknown ethnicity drifts East Asian** (bug AK): worth a default
    ethnicity-neutral negative or a "say the ethnicity if known" prompt in
    the app.
  - **Skin tone first in the prompt** (bug X) helped one child a little;
    not a fix.
  - ArcFace measures machine recognition. Posters are for people; a small
    human-rating test would measure what age progression is really for.
- **Phase 6b (built 18 Dec, `mvp/phase6b_lock_calibration.ipynb`, ~120 faces,
  ~70 min on a T4):** the fix for AL. Same 20 FG-NET people, gender and
  ethnicity set by eye (AJ, AK). On every other person: our current lock,
  the attention's lock +0, +0.1, +0.2, +0.3 (no extra growth easing) and
  fixed 0.6; it picks the offset closest to the real later photos (with at
  most 10% black-and-white faces). Then on the other 10, never used for
  picking: calibrated vs current vs fixed 0.6 vs the old photo, plus the
  four scenarios at the picked offset. Dry-run end to end with stand-in
  models, including a crash after 40 faces and a resume.
- **Phase 6b: run 18 Dec.** The calibration picked the highest lock (0.8),
  but by eye those faces stop ageing and copy the child photo, which
  ArcFace rewards (bug AM). Rejected. The useful finding: the attention's
  extra growth easing was the problem. Without it the attention scores the
  same as fixed 0.6 and the faces still age. **Done (18 Dec):** the easing
  is off (`FACEID_GROWTH_DECAY = 0`), so the attention's lock is used as
  it is. The attention is still the patent's module 420, and the app uses
  the change on its next fresh start.
- **Demo rehearsal (18 Dec, in the app).** A 5-year-old FG-NET girl aged to
  20: the faces finally look 20 and still like her (0.42 and 0.46, kept), so
  the easing fix works. Two old bugs showed up live: one face drifted East
  Asian with ethnicity blank (AK) and one came out grey from her
  black-and-white photo (AH). **Fixed the same day:** the app now warns
  when ethnicity is blank, asks SDXL for full colour when the child's
  photo is black and white, and flags grey faces by looking at the face
  only. Sepia is still an eye check.
- **Phase 6, the evaluation that tests what's distinctive about the
  patent.** Prior art already ages children's faces, and one paper already
  uses the parents, so every evaluation tests the parts that are ours, each
  against a version without it:
  - **attention vs fixed weights:** already in run 2 (3/10 stuck young with
    fixed 0.6, none with ours) and run 2b
  - **with vs without context** (medical conditions, stated ethnicity)
  - **four probabilistic outputs vs one:** on FG-NET, is the real later
    photo closer to the *best* of four than to a single output?
- **Demo cases:** settled (17 Dec). No real missing-children data: the demo
  uses FG-NET, TSKinFace and UTKFace under the same rules (closed academic
  demo, case IDs, never online). FG-NET gives the "reveal": generate from
  the child photo, then show the real later photo.
