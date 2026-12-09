# What we did & why

A running log of the MVP build, written so future-us (or a patent examiner, or
a teammate who just joined) can follow along without decoding a notebook.

**Companion docs:**
- [`dataset.md`](dataset.md): every dataset, its links, what's inside, the rules
- [`bug_debug.md`](bug_debug.md): everything that broke and how we dealt with it

### Where we're at

| Phase | What | Status |
|---|---|---|
| 0 | Read the patent, pick the stack, pick the data | ✅ Done |
| 1 | The brain: patent logic in plain numpy (`mvp/core.py`) | ✅ Done, 14 tests |
| 2 | The eyes: ArcFace face embeddings (`mvp/faces.py` + Colab notebook) | 🟡 Built and tested on laptop; **Colab run pending** |
| 3 | Actually generating faces (Stable Diffusion + IP-Adapter) | ⏳ Not started |
| 4–7 | Four-output loop, Gradio app, FG-NET eval, guardrails | ⏳ Not started |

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

1. Upload `FGNET.zip`, `TSKinFace_Data.zip` and `UTKFace.zip` to
   `MyDrive/age-progression-data/`, **plus the repo's whole `mvp/` folder**
   (so you get `MyDrive/age-progression-data/mvp/core.py` and so on). The repo
   is private, so Colab can't clone it without a login. Loading the code from
   Drive sidesteps that.
2. Open **only** `mvp/phase2_embeddings.ipynb` in Colab and set
   Runtime → T4 GPU, then Run all. You never run `faces.py` directly; the
   notebook imports it. The first run takes about 10–15 minutes; later runs
   are faster thanks to the cache.
3. Download the notebook with its outputs (File → Download → .ipynb).
4. **Clear the output of the "Look at one family" cell** before pushing. It
   shows real TSKinFace photos, and their terms forbid posting them anywhere.
5. Commit the notebook plus `phase2_summary.json` and the conditioning CSV
   from `phase2_cache/`. Numbers only: no `.pkl`, no `.joblib`, no images.

### Where it stands, honestly

- 24 laptop tests pass. They cover the dataset parsers, the image fixes, the
  cache and the classifier plumbing.
- We dry-ran the whole notebook on the real zips with a fake encoder. That
  proved every cell runs and the parsers count right.
- **It has not run on a GPU yet**, so there are no real accuracy numbers.
  Don't quote any until the Colab run saves `phase2_summary.json`.
- The code is on the `mvp-phase1` branch on GitHub. It was pushed before the
  Colab run, which it shouldn't have been (see `bug_debug.md` #1); we left
  it there. `main` hasn't been touched.

---

## Git & repo state

- Branch **`mvp-phase1`** holds all the MVP work. `main` is still the
  prior-trials version.
- Rule going forward: **commit locally freely, push only when asked.**
- The README still links to files that now live in `prior trials/`, so those
  links are broken. We left the README alone on purpose; it needs a rewrite
  once the MVP is further along anyway.

---

## What's next

- **Run Phase 2 on Colab** and read the numbers, especially how many
  TSKinFace faces needed the degraded fallback, and whether the kinship
  signal is actually there.
- **Phase 3:** plug the conditioning into Stable Diffusion + IP-Adapter and
  get actual faces out.
- **Phase 4–7:** the four-output loop, a Gradio app, a sanity eval on FG-NET,
  and guardrails.
