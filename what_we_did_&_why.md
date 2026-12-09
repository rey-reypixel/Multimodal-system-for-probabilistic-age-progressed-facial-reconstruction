# What we did & why

A running log of the MVP build, written so future-us (or a patent examiner, or
a teammate who just joined) can follow along without decoding a notebook.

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
- **Test data:** research datasets (FG-NET, TSKinFace, FIW, AgeDB, CACD,
  UTKFace), plus consenting team members' own childhood/now photos. Never
  real missing-children photos.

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

## What's next

- **Phase 2:** real face embeddings (ArcFace, i.e. the CNN that claim 6 wants)
  on Colab, plus the photo-based demographic guess for the guard.
- **Phase 3:** plug the conditioning into Stable Diffusion + IP-Adapter and
  get actual faces out.
- **Phase 4–7:** the four-output loop, a Gradio app, a sanity eval on FG-NET,
  and guardrails.
