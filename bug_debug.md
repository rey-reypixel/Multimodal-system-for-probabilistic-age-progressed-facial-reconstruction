# Bugs & debugging log

Every problem we've hit so far: what broke, how we figured it out, what we
did, and what we learned. Newest work first, then the stuff inherited from
`prior trials/`.

Status key: ✅ fixed · ⚠️ worked around / partly fixed · 🔓 still open


What the numbers mean: [`understanding_the_results.md`](understanding_the_results.md).

---

## MVP build (current work)

### Phase 2, run 1 findings (first real Colab run)

#### A. Half of UTKFace found no face ✅ fixed (run 2: 0.17% fail)
- **What:** 3,114 of 6,000 UTKFace images (52%) failed detection, even
  after upscaling and padding by 30%.
- **Why:** UTKFace crops are tight (200×200, face fills the frame). The
  detector needs some context around a face, and 30% padding wasn't
  enough for half of them.
- **Fix:** a 5-step retry ladder (30% → 60% → 100% padding, then a smaller
  320 detector window). Run-1 failures in the cache get retried
  automatically.
- **Also checking:** whether failures hit some ages or ethnicities more than
  others. The notebook now prints that breakdown, before vs after.
- **Result (run 2):** 41 of 23,705 failed (0.17%). Every age, gender and
  ethnicity group is under 0.5%. Before, ages 0–5 were hit hardest (83%).

#### B. The ethnicity guesser wasn't trustworthy ✅ fixed (run 2: 84%, cut-off 0.8)
- **What:** 66% overall accuracy; "other" had 25% precision.
- **Why it matters:** this powers a *warning*. A warning that's often wrong
  is worse than none.
- **Fix:**
  - drop "other" entirely
  - measure error *among confident guesses*
  - auto-pick the cut-off where that error is ≤ 5%
  - check error per age band and only warn from a trustworthy age
  - same treatment for gender
  - if nothing qualifies, the warning turns itself off
- **Result (run 2):** 84% accuracy. It picked a cut-off of 0.8, where
  confident guesses are 4.5% wrong. Ethnicity warnings fire from age 18
  (see I); gender warnings switched themselves off.

#### C. The attention barely moved ✅ fixed (run 2: all four checks pass)
- **What:** across 300 families, parent attention was ~0.15 (std 0.012)
  and the face lock ~0.61 (std 0.003). Basically constant.
- **Why:**
  1. every family got the same 10-year gap, so the age effect couldn't
     show (a test-design flaw)
  2. parents were scored by raw similarity (~0.17 for real family) against
     a child score of ~1.3, so parents could never compete
- **Fix:** rescale parent similarity against the measured stranger (0.051)
  and family (0.169) levels; base the child's trust on the measured FG-NET
  aging curve; give each family a random 2–20 year gap; and add four
  pass/fail checks that stop the notebook if the attention doesn't move.
- **Result (run 2):** the face lock spans 0.33 (was 0.014), its correlation
  with the gap is −0.96, and parent attention varies with std 0.107 (was
  0.012).

#### D. Most TSKinFace "children" are adults ✅ handled
- **What:** 254 of 300 children (85%) read as 17+.
- **Why:** TSKinFace includes grown-up children of public figures, and age
  guesses on 64×64 crops are shaky anyway.
- **Handling:** the notebook saves the families whose child reads as under
  17 for the Phase 3 demo. The model's age guess is never used as a real
  age; in the app, the user types it.

#### E. The cache would never have retried old failures ✅ (caught by a test)
- **What:** to retry run-1 failures, each cached result carries a
  `ladder_version`. Run-1 results were saved before that field existed.
  Python's `getattr(r, "ladder_version", 1)` then quietly returned the
  *class default* (the new version, 2), so every old failure looked
  up-to-date and would have been skipped.
- **How we found it:** a new test built a fake "old" cache, and it failed.
  On Colab it would have silently re-used all 3,114 UTKFace failures.
- **Fix:** read the field from the object's own saved data
  (`r.__dict__.get(...)`), which is missing for old results, so they count
  as version 1.
- **Lesson:** default values on a class can masquerade as saved data. Test
  migrations with *actually old* data.

### Phase 2, run 2 setup problems

#### F. Colab Enterprise wouldn't import the notebook ⚠️ dropped
- **What:** importing `phase2_embeddings.ipynb` into Colab Enterprise kept
  failing with "notebook import failed", even from Cloud Storage.
- **Likely why:** project setup (an API not enabled, or billing), not the
  notebook itself.
- **Decision:** not worth the time for the MVP. Back to free Colab with
  Drive; `STORAGE = "drive"` is the default again. The Cloud Storage mode
  stays in the notebook in case we retry.

#### G. Drive mount failed: "Mountpoint must not already contain files" ✅
- **What:** on free Colab, the data cell crashed at `drive.mount`.
- **Why:** the cell created the cache folder (which lives under
  `/content/drive/...`) *before* mounting Drive. That put files in the
  mountpoint, so the mount refused.
- **Fix:** mount first (skipped if Drive is already mounted), then create
  the cache folder.
- **Lesson:** our Colab Enterprise rewrite moved that line, and the laptop
  dry run couldn't catch it because it fakes the Drive cell. Anything
  touching the mount needs a real Colab check.

#### H. GitHub token prompt crashed: `'dict' object has no attribute 'strip'` ✅
- **What:** when the `GITHUB_TOKEN` secret couldn't be read, the notebook
  fell back to a hidden `getpass` prompt. On current Colab that returned a
  dict, not text, so it crashed.
- **Real cause underneath:** the secret existed but **Notebook access** was
  switched off for it.
- **Fix:** on Drive mode, no fallback: the notebook stops with a clear
  message to check the secret's name, value and Notebook access toggle.
  The Cloud Storage path still uses the prompt and now handles a dict.

### Phase 2, run 2 findings

#### I. No ethnicity or gender warnings for kids 🟡 open judgement call
- **What:** in run 2, the guard only warns on ethnicity from age 18, and
  never on gender.
- **Why (ethnicity):** confident guesses were wrong 4.1% of the time for
  ages 0–5 and 1.1% for 6–11, but 7.6% for 12–17. The rule picks the
  youngest age from which *every* older band passes, so 12–17 pushes the
  start to 18. That band had just 66 confident guesses (5 wrong): thin
  evidence.
- **Why (gender):** insightface's gender guess is 41% wrong for ages 0–5,
  37% for 6–11, 27% for 12–17 and 6.4% for adults. None meet the 5% bar.
- **Effect:** for a child photo, the "you typed X but the photo says Y"
  warning (the Problem 10 fix) stays silent. Typed demographics still
  never override the photos; that part of the fix doesn't depend on the
  guard.
- **Options:** keep it (safest), let each age band switch on by itself (so
  0–11 and 18+ would warn), or get more teenage data.

### Phase 3, run 1 findings

#### J. "With LoRA" was the same model twice ✅ understood
- **What:** the LoRA comparison gave the same averages as without it. Per
  face, similarity moved by 0.001, and no verdict changed.
- **Why:** diffusers already loads FaceID's own LoRA weights when it loads
  the FaceID adapter. Its log message about LoRA keys shows up in the
  *non*-LoRA run too. Loading the LoRA file again added nothing.
- **Fix:** drop the comparison from run 2 (saves ~4 minutes).
- **Lesson:** a comparison that comes out identical is a finding about the
  setup, not about the method.

#### K. No face at 20-year gaps ✅ cause found, fix in code
- **What:** at the 20-year gap, 4 of 10 outputs with our face lock had no
  detectable face. So did 4 of 10 with fixed 0.6, and 1 of 10 without
  parents. Every other gap: 100%.
- **Ruled out:** the safety filter (0 images flagged), and our face lock
  (fixed 0.6 failed just as often).
- **Cause (from the contact sheets):** the faces are fine. They're *framed*
  wrong.
  - Every output is an extreme close-up, and the older the target, the
    tighter it gets.
  - At 20 years the face fills the whole image, with the forehead and chin
  cut off.
  - The detector needs a whole face (it uses the eyes, nose and mouth
    corners plus the outline). Even the padding retries from Phase 2 can't
    bring back a chin that was never drawn.
- **Why:** the prompt says "headshot ... centered ... sharp focus", and
  Stable Diffusion 1.5 reads "headshot" as "fill the frame".
- **Fix planned:** ask for a head-and-shoulders portrait with the whole head
  in frame, and add "close-up, cropped, cut-off chin/forehead" to the
  negative prompt.

#### L. The "not aged" verdict misfired ✅ fixed in code
- **What:** many outputs were called "not aged". The rule calls it that
  when a face keeps much more identity than a real person does after that
  many years.
- **Why that's wrong:** the age guesses rose with the target (14.8 → 29.3),
  so the faces did age. Keeping strong identity while ageing is arguably
  what we want. The rule mixed up two separate things.
- **Fix planned:** the verdict judges identity only (`kept` / `lost`), and
  age gets its own column from the age guess, once we trust it (see M).

#### M. "Too old" ages: mostly the age guess, once real ✅ fix in code
- **What:** for young targets, the face model guessed 5–7 years older than
  asked (8.5 asked → 14.8 guessed).
- **Contact sheets, matched to families by their scores:**

  | Family | Child's age used (model's guess) | Target at +2 | What the +2 face looks like | Model's guess |
  |---|---|---|---|---|
  | FMSD-146-S | 3 | 5 | a 3–4-year-old ✅ | 4 |
  | FMD-106-D | **13** (the photo shows a toddler) | 15 | a 5–6-year-old | 22 |
  | FMSD-101-D | 7 | 9 | an 8–9-year-old girl ✅ | 23 |
  | FMS-216-S | 14 | 16 | older than 16: late teens to early 20s, judged by eye ❌ | 23 |

- **What that means:**
  - **The generator mostly draws kids the right age.** Only FMS-216-S (a
    teen target) really came out too old.
  - **The face model's age guess is the bigger problem, both ways.** It
    over-guessed the *outputs* (23 for a 9-year-old girl). It also
    over-guessed the *input* children: FMD-106-D's toddler was read as 13,
    so we asked for a 15-year-old in the first place.
  - TSKinFace has no real ages, so run 1 used that guess as the child's
    current age. In the app the user types the age, so this only affects
    our tests, but it makes `age_error` meaningless for kids.
- **Fix planned:**
  - Run 2 uses current ages we set by eye for the 10 children, instead of
    the model's guess. They're labelled as estimates.
  - For targets under 18, add "adult, mature, stubble, beard" to the
    negative prompt, for cases like FMS-216-S.
  - Stop reporting `age_error` for targets under 18.

#### N. Faces drift to looking white at long gaps ✅ fix in code, to confirm on Colab
- **What:** two East Asian children turned into white adult men in the
  contact sheets.
  - One drifted at the 20-year gap.
  - The other drifted already at the 2-year gap. At 14 years that was
    marked "identity lost".
- **Why:** the run didn't state any ethnicity (`ethnicity="unknown"`), so
  the prompt said only "a 26-year-old man". With nothing said, Stable
  Diffusion 1.5 defaults to a white face, and FaceID's lock isn't strong
  enough to hold ethnicity on its own, especially once the patent's
  attention loosens it at long gaps.
- **Why it matters:** this is the patent's context modality (ethnicity) and
  a fairness problem. An age-progressed photo of a missing child that
  changes their ethnicity is worse than useless.
- **Fix planned:**
  - If ethnicity is stated, use it (the demo form will ask for it).
  - If not, use the **parents'** predicted ethnicity, but only when both
    parents pass the Phase 2 guard (adults, confidence ≥ 0.8) and agree.
  - Mark it in the metadata as "inferred from parents", not stated.
  - Never use a prediction from the child: Phase 2 showed it's unreliable
    under 18.

#### What changed in code for run 2 (pilot notebook: `mvp/phase3_pilot_sdxl.ipynb`)
- **K, framing:** the prompt asks for a "head and shoulders portrait ... whole
  head and shoulders in frame". The negative prompt has close-up, cropped
  head, cut-off chin and forehead, plus rim light (the red ears).
- **L, verdict:** identity only, `kept` / `lost` / `no face`.
- **M, ages:**
  - Current ages for the test children are set by eye in the notebook.
  - Targets under 18 get "adult, mature, stubble, beard, wrinkles" in the
    negative prompt.
  - `age_error` is only reported for adult targets.
- **N, ethnicity:**
  - `core.resolve_ethnicity` is the new fallback: stated first, else both
    parents' confident guesses if they agree, else nothing.
  - Scoring now also checks the output: the guard's guess on adult outputs
    vs what was asked (`ethnicity_kept`).
- Every prompt combination, checked with the real CLIP tokenizer, fits in
  77 tokens (longest negative: 73).

#### O. Pilot crashed: "used all available RAM" ✅ fixed in the notebook
- **What:** SD1.5 finished. SDXL took 12 minutes to load and drew its first
  face (at about 1 step a second). Then the Colab session died: "Your
  session crashed after using all available RAM". Re-running later cells
  just gave `NameError: res`, because everything in memory was gone.
- **Why:** it's system RAM, not GPU memory. SDXL plus the CLIP image
  encoder plus the safety checker need about 25 GB of RAM while loading and
  decoding.
  - A standard T4 runtime has about 13 GB, and offloading to the CPU makes
    RAM use worse.
  - The slow speed (1 step/s) also points to a T4 with offload.
  - An L4 runtime comes with about 53 GB.
- **Fix, take 2 (no L4 available, Colab said "selected GPU not available"):**
  - The real culprit was CPU offload. It parks SDXL in system RAM.
  - SDXL in fp16 (~9 GB, including the image encoder and safety checker)
    fits the T4's own 15 GB of GPU memory, with tiled VAE decoding for the
    1024px image.
  - So on a T4 everything now stays on the GPU, and offload is only for
    GPUs smaller than a T4.
- **Fix, take 1:**
  - The notebook checks the GPU and RAM up front and stops if the machine
    is too small, instead of burning 15 minutes.
  - Each model's scores are saved to Drive the moment it finishes. After a
    crash, set `RESUME_RUN_ID` and Run all, and finished models are skipped.

#### P. The parents' ethnicity fallback only covered 1 of 4 families ⚠️ open
- **What:** on the pilot's families, both parents got a confident guess
  (East Asian) only for FMD-106-D. For the other three, the guard said
  "unknown" for both parents, so the prompt would again say nothing. Those
  three include both run 1 drift cases (FMSD-146-S, FMS-216-S).
- **Why:** the guard only speaks at ≥ 0.8 confidence, which covered about
  half of UTKFace faces in Phase 2. It also needs both parents. On small,
  low-res TSKinFace photos, that's rarely met.
- **For the pilot:** the ethnicity is set by eye in the notebook, as a family
  would state it in the app, so the pilot compares models and not the
  fallback. The table still shows what the fallback alone would have given.
- **For the app:** the form should ask for ethnicity clearly. The fallback
  is a safety net, not the main path.
- **Open question:** should one confident parent be enough when the other
  is "unknown" (as opposed to disagreeing)?

#### Q. SDXL loaded fine on the T4, then: `no attribute 'enable_vae_tiling'` ✅
- **Good news first:** the T4 fix worked as far as it got.
  - SD1.5 finished: 16 faces at 5.3 s each.
  - SDXL, the CLIP-H encoder, the fp16 VAE and PlusV2 (about 11 GB of
    downloads) all loaded without a RAM crash.
- **What broke:** Colab's diffusers is a newer release that removed
  `pipe.enable_vae_tiling()`.
- **Fix:** call the VAE's own `enable_tiling()`, which is the stable API,
  with the old call as a fallback. There's a test for both.
- **Recovery:** SD1.5's scores were already checkpointed. Setting
  `RESUME_RUN_ID` to this run's id skips SD1.5 and goes straight to SDXL.

### Phase 3 pilot findings (SD1.5 vs SDXL, run `20261212-070151`)

#### R. The ethnicity check cries wolf on SDXL faces ✅ fixed: CLIP probe scores outputs
- **What:** the "ethnicity kept" check flagged 2 of SDXL's 20-year faces
  as "black". Both are clearly East Asian men. It also only gave a
  confident answer on 4 of 32 faces.
- **Why:** the guard is a logistic regression on ArcFace embeddings,
  trained on UTKFace's 200×200 crops. SDXL's 1024px studio portraits, with
  even, bright lighting, are a different kind of picture from what it
  learned.
- **What it means:** as a metric, `ethnicity_kept` is unreliable on SDXL
  outputs. For now, ethnicity is judged by eye on the contact sheets.
- **Options:** recalibrate the guard on generated faces, use a dedicated
  ethnicity model for checking outputs, or drop the automatic check and
  keep the visual one.
- **What we built (13 Dec):**
  - **The guard keeps its job on real photos** (warnings, ethnicity from
    both parents). It works there. Only scoring of *outputs* changes.
  - **New `mvp/ethcheck.py`** compares three output checkers:
    - `arcface_probe`: the guard's recipe, refit on the same split, so the
      comparison is fair.
    - `clip_zeroshot`: CLIP ViT-L/14 against "a photo of an East Asian
      person", etc. No training, so no UTKFace look baked in.
    - `clip_probe`: a small classifier on CLIP image features, trained on
      UTKFace. CLIP was trained on a much wider mix of photos than
      ArcFace's identity data, so it should travel better to studio
      portraits.
  - **Tested on two domains:**
    - Held-out UTKFace adults.
    - Generated faces with a known answer: 48 text-only SDXL portraits
      (4 ethnicities × 2 genders × ages 22/35/50 × 2 seeds, face lock 0, no
      child photo), plus our ~30 adult East Asian age-progressed outputs.
  - **The rule:** a checker only counts if, at some cut-off, its confident
    guesses are wrong at most 5% of the time on **both** domains (at least
    20 guesses on real photos, at least 10 on generated). Of those, the one
    that speaks on the most generated faces wins. If none passes, we keep
    judging by eye, now with numbers behind it.
  - `score_generated(..., eth_checker=, clip=)` uses the chosen checker;
    without one it falls back to the old guard. Tests: 133 pass.
  - **First run crashed:** `'BaseModelOutputWithPooling' object has no
    attribute 'float'`. Colab's newer `transformers` returns an output
    object from CLIP's `get_image_features`, not a tensor. Fixed by
    spelling it out (vision tower → pooled output → projection), which
    works on both versions. There's a test with a fake model, and the
    notebook's version check now covers it.
  - **Run:** `mvp/phase3_ethcheck.ipynb` (about 40 min on a T4).
- **Result** (run `20261213-104322`, T4):
  - **Test sets:**
    - 3,683 held-out UTKFace adults.
    - 80 generated faces: 48 text-only (all 48 checked by eye: each shows
      what was asked) and 32 adult age-progressed outputs (East Asian).
  | Checker | Real accuracy | Generated accuracy | Passes the 5% rule? |
  |---|---|---|---|
  | `arcface_probe` (the guard's recipe) | 83% | **26%** | ❌ wrong 70–85% of the time on generated faces at every cut-off |
  | `clip_zeroshot` | 83% | 100% | ❌ on real photos it reads many white UTKFace faces as Black (365 of 1,647), never under 5.7% error |
  | **`clip_probe`** | **94%** | **100% (80/80)** | ✅ at cut-off 0.6: speaks on 97% of real faces, wrong 5.0%; speaks on 100% of generated, wrong 0% |
  - **The guard as actually used so far** got 26% of generated faces right.
    Where it was confident (31% of faces), it was mostly wrong. So bug R
    was real, and it's worse than the 2 faces we spotted.
  - **Why ArcFace fails:** it calls most SDXL faces "black", whatever was
    asked, including 24 of 44 East Asian ones. ArcFace is trained to tell
    *people* apart, not to describe them. Its embeddings shift on glossy
    studio portraits, and the ethnicity signal riding on them breaks.
    CLIP's image features hold up across both kinds of photo.
  - **Chosen:** `clip_probe`, saved to Drive as
    `phase2_cache/eth_output_checker.joblib`. It's trained on UTKFace, so
    it never goes in the repo.
  - **Limits, said plainly:**
    - 80 generated faces is a small test, and 44 of them are East Asian.
    - The text-only portraits are "typical" faces, an easy case.
    - It's tested on adult targets only, and it knows 4 groups (no
      Southeast Asian, Middle Eastern or Latino).
    - The 0.6 cut-off sits exactly on the 5% bar on real photos. 0.7 gives
      4.3% at 95% coverage, if we want margin. We kept the rule as decided
      before the run rather than move it afterwards.
  - **Next:** Phase 3 run 2 and the app score outputs with this checker
    (`score_generated(..., eth_checker=, clip=)`). It also
    saves a sheet of the text-only portraits with each checker's guess, to
    check by eye that SDXL drew what was asked.

#### S. Young children don't age until the adult column ✅ fixed (two parts, re-tested 13 Dec)
- **What:** on SDXL, FMSD-146-S asked for ages 4, 10 and 16, and all three
  look about 3–5. Then age 22 jumps to an adult man. FMD-106-D at 11 still
  looks about 5. SD1.5 does the same, but less.
- **Likely causes:**
  1. **Structure:** PlusV2 keeps the toddler's face structure at 0.8–0.9
     for gaps up to 8 years (tied to the face lock), and a toddler's face
     structure *is* "toddler".
  2. **The new under-18 negatives** ("adult, mature, ...") push younger
     on top of that.
- **Fix ideas:**
  - Let structure drop faster when the *change* in age is large relative
    to the current age. Going from 2 to 10 is a much bigger change than
    going from 20 to 28.
  - Keep the minor negatives only for teen targets.
  - Test on these same 4 families.
- **What we changed (13 Dec):**
  1. **Structure now decays with growth.** `structure_scale_for(ip, current_age,
     target_age)` starts from the face lock (as before) and multiplies by
     `exp(-0.8 × growth)`. Growth is the change in log-age, with both ages
     capped at 18, because adult ageing is skin, not bone. There's a floor of
     0.15, so the child's crop never goes to zero.
     | Case | Before | After |
     |---|---|---|
     | FMSD-146-S 2 → 10 | 0.79 | 0.28 |
     | FMD-106-D 3 → 11 | 0.81 | 0.34 |
     | FMSD-101-D 10 → 12 | 0.94 | 0.82 |
     | FMS-216-S 12 → 14 | 0.92 | 0.82 |
     | Adult → adult | unchanged | unchanged |
  2. **Age-band negatives.**
     - Teen targets (13–17): "toddler, adult, mature, stubble, beard,
       wrinkles". This keeps bug M's fix.
     - School-age targets (6–12): only "baby, toddler". The "adult, mature"
       words were pushing these younger.
     - Under 6 and adults: nothing extra.
     - The longest negative is 75 of CLIP's 77 tokens, checked with the
       real tokenizer.
  - Tests: 123 pass (log-age growth, structure decay and floor, the age bands).
- **Re-test:** `mvp/phase3_retest_bugS.ipynb` runs SDXL only, on the same 4
  families with the same seed. Each contact sheet puts the pilot's row
  ("before") above the new one ("after").
- **Risk to watch:** less structure could loosen identity for toddlers. The
  re-test checks identity is still "kept" in at least 80% of faces. If it
  isn't, the next lever is the decay rate (0.8), not the face lock.
- **Re-test result** (run `20261213-090309`, T4, 36 s per face; ages judged
  by eye on the contact sheets):
  | Family, target age | Before | After |
  |---|---|---|
  | FMD-106-D, 11 | about 4–5 | about 6–7 |
  | FMD-106-D, 17 | about 13–14 | about 17–19 ✅ |
  | FMSD-146-S, 10 | about 4 | about 5 ❌ |
  | FMSD-146-S, 16 | about 4 | about 9–10 (better, still short) |
  | FMSD-101-D, FMS-216-S | | about the same (expected: small growth) |
  - Identity was kept in 16 of 16 faces, so loosening the structure didn't
    cost identity.
  - Bonus: FMSD-101-D's 18-year face is a proper head-and-shoulders shot
    now. The pilot's was a mid-shot.
- **What's still holding the toddlers back:** at age 16, FMSD-146-S's
  structure is already at the 0.15 floor, so the crop isn't the reason any
  more. What's left is the **FaceID embedding**: its strength (the face lock)
  is still about 0.63 at an 8-year gap, and a toddler's ArcFace embedding
  carries "toddler".
- **Part 2 (in code, re-test pending): a growth prior on the FaceID
  strength.**
  - `faceid_scale_for(lock, current_age, target_age)` = lock ×
    `exp(-0.3 × growth)`, floored at 0.3.
  - **Only for targets under 18.** The toddlers' adult faces already looked
    the right age, so easing identity there would only risk losing it.
  - The attention's face lock is unchanged and still recorded as `ip_scale`.
    The strength actually used is recorded separately as `faceid_scale`.
  - The structure scale is still computed from the lock, not the eased
    value, so growth isn't counted twice.
  - The fixed-0.6 baseline gets no prior.
  | Case | Face lock | FaceID used |
  |---|---|---|
  | FMSD-146-S 2 → 10 | 0.63 | 0.43 |
  | FMSD-146-S 2 → 16 | 0.51 | 0.30 |
  | FMD-106-D 3 → 11 | 0.65 | 0.46 |
  | FMS-216-S 12 → 14 | 0.74 | 0.71 |
  | Any adult target | unchanged | unchanged |
  - Tests: 125 pass.
  - Re-test: same notebook. Its "before" row is now part 1's run
    (`retestS-20261213-090309`).
  - **Risk:** less identity for toddlers' child-age faces. Watch the
    "kept" rate and sim_child at gaps 8 and 14.
- **Part 2 re-test** (run `20261213-100818`, T4, 34 s per face; "before" is
  part 1; ages judged by eye):
  | Family, target age | Part 1 | Part 2 |
  |---|---|---|
  | FMSD-146-S, 10 | about 5 | about 7–9 ✅ |
  | FMSD-146-S, 16 | about 9–10 | about 13–15 ✅ |
  | FMD-106-D, 11 | about 6–7 | about 8–9 ✅ |
  | FMD-106-D, 17 | about 17–19 | about 16–18 (same) |
  | Adult targets, FMSD-101-D, FMS-216-S | | identical (as designed) |
  - **Identity:** kept in 16 of 16 faces. FMSD-146-S at 16 dropped to
    sim 0.33. That's exactly the real-person curve for a 14-year gap
    (0.327), and he still reads as the same boy.
  - **The notebook's "age closer to target" check FAILED (6.1 → 6.1),
    falsely.** The face model now guesses 16–18 for the 10–11-year-olds.
    On the sheet they look 7–9. It's the same estimator that read a toddler
    as 13 in run 1, so it can't judge children. Ages are judged by eye.
  - **What's left:** the 10-year-olds still look a year or two young. Good
    enough for the MVP. If it matters later, the decay (0.3) can go up a
    little.
- **Lesson from the run that failed (`KeyError: faceid_scale`):** the
  notebook was new but Colab cloned the code from GitHub before part 2 was
  pushed, so 16 faces were made with old code. The notebook now stops
  right after the tests if the cloned code is older than it. Notebook and
  code have to be pushed together.
- **Watch:** target age 12 now gets the child negatives (no "adult,
  mature"). FMSD-101-D at 12 looks about 16 both before and after, so this
  didn't make it worse, but the face model's guess went up from 14 to 23.

#### Also seen (no fix needed)
- **The variants look almost the same at a given gap:** same seed, same
  prompt. The face-lock difference shows up in the scores more than to the
  eye. Phase 4's four outputs vary the scenario and seed, so they will look
  different.
- **The 14- and 20-year faces look much alike:** once the face is adult,
  6 more years changes little. That's expected.
- **Some outputs have glowing red ears** (studio backlight). That's
  cosmetic; "rim light" can go in the negative prompt if it bothers us.

### Phase 3 run 2 findings (run `20261213-115855`, T4)

All 7 checks passed. Then we looked properly, and two real problems (U, V) turned up on top of T.

#### T. FMSD-101-D's "12-year-old" looks about 18 ⚠️ open (probably the input age)
- **What:** asked for ages 12, 18, 24 and 30, all four look like the same
  young woman around 18–25. The others age much better (but see U).
- **Likely cause:** the current age, not the model. We set it to 10 by eye,
  but the input photo is tiny and blurry and the face already looks
  teen-or-older. If the real age is ~15, then "12" is asking the model to
  make her *younger*, and the face lock (high, because the gap is short)
  holds the older face.
- **Next:** look at the full family photo in `TSKinFace_source/` (not the
  64×64 crop) and re-set the age.
  If it really is ~10, then it's a real miss and the age-band negatives
  need a look for 10–12.

#### U. Faces look off at full size 🟡 fix in code, to confirm in run 2b
- **What:** the first review used the 256 px contact sheets, where it all
  looked fine. Opened at full size:
  - FMSD-146-S: "4" looks 1–2, "10" looks about 6 (ours *and* fixed 0.6)
  - the input photo's expression shows up at every age (a toddler's scowl
    on a teen and a grown man; FMD-132-D's frown; FMD-146-D's grin)
  - FMD-49-D at 10: patchy, half-bald hairline, toddler cheeks with adult
    eyes and smile lines, in both variants
  - glassy, over-dark "doll" eyes; moody orange lighting; 2 black-and-white faces
- **Causes:**
  1. TSKinFace crops are **64×64**: the face embedding has almost no
     detail, so SDXL invents eyes, skin and teeth.
  2. FaceID copies **expression** along with identity, and the prompt's
     "neutral expression" loses to it.
  3. Toddler **face structure** + an older age prompt = mixed-age faces
     (bug S, reduced but not gone).
  4. **One seed per face**, shared across variants: one bad draw is copied
     into every row.
  5. Nothing checks **quality**: ArcFace says "same person" and that's it.
- **Fix (13 Dec):**
  - Negative prompt adds "frowning, scowling, crying, patchy hair, bald
    patch, glassy eyes, monochrome". To stay within 77 tokens it drops words
    SDXL never needed: glamour, jewelry, hat, sunglasses, busy background,
    cut off forehead, looking away, low quality. The teen negative is 75
    tokens, same as before.
  - `colour_saturation()` + a `monochrome` flag on every scored face.
  - Run 2b: two seeds for ours, 384 px sheets, UTKFace kids (200×200, a
    better input than 64×64), a same-seed redo of 146-S and 49-D, and a
    full-size look at every face.
- **Lesson:** a thumbnail grid is fine for "did it age", not for "does it
  look right". Full-size review is now part of "done".

#### V. Every run 2 family was East Asian ✅ covered by run 2b (with limits)
- **What:** all 10 families (run 1's random draw from the 44 with young
  kids) are East Asian. TSKinFace is about two-thirds Asian and has **no
  ethnicity labels**, and nobody checked the draw.
- **Why it matters:** whitewashing (N) was the bug ethnicity handling was
  built for, and it showed on long gaps. Run 2's "ethnicity kept 17/17"
  only covers East Asian faces, so N is not shown fixed for anyone else.
- **Fix:** run 2b. The CLIP check (94% on real adults) reads every
  TSKinFace parent; families where both parents read white, Black or South
  Asian go on a sheet, and the final pick is by eye. Plus UTKFace kids
  aged 2–6 with real ethnicity and age labels. Checks are per ethnicity now.
- **Limit:** the CLIP check was tested on 200×200 UTKFace photos, not
  64×64 crops, so on TSKinFace it's only a shortlist.
- **What the pick stage found (13 Dec):** among families with a young-ish
  child, both parents read **white in 15, Black in 2, South Asian in 0**.
  All 17 looked right by eye. So TSKinFace barely covers Black families and
  doesn't cover South Asian ones at all: **South Asian is tested without
  parents only** (UTKFace), and Black with parents on just 2 families.
- **Picked:** TSKinFace FMD-182-D (white girl, 2), FMSD-209-D (white girl,
  3), FMS-51-S (white boy, 5), FMD-203-D (Black girl, 2), FMSD-191-S (Black
  boy, 7); UTKFace 2 white, 2 Black, 3 South Asian kids aged 2–6. 124 faces.
- **Judgement call:** FMD-203-D's daughter is lighter-skinned than her
  parents. We state "Black", as the family likely would; if outputs come
  out darker than her, that's the prompt, not drift.
- **Result (run 2b, 13 Dec):** no whitewashing. All 41 adult outputs the
  CLIP check could judge kept the asked ethnicity (15 Black, 8 South Asian,
  16 white, 2 East Asian; 2 white ones too unsure to call), and all looked
  right by eye. Identity kept in 123/124. FMD-203-D came out at her own
  skin tone, not darker. **Limits:** 5 families with parents (none South
  Asian), 7 UTKFace kids, adults only for the automatic check. And see X:
  some faces drift *darker* than the child, which this check can't see.

### Phase 3 run 2b findings (run `20261213-155713`, T4, 124 faces)

All 12 checks passed. Every face reviewed on the 384 px sheets, worst ones
at full size. What the review found:

#### U (follow-up). The new negatives work ✅
- Same-seed redo of run 2's worst two: FMSD-146-S's scowl is gone (neutral
  face at every age), the doll eyes are gone; FMD-49-D's bald patch is gone
  and her "10" now looks 9–10. FMSD-146-S's "10" still looks about 7–8.
- One side effect: dropping "hat" from the negatives let a UTKFace girl's
  knitted hat carry over into her age-6 face (both seeds). See Z.

#### W. A vertical seam down the middle of some faces ✅ fixed, confirmed on a T4
- **What:** a straight light/dark line splitting the face (and background)
  down the centre, in maybe 1 in 10 faces (FMD-182-D, FMD-203-D, a UTKFace
  boy), in both seeds. Run 2's thumbnails hid it.
- **Cause:** tiled VAE decoding. On a T4 the image is decoded in tiles to
  save memory, and each tile's colours are normalised separately, so the
  tiles don't quite match at the join, which for a 1024 px image is the
  centre.
- **Fix:** `decode_latents()` decodes the whole image at once; only if the
  GPU runs out of memory does it retry with tiles (and counts how often).
  An L4 never tiled. Test with fake objects; real check on the next GPU run.
- **Confirmed (fix-check run, 13 Dec):** 0 of 33 faces needed tiles on a
  T4, so no seam is possible. Whole decoding fit in memory after all, and
  it was faster: 31.3 s a face vs 36.5 s in run 2b.

#### X. Some faces come out darker-skinned than the child ⚠️ open: tone first helps one child a little
- **What:** all 3 South Asian UTKFace kids and the Black boy FMSD-191-S
  aged into noticeably darker skin than their input photo, with heavier
  brows. Some dark skin also looks orange-red and plasticky, or ashy grey.
  The opposite of whitewashing, and the same root: the prompt's ethnicity
  word pulls toward SDXL's *average* face for that word.
- **Why the checks missed it:** "ethnicity kept" only asks *which group*;
  it can't see a shift *within* a group.
- **Fix ideas:** measure skin tone directly (the ITA° angle on cheek
  pixels, input vs output) as a new check; try a softer prompt (drop the
  ethnicity word when the child's photo is clear and trusted, keep it for
  long gaps where whitewashing showed up); a photorealistic SDXL fine-tune
  may render dark skin better.
- **Done so far: we can now see it.** `skin_ita()` measures skin tone as
  ITA°, the standard dermatology number (from the CIELAB lightness and
  yellowness of the skin; higher = lighter). It reads only the cheek/nose
  band of the face box, so hair, brows and hats don't count, and ignores
  shadows and shine. `score_generated(..., child_ita=)` adds `skin_ita`,
  `ita_shift` (output minus child) and `skin_shift` ("darker"/"lighter"
  past 15°, about one skin-tone band). It catches both directions, so a
  lighter shift (whitewashing of tone) gets flagged too. To get the
  child's number, the face encoder now reports where it found the face
  (`FaceResult.bbox`, mapped back through the padding ladder).
- **Fix-check run (13 Dec): the skin-tone number vs our eyes. It doesn't
  work against the child's photo.** No limit from 5° to 30° matched the
  cases we called darker by eye. At 15° it caught 3 of 4 but also flagged
  4 that looked fine. The reason: the *input photos* are lit every which
  way. FMD-182-D (a white toddler in a dim 64 px crop) reads 17°, which is
  "tan", and a UTKFace Black girl's photo reads −52°. The outputs are all
  studio-lit, so output minus photo mostly measures the photo's lighting.
  `skin_shift` stays in the scores as a hint only, not as a check.
- **What the numbers did show, clearly:** the output's skin tone is set by
  the *ethnicity word*, not by the child. Every white output sits near 50°
  (spread ±7) whatever the child's photo, South Asian near 21°, Black near
  −11°. That's bug X: SDXL draws its average skin for the word. FMSD-191-S
  even gets darker with every gap (−16° at +2 → −27° at +20).
- **Tried: dropping the ethnicity word** for the 3 South Asian kids and
  FMSD-191-S. Skin moved closer to the child (13° off on average vs 27°),
  but the South Asian kids' adult faces read as *East Asian* in 4 of 6
  judged, and one boy went 31° lighter. That's run 1's whitewashing (N)
  coming back, so **no**: the word stays.
- **By eye (FMSD-191-S's sheet):** the row without the word looks *most*
  like him. He's a light-skinned boy, and "Black" pulled him to SDXL's
  average dark skin, darker at every gap. The checker still read the
  no-word adults as Black. So dropping the word failed for the South Asian
  kids but worked for him.
- **Part of this is ours:** we picked "Black" by eye. One word can't hold
  a light-skinned Black or mixed child. A fairer input: let the family
  *state* a skin tone too (e.g. "light brown skin"), as one more context
  field next to ethnicity. It's stated, not guessed from the photo, which
  fits the rule that demographics never come from the child's photo.
- **Built for fix-check 2:** `generate(..., ethnicity_weight=0.5)` blends
  the SDXL text encoding with and without the word (`blend_prompt_embeds`),
  and `Context.skin_tone` (stated: fair / light / light brown / medium brown
  / dark brown / deep brown) adds "with light brown skin" to the prompt.
  Prompt only, not in the context vector yet. `mvp/phase3_fixcheck2.ipynb`
  tries blend, tone, and both. The fair skin number there compares outputs
  with each other: does skin drift darker from +8 to +20?
- **Next idea (original note):** a middle setting. Encode the prompt with and without the
  word and blend the two (e.g. 50/50), so the word pulls less hard. And
  judge skin by eye on the sheets, not with the number against the photo.
  A fairer number would compare outputs *to each other* (all lit the same),
  e.g. "skin shouldn't drift darker as the gap grows".
- **Fix-check 2 (17 Dec, T4, 36 faces for X): the stated skin tone wins.**

  | Variant | Ethnicity kept | Skin drift +8 → +20 | By eye |
  |---|---|---|---|
  | before (fix-check 1) | 6 of 6 | −5.4° (darker with age) | darker than the child, darker every gap |
  | no ethnicity word (fix-check 1) | 2 of 6 | +12.0° | South Asian adults read East Asian |
  | blend 0.5 | 2 of 5 | −6.8° | whitewashed; one girl's faces came out nearly black and white |
  | **stated skin tone** | **6 of 6** | **+4.9°** | **keeps the look, stops the darkening** |
  | blend 0.5 + skin tone | 3 of 6 | +8.9° | East Asian again at adult ages |

  All 36 are still the same person. The blend is out: halving the word
  brings back whitewashing (N), and on the South Asian girl it drained the
  colour (bug AH). The stated tone keeps the word, so ethnicity holds, and
  the extra "with light brown skin" stops the drift darker with age.
- **What it doesn't fix yet:** the base tone. By eye the outputs are still
  a shade darker and warmer than these light-skinned kids, at every age.
  All four were run as "light brown" (the default; nobody set it by eye),
  and for FMSD-191-S and the South Asian girl "light" would likely be
  closer. The tone has to come from the family, and the app doesn't ask
  for it yet.
- **Done (18 Dec):** the app has "Skin tone (as the family describes it)"
  next to ethnicity: optional, never guessed from the photo, said in the
  prompt as "with light skin". It goes into the summary JSON and (hashed)
  the audit log. The list lives in `core.SKIN_TONES`, shared with
  `generate.py`. 3 tests.
- **Still to check:** re-run the four cases with the tone picked by eye
  (e.g. "light" for FMSD-191-S) to see whether the base tone then matches.

#### Y. The growth easing switched off at 18 🟡 adult negative on by default; adults and teens still a bit young
- **What:** two kids looked years too young as adults: FMSD-191-S at "21"
  looked 14–18, the UTKFace white girl at "18" looked 10–12.
- **Cause:** bug S's growth easing of the FaceID strength only applied to
  targets *under* 18. At 18 it switched off and the lock jumped back up:
  a 4-year-old got 0.30 at a 14-year gap and 0.47 at 18. Exactly those
  cells looked too young.
- **Fix:** `faceid_scale_for()` no longer switches off; growth stops at
  18, so the easing just stays at its age-18 value. A test checks it never
  goes back up as the gap grows.
- **Risk:** adult faces of toddlers now get a looser identity hold.
  FMD-49-D's "22" was already near the "lost" line (0.19 vs 0.17), so the
  next run must check identity at adult targets.
- **Confirmed (fix-check run, same seed):** FaceID is lower at every adult
  target (FMSD-191-S "21": 0.50 → 0.39; the UTKFace girl's "18": 0.47 →
  0.32), and all 12 faces are still the same person. FMD-49-D's "22" is
  actually a bit further from the line now (0.23). Under-18 cells changed
  slightly too, only because "hat" is back in the negatives.
- **But by eye it's only half fixed.** The UTKFace girl's "18" went from
  looking 8–9 to 10–11, and her "24" from ~15 to ~17. FMSD-191-S's "21"
  still looks 15–16. FMD-182-D ages fine.
- **Why:** the numbers say it too. Her "24" is 0.47 like the child, where
  real people 20 years on are about 0.18. The face is *over-held*: FaceID is
  already at its floor (0.30), and the toddler's round cheeks and big eyes
  carry through. Nothing in the prompt says "not a child" for adult
  targets, because the age-band negatives (M, S) stop at 17.
- **Next to try:** adult-only negatives ("child, teenager, baby face, chubby
  cheeks"; adults have token room), and/or dropping the structure adapter
  (the toddler-crop proportions) at adult targets. Only lower FaceID's floor
  if those aren't enough: FMD-49-D is 0.23, close to the "lost" line.
- **Built for fix-check 2:** `ADULT_NEGATIVE` (opt-in via
  `negative_prompt_for(age, adult_negative=True)` or `generate(...,
  negative_prompt=)`), and `structure_scale=0.0` turns the structure adapter
  off. `mvp/phase3_fixcheck2.ipynb` tries both at adult ages.
- **Fix-check 2 (17 Dec, T4, 12 adult faces):** the adult negative helps,
  mostly by eye. The UTKFace girl's "18" went from looking ~14 to a real
  18–20, her "24" from ~18 to early 20s. FMSD-191-S's "27" looks a few
  years older. FMD-49-D and FMD-182-D were already fine and stay fine.
  The numbers move less: like-the-child drops by 0.00–0.09 (e.g. 0.45 →
  0.43 at 20 years), still far above real life's ~0.18 for most cases.
  So the face is still over-held; the negative just stops it reading as a
  child.
- **Dropping the structure adapter added nothing:** same faces, same
  numbers within 0.02. It stays on.
- **One "lost":** FMD-49-D's "22" with the adult negative is 0.158, just
  under the line, where real people 20 years on are 0.177. By eye it's the
  same young woman. That's the honest number for a 2-year-old aged 20
  years, not a failure.
- **Fix:** `negative_prompt_for()` now adds the adult negative for 18+ by
  default (`adult_negative=False` turns it off). Tests updated.
- **Still open:** FMSD-191-S's "21" still looks 17–18. A lower FaceID floor
  for very long gaps is the next lever, but it would push FMD-49-D further
  under the line, so it's a trade-off, not a free fix.

#### Z. Smaller things
- **One safety-filter false alarm:** FMSD-209-D's "17" (a plain portrait)
  came back black. 1 in 124. It also tripped the black-and-white flag,
  which is why that showed 0.8%; real black-and-white faces: 0.
- **Hat carried over** from a UTKFace input (see U). ✅ "hat" is back in
  the negatives; the teen negative is now exactly CLIP's 77 tokens, so the
  next word in needs one out.
- **Fixed 0.6 got stuck young again in 3 of 5 families** (FMD-182-D,
  FMSD-209-D, FMD-203-D: "16–17" looking 10–13). Across runs 2 and 2b
  that's 6 of 15 families; ours only where bug Y switched the easing off.
- **Seeds agree:** seed 0 and seed 1 give the same age and look, and the
  glitches (seam, hat) show up in both. So they're the method, not bad luck.

#### Also seen in run 2 (no fix needed)
- **Fixed 0.6 gets stuck young in 3/10 families** (132-D, 169-S, 146-S):
  15–16-year-olds that look 9–10. Not a bug in our method; it's the
  evidence *for* it. The attention-set face lock never got stuck.
- **Outputs stay closer to the child than real life** at 20 years (0.34
  vs the real curve's 0.18). Conservative on purpose for now; worth
  revisiting in Phase 6 against FG-NET's real later photos.
- **The age guesser still reads kids as years older** (~10 for 5–6-year-olds),
  same false alarm as the bug S re-test. Ages were judged by eye.
- **Two black-and-white faces** (both in the "no parents" row). Now
  flagged automatically and in the negative prompt (U).

---

### Phase 5: first real demo on Colab (14 Dec 2026)

#### AA. Scores showed, images didn't ✅ worked around
- **What:** the app ran a case, the scores and verdicts appeared, but all
  four images were broken icons.
- **Why:** the app was shown inside the notebook, and Colab's in-page proxy
  doesn't serve Gradio's image files. The generation itself was fine.
- **Fix:** the notebook always opens a `gradio.live` link with a password.
  Images load there.

#### AB. `CUBLAS failure 3: the resource allocation failed` ✅
- **What:** re-running "load the models" crashed.
- **Why:** SDXL was already on the GPU; the cell tried to load a second copy
  on top. It's GPU out-of-memory with a scarier name.
- **Fix:** the cell only loads if `bk` doesn't exist yet. The working models
  survive a failed re-run, so the app can still be started.

#### AC. `Cannot find empty port in range: 7860-7860` ✅
- **Why:** the first (inline) app was still running on that port.
- **Fix:** the launch cell calls `gr.close_all()` first.

#### AD. "Incorrect credentials" on the password link ✅
- **Why:** most likely the hidden password prompt caught a typo or stray
  characters; nobody can see what was typed.
- **Fix:** the password is generated (`secrets.token_urlsafe`) and printed,
  so it's copied, not retyped. It dies with the cell; clear the output
  before saving the notebook.

#### AE. Keeping the models on Drive broke the app start ✅ reverted (14 Dec)
- **What:** to skip re-downloading models on every new runtime, the app
  notebook pointed Hugging Face's cache at Google Drive (commit fcb62ec).
  On the first run, the files downloaded, then SDXL failed to load:
  `SafetensorError: Error while deserializing header: header too large`.
- **Why:** that error means the file being read looked corrupt. Big model
  files written to and read straight off the Drive mount aren't reliable
  (Drive syncs in the background, so a file can be read before it's fully
  there).
- **The bigger finding:** the download was never the slow part. The same log
  shows Hugging Face at about 100–140 MB/s: SDXL's 6.94 GB in 57 s, CLIP-H's
  3.94 GB in about 30 s. Caching would have saved about 2 minutes, for
  10 GB of Drive and this risk.
- **Fix:** reverted. Models download to the runtime's own disk again.
- **Lesson:** measure where the time goes before optimising it. The setup
  minutes are mostly package install and loading onto the GPU, not the
  download.

#### AF. A negative seed would crash the app mid-demo ✅ fixed before it happened
- **What:** the seed box took any number. NumPy refuses negative seeds
  (`ValueError: expected non-negative integer`), and numbers past about 9
  quadrillion get silently rounded by the browser, so two different seeds
  could become the same one.
- **Fix:** `app.validate_seed`: blank means 0, otherwise a whole number from
  0 to 999,999, with a plain message for anything else. The box itself has
  the same limits. Bigger seeds aren't "more random": every seed picks an
  equally random set of four faces, so small ones lose nothing and are easy
  to read out and retype. 13 tests.

#### AG. Fix-check 2 stopped at its test step: Gradio 6 ✅ fixed (18 Dec)
- **What:** the notebook runs the whole test suite before using the GPU.
  3 of 208 tests failed: `Image.__init__() got an unexpected keyword argument
  'show_download_button'`.
- **Why:** the fix-check notebook doesn't install Gradio, so it used Colab's
  preinstalled **Gradio 6**. Gradio 6 replaced `show_download_button` /
  `show_share_button` with a `buttons=[...]` list, and moved `css`/`theme`
  from `gr.Blocks` to `launch()`. The guardrails code (Phase 7) had used the
  old names. The app notebook pins Gradio below 6, so the demo never hit it.
- **Fix:** `app.py` checks the Gradio version: Gradio 6 gets
  `buttons=["fullscreen"]` (still no download or share on single outputs)
  and the look passed at launch; Gradio 5 keeps the old settings. The
  guardrail test checks whichever applies.
- **Checked:** Gradio 5 locally (208 pass). Gradio 6 needs Python 3.10+, which
  this laptop doesn't have, so it was checked against Gradio 6.33's source;
  the real check is the notebook's test step on Colab.
- **Lesson:** a notebook that doesn't pin a library gets whatever Colab
  ships that week.

#### AH. The black-and-white check missed a nearly grey face ✅ fixed (18 Dec), to confirm on a GPU
- **What:** in fix-check 2, "blend 0.5" turned the South Asian girl's three
  faces almost black and white (grey skin, grey hair). `monochrome` said
  False for all three.
- **Why:** `colour_saturation()` averages the *whole* image. The warm brown
  studio background kept the average at 0.11–0.17, above the 0.08 limit,
  while the face itself was grey.
- **Fix idea:** measure saturation on the face box only (the same cheek band
  the skin-tone check already reads).
- **Phase 4 (18 Dec): now worth fixing.** It happened with default settings:
  the UTK South Asian girl, precocious puberty, seed 0 came out nearly grey
  and wasn't flagged. 1 face in 68.
- **Demo rehearsal (18 Dec): seen in the app.** FG-NET girl, black-and-white
  photo at 5, target 20: scenario 4 came out fully grey and Warnings said
  "None". This one has a second cause: the *input* was black and white, and
  the structure branch (the CLIP face crop) carries that look across, even
  with "monochrome" in the negative.
- **Fix (18 Dec), three parts:**
  - **Face-only check.** `core.face_saturation()` reads the middle of the
    face box. An output now counts as black and white if the whole image is
    under 0.08 *or* the face is under 0.05 (`FACE_MONOCHROME_SATURATION`).
    Set from real photos: on all 1002 FG-NET photos, 187 scans have a face
    saturation of exactly 0 and the palest colour face is 0.07, with nothing
    in between. UTKFace (400 sampled): 6 grey, colour from 0.13 up.
  - **Black-and-white inputs.** The app checks the child's photo
    (`core.is_greyscale_photo`, under 0.03). If it's grey, the prompt starts
    "full colour …", says "natural skin colour and texture", and the
    negative gets "sepia" in place of "rim light" (so the teen negative
    stays at exactly 77 tokens, checked with the real CLIP tokenizer). A
    note says so under Warnings.
  - **Warnings.** Every output that comes out black and white now gets its
    own line ("came out black and white. Try another seed.").
- **Still open:** sepia. A sepia face *has* colour (brown), so a saturation
  check can't tell it from pale real skin. That stays an eye check. Whether
  the colour prompt actually stops grey faces needs a GPU run; the next demo
  rehearsal with the same girl will show it.

#### AI. A Phase 4 check passed by reading its own inputs ✅ fixed (18 Dec)
- **What:** "B: appearance age follows the condition" passed, but it compared
  the target ages we *asked* for (current age + gap × modifier), which follow
  the condition by construction. It could never fail.
- **Fix:** renamed it to say it checks the wiring only, with a note that how
  old the face *looks* is judged by eye on the sheets. By eye, the
  differences were barely visible (see `understanding_the_results.md`).
- **Lesson:** a check has to read the output, not the setting.

#### Phase 4 findings on X and Y (18 Dec)
- **X:** for FMSD-191-S (light-skinned, mixed-looking boy), stating "light"
  didn't lighten anything: dark brown at +8, darker at +20 (−11° vs +8°).
  The word "Black" wins over "light skin". For the South Asian kids, "light"
  vs "light brown" changed almost nothing; they all come out darker and more
  orange than their photo.
- **Change (18 Dec, not tested on a GPU yet):** the tone now goes *before*
  the ethnicity word, as an adjective: "a 14-year-old light-skinned Black
  teenage boy" instead of "a 14-year-old Black teenage boy with light skin".
  CLIP weighs earlier words more and reads the adjective as part of who the
  person is. The longest prompt is 54 of CLIP's 77 tokens (checked with the
  real tokenizer).
- **Phase 6, part S (18 Dec):** 4.3° lighter on average at the same seed,
  but nearly all of it is FMSD-191-S (+12° at +8, +17° at +20, visibly a
  bit lighter as an adult). The South Asian kids moved ±3°, and skin still
  darkens with age (−6.1°). A small step. Next: weight the tone word
  (prompt weighting, e.g. the Compel library), or correct the skin colour
  toward the child's after generation.
- **Y:** it's not only adults. FMSD-191-S at a target of 15 looks 10–11 (all
  six faces) and at 19 two of four look about 13. FMD-49-D goes the other
  way: a target of 14 looks 18–25. So the age in the prompt is only loosely
  followed, in both directions.

#### AJ. FG-NET gender read off old adult photos was wrong for 4 of 7 women ⚠️ open
- **What:** Phase 6 needed each person's gender (FG-NET has no labels), so
  it took the face model's guess from the *adult* photo. FGNET-010, 021,
  030 and 077 are women but were read as male, so "ours" and "fixed" drew
  boys for them. "No stated gender" won on exactly those four.
- **Why:** the guess is unreliable on old, low-quality scans (grain, colour
  casts, black and white).
- **Fix:** set gender by eye for the FG-NET people in the notebook config,
  as we did for ages in run 2. Results with the 4 left out are in
  `understanding_the_results.md`.

#### AK. With no ethnicity stated, outputs drift East Asian 🟡 the app now warns
- **What:** FG-NET's people mostly look Mediterranean. With ethnicity
  "unknown", 15 of 70 judged adult outputs read East Asian, and by eye
  FGNET-021, 030, 033, 060 and 073 look East Asian or mixed.
- **Why (likely):** without an ethnicity word, SDXL and the FaceID adapter
  fall back on their own defaults, and the identity signal is weak at our
  looser face lock.
- **Fix ideas:** a stronger lock (see Phase 6), or in the app, ask for
  ethnicity if the family knows it and say what happens if left blank.
- **Demo rehearsal (18 Dec): seen in the app.** Same FG-NET girl, ethnicity
  "unknown": scenario 3 came out East Asian. The hint under the dropdown
  even said "'unknown' is fine", which our own Phase 6 numbers say isn't.
- **Done (18 Dec):** the hint now says to set it if the family knows it, and
  that blank can make faces drift. Leaving it blank adds a warning with the
  results. We still never guess it from the child's photo. **Not fixed:**
  the drift itself when nobody knows the ethnicity; a stronger lock is out
  (it stops the face ageing, AM).

#### AL. Our attention loosens the face lock in the wrong way ✅ fixed (easing off), to confirm in the app
- **What:** on FG-NET, a fixed 0.6 lock beat our attention-set lock (about
  0.51) in 19 of 20 people for likeness to the real later photo.
- **Why:** the attention was calibrated so the generated face changes by as
  much as real faces do over the gap (the FG-NET same-person curve). SDXL
  spends that room on a generic change, not the person's actual change.
- **Fix:** calibrate the lock against real later photos instead: sweep the
  strength on half the FG-NET people, pick what matches best, test on the
  other half. Built as `mvp/phase6b_lock_calibration.ipynb` (18 Dec).
- **Phase 6b result:** without the growth easing, the attention's lock
  (about 0.52) scored 0.221 vs 0.203, the same as fixed 0.6, with faces
  that still look their age. Higher locks scored more but stopped ageing
  (AM). **Fix (18 Dec, done):** `FACEID_GROWTH_DECAY = 0`, so the FaceID
  strength is the attention's lock. The old easing stays behind the
  constant, with a test, in case it's wanted again. The app uses it
  automatically. Not yet seen on a GPU in the app itself.

#### AM. ArcFace similarity rewards faces that didn't age ⚠️ open (evaluation)
- **What:** Phase 6b's calibration picked a lock of 0.8 because its faces
  scored closest to the real later photos. By eye they look 9–12 for
  targets of 16–19, copy the child's expression, and often copy the old
  photo's sepia or black-and-white look.
- **Why:** ArcFace is built to recognise the same person, so a near-copy of
  the child, in the same scan style, scores as "close". It doesn't check
  that the face aged. The face model's age guess said about 27 for these,
  so it's no help on generated faces either.
- **Fix:** never pick the lock on similarity alone. Check the age by eye
  (or a small human rating), and keep the lock at or below about 0.6, where
  faces still age. AH's black-and-white check also missed sepia faces
  here (2% flagged, many more by eye).

#### AN. A fresh clone on Python 3.9 couldn't start the app ✅ fixed (19 Dec)
- **What:** testing `set_up.md` as a stranger would (fresh clone, new venv,
  `pip install -r mvp/requirements.txt`), the app died on start with
  `cannot import name 'HfFolder' from 'huggingface_hub'`, and the 3 Gradio
  tests were quietly skipped.
- **Why:** on Python 3.9 pip can only get Gradio 4.44, but it happily pulls
  the newest `huggingface_hub` (1.x, which dropped `HfFolder`) and `pydantic`.
  Our own venv only worked because it had older versions from before.
  `requirements.txt` had the right pins, but as a comment.
- **Fix:** the pins are real lines now, for Python 3.9 only:
  `pydantic<2.11` and `huggingface_hub<1.0`. On a fresh clone: 216 passed,
  3 skipped (the CLIP token checks, which need `transformers`), and the app
  answers on its port.
- **Lesson:** same as finding 0 below. A setup guide is only true once it's
  been run on a machine with nothing on it.

### 0. Colab couldn't clone the repo (exit status 128) ✅
- **What:** the notebook's `git clone` failed on Colab.
- **Debugging:** first we checked the branch really was on GitHub (it was).
  Then we tried cloning with no saved login, and GitHub's API returned
  **404**: the repo is **private**. The Mac only cloned fine because it has
  a GitHub login saved; Colab is a fresh machine with none.
- **Fix:** the notebook now loads the code from your Drive by default
  (`MyDrive/age-progression-data/mvp/`). Optional fallback: clone using a
  read-only `GITHUB_TOKEN` saved in Colab Secrets. The token is never printed
  and is masked out of error messages.
- **Not the fix:** making the repo public. `prior trials/outputs/` contains
  real TSKinFace photos, which can't be posted online.
- **Lesson:** "works on my machine" includes "my machine is logged in". Test
  as a stranger would.

### 1. Pushed Phase 2 before it had run on Colab ⚠️
- **What happened:** we were asked to commit the earlier changes. The Phase 2
  code and notebook got pushed to GitHub too, before anyone had run them on a
  GPU.
- **Why it happened:** the Colab notebook downloads its code from GitHub, so
  pushing looked like a setup step. It wasn't our call to make.
- **Damage:** small. It went to the `mvp-phase1` branch only, and `main` is
  untouched. We decided to leave it there.
- **Lesson:** commit ≠ push. Untested code doesn't go to the remote without
  an explicit yes. Possible fix later: let the notebook load code from Drive,
  so testing never depends on pushing.

### 2. Notebook output could leak dataset photos ✅
- **What:** the "Look at one family" cell in `phase2_embeddings.ipynb`
  displayed real TSKinFace photos, including a child. TSKinFace's terms
  forbid posting any image online, and that includes GitHub.
- **Fix:** the image was stripped from run 1's saved notebook. From run 2
  the cell shows numbers only, so the notebook is safe to push with
  outputs.

### 3. UTKFace zip was 4× bloated ✅
- **What:** the Kaggle zip was 347 MB with 66,976 files for a 23,708-image
  dataset.
- **Debugging:** we listed the folders, then compared the checksum and size
  of every file, not just the names:
  - `UTKFace/` and `utkface_aligned_cropped/UTKFace/` were 100% identical
  - `crop_part1/` (both copies) was a byte-for-byte subset of `UTKFace/`,
    except for one file
- **Fix:** deleted the extra folders inside the zip, which took it to 121 MB
  with the same 23,708 images. The integrity test passes.
- **Lesson:** never dedupe by filename alone. Check the bytes.

### 4. Three UTKFace files have broken names ✅
- **What:** files like `61_3_20170109150557335.jpg.chip.jpg` are missing a
  label field (here, gender). A naive parser would read the race as the
  gender.
- **Fix:** the parser regex requires all three fields, so these 3 files are
  skipped and 23,705 are used. There's a test for it.

### 5. Spurious "overflow / divide by zero in matmul" warnings ✅ (not our bug)
- **What:** the tests printed scary numpy and scikit-learn warnings.
- **Debugging:** we didn't assume the data was bad. We multiplied two plain
  random matrices with nothing to do with our code, and it still warned.
- **Cause:** a known quirk of numpy on macOS (Apple's Accelerate library).
  The numbers come out correct; the warning is a false alarm. Colab runs
  Linux, which doesn't do this.
- **Fix:** none needed. Local test runs can pass `-W ignore::RuntimeWarning`.

### 6. Can't test GPU code on a laptop ⚠️
- **What:** ArcFace and insightface need a GPU setup we don't have locally.
- **Workaround:**
  - all the logic that doesn't need a GPU (parsers, image fixes, caching,
    classifier plumbing) is unit-tested, with 24 tests in total
  - the whole notebook was dry-run against the **real zips** with a fake
    encoder standing in for ArcFace. That caught nothing broken: every cell
    ran and the counts matched (82 / 1,002 for FG-NET, 1,015 for TSKinFace,
    23,705 for UTKFace)
- **Still open:** the real GPU run. Nothing is proven about ArcFace itself
  until it happens.

### 7. TSKinFace photos are too small for the face detector ⚠️ (inherited fix)
- **What:** the crops are 64×64 with no background, and detectors need both
  resolution and context.
- **Fix:** carried over from `prior trials/`: try as-is, then upscale and
  pad, then fall back to embedding the whole image with a "degraded"
  warning. Every face records which path it took.
- **Still open:** we don't know how many faces will need the degraded path
  until the Colab run.

### 8. Conversation got rewound mid-task ✅
- **What:** the chat was rewound, but files on disk aren't rewound with it.
- **Fix:** before doing anything else, we checked `git status` and the
  branch log to see what actually existed. Both Phase 1 commits were intact.
- **Lesson:** after any rewind, trust the disk and git, not memory.

### 9. A hacky global variable in the scenario code ✅
- **What:** the first version of `scenario_conditionings` temporarily
  swapped a module-wide dictionary to inject each scenario's medical
  modifier. It worked, but it was fragile and not thread-safe.
- **Fix:** refactored so `build_conditioning()` and `encode_context()` take
  an explicit `modifier=` argument.

### 10. Phase 1 didn't actually cover the whole patent ✅
- **What:** we went through the claims one by one and found gaps.
  Demographics, medical and time weren't in the conditioning; null detection
  only handled photos; attention only weighed kid vs parents; there was no
  slot for parents' childhood photos; and the planned CLIP encoder is a
  transformer, not the CNN claim 6 describes.
- **Fix:** added a context vector, null detection for non-photo inputs, 4-way
  attention, childhood-photo slots, and ArcFace (a CNN) in Phase 2. Full
  story in `what_we_did_&_why.md`.

### 11. The placeholder embedding size was wrong ✅
- **What:** the first draft assumed 768-number embeddings (CLIP-sized).
  ArcFace, and the IP-Adapter-FaceID face channel, use **512**.
- **Fix:** `EMB_DIM = 512`, and `null_detect` now rejects the wrong size
  instead of silently accepting it.

### 12. Moving files broke things around them ⚠️
- **What:** moving everything into `prior trials/` would have:
  - broken the `.gitignore` rule that tracks old run outputs
  - broken the README's links to `progress.txt` and other moved files
- **Fix:** updated the `.gitignore` path, and kept `LICENSE` and
  `.gitignore` at the root, because a license only covers the repo from the
  top level and a nested `.gitignore` stops applying repo-wide.
- **Still open:** the README links. We were told to leave the README alone.

### 13. Dataset links rotting everywhere ⚠️
- **FG-NET:** the original site is gone. We found the yanweifu.github.io zip
  plus mirrors (HyperAI, TIB).
- **UTKFace:** the official download link is dead, so we used Kaggle (Hugging
  Face also works).
- **AgeDB:** password-protected; you have to email the author.
- **ITWCC:** no public access found at all.
- **KinFaceW:** the site is down; only the Wayback Machine has the files.
- **Lesson:** record every working link in `dataset.md` the moment we find
  it.

### 14. Local machine was missing tools ✅
- **What:** no `pdftotext` or `pdftoppm` (for the PDFs), no `python-pptx`
  (for the figures), no numpy, pytest, opencv or scikit-learn.
- **Fix:** read the `.doc`/`.docx` files with macOS's built-in `textutil`,
  the PDFs with the built-in reader, and the `.pptx` by unzipping it (a pptx
  is a zip of XML and images). Python packages went into a throwaway virtual
  environment, so nothing was installed system-wide.

### 15. Patent paperwork inconsistencies (spotted, not ours to fix) 🔓
Found while reading the filing, before any code. These are worth raising with
the patent agent if there's ever an amendment:
- The drawings say "Total Sheets: 3", but Form 1 declares 4 drawing pages.
  The sheet numbers are out of order (Fig 1 = 1, Fig 2 = 1, Fig 3 = 3,
  Fig 4 = 2).
- Fig. 1 labels the probabilistic output module "340, 450", but the
  specification only ever uses "310c, 450". 340 is never defined.
- Fig. 4 shows "parental childhood images" and a heritability feedback arrow
  the text doesn't describe. It also omits null detection and attention
  fusion, which the claims rely on.
- Form 1's scan prints "Mohammad Wazid" without "Dr.", while Form 5 has it.
- Form 1 lists Forms 3, 9 and 28 as attachments, but they weren't in the
  folder we got.
- Claim 1 states robustness to incomplete input only as a result. The actual
  mechanism, null detection, only appears in dependent claim 4.

### 16. Licensing mismatch 🔓
- **What:** the repo is under BUSL 1.1, which allows paid commercial use. But
  every dataset we use, *and* the ArcFace/insightface weights, are
  non-commercial.
- **Impact:** fine for the MVP and patent demo. A commercial product would
  need different data and a different face model.

---

## Inherited from `prior trials/`

Full detail is in `prior trials/progress.txt` and `research.txt`. These are
the headlines, kept here because the MVP is designed around several of them.

| # | Problem | Status | How the MVP handles it |
|---|---|---|---|
| P1 | `runwayml/stable-diffusion-v1-5` removed from Hugging Face | ✅ | Use `stable-diffusion-v1-5/stable-diffusion-v1-5` in Phase 3 |
| P2 | onnxruntime wouldn't use the GPU on the DGX (Blackwell) | ⚠️ | Colab's T4 is supported, so this shouldn't recur. The notebook prints the provider in use and warns if it's CPU |
| P3 | Faces came out distorted: wrong scheduler, no IP-Adapter scale, **3D vs 4D embedding shape** (accepted silently) | ✅ | Phase 3 must use DDIM, set the scale, and shape embeddings as `(2, 1, 1, 512)` |
| P4 | Output wasn't auditable (which inputs made which face?) | ✅ | `Conditioning` carries presence + reasons + warnings for every output |
| P5 | "No photo given" vs "photo given but no face found" looked identical | ✅ | Separate reasons: `not provided` / `invalid`, and detection paths `none` / `precropped` |
| P6 | Every run overwrote the last one | ✅ | Phase 2 caches to Drive; Phase 3 will use timestamped outputs |
| P7 | Prompt produced glamour/fashion portraits | ✅ | Phase 3 prompt is plain, frontal and neutral |
| P8 | 64×64 TSKinFace crops defeated detection | ✅ | Upscale + pad fallback, in `faces.py` |
| P9 | "Passport-style" in the prompt rendered actual passports; prompt went past CLIP's 77-token limit | ✅ | No document nouns in prompts, plus a token-budget check (Phase 3) |
| P10 | **One wrong ethnicity word beat three real photos** | ⚠️ | Ethnicity defaults to "unknown", and a contradiction warning was added (Phase 1 + 2) |
| P11 | **The age gap did nothing:** fusion layer zero-initialised, so the system didn't actually age anyone | ⚠️ | The context's attention weight now sets identity strength, so a bigger gap gives a looser face lock. Tested in logic; not yet shown on real images |
| P12 | Dataset downloads: dead links, Drive quota, broken RAR codec, `gdown --id` removed, `datasets` library import bug | ⚠️ | Pinned working links in `dataset.md`; the MVP only needs 3 datasets |
| P13 | Benchmark numbers in the patent draft were *projected*, not measured | 🔓 | Don't quote any accuracy until the FG-NET eval runs |
