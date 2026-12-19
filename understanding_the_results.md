# Understanding the results

What every number we've produced actually means, in plain words. If you're
about to present this at uni, answer an examiner, or you just opened a
results file and went "ok but is 0.169 good?", this is the doc.

**How it's organised:**
- **Part 0** is the vocabulary. Read it once; everything else leans on it.
- Then one part per phase, in the order we ran things.
- Each result follows the same pattern: **the question → how we measured it →
  the number → what it means → the catch.**
- It grows with the project. Phases that haven't happened yet are listed at
  the end as placeholders.

**Companion docs:** [`what_we_did_&_why.md`](what_we_did_&_why.md) (the
story and the decisions), [`dataset.md`](dataset.md) (the data),
[`bug_debug.md`](bug_debug.md) (what broke).

**Where the raw numbers live:** `mvp/results/phase 2/`. Files starting
`run1_` are the first Colab run, `run2_` the second (see
[the file guide](#file-guide) at the bottom).

---

## Part 0: the vocabulary

**Embedding.** ArcFace turns a face photo into a list of 512 numbers. Faces
that look alike get similar lists. Everything the system does with faces, it
does with these lists, not the pixels. Think of it as the face's fingerprint.

**Cosine similarity (or just "similarity").** How alike two embeddings are,
from −1 to 1. 1 = identical, 0 = unrelated, around 0.05 = two random
strangers. For ArcFace, two photos of the same adult taken on the same day
usually score 0.6–0.8.

**Mean and std (standard deviation).** The mean is the average. The std is
how spread out the values are around it: std 0.01 means "basically all the
same", std 0.1 means "they genuinely vary". We use std to check whether
something actually changes between families.

**AUC.** Take one pair that *should* match (same person, or child + own
parent) and one that shouldn't (strangers). AUC is the chance the matching
pair scores higher. 0.5 = coin flip, the system can't tell. 1.0 = perfect.
Rough guide: 0.7 decent, 0.8 good, 0.9+ excellent.

**Correlation (corr).** Whether two things move together, from −1 to 1.
+1 = one goes up, the other goes up, perfectly. −1 = one goes up, the other
goes down, perfectly. 0 = no relationship. Past ±0.8 is a strong link.

**Heritability weights.** How much each parent's face counts toward the
"family look", always adding up to 1. Mother 0.7 / father 0.3 means the kid
looks more like mum. A missing parent gets 0. (Patent module 430, claim 8.)

**Attention.** How much the final face blend trusts each source: the child's
own photo, the parents, the parents' childhood photos, and "context" (age,
medical info). The shares add up to 1. (Patent module 420, claims 1 and 7.)

**Face lock (`ip_adapter_scale`).** In Phase 3, how tightly the image
generator sticks to the input face, from 0.35 (loose, lots of change
allowed) to 0.8 (tight, stays close to the photo). It's set from the
attention: the more weight context gets, the looser the lock, so the face
is free to age.

**Calibration.** Replacing guessed constants with numbers we measured. For
example, "how similar is a kid to their parent?" was a guess in Phase 1; now
it's 0.169, measured on 300 real families.

**Coverage and error (for the warning guard).** If the guard only speaks
when it's confident, two things trade off:
- *coverage* = what share of faces it's willing to make a guess on
- *error* = how often those guesses are wrong

A higher confidence bar means less coverage but fewer mistakes.

**Cut-off (threshold).** The confidence bar itself. "Cut-off 0.8" = the guard
only gives an answer when it's at least 80% sure.

**Age bands.** We split ages into 0–5, 6–11, 12–17 and 18+ (in the files:
`0-6`, `6-12`, `12-18`, `18-200`, where the second number is "up to, not
including"). Face models often behave very differently on kids, so we check
each band separately.

---

## Part 1: Phase 1 (the logic, no real faces yet)

Phase 1 built the patent's logic in plain code (`mvp/core.py`) and tested it
with random vectors standing in for faces. There are no "results" in the
data sense, just tests that prove the rules behave:

| The rule | What the test proves |
|---|---|
| Missing photos become zeros (module 300) | A missing parent never sneaks into the blend |
| Medical conditions change biological age (310a) | Growth-hormone deficiency ages slower, precocious puberty faster |
| Bigger age gap → looser face lock | The fix for prior-trials Problem 11, where the gap did nothing |
| Typed demographics can't override photos | The fix for prior-trials Problem 10 |
| Four probabilistic scenarios (450) | Scenario 0 is the main guess; the other three are believable variations |

**The catch:** random vectors aren't faces. Phase 2 is where the logic met
real photos. That's also where we found the constants we'd guessed were
off (see Part 3).

---

## Part 2: Phase 2, run 1 (first real faces)

First GPU run, 9 Dec 2026. Files: `run1_*`.

### 2.1 Does ArcFace recognise the same person across ages? (FG-NET)

- **Question:** the whole system relies on the face fingerprint. Does it
  still work on children, and across years?
- **How:** FG-NET has 82 people photographed from childhood to adulthood
  (1,002 photos). We compare same-person pairs against different-person
  pairs.
- **Numbers (same in run 2):**

| | Same person | Different people | AUC |
|---|---|---|---|
| All ages | 0.475 | 0.045 | **0.983** |
| Only ages 0–17 | 0.446 | 0.065 | **0.970** |

- **Means:** ArcFace tells "same person" from "someone else" right about 97–98%
  of the time, even using only childhood photos. The fingerprint is
  trustworthy, which claim 6 relies on.
- **Catch:** FG-NET is small (82 people) and mostly one ethnicity. That's
  enough to show the method works, not to claim it works for everyone.

### 2.2 How fast do people stop looking like themselves?

- **Question:** the patent's core problem. If a kid went missing 10 years
  ago, how much does the old photo still help?
- **How:** same FG-NET people, grouped by how many years apart the two photos
  are.
- **Numbers:**

| Years between photos | Same-person similarity |
|---|---|
| 0–4 | 0.603 |
| 5–9 | 0.502 |
| 10+ | 0.377 |

- **Means:** a face keeps drifting away from its old photo, steadily. After
  10+ years it's at about 60% of its short-gap similarity. That's the
  measured reason the system has to lean on other information (parents, age
  modelling) as the gap grows.
- **Where it's used:** this curve now sets how much the child's photo is
  trusted at any gap (Part 3.3).

### 2.3 Do kids actually look like their parents? (TSKinFace)

- **Question:** the patent blends in parents' faces (heritability, claim 8).
  That only makes sense if kids measurably resemble their parents.
- **How:** for 300 families, the child's best similarity to either own
  parent vs to the parents of a different, random family.
- **Numbers:**

| | Similarity |
|---|---|
| Child vs own parents | **0.169** |
| Child vs a stranger's parents | **0.051** |
| Kinship AUC | **0.878** |

- **Means:** 0.169 looks small next to 0.6 for the same person, and that's
  expected: a kid is a *different person* from their parents. What matters is
  the gap. Own parents score about 3× strangers, and 88% of the time the real
  parents win. There's a real family signal for the system to use.
- **Catch:** a 0.88 AUC means the signal is real but imperfect. Some kids
  just don't look like either parent. That's why the system *weighs* the
  parents rather than trusting them blindly.

### 2.4 Can the system find faces in tiny photos?

- **Question:** TSKinFace photos are 64×64 pixels, too small for the face
  detector out of the box.
- **Numbers:** 850 of 856 photos were found after upscaling and padding.
  Only 3 needed the "no face found, use the whole image" fallback.
- **Means:** the fix from prior trials works, and nearly every embedding is a
  proper, aligned one.

### 2.5 Does the heritability weighting adapt per family?

- **Numbers (from the run 2 file; the weights don't depend on the fixes):**
  - Mother's weight ranged from **0.04 to 0.97** across families.
  - **61 of 300** were strongly one-sided (one parent above 0.8).
  - When we removed the father, his weight was **exactly 0 in all 300**.
- **Means:** the system isn't splitting 50/50 by default. It picks the parent
  the kid actually resembles, and a missing parent can't leak in (module 300
  working on real faces).

### 2.6 What run 1 got wrong

Three weak spots, all fixed in run 2 (details in `bug_debug.md` A–C):

1. **52% of UTKFace photos found no face**, so the warning guard trained on
   only half the data.
2. **The ethnicity guesser was 66% accurate.** Too unreliable to raise
   warnings.
3. **The attention was basically constant:**
   - parents got ~0.15 and the face lock ~0.61 for every family
   - stds of 0.012 and 0.003, meaning nothing moved

   An "attention-guided" system whose attention does nothing would be hard
   to defend.

Plus a surprise: **85% of TSKinFace "children" looked adult.** The dataset
includes grown-up children of public figures.

---

## Part 3: Phase 2, run 2 (after the fixes)

Second GPU run, 9 Dec 2026, free Colab, T4. Files: `run2_*`. All 37 code
tests passed on the GPU machine too.

### 3.1 Finding faces: fixed

- **What changed:** a 5-step retry ladder: try as-is → add 30% padding → 60%
  → 100% → a smaller detector window.
- **Numbers:**

| | Run 1 | Run 2 |
|---|---|---|
| UTKFace photos used | 6,000 | all 23,705 |
| No face found | 52% | **0.17%** (41 photos) |

  By group (`run2_phase2_utkface_detection_by_group.csv`):

| Group | Failed with the old 2 steps | Failed with the new 5 steps |
|---|---|---|
| Ages 0–5 | 83.2% | 0.4% |
| Ages 6–11 | 60.3% | 0.0% |
| Ages 12–17 | 45.5% | 0.0% |
| Adults | 47.8% | 0.2% |
| Each ethnicity | 46–56% | 0.1–0.2% |
| Female / male | 53.6% / 49.9% | 0.1% / 0.2% |

- **Means:** the detector now works almost everywhere. And it's **even**:
  no age, gender or ethnicity is left behind. That matters because the
  youngest kids were the worst off before (83%), and kids are exactly who
  this system is for.
- **Why it worked:** most photos (12,173) needed 60% padding. The face fills
  the whole UTKFace crop, and the detector needs some background around a
  face to recognise it as one.

### 3.2 The warning guard: better, and careful with kids

**Background:** in prior trials, typing the wrong ethnicity in a dropdown
overrode three real photos (Problem 10). The fix has two parts:
1. Typed demographics can never override the photos. This is built into the
   logic and doesn't depend on any model.
2. A *warning* when what was typed disagrees with what the photo suggests.
   That's this guard. It's only a warning, so it must rarely be wrong.

**The bar we set:** when it speaks up, it may be wrong at most **5%** of the
time.

**Ethnicity accuracy:** **84%** (run 1: 66%). "Other" was dropped: it's a
catch-all of very different groups, so it can't be predicted.

**The coverage vs error table** (`confidence_table` in
`run2_phase2_summary.json`), selected rows:

| Cut-off | Speaks up on | Wrong when it speaks |
|---|---|---|
| 0.3 | 99.9% | 15.9% |
| 0.5 | 86.3% | 10.9% |
| 0.7 | 63.1% | 5.8% |
| **0.8** | **48.9%** | **4.5%** ← first one under 5% |
| 0.9 | 28.6% | 3.3% |

So it picked **0.8**: it guesses on about half of faces, and says
"unknown" for the rest.

**By age, at that cut-off:**

| Age band | Confident guesses | Wrong |
|---|---|---|
| 0–5 | 271 | 4.1% ✅ |
| 6–11 | 89 | 1.1% ✅ |
| 12–17 | 66 | 7.6% ❌ |
| 18+ | 1,724 | 4.6% ✅ |

The rule is "start warning from the youngest age where *every* older band
passes". 12–17 fails, so **ethnicity warnings start at 18**.

**Gender:**

| Age band | Gender guess wrong |
|---|---|
| 0–5 | 40.6% |
| 6–11 | 36.7% |
| 12–17 | 26.8% |
| 18+ | 6.4% |

No band gets under 5%, so **gender warnings switched themselves off**.

**Means:**
- For adults, the ethnicity warning is trustworthy.
- For children, the guard stays quiet. That's the right call for gender,
  where the model is close to a coin flip for little kids. Face models
  genuinely struggle there, because kids' faces don't show much of a
  difference yet.
- For ethnicity it's a judgement call. The 12–17 band rests on only 66
  guesses, 5 of them wrong. Logged as `bug_debug.md` finding I, with
  options.

**The demo:** typing "east asian" for a face the guard reads as Black
(confident, adult-looking) gives the warning:
`stated ethnicity 'east asian' disagrees with photo-based prediction 'black'`.

**Catch:** UTKFace's labels come from the dataset makers, not the people in
the photos, and its groups are broad. The guard is a sanity check, never an
identity claim.

### 3.3 Attention: it moves now

**What changed:**
- **Parents** are scored on a scale built from the measured numbers in 2.3.
  A stranger's similarity (0.051) = 0, a typical parent (0.169) = 1, a strong
  resemblance = up to 2. Before, the raw 0.17 could never compete.
- **The child's own photo** is trusted according to the measured curve in
  2.2: full trust at 1 year apart, 0.90 at 5 years, 0.71 at 10, 0.50 at 15,
  0.29 at 20.
- **Each family got its own random gap** (2–20 years). In run 1 every family
  got 10 years, so the gap's effect couldn't show.

**The four checks** (the notebook stops if any fails):

| Check | What it guards against | Run 1 | Run 2 |
|---|---|---|---|
| Missing father gets weight 0 | a missing parent leaking in | ✅ | ✅ |
| Face lock range across families > 0.15 | the lock being stuck | 0.014 | **0.33** ✅ |
| Longer gap → looser lock, corr < −0.8 | the gap not mattering (Problem 11) | not tested | **−0.96** ✅ |
| Parent attention std > 0.03 | parents counting the same for every family | 0.012 | **0.107** ✅ |

**Ranges across the 300 families:**
- parent attention 0.05–0.47
- face lock 0.42–0.75

**One family, gap swept from 1 to 20 years:**

| Gap (years) | Child's photo | Parents | Context | Face lock |
|---|---|---|---|---|
| 1 | 0.71 | 0.14 | 0.15 | 0.73 |
| 5 | 0.60 | 0.15 | 0.25 | 0.69 |
| 10 | 0.40 | 0.14 | 0.46 | 0.59 |
| 15 | 0.21 | 0.11 | 0.68 | 0.50 |
| 20 | 0.09 | 0.07 | 0.84 | 0.42 |

- **Means:** this is the patent's attention-guided fusion working the way
  it's described.
  - At a short gap, the system mostly trusts the photo and holds the face
    tight.
  - As the gap grows, it hands over to the age and context information and
    loosens the lock, so the face can actually age.
  - Families whose kid resembles the parents give the parents more say.
- **Missing father:** average parent attention drops from 0.219 to 0.187.
  With one parent there's less family evidence, so it counts a bit less.
  That's the sensible direction.
- **Catch, for Phase 3:** at 20 years, the child's photo gets ~9%. The face
  blend then leans heavily on the parents, which may lose too much of the
  kid's own identity in the actual images. The numbers can't tell us that;
  generated faces will. If so, we add a minimum trust level for the child's
  photo.

### 3.4 Which families are kids, really?

- **Number:** **44 of 300** TSKinFace families have a child the model reads
  as under 17 (`run2_phase2_demo_families.csv`).
- **Means:** these are the families Phase 3 demos with.
- **Important:** the model's age *guess* is never treated as a real age. In
  the app, the user types the current age.

### 3.5 Did the calibration change between runs?

No: same data, same random seed, so run 2 measured exactly the numbers
`core.py` was calibrated with (0.051 / 0.169, and 0.603 / 0.502 / 0.377).
That's a consistency check, not new evidence. With different data the
notebook would re-measure them automatically.

---

## Part 4: what all this does and doesn't prove

**It does show:**
- The face fingerprint works on kids and across years (AUC 0.97).
- The age-drift problem the patent targets is real and measurable.
- There's a real family resemblance signal, and the system uses it per
  family.
- Missing inputs are handled safely.
- The attention responds to the age gap and to family resemblance, as
  claimed.
- Detection works evenly across groups.

**It doesn't show (yet):**
- **Any generated images.** All of this is numbers going *into* the
  generator. Whether the aged faces look right is Phase 3 and 6.
- **Aging accuracy.** That needs generated faces compared to real later
  photos (FG-NET, Phase 6).
- **Fairness across ethnicities for the full pipeline.** Detection is even,
  but FG-NET is small and not diverse.
- **Real-world readiness.** These are research datasets with research-only
  licences. It's an MVP, not a forensic tool.

---

## Part 5: results mapped to the patent

| Patent part | Result that backs it | Where |
|---|---|---|
| 300: missing-input detection (claim 1) | Missing father = weight 0 in 300/300 families | 2.5, 3.3 |
| 310a: temporal and medical adjustment | Tested in Phase 1; gap drives attention | Part 1, 3.3 |
| 410: CNN feature extraction (claim 6) | ArcFace AUC 0.983 (0.970 for kids) | 2.1 |
| 420: attention-guided fusion (claims 1, 7) | 4/4 checks; lock range 0.33; corr −0.96 | 3.3 |
| 430: heritability weighting (claim 8) | Kinship AUC 0.878; mother's weight 0.04–0.97 | 2.3, 2.5 |
| 440: generator (claim 9) | Not yet | Phase 3 |
| 450: probabilistic outputs (claims 10, 12) | Logic tested; images not yet | Part 1, Phase 4 |

---

## Coming next (filled in as we go)

### Phase 3: generating the aged face
*Run 1 done (10 Dec 2026, free Colab, T4). Files: `mvp/results/phase 3/run1_*`.*

First, how each face is scored. Then the run 1 results.

Each generated face is scored with ArcFace:

| Score | Question | How to read it |
|---|---|---|
| `face_found` | Is there a proper face? | Should be true for ≥95% of outputs |
| `sim_child` | Does it still look like the input child? | Compare with `expected_sim` |
| `expected_sim` | How similar a *real* person stays after this many years | From FG-NET: ~0.60 at 0–4 yrs, ~0.50 at 5–9, ~0.38 at 10+ |
| `sim_mother` / `sim_father` | Does it look like the family? | Above ~0.17 (the measured parent level) = family resemblance |
| `est_age` | Does it look the target age? | The face model's guess. Shaky on kids, so a sanity check only |

The verdict, per face:
- **`identity lost`:** `sim_child` is below 0.169, the level a real parent
  reaches. The output is no more like the kid than their mum is.
- **`not aged`:** `sim_child` is more than 0.15 above `expected_sim`. It
  barely changed, so the age gap didn't take.
- **`ok`:** in between, plausibly the same kid after that many years.

**The catch:** ArcFace ignores age by design (that's what makes it good at
identity). So `ok` means "plausibly the same kid", not "the right age".
The age guess and human eyes cover that.

#### Phase 3 run 1: what happened

**Setup:** 10 families (child currently 3–14), 4 gaps (2, 8, 14 and 20
years), three variants, same random seed. That's 120 faces in 11.4 minutes,
plus 40 more with the LoRA.

**Results for "attention (ours)", averaged over the 10 families:**

| Gap | Face lock | Face found | Similarity to child | Real-person level (FG-NET) | Best-parent similarity | Age asked | Age guessed |
|---|---|---|---|---|---|---|---|
| 2 | 0.73 | 100% | 0.66 | 0.60 | 0.19 | 8.5 | 14.8 |
| 8 | 0.65 | 100% | 0.60 | 0.48 | 0.23 | 14.5 | 19.8 |
| 14 | 0.54 | 100% | 0.44 | 0.33 | 0.22 | 20.5 | 25.4 |
| 20 | 0.45 | **60%** | 0.36 | 0.18 | 0.35 | 26.5 | 29.3 |

**The five checks:**

| Check | Result |
|---|---|
| A proper face in ≥95% of outputs | ❌ 90%. All misses at the 20-year gap |
| Looks less like the child as the gap grows | ✅ 0.66 → 0.36 |
| Identity kept at gaps ≤ 8 years | ✅ lost in 0% |
| Our face lock changes long-gap faces more than fixed 0.6 | ✅ 0.36 vs 0.50 at 20 years |
| Parents show up in the face | ✅ 0.24 vs 0.10 without parents |

**What it means:**
- **The patent's attention is doing real work in actual images.**
  - At short gaps it holds the face *tighter* than the old fixed 0.6
    (0.73 lock).
  - At long gaps it lets go (0.45), so the face changes more: 0.36
    similarity vs 0.50 with the fixed lock.
  - That's prior-trials Problem 11 (the gap did nothing) fixed, measured on
    generated faces.
- **Identity holds where it matters.** No face lost the child's identity up
  to 8 years.
  - Similarity stays *above* the real-person curve, so the generator keeps
    more identity than nature does.
  - For a "find this kid" tool, that's arguably the safer direction.
- **Heritability shows up in the faces.**
  - With parents, outputs resemble the best-matching parent at 0.24 on
    average, vs 0.10 without them.
  - Both are above the 0.17 a real child reaches with their parent, except
    without parents.
  - At 20 years it reaches 0.35: the face leans on the family as the
    child's photo gets less trust, which is the design.
- **The 20-year gap is the weak point.** 4 of 10 outputs had no detectable
  face.
  - It's not the safety filter (0 flagged).
  - It's not our face lock either: fixed 0.6 failed just as often.
  - The images are needed to see what's going on (`bug_debug.md` K).

**Two things that are less clear than they look:**
- **The "not aged" verdict misfired.** It flagged faces as "not aged" because
  they kept more identity than real people do. But the age guesses *did*
  climb with the target (14.8 → 29.3), so the faces got older. The verdict
  mixed up "kept strong identity" with "didn't age". It needs fixing
  (`bug_debug.md` L).
- **Ages come out about 5–7 years older than asked** for young targets
  (8.5 asked, 14.8 guessed). Either Stable Diffusion 1.5 draws kids too old
  (a known weakness), or the face model over-guesses kids' ages (Phase 2
  showed it reads many kids as adults). The numbers can't separate those;
  the contact sheets can (`bug_debug.md` M).

**The LoRA changed nothing.**
- Per face, it moved similarity by 0.001 on average, and no verdict changed.
- Diffusers already loads FaceID's own LoRA together with the adapter (its
  log message about LoRA keys appears in the non-LoRA run too). So "with
  LoRA" was the same model twice.
- Dropped from future runs (`bug_debug.md` J).

**What the contact sheets showed** (looked at by eye; the images stay on
Drive):
- **The 20-year "no face" was framing, not a broken face.** The outputs are
  extreme close-ups with the chin and forehead cut off, so the detector
  can't find a whole face (`bug_debug.md` K).
- **The generator mostly draws kids the right age; the face model's age
  guess doesn't.** It guessed 23 for an output that clearly shows a
  9-year-old. It also read a toddler's input photo as 13, so we asked for
  the wrong age to begin with. Only one teen target (FMS-216-S) really came
  out too old (`bug_debug.md` M).
- **The biggest issue: ethnicity drift.** With no ethnicity stated, two East
  Asian boys became white men: one at 20 years, one already at 2 years.
  Fix: fall back to the parents' confidently predicted ethnicity
  (`bug_debug.md` N).

**Open question answered:** at 20 years, identity was lost in only 1 of 10.
So no minimum trust for the child's photo is needed yet. The no-face
problem comes first.

#### Phase 3 pilot: the results (12 Dec 2026, T4)

*Run `20261212-070151`. Files: `mvp/results/phase 3/pilot_*`.*

**Speed:** SD1.5 took 5.3 s per face; SDXL took 34.5 s per face, on the
T4's GPU with no offload.

| Gap | SD1.5 similarity to child | SDXL similarity to child | Real-person level | Face found (both) |
|---|---|---|---|---|
| 2 | 0.65 | 0.56 | 0.60 | 100% |
| 8 | 0.60 | 0.55 | 0.48 | 100% |
| 14 | 0.53 | 0.47 | 0.33 | 100% |
| 20 | 0.36 | 0.36 | 0.18 | 100% |

**What the contact sheets show (looked at by eye):**
- **Framing is fixed.** 32 of 32 faces were found, including every
  20-year face. SDXL draws natural head-and-shoulders portraits; SD1.5 is
  still close up, but no longer cropped.
- **Ethnicity drift is fixed.** Every face from both models stays East
  Asian, including the two boys who turned white in run 1. Stating the
  ethnicity was what did it.
- **SDXL looks far more like a real photo:** plain clothes, natural skin,
  even studio light. SD1.5 adds odd extras (pink-dyed hair, hoods, glowing
  ears).
- **Ages:**
  - FMSD-101-D (10 → 30) and FMS-216-S on SDXL age believably step by step.
    FMS-216-S at 32 looks closer to 40.
  - **Problem:** with SDXL, toddlers stay toddlers until the adult column.
    FMSD-146-S asked for ages 4, 10 and 16, and all three look about 3–5.
    FMD-106-D at 11 still looks about 5. SD1.5 has the same problem, milder.
    Fix now in code: the child's face structure fades faster when the face
    has a lot of growing to do (`bug_debug.md` S).
  - **Re-test (13 Dec): better, not solved.**
    - FMD-106-D at 17 now looks 17–19 (was about 13).
    - FMSD-146-S at 16 now looks about 9–10 (was about 4).
    - FMSD-146-S at 10 still looks about 5.
    - Identity kept in all 16 faces.
    - The rest of the hold-back comes from the face lock itself, not the
      structure.
    - Part 2 eases the FaceID strength too, for child targets with a lot of
      growing to do.
  - **Part 2 re-test (13 Dec): fixed, near enough.**
    - The toddler boy now looks about 7–9 at 10 and about 13–15 at 16.
    - The toddler girl looks about 8–9 at 11.
    - Identity kept in all 16 faces.
    - Adult targets are unchanged, as designed.
    - Ignore the face model's age guesses for kids (it says 16–18 for the
      10-year-olds). Judge on the sheet.
- **Identity:**
  - Every face kept the child's identity on both models.
  - SDXL is a bit looser at short gaps (0.56 vs 0.65) and the same at 20
    years.
  - Both stay above the real-person curve.

**One check FAILED, falsely:** "ethnicity kept, SDXL 33%". The two "drift"
flags (guessed "black") are on faces that are plainly East Asian. Our
ethnicity guesser was trained on small, low-res UTKFace photos and
misreads SDXL's 1024px studio portraits. It also only spoke up on 4 of 32
faces. So that number can't be trusted for SDXL (`bug_debug.md` R).

**Verdict: SDXL wins** on realism and framing, with identity as good where
it matters. It becomes the default. **Next fix:** young children not
ageing until adulthood (`bug_debug.md` S).

**The setup:**
- The same 4 families on both models, with the same fixes and the same seed.
- So any difference comes from the model.

**What's new in the scores:**
- **`verdict`:** `kept` / `lost` / `no face`. Identity only; age is judged
  separately.
- **`ethnicity_kept`:** our Phase 2 ethnicity guesser, run on the *output*
  face and compared with the ethnicity we asked for.
  - It's only judged on adult-looking targets (18+), where the guesser is
    trusted.
  - Blank means "couldn't tell", not "fine".
  - This is the number that catches run 1's whitewashing.
- **`age_error`:** only for adult targets, because the age guess is
  useless on kids.
- **`structure_scale`:** SDXL only. How much of the child's face structure
  was kept, tied to the attention's face lock.

**Each model passes if:**
- a face is found in ≥ 95% of outputs
- it looks less like the child as the gap grows
- identity is kept in ≥ 80% at gaps ≤ 8 years
- ethnicity is kept in ≥ 90% of the judged outputs

**SDXL wins if** it does at least as well on all four, and the contact
sheets look clearly better: right age, same kid, same ethnicity.

### Phase 3: can we trust the "ethnicity kept" check? (bug R)

Our old check (the guard: a classifier on ArcFace face fingerprints, learned
from small real photos) was right on 26% of generated faces. That's about
the same as guessing among 4 options. It called most SDXL faces "black"
whatever they were, including over half of our East Asian outputs. So every
"ethnicity drift" flag it raised on SDXL was noise.

We tested three replacements on real photos (3,683 UTKFace adults) and on
80 generated faces whose ethnicity we know:

| Checker | Real photos | Generated faces |
|---|---|---|
| Old recipe (ArcFace) | 83% | 26% |
| CLIP, no training ("does this look like an East Asian person?") | 83% | 100% |
| **CLIP features + a small classifier trained on UTKFace** | **94%** | **100%** |

**How to read it:**
- The winner is the only one whose confident guesses are wrong at most 5%
  of the time on both kinds of photo. It's now the official output check.
- CLIP-without-training aced the generated faces but read lots of real
  white faces as Black. That's a known weak spot on old, low-res photos, so
  it failed the real-photo half of the test.
- "100%" is on 80 faces, mostly typical-looking adults. It's good evidence,
  not proof. It only covers 4 groups and adults.

### Phase 3 run 2: the full SDXL test (13 Dec 2026)

**What ran:** all 10 families × 3 variants × 4 gaps = 120 faces, with
both bug fixes and the CLIP ethnicity check. Ages and ethnicity were set
by eye.

| Gap | Ours: looks like the child | Fixed 0.6 | No parents | Real-life curve |
|---|---|---|---|---|
| 2 yrs | 0.58 | 0.57 | 0.59 | 0.60 |
| 8 yrs | 0.50 | 0.53 | 0.53 | 0.48 |
| 14 yrs | 0.39 | 0.48 | 0.46 | 0.33 |
| 20 yrs | 0.34 | 0.39 | 0.45 | 0.18 |

**How to read it:**
- **Higher = more like the child.** Real people drift down the right-hand
  column as they grow up. Ours tracks it closely to 14 years, then stays a
  bit higher. Fixed 0.6 and no-parents stay much higher, which on the
  contact sheets looks like *not growing up*.
- **Identity was kept in all 120.** So "lower" didn't mean "lost the kid";
  it means the face changed the way faces do.
- **Parents:** with parents in, outputs look about twice as much like the
  closest parent (0.21 vs 0.09 without). Kids look like their parents;
  now the outputs do too.
- **Ethnicity:** 17 of 17 adult outputs the CLIP checker could judge kept
  it (the rest were too unsure to call, or under 18).
- **By eye, the strongest result:** fixed 0.6 left 3 of 10 kids stuck
  looking about 10 when asked for 15–16. Ours got all 10 ageing on time
  except FMSD-101-D, which is probably our age guess for the input
  (`bug_debug.md` T).
- **Ignore `est_age` in the CSV for kids.** The age model reads children
  as years older.

**Two big caveats (found after, at full size):**
- **All 10 families are East Asian.** Everything above, ethnicity
  included, is about East Asian kids only (`bug_debug.md` V).
- **"Ages on time" came from thumbnails.** At full size, some young
  targets still look younger than asked (FMSD-146-S's "10" looks about 6),
  expressions are copied from the input photo, and some faces have glitches
  (patchy hair, doll eyes). The numbers measure identity, not "does it look
  right" (`bug_debug.md` U).

### Phase 3 run 2b: other ethnicities, better faces (13 Dec 2026)

**What ran:** 124 faces on a T4 (36 s each). 5 TSKinFace families (3
white, 2 Black) with parents, 7 UTKFace kids (2 white, 2 Black, 3 South
Asian) without, and a same-seed redo of run 2's two worst cases. Ours at
two seeds, fixed 0.6 on the families. **All 12 checks passed.**

**Looks like the child, by gap (ours):**

| | 2 yrs | 8 yrs | 14 yrs | 20 yrs |
|---|---|---|---|---|
| White (families) | 0.63 | 0.61 | 0.44 | 0.43 |
| Black (families) | 0.62 | 0.60 | 0.46 | 0.37 |
| White (UTKFace) | 0.67 | 0.57 | 0.48 | 0.47 |
| Black (UTKFace) | 0.62 | 0.52 | 0.42 | 0.43 |
| South Asian (UTKFace) | 0.65 | 0.58 | 0.47 | 0.48 |
| Real-life curve | 0.60 | 0.48 | 0.33 | 0.18 |

**How to read it:**
- **Every group behaves the same way:** starts near the child and drifts
  down. No group is treated differently by the numbers.
- **Ethnicity:** every adult output the checker could judge kept it, in
  every group (41 of 43; 2 too unsure). No whitewashing.
- **Identity kept in 123 of 124.** The one miss is a black image from the
  safety filter (a false alarm), not a different face.
- **Attention vs fixed 0.6 again:** fixed 0.6 left 3 of the 5 families
  looking 10–13 at "16–17"; ours aged them on time. With run 2, that's 6 of
  15 families stuck young with a fixed lock.

**What the eye caught that the numbers didn't** (`bug_debug.md` W–Z):
- **Skin drifts darker within a group** (all 3 South Asian kids, one Black
  boy). "Ethnicity kept" can't see that; a skin-tone check is the fix.
- **Two kids looked too young as adults**, both where the growth easing
  switched off at 18 (bug Y, now fixed in code).
- **A seam down the middle of some faces** from tiled decoding (bug W,
  fixed in code).
- **The new negatives worked:** the scowl, doll eyes and bald patch from
  run 2 are gone in the redo.

**Fix-check run (`fixcheck_phase3_fixcheck_*`, 33 faces, T4).** W fixed
(0 of 33 tiled decodes). Y only half: FaceID is lower at adult targets and
all 12 are still the same person, but by eye toddlers still look too young
as adults (an "18" looks 10–11). The tell is in the numbers: 0.47 like the
child at 20 years, where real life is about 0.18. For X, the skin-tone number turned out to mostly
measure the *input photo's lighting*, so `skin_shift` against the child is a
hint, not a check (details in `bug_debug.md` X). Dropping the ethnicity word
brought skin closer but made South Asian adults read East Asian, so that
idea is out.

**Fix-check 2 (`fixcheck2_phase3_fixcheck2_*`, 48 faces, T4, 17 Dec).**
Same cases and seed as fix-check 1, so its faces are the "before" rows.

*Y, adult faces of toddlers.* The adult negative ("child, teenager, baby
face, chubby cheeks") makes 18+ faces look adult by eye (the UTKFace girl's
"18" no longer reads as 14). Like-the-child drops a little (UTKFace girl at
20 years: 0.47; FMSD-191-S: 0.39 → 0.30), still above real life's 0.18 for
most. Turning off the structure adapter changed nothing. It's now on by
default for 18+.

*X, skin darker than the child.* Stated skin tone ("with light brown skin"
added, ethnicity word kept): ethnicity kept 6 of 6, and skin no longer gets
darker with age (+4.9° from +8 to +20, against −5.4° before). The 50/50
blend whitewashed (2 of 5 kept) and greyed one girl out. Outputs are still
a shade darker than these light kids: they were all run as "light brown"
without picking by eye, and the app doesn't ask for a tone yet.

| X variant | eth kept | skin drift +8→+20 |
|---|---|---|
| before | 6/6 | −5.4° |
| no ethnicity word | 2/6 | +12.0° |
| blend 0.5 | 2/5 | −6.8° |
| **stated skin tone** | **6/6** | **+4.9°** |
| blend 0.5 + tone | 3/6 | +8.9° |

**From the fix-check run on: `skin_ita`, `ita_shift`, `skin_shift`.** Skin
tone as an angle (ITA°): roughly above 55 very light, 41–55 light, 28–41
intermediate, 10–28 tan, −30–10 brown, below −30 dark. `ita_shift` is the
output minus the child; "darker"/"lighter" means it moved by 15° or more,
about one band. Ageing and lighting move it a bit on their own, so a few
degrees means nothing; a whole band is what bug X looked like.

**Limits:** small numbers (5 families, 7 kids), no South Asian family with
parents (TSKinFace has none), and the automatic ethnicity check is adults
only.

### Phase 4: the four probabilistic outputs
Run on 18 Dec 2026 (`phase4-20066803`, T4, 39 s a face, 68 faces, all 68
"kept", none blacked out). 8 of 9 checks pass, but the honest reading is
more mixed than that. I looked at every sheet at full size.

| Part | Check | Result |
|---|---|---|
| A | four outputs genuinely different (every pair < 0.85) | ✅ highest pair 0.84 |
| A | all four still the same child | ✅ 24 of 24 |
| A | ours at least as varied as seed-only | ✅ 6 of 6, but by a hair (below) |
| A | leaning on the mother looks more like her | ✅ rank correlation +0.64 |
| B | target age follows the condition | ✅ but it only checks the inputs (bug AI) |
| B | still the same child with a condition | ✅ 18 of 18 |
| C | no darkening with age (+8 → +20) | ❌ −5.1° on average |
| C | ethnicity kept / same child | ✅ 4 of 4 / 8 of 8 |

**A: what the four outputs really are.** Average similarity between the four
(lower = more varied):

| Case | Ours | Seed only |
|---|---|---|
| FMD-182-D (white girl) | 0.747 | 0.754 |
| FMD-203-D (Black girl) | 0.720 | 0.754 |
| FMD-49-D (East Asian girl) | 0.764 | 0.812 |
| FMSD-191-S (Black boy) | 0.709 | 0.767 |
| UTK South Asian boy | 0.768 | 0.765 |
| UTK South Asian girl | 0.706 | 0.710 |

- **The four are different people-of-the-same-child,** not copies: different
  hair length, face shape, expression, build. A real person 12 years apart
  scores about 0.4 against their old photo; ours score 0.29–0.57, all "kept".
- **Most of that variety comes from the seed.** Put "ours" and "seed only"
  side by side and each pair of tiles is nearly the same picture. Our
  scenario settings add a little on top (0.00–0.06 lower similarity, biggest
  for FMSD-191-S and FMD-49-D), mostly through scenario 4, whose medical
  jitter (×0.81) draws the child about 2 years younger, and you can see it.
- **What this means for claim 10:** the varied latent (seed) does the heavy
  lifting, the parameter jitter is a small, visible nudge. That's still
  what the claim describes ("latent variables and parental weighting
  parameters"), but we shouldn't oversell the second part. Bigger jitter is
  a knob we could turn later.
- **Heritability (claim 8):** within each family, a scenario that leans more
  on the mother does look a bit more like her (+0.64 rank correlation over 16
  faces). Clearest in FMD-203-D: mother weight 0.82 → 0.70, likeness to
  mother 0.41 → 0.33. Small numbers, 4 families: a hint, not proof.
- **Age by eye:** FMSD-191-S's "19" looks 12–17 (two of the four look about
  13), the same too-young problem as bug Y, now at teen ages too. FMD-49-D's
  "14" goes the other way: all four look 18–25. The others look about right.

**B: medical, by eye.** The target ages were 8.8 / 10 / 11.2 (FMD-182-D),
13.8 / 15 / 16.2 (FMSD-191-S) and 10.8 / 12 / 13.2 (UTK girl).
- **The differences are barely visible.** None vs growth hormone deficiency
  is nearly the same picture with the same seed; precocious puberty looks a
  touch older in some rows. ±1.2 years on an 8-year gap is too small to see,
  as expected.
- **FMSD-191-S's "15" looks about 10–11** in all six faces: bug Y again.
- **One grey face:** the UTK girl, puberty, seed 0 came out almost black and
  white, and `monochrome` said False. That's bug AH, now seen without the
  blend that first caused it.
- **What B proves:** the condition reaches the generator, changes the target
  age in the right direction, and the face stays the same child (18 of 18).
  It doesn't prove the face *looks* the condition, which needs a bigger
  effect or clinical data (see "Medical conditions: now vs at scale").

**C: skin tone picked by eye.** For the light-skinned, mixed-looking
FMSD-191-S, "light" didn't help: both rows are dark brown, and the adult
("+20") came out darker (−11° vs +8°). The stated tone loses to the word
"Black". For the South Asian kids, "light" vs "light brown" changed
almost nothing; all of them come out darker and warmer (orange-brown) than
their photo. The +20 column isn't a fair comparison with fix-check 2: that
run had no adult negative, this one does, so the adult faces differ for that
reason too. Bug X stays open.

**How to read part A.** For each case, every pair of the four outputs is
compared with ArcFace: 1 is the same photo, a real person 12 years apart is
about 0.4, strangers about 0.05. Four near-copies would sit near 0.9, so
"genuinely different" means every pair below 0.85 while each output is
still "kept" (the same child). The *seed-only* row uses scenario 1's
settings with the other scenarios' seeds: if ours isn't more varied than
that, the scenario settings (parent weights, medical modifier) add nothing
beyond random noise. Each sheet tile is labelled M/F (parent weights) and x
(medical modifier).

**How to read part B.** `appearance_age` is the age the face is drawn at:
current age + years × modifier (0.85 for growth hormone deficiency, 1.15 for
precocious puberty, both placeholders). At an 8-year gap that's ±1.2 years,
so differences by eye will be small. A stated condition also adds context
attention, which loosens the face lock a little (`ip_scale`): note it when
comparing.
Planned comparisons, each against a version without the patent's part:
with vs without context (medical conditions, stated ethnicity), so we can
see what context changes in the face.
For medical conditions this tests **growth only** (does a slower-growth
condition look younger, a faster one older?). Conditions that change how a
face *looks* (e.g. Down syndrome) can't be tested without clinical data;
see "Medical conditions: now vs at scale" in `what_we_did_&_why.md`.

### Phase 5: the demo app (rehearsals, 18–19 Dec 2026)
Run in the real app on a Colab T4 (SDXL + FaceID-PlusV2, all guardrails on),
one FG-NET girl: a black-and-white photo at 5, female, no parents, no
medical conditions. Numbers are read off the app's screen; the faces stay
on the Colab runtime (FG-NET: closed demo only).

**Rehearsal 1 (18 Dec), target 20, ethnicity "unknown", before the AH/AK fix.**

| Scenario | Like the child | Verdict | By eye |
|---|---|---|---|
| 1 most likely | 0.42 | kept | looks about 20, clearly her |
| 2 small variation | 0.46 | kept | looks about 20 |
| 3 | — | — | East Asian (bug AK) |
| 4 | — | — | fully grey, not flagged (bug AH) |

A real person keeps about 0.30 at a 15-year gap. Face lock 0.46, context 76%.
- **The easing fix (AL) works in the app:** faces finally look their target
  age while still looking like her.
- Two old bugs showed up live; both fixed the same day (6f35136).

**Rehearsal 2 (19 Dec), target 22, same photo and seed, after the fix.** Run
twice, changing only the ethnicity box:

| Scenario | Like the child, ethnicity "unknown" | Like the child, ethnicity "white" |
|---|---|---|
| 1 most likely (looks 22.0) | 0.34 | 0.40 |
| 2 small variation (21.8) | 0.32 | 0.36 |
| 3 small variation (22.1) | not read | 0.44 |
| 4 faster development (23.8) | East Asian by eye | 0.35 |

A real person keeps about 0.25 at a 17-year gap; every face shown is "kept".
- **No grey faces** in either run. The colour prompt for black-and-white
  photos (AH) did its job on the case that failed before.
- **Unknown ethnicity still drifted** in one face of four (scenario 4). The
  app now warns about it; it can't prevent it.
- **Stating the ethnicity fixed the drift and raised likeness** (0.35–0.44
  vs 0.32–0.34). Same photo, seed and scenarios, so the only difference is
  the context input (claims 1 and 3). One child: an example for the demo,
  not proof. Phase 6 measured stated *gender* on 20 people and found no
  clear effect, so don't generalise from this.
- **Scenario 4 (faster development, ×1.10)** looks about 2 years older, as
  it should.
- Not checked on these screenshots: the Warnings box (it should list the
  "ethnicity not stated" and "black and white photo" notes).

### Phase 6: evaluation on FG-NET
Run on 18 Dec 2026 (`phase6-20261218-080921`, T4, 33 s a face, 128 faces).
Generated face vs the real later photo: the closest thing we have to "did
it get it right?" **The honest headline: not yet.** I looked at all 24
sheets.

**Part E, the 20 FG-NET people (similarity to the real later photo):**

| | All 20 | 16 with the right gender |
|---|---|---|
| old photo, as it is | **0.361** | **0.351** |
| fixed 0.6 face lock | 0.219 | 0.231 |
| best of our 4 | 0.222 | 0.235 |
| no stated gender | 0.209 | 0.212 |
| ours, scenario 1 | 0.181 | 0.196 |

Identification among the 16 (right person = closest of 20 real photos):
old photo 15, fixed 15, best of 4 14, no gender 13, ours 12.

- **The old photo wins, clearly** (ours closer for 1 of 20). ArcFace is
  built to recognise people across age, and it bridges 12 years better
  from the real childhood photo than from our generated face. Two reasons
  we can see: our faces look like generic SDXL studio portraits (same
  quiff, same grey T-shirt) and carry only part of the identity
  (similarity to the input child 0.42), and the real photos share the same
  old-scan look, which ArcFace partly picks up. This doesn't measure what
  age progression is mostly for (a *person* recognising the face on a
  poster), but it's the number a sceptical examiner would ask for.
- **A stronger face lock is better.** Fixed 0.6 beat our attention in 19 of
  20 (+0.038, clearly outside noise). Our attention loosens the lock for
  long gaps (about 0.51, FaceID about 0.37) so the face can change by as
  much as real faces do. But SDXL spends that freedom on a *generic* change,
  not on the change this person actually went through. Matching the
  *amount* of change isn't the same as matching its *direction*.
- **Four outputs:** the best of four is closer than one output in 18 of 20
  (+0.041), as expected, but it only reaches the fixed lock's single face.
  The spread helps, it doesn't fix the lock.
- **Stated gender:** with the 4 wrong labels removed, within noise
  (−0.013, CI −0.034 to +0.007). No evidence it helps or hurts.
- **What went wrong in the setup (bugs AJ, AK):**
  - FG-NET has no gender labels, so we read gender off the adult photo.
    The face model got 4 of the 7 women wrong (FGNET-010, 021, 030, 077),
    so "ours" and "fixed" drew boys for girls. That's why "no stated gender"
    won on those four.
  - With no ethnicity stated, several outputs drifted East Asian (15 of 70
    judged adult faces) for people who look Mediterranean.
  - 3 of 120 faces blacked out by the safety checker (false positives).

**Phase 6b, calibrating the lock (18 Dec, `phase6b-20261218-100455`,
120 faces, 34 s each; gender and ethnicity set by eye).** On 10 people it
tried our current lock (about 0.39 after the growth easing), the
attention's lock + 0 / 0.1 / 0.2 / 0.3 with no easing, and fixed 0.6:

| Calibration (10 people) | Lock used | Similarity to real later photo |
|---|---|---|
| ours (current) | 0.39 | 0.203 |
| attention +0.0 (no easing) | 0.52 | 0.221 |
| attention +0.1 | 0.62 | 0.221 |
| fixed 0.6 | 0.60 | 0.217 |
| attention +0.2 | 0.72 | 0.238 |
| attention +0.3 | 0.82 | 0.250 ← picked |
| old photo | — | 0.411 |

On the other 10 (the test): +0.3 beat our current lock (0.225 vs 0.186,
95% CI +0.001 to +0.084, just clear), tied fixed 0.6 (0.225 vs 0.223), and
still lost to the old photo (0.311).

**But by eye, +0.3 is wrong, and I'm rejecting it.** At a lock of 0.8 the
faces don't age: FGNET-082 (target 16) and FGNET-010 (target 18) look
about 9, FGNET-033 (target 18) looks 10–12. They copy the child photo's
expression and its look (sepia, black and white, pinched features). ArcFace
rewards that because an un-aged copy of the child, in the same old-scan
style, is "closer" to the real person. The number went up for the wrong
reason (bug AM). The face model's age guess says these look 27, so it
can't catch this either.

**What the run does tell us:**
- **The growth easing is what hurt.** Same attention, no easing (+0.0,
  lock about 0.52) scored 0.221 vs 0.203, the same as fixed 0.6, and by eye
  those faces still look their target age. So the fix is to drop the extra
  easing, not to crank the lock.
- **Up to about 0.6 the faces age properly; above about 0.7 they stop.**
  That's the useful range for the attention.
- **No automatic number here can pick the lock alone.** ArcFace similarity
  rewards copying, and the age guess is unreliable on generated faces. The
  lock has to be checked by eye, or with a human rating.
- **Still true from Phase 6:** the old photo beats every generated face on
  ArcFace, even with correct gender and ethnicity.

**Part S, the skin-tone wording.** "Light-skinned Black boy" (tone first)
vs "Black boy with light skin" (tone last), same seed: 4.3° lighter on
average, almost all of it FMSD-191-S (+12° and +17°), who is visibly a bit
lighter as an adult. The South Asian kids barely changed (±3°), and skin
still darkens with age (−6°). It's a small step, not a fix: bug X stays
open.

**How to read it.** `sim_truth` is ArcFace similarity between a face and the
person's real later photo. For scale: the same real person 12 years apart is
about 0.4, strangers about 0.05. The *old photo* row is the baseline every
method has to beat: just use the childhood photo as it is. *Identification*
ranks the right person among all 20 real later photos; rank 1 = picked out
correctly, chance is 1 in 20 (mean rank 10.5). Every difference comes with a
95% bootstrap interval; with 20 people, "within noise" is a real possibility
and gets reported as such. "Best of 4" can only match or beat one output (it
includes it), so the question is how much it adds.
Planned comparisons: attention vs fixed weights, with vs without context,
and **four outputs vs one** (is the real later photo closer to the best of
four than to a single output?). These test what's distinctive about the
patent, not just "does ageing work".

### Phase 7: guardrails
*Not run yet.* Consent, labelling outputs as estimates, watermarking.

---

## File guide

Everything is in `mvp/results/phase 2/`:

| File | What's in it |
|---|---|
| `run1_phase2_embeddings.ipynb` | Run 1 notebook with outputs (dataset photo removed) |
| `run1_phase2_summary.json` | Run 1 headline numbers |
| `run1_phase2_tskinface_conditioning.csv` | Run 1: every family's weights and attention |
| `run2_phase2_embeddings.ipynb` | Run 2 notebook with outputs (no photos shown) |
| `run2_phase2_summary.json` | Run 2 headline numbers, the calibration, the guard's full tables |
| `run2_phase2_tskinface_conditioning.csv` | Run 2: each family × (both parents / father missing): gap, weights, attention, face lock |
| `run2_phase2_utkface_detection_by_group.csv` | Detection failure by age, gender and ethnicity, before vs after |
| `run2_phase2_demo_families.csv` | The 44 families whose child reads as under 17 |

And in `mvp/results/phase 3/`:

| File | What's in it |
|---|---|
| `run1_phase3_generation.ipynb` | Phase 3 run 1 notebook with outputs (no faces shown) |
| `run1_phase3_summary.json` | Settings, checks, and the variant × gap table |
| `run1_phase3_scores.csv` | Every generated face: family, variant, gap, face lock, scores, verdict, file name on Drive |
| `run1_phase3_scores_lora.csv` | Same, for the LoRA repeat |

The pilot's files are in the same folder as `pilot_*`. So are the bug S re-test's: `retestS_phase3_retestS_summary.json` (incl. a before/after table) and `retestS_phase3_retestS_scores.csv`. Part 2's are `retestS2_*` (its "before" is part 1). Run 2 is `run2_phase3_run2_summary.json` (settings, the 7 checks, the variant × gap table) and `run2_phase3_run2_scores.csv` (all 120 faces; file names only). Phase 6b is in the same folder: `phase6b_summary.json` and `phase6b_scores.csv`. Phase 6 is in `mvp/results/phase 6/`: `phase6_summary.json` (the checks, the per-person table, the comparisons with 95% intervals, identification ranks, the people used) and `phase6_scores.csv` (all 128 faces, incl. prompts and sim_truth; file names only). Phase 4 is in `mvp/results/phase 4/`: `phase4_summary.json` (the 9 checks and the A, heritability, B and C tables) and `phase4_scores.csv` (all 68 faces, incl. prompts, weights, modifier and target age; file names only). Fix-check 2 is `fixcheck2_phase3_fixcheck2_summary.json` (the 10 checks, the Y and X tables, the skin tones used) and `fixcheck2_phase3_fixcheck2_scores.csv` (48 faces, incl. prompts; file names only). The fix-check run is `fixcheck_phase3_fixcheck_summary.json` (the 5 checks, the skin-tone sweep vs our eyes, the with/without ethnicity word table) and `fixcheck_phase3_fixcheck_scores.csv` (33 faces, incl. the exact prompt). Run 2b is `run2b_phase3_run2b_summary.json` (cases, negative prompt, the 12 checks, the table) and `run2b_phase3_run2b_scores.csv` (all 124 faces, incl. seed, saturation and the monochrome flag; file names only). The bug R checker comparison is `ethcheck_phase3_ethcheck_summary.json` (every checker's coverage/error table on both domains) and `ethcheck_per_face.csv` (each generated face's label and each checker's guess; file names only).

The generated images themselves stay on Drive; they're derived from
TSKinFace children.

Not in the repo, on purpose: the `.pkl` embedding caches and the `.joblib`
guard. They're derived from research-only datasets that can't be
redistributed.
