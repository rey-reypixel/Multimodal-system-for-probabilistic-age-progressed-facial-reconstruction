# Resource-constrained ML engineering: problems hit and how work kept moving

This is a record of the engineering problems behind this project's MVP and the
workarounds that kept it moving. The project is a patented multimodal system
for probabilistic, age-progressed facial reconstruction.

It's written to be pulled from for a CV, a portfolio or an interview. Every
number here comes from a real run logged in `bug_debug.md` and
`understanding_the_results.md`.

---

## The setup

**What the system does:**
- ages a child's photo forward, using the parents' photos and context (age
  gap, gender, ethnicity, medical conditions)
- an attention mechanism weights those inputs and controls a diffusion model

**The stack:**
- ArcFace / insightface for face embeddings
- scikit-learn for the demographic guard
- Stable Diffusion 1.5 and SDXL, with IP-Adapter-FaceID / FaceID-PlusV2
  (Hugging Face diffusers)
- Gradio for the demo app
- Python, pytest

**The constraints:**

| Constraint | What it meant |
|---|---|
| No local GPU | Every model run happened on Google Colab. Development happened on a laptop with no CUDA. |
| Colab T4: 15 GB GPU memory, ~13 GB system RAM | A 7 GB+ image model plus its helpers has to fit in both |
| L4 / A100 not always available | Colab returned "selected GPU not available" even with paid compute units |
| A small compute budget (100 units) | Wasted runs cost real money, so failures have to be cheap and early |
| Private repo | A fresh cloud machine can't clone it without credentials |
| Licence-restricted datasets (TSKinFace, insightface models) | No images may be posted anywhere, including notebook outputs pushed to GitHub |

---

## Skills shown

| Area | What was done |
|---|---|
| **GPU memory engineering** | Fit SDXL + FaceID-PlusV2 + a CLIP-H image encoder + a safety checker onto a 15 GB T4 (fp16, tiled VAE decoding, one model resident at a time) |
| **Fault tolerance** | Checkpoint-and-resume runs, a versioned embedding cache that retries stale failures, outputs that never overwrite |
| **Development without the hardware** | GPU-free test suite (109 tests), lazy imports, fake encoders and backends, dry runs against real datasets |
| **Data pipeline work** | Detection failure rate cut from 52% to 0.17% over 23,705 images; a 4× bloated dataset deduplicated by checksum |
| **Cloud environment debugging** | Private-repo cloning via a secrets-managed token, Drive mount ordering, Colab API quirks |
| **Compute budgeting** | Small pilots before full runs, fail-fast hardware checks, removing a no-op comparison |
| **Measurement over eyeballing** | Every generated image scored automatically (identity, ethnicity, age, face found); failures turned into logged findings |

---

## Case studies

Each one follows the same pattern: problem → diagnosis → workaround →
result.

### 1. SDXL crashed a Colab runtime: "used all available RAM"

- **Problem:**
  - The plan was to switch the generator from SD1.5 to SDXL with
    IP-Adapter-FaceID-PlusV2 for better identity and prompt-following.
  - On a T4, SDXL took 744 s to load and drew one face at about 1 diffusion
    step per second.
  - Then the whole session died. All in-memory state was lost, so later
    cells failed with `NameError`.
- **Diagnosis:**
  - It was **system RAM, not GPU memory**.
  - The pipeline used CPU offload, which parks model weights in system RAM
    between steps. SDXL (UNet + two text encoders + VAE) plus the CLIP ViT-H
    image encoder plus a separate safety checker overflowed the runtime's
    ~13 GB.
  - The 1 step/s speed confirmed offload was active.
- **First workaround:** request an L4 (24 GB GPU, ~53 GB RAM). Colab
  answered "selected GPU not available" and connected a T4 anyway.
- **The real fix:** keep everything on the GPU instead.
  - SDXL in fp16, including the image encoder and safety checker, is about
    9 GB, which fits in the T4's 15 GB of GPU memory.
  - Turn offload off for GPUs of 14 GB or more.
  - Decode the 1024px output with **tiled VAE decoding**, to avoid the
    memory spike at the end.
  - Load with `low_cpu_mem_usage`, and free each model (pipeline set to
    None, garbage-collect, empty the CUDA cache) before loading the next.
  - Use `madebyollin/sdxl-vae-fp16-fix`: the stock SDXL VAE can produce NaNs
    (black images) in fp16.
- **Result:** the same code adapts to the hardware it lands on:
  - T4: no offload, tiled decoding
  - L4 / A100: no offload, no tiling
  - smaller GPUs: offload

  The notebook prints which plan it picked before anything heavy loads.
- **Verified on a T4:** all 16 SDXL faces generated at 34.5 s each, with no
  crash. A follow-up API change in a newer diffusers release
  (`pipe.enable_vae_tiling` removed) was handled by switching to the VAE's
  own `enable_tiling()`, with a fallback. The SD1.5 results already
  checkpointed were reused through `RESUME_RUN_ID`, so no work was
  repeated.

### 2. Making expensive runs survivable

- **Problem:** a crash at minute 25 shouldn't cost 25 minutes of paid
  compute.
- **Workarounds:**
  - **Per-model checkpoints:**
    - Each model's scores are written to Drive the moment it finishes.
    - A `RESUME_RUN_ID` setting skips finished models after a crash.
    - Results reload through the same CSV path either way, so resumed and
      fresh runs behave the same.
  - **Fail-fast hardware check:** the first cell reads the GPU (nvidia-smi)
    and system RAM (`/proc/meminfo`). It stops with a clear instruction if
    the machine can't run the job, instead of failing 15 minutes in.
  - **Model cache on Drive (Phase 5 app):** a lost runtime used to mean
    re-downloading ~10 GB of models every time. The app notebook now points
    Hugging Face's cache (`HF_HOME`) and ArcFace's model folder at Drive,
    set before anything imports Hugging Face (it reads the location once,
    at import). Models download once; every new runtime reads them from
    Drive.
  - **Never overwrite outputs:** every image is saved under a timestamp,
    with a collision check, alongside a JSON sidecar of its settings.

### 3. A cache bug that would have silently thrown away a retry

- **Problem:**
  - Phase 2 embeds 23,705 UTKFace faces, and results are cached so reruns
    are cheap.
  - After improving face detection, old failures needed to be retried. Each
    cached result carries a `ladder_version` for that.
- **Diagnosis:**
  - Results cached before that field existed still "had" it.
  - Python's `getattr(obj, "ladder_version", 1)` returned the **class
    default** (the new version), so every stale failure looked up to date.
  - Caught by a unit test built on a deliberately old-format cache, before
    any GPU time was spent. On Colab, it would have silently reused 3,114
    failures.
- **Fix:** read the field from the instance's own saved data
  (`obj.__dict__.get(...)`), so old records count as version 1 and get
  retried.
- **Lesson:** test migrations with actually old data.

### 4. Cutting face-detection failures from 52% to 0.17%

- **Problem:** 3,114 of 6,000 sampled UTKFace images (52%) had no detected
  face. Young children were hit hardest (83% of ages 0–5).
- **Diagnosis:** the crops are tight (the face fills a 200×200 frame), and
  the detector needs surrounding context.
- **Fix:**
  - A 5-step retry ladder: as-is, then 30% / 60% / 100% padding, then a
    smaller 320px detector window.
  - Each face records which step found it.
  - Detection rates are reported per age, gender and ethnicity group, to
    check the fix didn't favour any group.
- **Result:** 41 of 23,705 failed (0.17%), and every group is under 0.5%.

### 5. Building and testing GPU software without a GPU

- **Problem:** every model needs CUDA, and the development machine has none.
- **Workarounds:**
  - **Lazy imports:** torch, diffusers, insightface and OpenCV load only
    inside the GPU code paths. Everything else (parsers, attention maths,
    prompt building, saving with labels, scoring, the app's logic) runs and
    is tested on a laptop.
  - **A 109-test GPU-free suite,** run on every change. The Colab notebooks
    run it again before using any GPU time.
  - **Fake encoder dry runs:** the full Phase 2 notebook was run against
    the real dataset zips with a stand-in for ArcFace. Every cell executed
    and the counts matched before the first GPU run.
  - **A backend seam for the demo app:** the Gradio app talks to a
    `Backend` interface.
    - A `FakeBackend` (deterministic placeholder images, real attention
      maths) let the UI be built and tested in parallel while the generator
      was still changing.
    - A `RealBackend` wires in the GPU models.
  - **The real tokenizer in tests:** prompts are checked against CLIP's
    actual 77-token limit for every age × gender × ethnicity combination, so
    nothing gets silently cut off on the GPU.

### 6. Cloud environment issues that blocked runs

| Problem | Diagnosis | Fix |
|---|---|---|
| `git clone` failed on Colab (exit 128) | The repo is private. It worked locally only because the laptop had saved credentials. Confirmed with an unauthenticated API call (404). | Clone with a read-only token from Colab Secrets. It's never printed and is masked in error messages. The repo stays private, since it holds licence-restricted images. |
| Drive mount failed: "Mountpoint must not already contain files" | A folder under `/content/drive` was created before mounting | Mount first, then create folders |
| Token prompt crashed: `'dict' object has no attribute 'strip'` | The secret's "Notebook access" toggle was off, and the `getpass` fallback returned a dict on this Colab version | Stop with an exact instruction instead of falling back; the fallback also accepts dicts |
| Colab Enterprise kept failing to import the notebook | Project-level setup, not the code | Time-boxed and dropped; stayed on Colab + Drive, with the Cloud Storage mode kept for later |
| Scary numpy "overflow in matmul" warnings locally | Reproduced with plain random matrices: a known macOS Accelerate quirk, with correct results | No code change; documented and filtered in local runs |
| A re-test failed at the end with `KeyError: 'faceid_scale'` after 16 faces (~10 GPU-minutes) | The notebook was the new version, but it clones its code from GitHub, and the matching code change wasn't pushed yet. The faces were made with old code, so the run was worthless. | A version guard right after the tests: the notebook checks the cloned code has the function it needs and stops before any GPU work, with the fix in the message. Rule since: push the notebook and the code together. |
| CLIP embedding crashed: `'BaseModelOutputWithPooling' object has no attribute 'float'` | Colab's newer `transformers` changed `get_image_features` to return an output object instead of a tensor (same kind of drift as diffusers dropping `enable_vae_tiling`) | Called the model's stable building blocks directly (tower → pooled output → projection), so the code works on old and new versions; added a fake-model test |
| Demo app: scores showed but images were broken | The app was displayed inside the notebook; Colab's in-page proxy doesn't serve Gradio's files | Serve through a password-protected `gradio.live` link instead (the notebook's default now) |
| Demo app: `CUBLAS failure 3` after re-running the model cell | A second SDXL copy loaded on top of the first on a 15 GB T4 | Load once (`if "bk" not in globals()`); the loaded models survive the failed re-run, so the demo kept going |
| Run 2 stopped at the GPU check: `FileNotFoundError: 'nvidia-smi'` | The runtime was a TPU ("v5e1"), not a GPU. Colab offers both, and the whole stack (diffusers, insightface, CLIP) needs CUDA | Switched the runtime to a GPU; caught in the first cell, so no compute was wasted. The GPU cell fails loudly before any model loads |

### 7. Spending compute only where it teaches something

- **Removing a no-op comparison:**
  - A "with vs without FaceID LoRA" comparison changed similarity by 0.001
    on average, and no verdict changed.
  - Diagnosis: diffusers already loads that LoRA with the adapter, so it was
    the same model twice.
  - Removing it saves ~4 minutes per run.
- **Pilot before a full run:** before committing to SDXL, a 32-image pilot
  (4 families × 4 age gaps × 2 models, same seed) compares the two models
  side by side, instead of a full 120+ image run on an untested model.
- **Measured throughput** (logged for planning):
  - SD1.5 + FaceID on a T4: 120 images in 11.4 min (~5.7 s each), plus 40
    more in 3.6 min.
- **Automatic scoring instead of manual review:**
  - Each output gets: face found, identity similarity vs a real-ageing curve
    (FG-NET), resemblance to each parent, ethnicity kept, and age (adults
    only).
  - That turned the contact sheets into data, which is how the 20-year
    failures were traced to over-tight framing in the prompt.

---

## Ready-to-use resume bullets

Pick and trim. All of these are backed by the logs above.

- **GPU memory:** fit (and ran, at 34.5 s/image) an SDXL + IP-Adapter-FaceID-PlusV2 diffusion
  pipeline (with a CLIP-H image encoder and a safety checker) onto a 15 GB
  T4, after CPU offload exhausted 13 GB of system RAM. Used fp16 weights,
  tiled VAE decoding and hardware-aware loading, so work continued when
  larger GPUs were unavailable.
- **Fault tolerance:** designed checkpoint-and-resume for paid cloud GPU
  runs (per-model persistence, fail-fast hardware checks, non-overwriting
  labelled outputs), cutting the cost of a mid-run crash from a full rerun
  to the unfinished part.
- **Detection pipeline:** reduced face-detection failures from 52% to
  0.17% across 23,705 images with a multi-step padding/resolution retry
  ladder, and verified no age, gender or ethnicity group was left behind
  (all under 0.5%).
- **Testing:** built a 109-test GPU-free suite and a mock backend for an ML
  system developed without local GPU access. It caught a silent cache
  migration bug that would have discarded 3,114 retries, before any compute
  was spent.
- **Automated evaluation:** created an automated scoring harness for
  generative outputs (identity vs an empirical ageing curve, kinship
  resemblance, ethnicity retention, face presence). It turned visual review
  into measurable findings and guided prompt and model fixes.
- **Cloud debugging:** debugged Colab/Drive/secrets issues (private-repo
  cloning, mount ordering, API changes) and kept data licence rules intact
  (no restricted images in any pushed artifact).

---

## Where this stands

| Item | Status |
|---|---|
| Detection ladder, cache migration fix, GPU-free tests, cloud fixes | ✅ verified on real runs |
| SD1.5 generation and scoring | ✅ verified (Phase 3 run 1) |
| SDXL on a T4 without offload | ✅ verified: 16 faces at 34.5 s each, no crash |
| Checkpoint/resume | ✅ used for real: SD1.5 results reused after the diffusers API error |
| Notebook/code version guard | ✅ added after one wasted run; later runs pass it |
| Full SDXL run on a free-tier T4 | ✅ verified: 120 faces at 33.6 s each (~67 min), checkpointed per family, all 7 checks passed; run 2b 124 faces at 36.5 s |
| Live demo on a free-tier T4 | ✅ the app ran with the real models: ~8–10 min to start, ~2 min per case (four faces) |
| Model cache on Drive (app notebook) | 🟡 built and dry-run tested locally; first real Colab run pending (expect the second start to skip the ~10 GB download) |
| Tiled VAE decoding (the T4 memory saver) | ⚠️ left a seam in some faces (bug W): now decode whole, tile only on out-of-memory. ✅ On a T4, 0 of 33 faces ran out of memory, and whole decoding was faster (31.3 s vs 36.5 s a face) |

Update this file as Phases 4–7 run.
