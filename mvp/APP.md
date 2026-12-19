# The demo app (Phase 5)

A Gradio app that runs the whole pipeline on one case and shows its working:
the four possible faces, how much each input counted, how tightly the
generator stuck to the child's face, and how each output scores. Built for
the uni showcase, so it explains itself to people who don't do ML.

Files:

| File | What it is |
|---|---|
| `mvp/app.py` | The app. `run_case()` is the pipeline (no Gradio inside), `build_app()` is the UI. |
| `mvp/backend.py` | The seam to the models: `Backend` protocol, `FakeBackend`, `RealBackend`. |
| `mvp/phase5_app.ipynb` | Colab launcher, 7 cells: install, clone, optional Drive calibration, models (once), app. |
| `mvp/requirements.txt` | What the laptop rehearsal and the tests need. |
| `mvp/tests/test_app.py` | Tests for all of the above, no GPU needed. |

---

## Run it on your laptop (rehearsal mode)

No GPU, no models, no downloads. Images are drawn placeholders, but the
attention, scenarios, warnings and labelling are the real code.

```bash
python3 -m venv .venv
.venv/bin/pip install -r mvp/requirements.txt
.venv/bin/python mvp/app.py
```

Then open http://127.0.0.1:7860. Hit **Fill with drawn sample faces**, then
**Generate four estimates**.

On Python 3.9 (macOS system Python) pip gives you gradio 4.44, which breaks
with the newest pydantic and huggingface_hub. `requirements.txt` pins both
for 3.9 only, so nothing to do. The full setup for a new laptop is in
[`set_up.md`](../set_up.md).

Tests (whole suite, including the app):

```bash
.venv/bin/python -m pytest -q mvp/tests
```

## Run it on Colab (real models)

First run with the real models: 14 Dec 2026, on a free T4. About 8–10 min
to start, then about 2 min per case (four faces at ~31 s each).

1. Open `mvp/phase5_app.ipynb` from GitHub, **Runtime → T4 GPU**.
2. Secrets (key icon): `GITHUB_TOKEN` with read access to this repo,
   **Notebook access ON**. The token is never typed into a cell.
3. **Run all.** The last cell prints a `gradio.live` link and a random
   password. Copy the password (don't retype it), log in as `demo`.
   Tick the authorised-use box before generating: nothing runs without it.
4. When you're done: **Runtime → Disconnect and delete runtime**, so the GPU
   stops eating quota. Closing the tab doesn't stop it.

Things that bit us on the first real run (all handled in the notebook now):
- **Images don't show when the app runs inside the notebook.** Scores came
  through, images were broken icons: Colab's in-page proxy doesn't serve the
  image files. So the notebook always uses the password link.
- **Re-running "load the models" crashed** (`CUBLAS failure 3`): it loaded a
  second SDXL on top of the first. The cell now loads only once.
- **"Cannot find empty port 7860"**: the old app was still running. The
  launch cell calls `gr.close_all()` first.
- **"Incorrect credentials"** with a typed password. The password is now
  generated and printed.

**For a teammate cloning the repo:** they need access to the private repo
(added as a collaborator) and their own token in Colab Secrets. Your Drive is
optional: without `phase2_cache/` the app uses the calibration already in
`core.py` (Phase 2's measured numbers); only the "stated vs photo" warning is
off, because its model is trained on UTKFace and can't live in the repo.

Nothing is written to Drive.

## Privacy and safety, the short version

- **Case ID, never a name.** The case ID box only takes letters, digits, `-`
  and `_`, with at least one digit (e.g. `CASE-0412`). Output files are named
  after it.
- **Every output is labelled.** The AI label (`generate.AI_LABEL`) is on screen,
  stamped into the pixels of every image, inside every PNG (text chunks), and
  in every JSON.
- **No public link by default.** `share=False`. A public link only happens if
  you ask for one, and then it needs a password:
  - laptop: `python mvp/app.py --share --password '...'` (or set `DEMO_PASSWORD`)
  - Colab: always a link with a random password (printed once; dies with the cell), because images don't display inside the notebook
  - code: `app.launch(backend, share=True, auth=("demo", password))`; `share=True` without `auth` raises an error
- **Uploads don't stick around.** Photos are only turned into fingerprints in
  memory. Outputs go to a temp folder per browser tab, wiped on each new run
  and when the tab closes. Gradio's own upload cache lives in a temp folder
  that's swept every 5 minutes (anything older than 15 minutes goes) and
  deleted when the app stops.
- **No TSKinFace photos as built-in examples.** The sample button draws
  cartoon faces, and it only exists in rehearsal mode. Dataset photos can be
  uploaded by hand in a closed, on-screen academic demo (they stay on your
  machine, outside the repo); never bundle, send or post them.
- The safety filter stays on. A blocked image shows up as a failed output with a warning.

---

## The backend interface

The app never imports the models. It calls a `Backend` with three methods
(all in `mvp/backend.py`):

```python
class Backend(Protocol):
    name: str
    is_placeholder: bool          # True -> the app shows the "rehearsal mode" banner
    cal: core.Calibration         # optional; passed to core.build_conditioning

    def encode(self, photos: dict, current_age: float | None) -> Encoded
        # photos: {"child", "mother", "father", "mother_childhood", "father_childhood"} -> PIL or None
        # Encoded.faces[slot] = FaceInfo(emb 512-d or None, provided, warnings, est_age, est_gender)
        # Encoded.predicted_demographics = {"ethnicity", "gender"} or None

    def generate(self, cond: core.Conditioning, ctx: core.Context, seed: int) -> Output
        # Output(image: PIL, metadata: dict, nsfw_flagged: bool)

    def score(self, out: Output, child_emb, parent_embs: dict, elapsed_years: float) -> dict
        # keys the app reads: sim_child, expected_sim, sim_mother / sim_father
        # (falls back to sim_<parent>_childhood), verdict
```

Everything else (attention, heritability, the four scenarios, warnings) is
`core.py`, called by `app.run_case()`:
`core.null_detect_faces`, `core.Context`, `core.build_conditioning`,
`core.sample_scenarios(4, ...)`, `core.scenario_conditionings`.

### What `RealBackend` relies on

If `faces.py` or `generate.py` changes, these are the calls to check (also in
`backend.REAL_BACKEND_CALLS`, which the notebook prints):

- `faces.FaceEncoder()` and `encoder.embed(bgr_ndarray, allow_precropped_fallback=False)`
  returning a `FaceResult` with `.emb`, `.warnings`, `.age`, `.gender`
- `faces.predict_demographics(result, guard, age=current_age)`, only when a guard is given
- `encoder.aligned_face(bgr_ndarray)`, for the child photo only, and only when the
  generator says `needs_face_image = True` (SDXL FaceID-PlusV2 does)
- `generate.make_generator(model, **generator_kwargs)` with `model="sdxl"` (default)
  or `"sd15"`. To use some other generator class without editing anything, pass
  `RealBackend(generator_factory=TheNewClass)`
- `generator.generate(cond, ctx, seed=, steps=, guidance_scale=)`, plus
  `face_image=` when the generator needs it, returning an object with `.image`
  (PIL), `.nsfw_flagged` and `.metadata()`
- `generate.score_generated(encoder, g, child_emb, parent_embs, calibration, guard=)`
  (`guard=` only if the function takes it)
- `generate.AI_LABEL`. `generate.identity_verdict(sim, gap, calibration)` is
  also used by FakeBackend, so its fake verdicts follow whatever the real rule is.

Models load lazily, so the app starts instantly; `RealBackend(...).warm_up()`
loads them up front (the notebook does this). SDXL wants ~16 GB of GPU (L4/A100);
on a T4 use `generator_kwargs={"offload": True}` or `model="sd15"`.

One case runs at a time (Gradio queues clicks), which `RealBackend` relies on:
it keeps the child's aligned face crop between `encode()` and `generate()`.

---

## Demo script (about 3 minutes)

**0:00, the problem.** Open the app, point at the yellow banner.
> "A child goes missing, years pass, and all anyone has is an old photo. This
> system estimates what they might look like now. Not one answer: four,
> because nobody can know for sure. Everything you'll see is labelled as an
> AI estimate."

**0:20, how it works.** Open **How it works**, skim steps 1-5.
> "Photos become face fingerprints. Medical conditions adjust the time.
> The system checks which parent the child looks more like. Then an attention
> step decides how much to trust each source, and that decision controls how
> tightly the generator holds on to the child's face."

**0:50, input a case.** Type the case ID (`CASE-0412`), upload the child's photo,
age in the photo, years passed. Open **Family photos** and add the parents
(and their childhood photos if you have them). Open **Context**: set the
gender, and the ethnicity if you know it.
> "Case ID only, never a name. Ethnicity is what the family states, never
> guessed from the photo. If it's left blank the faces can drift to another
> ethnicity, so the app warns about that."

For the demo, pick FG-NET children with a **colour** photo. A black-and-white
scan works (the app asks for full-colour faces and says so under Warnings),
but some outputs can still come out grey; those get flagged (bug AH).

If the family has described the child's skin tone, set **Skin tone** too
(e.g. `light` for a light-skinned Black or mixed-heritage child). It's
optional and stated, never guessed from the photo. Without it SDXL draws
its average skin for the ethnicity word, which came out darker than these
kids in our runs (bug X).

**1:20, generate.** Click **Generate four estimates**.

**1:30, the attention panel.** Point at the four bars, the face lock and the family split.
> "This is the patent's attention, made visible. Here the child's own photo
> counts X%, the parents Y%. The longer the gap, the more context counts and
> the looser the face lock, so the face is actually allowed to age. The family
> split says this kid looks more like dad."

**2:00, the four faces.** Read the scenario names.
> "Scenario 1 is the most likely one. The others nudge the family weights and
> development speed: leaning to mum's side, slower development, and so on.
> That spread is the honest part: it shows the uncertainty."

**2:20, the scores.** Point at "Like the child" vs "Real people keep".
> "We can't check the future, but we can check plausibility. Real people stay
> about this similar to their own photo after this many years, measured on
> FG-NET. Close to that number means it aged believably. Much higher means it
> barely aged. Too low means it lost the child."

**2:45, close.** Show the download list.
> "Every file carries the AI label inside it, and nothing is kept after the
> tab closes. It's a tool to support investigators, not evidence."

**Party trick if there's time:** rerun with years passed at 2, then 20. The
child's bar shrinks and the face lock loosens. That's the attention doing its job.

**If asked "is this the real model?"** on the laptop: no, it's rehearsal
mode (red banner): same logic, placeholder pictures. On Colab: yes.

---

## Not done yet

- Phase 4 proper: the four outputs come from `core.sample_scenarios` and are
  named from what changed in each (mum/dad lean, faster/slower development).
  No analysis of the spread between them yet.
- The medical modifiers are illustrative, not clinical. The app says so.

---

## Guardrails (Phase 7)

Added on top of what was already there (AI label in pixels/PNG/sidecar, case
ID not names, no `share=True` without a password, safety checker, reproducible
seeds). The rules live in `mvp/guardrails.py` (numpy + PIL only), are wired
into `app.py`, `backend.py`, `faces.py` and `generate.save_generated`, and
are tested in `mvp/tests/test_guardrails.py` (no GPU).

### 1. Who can run it, and the audit log

- **Password: optional locally, required for a public link.**
  `python mvp/app.py --password '...'` (or `DEMO_PASSWORD`) puts a login in
  front of the app even without `--share`. Any password must be 8+ characters.
  User name defaults to `demo` (`--user`).
- **Authorised-use tick box, required.** Nothing runs until it's ticked
  (`guardrails.AUTHORISED_USE_TEXT`). `run_case` enforces it too
  (`CaseInput.authorised`), so code paths can't skip it.
- **Append-only audit log**, one JSON line per completed run, default
  `~/.agedemo/audit.jsonl` (`--audit-log` to move it, never Drive). Each line
  has: case ID, UTC time, seed and the four scenario seeds, a SHA-256 of
  each photo's pixels, a SHA-256 of the context (ages, gender, ethnicity, skin tone,
  conditions), the backend, the watermark tags, and a SHA-256 of the login
  name. **No images, no names, no medical conditions in plain text.**
  `AuditLog` only appends (`O_APPEND`) and refuses any other field or raw
  data. Every line carries the hash of the line before it, so
  `AuditLog(path).verify()` is `False` if a line was edited or deleted.

### 2. Invisible watermark

Every saved PNG (the four outputs, the all-four sheet, and anything saved
with `generate.save_generated` in the research notebooks) gets an invisible
watermark *and* keeps the visible label. It carries a 32-bit tag that's also
in the PNG metadata, the summary JSON and the audit log, so a found image
leads back to its run.

```python
from PIL import Image
import guardrails
guardrails.detect_watermark(Image.open("found.png"))
# WatermarkResult(found=True, magic_bits=32, confidence=0.99, tag='3f2a9c01')
```

How: two mid-frequency DCT coefficients per 8x8 block, quantised (QIM),
payload repeated across the image. Changes pixels by a few grey levels
(~45 dB PSNR). Tested to survive the label strip being cut off and JPEG down
to quality 75; unmarked images match at most ~24 of the 32 check bits
(threshold 30). **It does not survive resizing, rotating or cropping from
the top/left.** It's one layer next to the visible label and PNG text, not
proof against a determined person.

### 3. All four together, no identification claims

- The four outputs always appear together. `app.display_outputs()` refuses
  anything but four, and a safety-blocked output still takes its slot.
- The download is **one sheet with all four** (2x2, labelled, watermarked)
  plus the summary JSON. The single images have no download/share buttons.
- Wording: `guardrails.claims_identification(text)` flags phrases like
  "identified as", "this is the child", "same person", "confirmed match",
  "will look like". A test runs it over every on-screen text and every saved
  JSON. "Identification" is only allowed negated ("not an identification").
  The old "same person, plausibly" line in *How it works* is gone.

### 4. Input checks

- The child's photo **must show a face**. Before, a faceless child photo
  still generated from the parents alone; now it's refused.
- Warnings (the run goes ahead): more than one face in a photo (the largest is
  used, crop to one person), a photo under 128 px on its short side, or a face
  under 128 px. Face count and size come from `faces.run_ladder`
  (`FaceResult.n_faces`, `.face_px`, mapped back to the photo's own pixels).
  FakeBackend always reports one face.

### 5. Retention and Drive

- Default unchanged: outputs live in a temp folder per tab, wiped on each run
  and when the tab closes.
- To keep them: `--out-dir PATH` (optionally `--keep-days N`, default 7).
  Files older than N days are deleted at start and before every run
  (`guardrails.purge_old_outputs`). The purge only runs while the app runs.
- **Nothing goes to Google Drive by default.** Output folders and the audit
  log are refused if the path looks like Drive (`/content/drive`,
  `MyDrive`, `Google Drive`, `CloudStorage/GoogleDrive...`) unless
  `allow_drive=True` is passed in code. On Colab the audit log is at
  `/root/.agedemo/audit.jsonl` and is lost when the runtime ends; download it
  first if you need it.

### 6. Medical conditions

- **Never on an output.** `stamp_label` refuses a title containing one, and
  every saved JSON/PNG text has `conditions` replaced by
  `medical_conditions_given: <count>`, with condition names (including
  made-up ones the user typed) redacted from warnings. The app still shows
  warnings on screen to the person who typed them, and the conditions still
  change the appearance age.
- **Disclaimer** (`guardrails.MEDICAL_DISCLAIMER`): the modifiers are
  placeholder values, not clinical, not validated. Shown under the
  conditions box, in *How it works*, and in every summary JSON.

### Known limits

- The photo hashes are plain SHA-256: anyone holding the log and a photo can
  check whether that photo was used. That's the point of an audit log, but
  keep the log as private as the case.
- The audit chain shows tampering; it doesn't prevent it (deleting the
  whole file is still possible). Copy it somewhere safe if it matters.
- The identification checker is a phrase list, not an understanding of
  language. New wording needs a look by a person too.
- The Drive check goes by path name; a Drive folder mounted somewhere unusual
  won't be caught.
