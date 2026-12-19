# Setting this up on your own laptop

So you've cloned the repo (or you're about to). Here's how to get it running
without retracing all our mistakes.

**What runs where:**

| Where | What you get | GPU? |
|---|---|---|
| **Your laptop** | the demo app in rehearsal mode, plus the whole test suite. The faces are drawn placeholders, but the attention, scenarios, warnings and labels are the real code | no |
| **Google Colab (free T4)** | the real models (SDXL, the face adapter, ArcFace) and every phase notebook | yes, Colab's |

Nothing here trains a big model, and nothing needs a GPU on your laptop.

---

## 0. Before you start

- **Access to the repo.** It's private, so the owner has to add you as a
  collaborator on GitHub first.
- **A GitHub token** for Colab: GitHub → Settings → Developer settings →
  Personal access tokens → **Fine-grained**, this repo only,
  **Contents: read-only**. Keep it to yourself. It goes in Colab Secrets
  and nowhere else (not in a cell, a file, or a chat).
- **Python 3.9 to 3.12.** Check with `python3 --version` (Windows:
  `py --version`). The macOS system Python 3.9 is fine; step 2 handles its quirks.
- **git.** On a Mac, `xcode-select --install` if `git` isn't found.
- For the Colab part: **a Google account** with about 1 GB free on Drive.

## 1. Clone it

```bash
git clone https://github.com/rey-reypixel/Multimodal-system-for-probabilistic-age-progressed-facial-reconstruction.git repo
cd repo
```

It's private, so git asks you to log in. Your username, then **your token as
the password** (GitHub doesn't take account passwords here). If you have the
GitHub CLI, `gh auth login` once and the clone just works.

## 2. Make a virtual environment and install

macOS / Linux:

```bash
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r mvp/requirements.txt
```

Windows (PowerShell):

```powershell
py -m venv .venv
.venv\Scripts\pip install --upgrade pip
.venv\Scripts\pip install -r mvp/requirements.txt
```

On Python 3.9 pip can only get Gradio 4.44, which breaks with the newest
`pydantic` and `huggingface_hub`. `requirements.txt` pins both for 3.9 only,
so you don't have to do anything. (On 3.10+ you get Gradio 5 and no pins.)

The `.venv/` folder is already in `.gitignore`, so it never gets committed.

## 3. Run the tests

```bash
.venv/bin/python -m pytest -q mvp/tests
```

(Windows: `.venv\Scripts\python -m pytest -q mvp/tests`.)

Expect something like **216 passed, 3 skipped** in under a minute. The 3
skips are the CLIP token-length checks: they need `transformers`, which is a
GPU-side package. Want them too? `.venv/bin/pip install transformers`. They
download a small tokenizer the first time.

If anything fails on a fresh clone, that's a real bug, so tell the owner.

## 4. Run the demo app (rehearsal mode)

```bash
.venv/bin/python mvp/app.py
```

Open http://127.0.0.1:7860, hit **Fill with drawn sample faces**, tick the
authorised-use box, then **Generate four estimates**. Stop it with Ctrl+C.

Useful flags (all optional):

| Flag | What it does |
|---|---|
| `--port 7861` | another port, if 7860 is taken |
| `--password <something>` | asks for a login (user `demo`) |
| `--share --password <something>` | a public link. It refuses to start without a password, on purpose |
| `--out-dir <folder>` | keeps outputs (by default they're wiped when the tab closes) |

The how-it-works guide for the app is [`mvp/APP.md`](mvp/APP.md).

---

## 5. The datasets (only for the Colab notebooks)

The laptop steps above need **no data at all**. The phase notebooks need
three zips on **your own** Google Drive:

```
MyDrive/age-progression-data/
├── FGNET.zip            (46 MB)
├── TSKinFace_Data.zip   (151 MB)
└── UTKFace.zip          (121 MB, after cleanup)
```

Download links, what's inside each zip, and how we cleaned UTKFace are all
in [`dataset.md`](dataset.md). Get them from the official sources yourself,
because the owner can't pass you copies (their terms don't allow it).

**The rules come with the data.** All three are non-commercial research
only:

- **Never commit** the zips, the photos, or anything generated from them.
  `.gitignore` blocks `data/` and images, so don't force-add them.
- **Never post them anywhere public:** not GitHub, not slides you upload,
  not social media. TSKinFace is the strictest: no redistribution at all.
- Generated faces and contact sheets **stay on your Drive**. The repo only
  ever holds file names and numbers.
- No real missing-children data, ever. The demo "cases" are from these three
  datasets, shown as case IDs, never names.

## 6. Run the notebooks on Colab

1. In Colab: **File → Open notebook → GitHub**, find the repo, pick a notebook.
2. **Runtime → Change runtime type → T4 GPU.**
3. **Key icon (Secrets)** → add `GITHUB_TOKEN` with your token, and switch
   **Notebook access ON**. The notebooks clone the code with it.
4. **Run all.** Each notebook mounts your Drive, unzips the data onto the
   runtime's own disk, and saves its outputs to your Drive.
5. When you're done: **Runtime → Disconnect and delete runtime**. Closing
   the tab doesn't stop the GPU eating your quota.

**Which notebook, in which order:**

| Notebook | Needs first | Time on a T4 |
|---|---|---|
| `phase2_embeddings.ipynb` | the three zips | makes `phase2_cache/` on your Drive, which most of the others load |
| `phase5_app.ipynb` (the real app) | nothing. `phase2_cache/` is optional: without it, only the "stated vs photo ethnicity" warning is off | ~8–10 min to start, then ~2 min per case |
| `phase3_fixcheck2.ipynb` | Phase 2 + a Phase 3 fix-check run | ~30 min |
| `phase4_scenarios.ipynb` | Phase 2 + a fix-check 2 run | ~45 min |
| `phase6_fgnet_eval.ipynb` | Phase 2 + a Phase 4 run | ~90 min |
| `phase6b_lock_calibration.ipynb` | Phase 2 | ~70 min |

The other `phase3_*` notebooks are the earlier runs, kept as the record. You
don't need them.

**One catch: some notebooks compare with an earlier run.** Their config
cell points at a folder with the owner's run ID in it, like
`phase4_outputs/phase4-20066803`. On your Drive that folder doesn't exist,
and the notebook stops early with "folder not found". Run the earlier
notebook first, then put **your** run ID in that line.

**If Colab disconnects mid-run:** nothing is lost. Copy the run ID from the
output folder's name on Drive (for example `phase6_outputs/phase6-<run id>`),
paste it into `RESUME_RUN_ID` in the config cell, and Run all. Finished
faces are skipped; you only redo the ~8 min of setup.

---

## When things go wrong

| You see | What's up | Fix |
|---|---|---|
| `cannot import name 'HfFolder' from 'huggingface_hub'` | an old `requirements.txt` on Python 3.9 | `git pull`, then step 2's install again |
| `Cannot find empty port 7860` | the app is already running (or something else is on 7860) | stop it with Ctrl+C, or add `--port 7861` |
| git asks for a password and refuses yours | GitHub wants a token, not your account password | paste the token as the password, or `gh auth login` |
| `Repository not found` on clone | you're not a collaborator yet, or the token can't see this repo | ask the owner to add you; check the token's repo access |
| Colab: `GITHUB_TOKEN` not found | the secret is missing or Notebook access is off | key icon, add it, toggle access on |
| Colab: "…folder not found" in a config cell | it compares with one of the owner's earlier runs | run that earlier notebook, put your run ID in |
| Colab: `CUBLAS failure` after re-running the model cell | SDXL got loaded twice | Runtime → Restart session, Run all |
| something else | probably already met | search [`bug_debug.md`](bug_debug.md), everything that broke is in there |

## Where to read next

- [`what_we_did_&_why.md`](what_we_did_&_why.md): the whole build, phase by phase
- [`understanding_the_results.md`](understanding_the_results.md): what every number means
- [`dataset.md`](dataset.md): the data, the links, the rules
- [`mvp/APP.md`](mvp/APP.md): the app, its backends and the guardrails
