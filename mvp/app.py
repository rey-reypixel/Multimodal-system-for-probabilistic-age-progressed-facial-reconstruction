"""Phase 5: the demo app (Gradio).

What it shows, in the order an examiner would ask about it:
  1. The four probabilistic outputs (patent 310c / 450, claims 10 and 12).
  2. The attention made visible (420, claims 1 and 7): how much the child's
     photo, the parents, the parents' childhood photos and the context each
     count, and the face-lock strength that follows from it.
  3. Per-output scores: similarity to the child and to each parent.
  4. The AI label, on screen and inside every saved file.
  5. The Phase 7 guardrails (guardrails.py): authorised-use tick box,
     optional password, audit log, invisible watermark, all four outputs
     always together, input checks, retention, no medical info on outputs.

The pipeline logic (run_case) is plain Python so it's testable without
Gradio; the UI is built in build_app(). Models live behind a Backend
(backend.py): FakeBackend to rehearse on a laptop, RealBackend on Colab.

Run locally:   python mvp/app.py                  (FakeBackend, http://127.0.0.1:7860)
On Colab:      mvp/phase5_app.ipynb               (RealBackend)
"""

import argparse
import atexit
import datetime
import json
import os
import re
import shutil
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import backend as be  # noqa: E402
import core  # noqa: E402
import guardrails as grd  # noqa: E402

AI_LABEL = be.AI_LABEL
N_OUTPUTS = 4
GROUPS = ("child", "parents", "parents_childhood", "context")

GROUP_TEXT = {
    "child": ("Child's photo", "The anchor. Trusted less as the gap grows, because people "
                               "stop looking like their old photos (measured on FG-NET)."),
    "parents": ("Parents now", "Family resemblance, weighted toward whichever parent the "
                               "child looks more like."),
    "parents_childhood": ("Parents as kids", "Same idea, with a bonus while the target age "
                                             "is still under 18."),
    "context": ("Context", "Age gap and medical info. The bigger this share, the looser "
                           "the face lock, so the face is free to age."),
}

CONDITION_CHOICES = [c for c in core.MEDICAL_MODIFIERS if c != "none"]

# A case ID, never a name: letters/digits/-/_, and at least one digit.
CASE_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{2,31}$")


# ---------------------------------------------------------------------------
# Inputs
# ---------------------------------------------------------------------------

def validate_case_id(case_id: Optional[str]) -> str:
    cid = (case_id or "").strip()
    if not CASE_ID_RE.match(cid) or not any(ch.isdigit() for ch in cid):
        raise ValueError("Case ID should look like CASE-0412: 3-32 letters, digits, - or _, "
                         "with at least one digit. Never a name.")
    return cid


SEED_MAX = 999_999   # small enough to read out and retype; any seed is equally random


def validate_seed(seed) -> int:
    """Blank -> 0. Otherwise a whole number from 0 to SEED_MAX: a negative seed
    crashed numpy, and very long ones get rounded by the browser's number box."""
    if seed is None or (isinstance(seed, str) and not seed.strip()):
        return 0
    try:
        f = float(seed)
    except (TypeError, ValueError):
        raise ValueError(f"Seed must be a whole number from 0 to {SEED_MAX:,}.") from None
    if f != f or not f.is_integer() or not 0 <= f <= SEED_MAX:
        raise ValueError(f"Seed must be a whole number from 0 to {SEED_MAX:,}.")
    return int(f)


# Bug AK (Phase 6, 18 Dec): with ethnicity left blank, SDXL drifts. In the
# FG-NET test several white kids came out East Asian, and the app did it again
# in the demo rehearsal (1 of 4). The photo alone doesn't hold it.
ETHNICITY_HINT = ("Set it if the family knows it. Left as 'unknown', some of the four faces "
                  "can drift to another ethnicity.")
UNKNOWN_ETHNICITY_WARNING = ("Ethnicity not stated, so some faces may drift to another "
                             "ethnicity. Set it if the family knows it.")
GREY_PHOTO_WARNING = ("The child's photo is black and white. We ask for full-colour faces, "
                      "but some may still come out grey; those are flagged below.")


def context_warnings(ctx: core.Context) -> list:
    """Notes about the stated context, shown with the results."""
    w = []
    if (ctx.ethnicity or "unknown") == "unknown":
        w.append(UNKNOWN_ETHNICITY_WARNING)
    if getattr(ctx, "grey_input", False):
        w.append(GREY_PHOTO_WARNING)
    return w


def resolve_elapsed(current_age, mode: str, years, target_age) -> float:
    """Years to progress by, from either 'years missing' or 'target age'."""
    if current_age is None:
        raise ValueError("Enter the child's age in the photo.")
    if mode == "target":
        if target_age is None:
            raise ValueError("Enter the target age.")
        elapsed = float(target_age) - float(current_age)
        if elapsed < 0:
            raise ValueError("Target age is younger than the age in the photo.")
    else:
        if years is None:
            raise ValueError("Enter how many years have passed.")
        elapsed = float(years)
        if elapsed < 0:
            raise ValueError("Years passed can't be negative.")
    return elapsed


@dataclass
class CaseInput:
    case_id: str
    child: object                      # PIL.Image (required)
    current_age: float
    mode: str = "years"                # "years" | "target"
    years: Optional[float] = None
    target_age: Optional[float] = None
    mother: object = None
    father: object = None
    mother_childhood: object = None
    father_childhood: object = None
    gender: str = "unknown"
    ethnicity: str = "unknown"
    conditions: tuple = ()
    seed: int = 0
    authorised: bool = False           # the authorised-use tick box: required
    skin_tone: str = "unknown"         # as the family describes it (bug X); never from the photo

    def photos(self) -> dict:
        return {s: getattr(self, s) for s in be.PHOTO_SLOTS}


# ---------------------------------------------------------------------------
# The pipeline (no Gradio in here)
# ---------------------------------------------------------------------------

@dataclass
class ScenarioResult:
    index: int
    title: str
    subtitle: str
    scenario: core.Scenario
    cond: core.Conditioning
    image: object                      # PIL, label stamped on
    path: str                          # saved PNG (label in pixels + PNG text + JSON sidecar)
    scores: dict


@dataclass
class CaseResult:
    case_id: str
    ctx: core.Context
    nominal: core.Conditioning
    scenarios: list
    warnings: list
    files: list                        # everything saved
    backend_name: str
    is_placeholder: bool
    slot_status: dict = field(default_factory=dict)
    sheet: str = ""                    # all four on one labelled PNG
    downloads: list = field(default_factory=list)   # what the UI offers: sheet + summary only
    audit_entry: Optional[dict] = None


def scenario_text(i: int, sc: core.Scenario, base: core.Scenario) -> tuple:
    """(title, subtitle) for one output. core numbers scenarios but doesn't
    name them, so the names are made from what actually changed."""
    if i == 0:
        return (f"Scenario {i + 1}: most likely",
                f"measured family weights, growth x{sc.modifier:.2f}, looks {sc.target_age:.1f}")
    bits = []
    if sc.mother_w + sc.father_w > 0:
        dm = sc.mother_w - base.mother_w
        if abs(dm) >= 0.03:
            bits.append("leans to mum's side" if dm > 0 else "leans to dad's side")
    dmod = sc.modifier - base.modifier
    if abs(dmod) >= 0.02:
        bits.append("faster development" if dmod > 0 else "slower development")
    title = f"Scenario {i + 1}: " + (", ".join(bits) if bits else "small variation")
    sub = (f"mum {sc.mother_w:.0%} / dad {sc.father_w:.0%}, growth x{sc.modifier:.2f}, "
           f"looks {sc.target_age:.1f}")
    return title, sub


def _slot_status(enc: be.Encoded) -> tuple:
    status, warns = {}, []
    nice = {"child": "Child photo", "mother": "Mother photo", "father": "Father photo",
            "mother_childhood": "Mother's childhood photo", "father_childhood": "Father's childhood photo"}
    for slot, f in enc.faces.items():
        if not f.provided:
            status[slot] = "not given"
        elif f.emb is None:
            status[slot] = "no face found"
            warns.append(f"{nice[slot]}: no face found, so it was left out.")
        else:
            status[slot] = "used"
            for w in f.warnings:
                warns.append(f"{nice[slot]}: {w}")
    return status, warns


def _clean_meta(meta: dict) -> dict:
    return {k: v for k, v in meta.items() if not k.startswith("_")}


def contact_sheet(results: list, cid: str):
    """All four labelled outputs on one image, 2x2, with the AI label under
    them: the one picture to download, so no single estimate travels alone."""
    from PIL import Image

    if len(results) != N_OUTPUTS:
        raise ValueError(f"the sheet needs all {N_OUTPUTS} outputs")
    tw = max(r.image.size[0] for r in results)
    th = max(r.image.size[1] for r in results)
    gap = max(4, tw // 64)
    sheet = Image.new("RGB", (2 * tw + 3 * gap, 2 * th + 3 * gap), (20, 20, 24))
    for i, r in enumerate(results):
        sheet.paste(r.image.convert("RGB"), (gap + (i % 2) * (tw + gap), gap + (i // 2) * (th + gap)))
    return be.stamp_label(sheet, title=f"Case {cid} | all four estimates together: "
                                       "none of them is the answer on its own")


def display_outputs(res: "CaseResult") -> tuple:
    """(image paths, captions) for the four slots. All four or nothing."""
    if len(res.scenarios) != N_OUTPUTS:
        raise ValueError(f"expected {N_OUTPUTS} outputs, got {len(res.scenarios)}: "
                         "outputs are only ever shown all together")
    return [r.path for r in res.scenarios], [slot_caption(r) for r in res.scenarios]


def run_case(backend, inp: CaseInput, out_dir: str, audit: Optional[grd.AuditLog] = None,
             operator: Optional[str] = None, allow_drive: bool = False) -> CaseResult:
    """Photos + context in -> attention + four labelled, scored outputs.
    Raises ValueError with a plain-English message on bad input.
    With `audit`, appends one hashed record per completed run."""
    cid = validate_case_id(inp.case_id)
    seed = validate_seed(inp.seed)
    if not inp.authorised:
        raise ValueError("Tick the authorised-use box first.")
    grd.refuse_drive(out_dir, allow_drive)
    if inp.child is None:
        raise ValueError("A photo of the child is required.")
    elapsed = resolve_elapsed(inp.current_age, inp.mode, inp.years, inp.target_age)
    conds = tuple(c for c in (inp.conditions or ()) if c and c != "none")
    tone = (inp.skin_tone or "unknown").strip().lower()
    if tone not in core.SKIN_TONES:
        raise ValueError(f"Skin tone should be one of: {', '.join(core.SKIN_TONES)}.")
    grey = core.is_greyscale_photo(inp.child)
    ctx = core.Context(current_age=float(inp.current_age), elapsed_years=elapsed,
                       conditions=conds, ethnicity=inp.ethnicity or "unknown",
                       gender=inp.gender or "unknown", skin_tone=tone, grey_input=grey)
    cal = getattr(backend, "cal", None)

    enc = backend.encode(inp.photos(), current_age=float(inp.current_age))
    errors, input_warnings = grd.input_checks(inp.photos(), enc.faces)
    if errors:
        raise ValueError(errors[0])
    status, warnings = _slot_status(enc)
    warnings = input_warnings + warnings + context_warnings(ctx)
    face_slots = core.null_detect_faces(enc.embeddings())
    if not face_slots["child"].present and not any(face_slots[s].present for s in be.PARENT_SLOTS):
        raise ValueError("No face could be found in any photo. Try a clearer, front-facing photo.")
    nominal = core.build_conditioning(face_slots, ctx,
                                      predicted_demographics=enc.predicted_demographics,
                                      calibration=cal)
    warnings += nominal.warnings

    scens = core.sample_scenarios(N_OUTPUTS, nominal.heritability, ctx.current_age, elapsed,
                                  conds, seed=seed)
    sconds = core.scenario_conditionings(face_slots, ctx, scens, enc.predicted_demographics, cal)

    child_emb = enc.faces["child"].emb
    parent_embs = {s: enc.faces[s].emb for s in be.PARENT_SLOTS if enc.faces[s].emb is not None}
    stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M%S")
    results, files, tags = [], [], []
    for i, (sc, cond) in enumerate(zip(scens, sconds)):
        title, sub = scenario_text(i, sc, scens[0])
        grd.assert_no_medical(title, conds)
        out = backend.generate(cond, ctx, sc.seed)
        scores = backend.score(out, child_emb, parent_embs, elapsed)
        if out.nsfw_flagged:
            warnings.append(f"{title}: blocked by the safety filter, counted as a failed output.")
        elif scores.get("monochrome"):
            warnings.append(f"{title}: came out black and white. Try another seed.")
        labelled = be.stamp_label(out.image, title=f"Case {cid} | {title}")
        meta = {"case_id": cid, "scenario": title, "scenario_detail": sub,
                "scenario_params": asdict(sc), "attention": cond.attention,
                "heritability": cond.heritability,
                "ip_adapter_scale": round(cond.ip_adapter_scale, 3),
                "appearance_age": round(cond.target_age, 2), "scores": scores,
                "backend": backend.name, "generation": _clean_meta(out.metadata),
                "shown_with": f"all {N_OUTPUTS} scenarios of this run"}
        tag = grd.watermark_tag(cid, stamp, seed, i)
        tags.append(tag)
        path = be.save_labelled(labelled, grd.scrub_medical(meta, conds), out_dir,
                                f"{cid}_{stamp}_scenario{i + 1}_age{round(cond.target_age)}",
                                watermark_tag=tag, allow_drive=allow_drive)
        files += [path, path[:-4] + ".json"]
        results.append(ScenarioResult(i, title, sub, sc, cond, labelled, path, scores))

    if len(results) != N_OUTPUTS:   # never hand back a partial set
        raise RuntimeError(f"expected {N_OUTPUTS} outputs, got {len(results)}")
    sheet_tag = grd.watermark_tag(cid, stamp, seed, "sheet")
    sheet = be.save_labelled(contact_sheet(results, cid),
                             {"case_id": cid, "contents": f"all {N_OUTPUTS} scenarios",
                              "files": [os.path.basename(r.path) for r in results]},
                             out_dir, f"{cid}_{stamp}_all-four", watermark_tag=sheet_tag,
                             allow_drive=allow_drive)
    files += [sheet, sheet[:-4] + ".json"]

    summary = {
        "label": AI_LABEL, "case_id": cid, "backend": backend.name,
        "medical_disclaimer": grd.MEDICAL_DISCLAIMER,
        "placeholder_images": bool(backend.is_placeholder),
        "inputs": {"current_age": ctx.current_age, "elapsed_years": elapsed,
                   "gender": ctx.gender, "ethnicity": ctx.ethnicity, "skin_tone": ctx.skin_tone,
                   "conditions": list(conds), "photos": status},
        "attention": nominal.attention, "heritability": nominal.heritability,
        "face_lock": round(nominal.ip_adapter_scale, 3),
        "appearance_age": round(nominal.target_age, 2), "warnings": warnings,
        "outputs": [{"scenario": r.title, "detail": r.subtitle, "scores": r.scores,
                     "file": os.path.basename(r.path), "watermark_tag": t}
                    for r, t in zip(results, tags)],
        "all_four": {"file": os.path.basename(sheet), "watermark_tag": sheet_tag},
    }
    sp = os.path.join(out_dir, f"{cid}_{stamp}_summary.json")
    with open(sp, "w") as fh:
        json.dump(grd.scrub_medical(summary, conds), fh, indent=2, default=str)
    files.append(sp)

    entry = None
    if audit is not None:
        entry = audit.append(grd.audit_record(
            cid, seed, inp.photos(),
            {"current_age": ctx.current_age, "elapsed_years": elapsed, "gender": ctx.gender,
             "ethnicity": ctx.ethnicity, "skin_tone": ctx.skin_tone, "conditions": sorted(conds)},
            backend.name, bool(backend.is_placeholder), [sc.seed for sc in scens],
            tags + [sheet_tag], operator=operator))
    return CaseResult(cid, ctx, nominal, results, warnings, files, backend.name,
                      bool(backend.is_placeholder), status, sheet=sheet,
                      downloads=[sheet, sp], audit_entry=entry)


# ---------------------------------------------------------------------------
# Rendering (plain strings, so they're testable)
# ---------------------------------------------------------------------------

def _esc(s) -> str:
    return (str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))


def attention_html(res: CaseResult) -> str:
    n = res.nominal
    rows = []
    for g in GROUPS:
        name, why = GROUP_TEXT[g]
        if g in n.attention:
            w = n.attention[g]
            rows.append(
                f'<div class="att-row"><div class="att-name">{name}</div>'
                f'<div class="att-bar"><div class="att-fill att-{g}" style="width:{w * 100:.1f}%"></div></div>'
                f'<div class="att-val">{w:.0%}</div><div class="att-why">{why}</div></div>')
        else:
            rows.append(
                f'<div class="att-row att-off"><div class="att-name">{name}</div>'
                f'<div class="att-bar"></div><div class="att-val">off</div>'
                f'<div class="att-why">No photo given, so it\'s masked out (zero, not guessed).</div></div>')
    lock = n.ip_adapter_scale
    lock_pos = (lock - core.IP_SCALE_MIN) / (core.IP_SCALE_MAX - core.IP_SCALE_MIN)
    h = n.heritability
    if h["mother"] + h["father"] > 0:
        herit = f"mum {h['mother']:.0%} / dad {h['father']:.0%}"
    else:
        herit = "no parent photos"
    warns = "".join(f"<li>{_esc(w)}</li>" for w in res.warnings) or "<li>None.</li>"
    return f"""
<div class="att-wrap">
  <div class="att-head">How much each input counts (attention, patent claims 1 and 7)</div>
  {''.join(rows)}
  <div class="att-facts">
    <div><b>Face lock</b> {lock:.2f}
      <span class="lock-scale"><span class="lock-dot" style="left:{lock_pos * 100:.0f}%"></span></span>
      <span class="muted">{core.IP_SCALE_MIN} loose ... {core.IP_SCALE_MAX} tight</span></div>
    <div><b>Family split</b> {herit} <span class="muted">(who the child looks more like)</span></div>
    <div><b>Appearance age</b> {n.target_age:.1f}
      <span class="muted">({res.ctx.current_age:g} + {res.ctx.elapsed_years:g} yrs, adjusted for medical info)</span></div>
  </div>
  <div class="att-head">Warnings</div>
  <ul class="att-warn">{warns}</ul>
</div>"""


SCORE_HEADERS = ["Output", "Looks (age)", "Face lock", "Like the child", "Real people keep",
                 "Like mum", "Like dad", "Verdict"]


def _fmt(v):
    return "-" if v is None else (f"{v:.2f}" if isinstance(v, float) else str(v))


def score_rows(res: CaseResult) -> list:
    rows = []
    for r in res.scenarios:
        s = r.scores
        mum = s.get("sim_mother", s.get("sim_mother_childhood"))
        dad = s.get("sim_father", s.get("sim_father_childhood"))
        rows.append([f"Scenario {r.index + 1}", f"{r.cond.target_age:.1f}",
                     f"{r.cond.ip_adapter_scale:.2f}", _fmt(s.get("sim_child")),
                     _fmt(s.get("expected_sim")), _fmt(mum), _fmt(dad), _fmt(s.get("verdict"))])
    return rows


def slot_caption(r: ScenarioResult) -> str:
    s = r.scores
    parts = [f"**{r.title}**", f"<span class='muted'>{r.subtitle}</span>"]
    sim = s.get("sim_child")
    if sim is not None:
        parts.append(f"like the child **{sim:.2f}** (a real person keeps ~{s.get('expected_sim', 0):.2f})")
    parts.append(f"verdict: `{s.get('verdict', 'n/a')}`")
    return "  \n".join(parts)


def empty_caption(i: int) -> str:
    name = "most likely" if i == 0 else "a variation"
    return f"**Scenario {i + 1}: {name}**  \n<span class='muted'>waiting for a run</span>"


# ---------------------------------------------------------------------------
# Drawn sample faces (FakeBackend rehearsal only: not real people)
# ---------------------------------------------------------------------------

def sample_face(kind: str):
    """Cartoon faces so the demo can be rehearsed without any real photo.
    They won't pass ArcFace's face detector, so they're FakeBackend-only."""
    from PIL import Image, ImageDraw

    palette = {"child": ((250, 220, 190), (110, 70, 40)), "mother": ((235, 200, 170), (60, 40, 30)),
               "father": ((225, 190, 160), (40, 30, 25)), "mother_childhood": ((245, 215, 185), (70, 45, 30)),
               "father_childhood": ((240, 205, 175), (50, 35, 25))}
    skin, hair = palette[kind]
    s = 256
    img = Image.new("RGB", (s, s), (200, 210, 220))
    d = ImageDraw.Draw(img)
    big = kind in ("mother", "father")
    r = 80 if big else 70
    d.ellipse([s / 2 - r - 6, 40, s / 2 + r + 6, 40 + 2 * r], fill=hair)
    d.ellipse([s / 2 - r, 55, s / 2 + r, 55 + 2.2 * r], fill=skin)
    for dx in (-30, 30):
        d.ellipse([s / 2 + dx - 8, 125, s / 2 + dx + 8, 141], fill=(40, 40, 40))
    d.arc([s / 2 - 28, 150, s / 2 + 28, 190], 20, 160, fill=(150, 60, 60), width=4)
    d.text((8, s - 18), "drawn sample, not a real person", fill=(60, 60, 60))
    return img


# ---------------------------------------------------------------------------
# Gradio UI
# ---------------------------------------------------------------------------

HOW_IT_WORKS = f"""
**The problem.** A child has been missing for years. Investigators have an old photo. What might
they look like now? Nobody knows for sure, so this system gives **four** plausible versions, not one
confident guess.

**What goes in.** The child's photo (required), optionally both parents now and as kids, and context:
the child's age, how many years have passed, gender, ethnicity, skin tone as the family describes it, and
medical conditions that change how
fast someone develops.

**What happens.**
1. **Faces to fingerprints.** Every photo becomes a 512-number face fingerprint (ArcFace). Missing
   photos become zeros and are masked out, never guessed (patent claims 4 and 11).
2. **Medical and time adjustment.** The years are adjusted for conditions that slow or speed up
   development, so "8 years" might look more like 7 (claim 5). {grd.MEDICAL_DISCLAIMER}
3. **Who does the child look like?** The child is compared with each parent, and the parent they
   resemble more counts more (heritability, claim 8).
4. **Attention.** The system decides how much to trust each source. Short gap: mostly the child's own
   photo. Long gap: parents and context matter more. That decision also sets the **face lock**: how
   tightly the generator sticks to the child's face. Loose lock = room to age (claims 1 and 7).
5. **Four outputs.** It reruns with slightly different family weights and development speeds, giving
   four plausible faces (claims 10 and 12), always shown together: none of them is the answer on its
   own. Each one is scored: does it still resemble the child's photo, about as much as a real person
   does after that many years?

**What it isn't.** {AI_LABEL} Not evidence, and not an identification of anyone. Similarity scores come
from a face model that ignores age, so they measure resemblance to the child's photo, not age, and a
high score does not mean an output is the child.

**Guardrails.** Authorised use only (tick box), every run goes in an audit log as hashes (no photos,
no names), every image carries the visible AI label plus an invisible watermark, and medical
conditions are never written on an image or into a saved file.
"""


def banner_text(keep_days: Optional[float] = None) -> str:
    kept = ("Uploads and outputs are deleted when you close this tab." if not keep_days else
            f"Outputs are kept on this machine for {keep_days:g} days, then deleted. "
            "Nothing goes to Google Drive.")
    return (f"<b>Every face here is an AI estimate.</b> {AI_LABEL} The four outputs are possibilities, "
            f"always shown together, and none of them identifies anyone. Cases are referred to by "
            f"case ID only, never by name. {kept}")


DOWNLOAD_LABEL = ("Download: all four together on one sheet + the summary "
                  "(every file carries the AI label and an invisible watermark)")

CSS = """
.ai-banner {border-left: 4px solid #e0a100; padding: 8px 12px; background: rgba(224,161,0,0.10); border-radius: 6px;}
.placeholder-banner {border-left: 4px solid #c0392b; padding: 8px 12px; background: rgba(192,57,43,0.10); border-radius: 6px;}
.muted {opacity: 0.7; font-size: 0.92em;}
.att-wrap {font-size: 0.95em;}
.att-head {font-weight: 600; margin: 6px 0 8px;}
.att-row {display: grid; grid-template-columns: 130px 1fr 48px; gap: 4px 10px; align-items: center; margin-bottom: 8px;}
.att-why {grid-column: 1 / 4; opacity: 0.7; font-size: 0.88em; margin-top: -2px;}
.att-bar {height: 14px; border-radius: 7px; background: rgba(127,127,127,0.18); overflow: hidden;}
.att-fill {height: 100%; border-radius: 7px;}
.att-child {background: #3b82f6;} .att-parents {background: #10b981;}
.att-parents_childhood {background: #8b5cf6;} .att-context {background: #f59e0b;}
.att-off {opacity: 0.55;}
.att-val {text-align: right; font-variant-numeric: tabular-nums; font-weight: 600;}
.att-facts > div {margin: 4px 0;}
.lock-scale {display: inline-block; position: relative; width: 120px; height: 6px; border-radius: 3px;
  background: linear-gradient(90deg, #f59e0b, #3b82f6); margin: 0 8px; vertical-align: middle;}
.lock-dot {position: absolute; top: -4px; width: 14px; height: 14px; margin-left: -7px; border-radius: 50%;
  background: var(--body-text-color, #222); border: 2px solid var(--background-fill-primary, #fff);}
.att-warn {margin: 0; padding-left: 18px;}
"""


def _session_dir(root: str, request) -> str:
    sid = getattr(request, "session_hash", None) or "local"
    return os.path.join(root, re.sub(r"[^A-Za-z0-9]", "", sid) or "local")


def _gradio_major(gr) -> int:
    try:
        return int(str(gr.__version__).split(".")[0])
    except ValueError:
        return 0


def _no_download_kwargs(gr6: bool) -> dict:
    """Output images get no download/share buttons (only the all-four sheet
    can be downloaded). Gradio 5: show_*_button=False; Gradio 6 replaced those
    with a `buttons` list (bug AG)."""
    if gr6:
        return {"buttons": ["fullscreen"]}
    return {"show_download_button": False, "show_share_button": False}


def build_app(backend, out_root: Optional[str] = None, keep_days: Optional[float] = None,
              audit: Optional[grd.AuditLog] = None, allow_drive: bool = False):
    """The gr.Blocks app. By default outputs go to a per-browser-session temp
    folder that's deleted when the tab closes; Gradio's own upload cache is
    swept every few minutes and wiped on restart.
    keep_days: keep outputs under out_root for that many days instead (purged
    at start and before every run). audit: where runs are logged (default
    guardrails.DEFAULT_AUDIT_PATH, never Drive unless allow_drive)."""
    import gradio as gr
    gr6 = _gradio_major(gr) >= 6

    if out_root is None:
        out_root = tempfile.mkdtemp(prefix="agedemo-out-")
        atexit.register(shutil.rmtree, out_root, True)
    grd.refuse_drive(out_root, allow_drive)
    if keep_days is not None:
        grd.purge_old_outputs(out_root, keep_days)
    if audit is None:
        audit = grd.AuditLog(allow_drive=allow_drive)

    # Gradio 6 moved css/theme to launch() (bug AG); Gradio 5 wants them here.
    look = {} if gr6 else {"css": CSS, "theme": gr.themes.Soft()}
    with gr.Blocks(title="Age progression demo", delete_cache=(300, 900), **look) as demo:
        gr.Markdown("# Multimodal probabilistic age progression\n"
                    "Patent MVP demo (Graphic Era University). Closed academic demo.")
        gr.HTML(f'<div class="ai-banner">{banner_text(keep_days)}</div>')
        if backend.is_placeholder:
            gr.HTML('<div class="placeholder-banner"><b>Rehearsal mode:</b> running on '
                    f"{_esc(backend.name)}. Images are drawn placeholders; the attention and "
                    "scenario numbers are real code paths fed with made-up face fingerprints.</div>")
        with gr.Accordion("How it works (read this first)", open=False):
            gr.Markdown(HOW_IT_WORKS)

        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=320):
                gr.Markdown("### 1. The case")
                case_id = gr.Textbox(label="Case ID (never a name)", placeholder="e.g. CASE-0412",
                                     max_lines=1)
                child = gr.Image(label="Child's photo (required)", type="pil", sources=["upload"],
                                 height=220)
                current_age = gr.Number(label="Child's age in the photo", value=None, minimum=0,
                                        maximum=core.MAX_AGE)
                mode = gr.Radio([("Years passed", "years"), ("Target age", "target")], value="years",
                                label="I know the...")
                years = gr.Slider(0, 30, value=8, step=1, label="Years passed since the photo")
                target_age = gr.Number(label="Target age", value=None, visible=False)
                with gr.Accordion("2. Family photos (optional)", open=False):
                    with gr.Row():
                        mother = gr.Image(label="Mother now", type="pil", sources=["upload"], height=150)
                        father = gr.Image(label="Father now", type="pil", sources=["upload"], height=150)
                    with gr.Row():
                        mother_c = gr.Image(label="Mother as a child", type="pil", sources=["upload"],
                                            height=150)
                        father_c = gr.Image(label="Father as a child", type="pil", sources=["upload"],
                                            height=150)
                with gr.Accordion("3. Context (optional)", open=False):
                    gender = gr.Dropdown(list(core.GENDERS), value="unknown", label="Gender")
                    ethnicity = gr.Dropdown(list(core.ETHNICITIES), value="unknown", label="Ethnicity",
                                            info=ETHNICITY_HINT)
                    skin_tone = gr.Dropdown(list(core.SKIN_TONES), value="unknown",
                                            label="Skin tone (as the family describes it)",
                                            info="Optional, never guessed from the photo. Helps when one "
                                                 "ethnicity word doesn't fit, e.g. a light-skinned Black "
                                                 "or mixed-heritage child.")
                    conditions = gr.CheckboxGroup(CONDITION_CHOICES, label="Medical conditions",
                                                  info=grd.MEDICAL_DISCLAIMER)
                    seed = gr.Number(label=f"Seed, 0 to {SEED_MAX:,} (same seed = same four outputs)", value=0,
                                     precision=0, minimum=0, maximum=SEED_MAX)
                authorised = gr.Checkbox(value=False, label=grd.AUTHORISED_USE_TEXT)
                run = gr.Button("Generate four estimates", variant="primary")
                if backend.is_placeholder:
                    sample = gr.Button("Fill with drawn sample faces", variant="secondary")
                status = gr.Markdown()

            with gr.Column(scale=6, min_width=420):
                gr.Markdown("### What the system decided")
                att = gr.HTML('<div class="muted">Run a case to see how much each input counts.</div>')
                gr.Markdown("### Four possible faces (always shown together)")
                imgs, caps = [], []
                for row in range(2):
                    with gr.Row():
                        for col in range(2):
                            i = row * 2 + col
                            with gr.Column(min_width=200):
                                # caption below names the slot; a label badge would cover the image
                                imgs.append(gr.Image(label=f"Scenario {i + 1}", show_label=False,
                                                     type="filepath", interactive=False, height=300,
                                                     format="png", **_no_download_kwargs(gr6)))
                                caps.append(gr.Markdown(empty_caption(i)))
                gr.Markdown("### Scores")
                table = gr.Dataframe(headers=SCORE_HEADERS, interactive=False, wrap=True)
                gr.Markdown("<span class='muted'>Similarity runs 0 (strangers ~0.05) to 1. "
                            "'Real people keep' is how similar a real person stays to their own photo "
                            "after this many years (FG-NET). Close to it = aged believably.</span>")
                files = gr.File(label=DOWNLOAD_LABEL, file_count="multiple", interactive=False)

        mode.change(lambda m: (gr.update(visible=m == "years"), gr.update(visible=m == "target")),
                    mode, [years, target_age])

        def on_run(cid, c, age, m, yrs, tgt, mo, fa, moc, fac, gen_, eth, tone, conds, sd, ok,
                   request: gr.Request):
            sdir = _session_dir(out_root, request)
            if keep_days is None:
                shutil.rmtree(sdir, ignore_errors=True)   # only the latest run is kept
            else:
                grd.purge_old_outputs(out_root, keep_days)
            inp = CaseInput(cid, c, age, m, yrs, tgt, mo, fa, moc, fac, gen_, eth,
                            tuple(conds or ()), sd, authorised=bool(ok), skin_tone=tone or "unknown")
            try:
                res = run_case(backend, inp, sdir, audit=audit,
                               operator=getattr(request, "username", None), allow_drive=allow_drive)
            except ValueError as e:
                raise gr.Error(str(e))
            paths, captions = display_outputs(res)
            note = (f"Done: case **{res.case_id}**, all {len(paths)} estimates shown together "
                    f"({'placeholders' if res.is_placeholder else res.backend_name}). Logged to "
                    "the audit log.")
            return ([note, attention_html(res)] + paths + captions + [score_rows(res), res.downloads])

        run.click(on_run, [case_id, child, current_age, mode, years, target_age, mother, father,
                           mother_c, father_c, gender, ethnicity, skin_tone, conditions, seed,
                           authorised],
                  [status, att] + imgs + caps + [table, files])

        if backend.is_placeholder:
            sample.click(lambda: ["DEMO-001", sample_face("child"), 7, sample_face("mother"),
                                  sample_face("father"), sample_face("mother_childhood"),
                                  sample_face("father_childhood")],
                         None, [case_id, child, current_age, mother, father, mother_c, father_c])

        def on_unload(request: gr.Request):
            shutil.rmtree(_session_dir(out_root, request), ignore_errors=True)

        if keep_days is None:   # with a retention period, the purge does the deleting
            demo.unload(on_unload)
    return demo


def check_auth(auth: Optional[tuple], share: bool = False) -> Optional[tuple]:
    """auth is optional locally, required with share=True. If given it must
    be (user, password) with a password of 8+ characters."""
    if share and not auth:
        raise ValueError("A public link needs a password: pass auth=(user, password).")
    if auth is None:
        return None
    if not (isinstance(auth, (tuple, list)) and len(auth) == 2 and all(auth)):
        raise ValueError("auth must be (user, password).")
    if len(str(auth[1])) < 8:
        raise ValueError("Use a password of at least 8 characters.")
    return tuple(auth)


def launch(backend, share: bool = False, auth: Optional[tuple] = None,
           server_name: str = "127.0.0.1", server_port: int = 7860,
           out_dir: Optional[str] = None, keep_days: Optional[float] = None,
           audit_path: Optional[str] = None, allow_drive: bool = False, **kw):
    """Start the app. Password optional (auth=(user, password)), required for
    a public link (share=True). out_dir + keep_days keep outputs for that many
    days; by default they're temporary. Nothing goes to Drive unless
    allow_drive=True."""
    auth = check_auth(auth, share)
    if out_dir is not None:
        grd.refuse_drive(out_dir, allow_drive)
        os.makedirs(out_dir, exist_ok=True)
    audit = grd.AuditLog(audit_path or grd.DEFAULT_AUDIT_PATH, allow_drive=allow_drive)
    if not os.environ.get("GRADIO_TEMP_DIR"):
        tmp = tempfile.mkdtemp(prefix="agedemo-uploads-")
        os.environ["GRADIO_TEMP_DIR"] = tmp
        atexit.register(shutil.rmtree, tmp, True)
    demo = build_app(backend, out_root=out_dir, keep_days=keep_days, audit=audit,
                     allow_drive=allow_drive)
    import gradio as gr
    if _gradio_major(gr) >= 6:   # Gradio 6 takes the look here, not in Blocks
        kw.setdefault("css", CSS)
        kw.setdefault("theme", gr.themes.Soft())
    return demo.launch(share=share, auth=auth, server_name=server_name,
                       server_port=server_port, **kw)


def main(argv=None):
    p = argparse.ArgumentParser(description="Age-progression demo app")
    p.add_argument("--backend", choices=("fake", "real"), default="fake")
    p.add_argument("--port", type=int, default=7860)
    p.add_argument("--share", action="store_true", help="public link (needs --password)")
    p.add_argument("--user", default="demo")
    p.add_argument("--password", default=os.environ.get("DEMO_PASSWORD"),
                   help="ask for a login (optional locally, required with --share)")
    p.add_argument("--out-dir", default=None,
                   help="keep outputs here (default: a temp folder wiped when the tab closes)")
    p.add_argument("--keep-days", type=float, default=None,
                   help="with --out-dir: delete outputs older than this many days (default 7)")
    p.add_argument("--audit-log", default=grd.DEFAULT_AUDIT_PATH)
    a = p.parse_args(argv)
    if a.share and not a.password:
        p.error("--share needs --password (or DEMO_PASSWORD): no open public links.")
    if a.keep_days is not None and not a.out_dir:
        p.error("--keep-days needs --out-dir (otherwise outputs are deleted when the tab closes).")
    keep = (7.0 if a.keep_days is None else a.keep_days) if a.out_dir else None
    bk = be.FakeBackend() if a.backend == "fake" else be.RealBackend()
    return launch(bk, share=a.share, auth=(a.user, a.password) if a.password else None,
                  server_port=a.port, out_dir=a.out_dir, keep_days=keep, audit_path=a.audit_log)


if __name__ == "__main__":
    main()
