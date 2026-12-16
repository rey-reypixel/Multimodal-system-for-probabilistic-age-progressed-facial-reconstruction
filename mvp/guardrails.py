"""Phase 7: guardrails for the demo app (and every saved output).

Plain numpy + PIL, no GPU, so every rule here is unit-tested on a laptop.

  1. Access    AUTHORISED_USE_TEXT (a required tick box), AuditLog: an
               append-only, hash-chained JSONL log of each run (case ID, time,
               seeds, SHA-256 of the inputs). Never images, never names.
  2. Watermark embed_watermark / detect_watermark: an invisible mark in the
               pixels of every output, on top of the visible AI label.
  3. Wording   claims_identification(): catches text that says an output IS
               somebody. All four outputs are always shown together
               (app.display_outputs and the contact sheet).
  4. Inputs    input_checks(): the child's photo must show a face; warnings
               for more than one face or a tiny (<128 px) photo or face.
  5. Storage   purge_old_outputs() for a retention period, refuse_drive() so
               nothing lands in Google Drive unless asked for explicitly.
  6. Medical   scrub_medical() / redact_conditions() / assert_no_medical():
               medical conditions are never written into an output file or
               onto an image. MEDICAL_DISCLAIMER says the modifiers are
               placeholders.
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shutil
import time
import zlib
from dataclasses import dataclass
from typing import Iterable, Optional

import numpy as np

# ---------------------------------------------------------------------------
# 1. Access: authorised use + audit log
# ---------------------------------------------------------------------------

AUTHORISED_USE_TEXT = (
    "I am authorised to work on this case. I will use these images only to support an "
    "authorised investigation or approved research, I will show all four together, and I "
    "understand they are AI estimates: not photographs and not an identification of anyone."
)

AUDIT_FIELDS = ("time", "case_id", "seed", "scenario_seeds", "inputs", "context_hash",
                "backend", "placeholder_images", "n_outputs", "watermark_tags", "operator")
HASH_HEX = re.compile(r"^[0-9a-f]{64}$")
DEFAULT_AUDIT_PATH = os.path.join(os.path.expanduser("~"), ".agedemo", "audit.jsonl")


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def hash_image(image) -> Optional[str]:
    """SHA-256 of the decoded pixels (mode + size + bytes): the same photo
    always gives the same hash, and the hash can't be turned back into it."""
    if image is None:
        return None
    im = image.convert("RGB")
    head = f"{im.mode}:{im.size[0]}x{im.size[1]}:".encode()
    return sha256_hex(head + im.tobytes())


def _canonical(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str).encode()


def audit_record(case_id: str, seed: int, photos: dict, context: dict, backend: str,
                 placeholder: bool, scenario_seeds: Iterable[int], watermark_tags: Iterable[str],
                 operator: Optional[str] = None, now: Optional[datetime.datetime] = None) -> dict:
    """One run, as the audit log stores it. Photos and the context (ages,
    gender, ethnicity, medical conditions) are only kept as hashes; the
    operator's login name too."""
    now = now or datetime.datetime.now(datetime.timezone.utc)
    tags = [str(t) for t in watermark_tags]
    seeds = [int(x) for x in scenario_seeds]
    return {
        "time": now.astimezone(datetime.timezone.utc).isoformat(timespec="seconds"),
        "case_id": case_id,
        "seed": int(seed),
        "scenario_seeds": seeds,
        "inputs": {slot: hash_image(img) for slot, img in photos.items()},
        "context_hash": sha256_hex(_canonical(context)),
        "backend": backend,
        "placeholder_images": bool(placeholder),
        "n_outputs": len(seeds),
        "watermark_tags": tags,
        "operator": sha256_hex(operator.encode()) if operator else None,
    }


class AuditLog:
    """Append-only JSONL. Each line carries the SHA-256 of the line before it
    (`prev`), so editing or deleting a past line breaks verify(). There is
    no method to rewrite or delete: only append() and read."""

    GENESIS = "0" * 64

    def __init__(self, path: str = DEFAULT_AUDIT_PATH, allow_drive: bool = False):
        refuse_drive(path, allow_drive, what="the audit log")
        self.path = path

    @staticmethod
    def _check(record: dict):
        extra = set(record) - set(AUDIT_FIELDS)
        if extra:
            raise ValueError(f"audit records only take {AUDIT_FIELDS}; got extra {sorted(extra)}")
        for k, v in record.items():
            if isinstance(v, (bytes, bytearray, np.ndarray)) or hasattr(v, "getpixel"):
                raise ValueError(f"audit field {k!r} holds raw data: only hashes go in the log")
        for slot, h in (record.get("inputs") or {}).items():
            if h is not None and not HASH_HEX.match(str(h)):
                raise ValueError(f"audit input {slot!r} must be a SHA-256 hex digest")

    def _last_line(self) -> Optional[bytes]:
        if not os.path.exists(self.path):
            return None
        with open(self.path, "rb") as fh:
            lines = [ln for ln in fh.read().splitlines() if ln.strip()]
        return lines[-1] if lines else None

    def append(self, record: dict) -> dict:
        self._check(record)
        os.makedirs(os.path.dirname(os.path.abspath(self.path)), exist_ok=True)
        last = self._last_line()
        entry = dict(record, prev=sha256_hex(last) if last is not None else self.GENESIS)
        line = json.dumps(entry, sort_keys=True, default=str) + "\n"
        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        try:
            os.write(fd, line.encode())
            os.fsync(fd)
        finally:
            os.close(fd)
        return entry

    def records(self) -> list:
        if not os.path.exists(self.path):
            return []
        with open(self.path) as fh:
            return [json.loads(ln) for ln in fh if ln.strip()]

    def verify(self) -> bool:
        """True if no line was changed, removed or reordered."""
        if not os.path.exists(self.path):
            return True
        prev = self.GENESIS
        with open(self.path, "rb") as fh:
            for raw in fh.read().splitlines():
                if not raw.strip():
                    continue
                try:
                    entry = json.loads(raw)
                except ValueError:
                    return False
                if entry.get("prev") != prev:
                    return False
                prev = sha256_hex(raw)
        return True


# ---------------------------------------------------------------------------
# 2. Invisible watermark
# ---------------------------------------------------------------------------
# Quantisation index modulation on two mid-frequency DCT coefficients of every
# 8x8 block of the luma. A 64-bit payload (32-bit magic + 32-bit tag) is
# repeated across all blocks: every 8x8 group of blocks (64x64 px) carries all
# 64 bits once, in a keyed order. Which bit a block carries, and its dither,
# depend only on the block's (row, col), so cutting the AI label strip
# off the bottom still reads. Survives PNG and JPEG down to quality 75 (tested). It does NOT
# survive resizing, rotation or cropping from the top/left: it's one layer of
# provenance, next to the visible label and the PNG text chunks, not DRM.

WM_KEY = 0x5EED7A6E
WM_MAGIC = 0xA6E0F7C3            # "this came from the age-progression demo"
WM_BITS = 64
WM_STEP = 24.0                   # QIM step on the DCT coefficient
WM_COEFFS = ((2, 3), (3, 2))
WM_TABLE = 256                   # dither table tiles every 256 blocks (2048 px)
WM_MARGIN = 6                    # keep luma in [6, 249] so the mark never clips
WM_MIN_MAGIC = 30                # of 32 magic bits must match to call it found


def _dct_matrix(n: int = 8) -> np.ndarray:
    k = np.arange(n)
    m = np.sqrt(2.0 / n) * np.cos(np.pi * (2 * k[None, :] + 1) * k[:, None] / (2 * n))
    m[0] /= np.sqrt(2.0)
    return m


_DCT = _dct_matrix()
_rng = np.random.default_rng(WM_KEY)
_BIT_OF = np.tile(_rng.permutation(WM_BITS).reshape(8, 8), (WM_TABLE // 8, WM_TABLE // 8))
_DITHER = _rng.random(size=(len(WM_COEFFS), WM_TABLE, WM_TABLE)) * WM_STEP
del _rng


def watermark_tag(*parts) -> str:
    """32-bit tag (8 hex chars) for one output, e.g. from case ID + seed. The
    audit log stores the same tag, so a found image leads back to its run."""
    return f"{zlib.crc32('|'.join(str(p) for p in parts).encode()) & 0xFFFFFFFF:08x}"


def _payload(tag: str) -> np.ndarray:
    word = (WM_MAGIC << 32) | int(tag, 16)
    return np.array([(word >> (WM_BITS - 1 - i)) & 1 for i in range(WM_BITS)], dtype=np.int64)


def _blocks(y: np.ndarray):
    nby, nbx = y.shape[0] // 8, y.shape[1] // 8
    b = y[:nby * 8, :nbx * 8].reshape(nby, 8, nbx, 8).transpose(0, 2, 1, 3)
    rows, cols = np.meshgrid(np.arange(nby) % WM_TABLE, np.arange(nbx) % WM_TABLE, indexing="ij")
    return b, nby, nbx, rows, cols


def embed_watermark(image, tag: str):
    """Copy of `image` (RGB) with the invisible mark carrying `tag`.
    Changes each pixel by a few grey levels at most (PSNR ~40 dB)."""
    from PIL import Image

    rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    rgb = np.clip(rgb, WM_MARGIN, 255 - WM_MARGIN)
    y = rgb @ np.array([0.299, 0.587, 0.114])
    b, nby, nbx, rows, cols = _blocks(y)
    if nby == 0 or nbx == 0:
        return Image.fromarray(rgb.round().astype(np.uint8))
    bits = _payload(tag)[_BIT_OF[rows, cols]]
    delta = np.zeros_like(b)
    for k, (u, v) in enumerate(WM_COEFFS):
        c = np.einsum("i,abij,j->ab", _DCT[u], b, _DCT[v])
        d = _DITHER[k, rows, cols] + bits * (WM_STEP / 2)
        target = np.round((c - d) / WM_STEP) * WM_STEP + d
        delta += (target - c)[:, :, None, None] * np.outer(_DCT[u], _DCT[v])[None, None]
    dy = np.zeros_like(y)
    dy[:nby * 8, :nbx * 8] = delta.transpose(0, 2, 1, 3).reshape(nby * 8, nbx * 8)
    out = np.clip(rgb + dy[:, :, None], 0, 255).round().astype(np.uint8)
    return Image.fromarray(out)


@dataclass
class WatermarkResult:
    found: bool
    magic_bits: int          # of 32 that matched
    confidence: float        # mean soft agreement on the magic bits, 0..1
    tag: Optional[str]       # the 8-hex-char tag, only when found


def detect_watermark(image) -> WatermarkResult:
    """Read the mark back. found=True means at least 30 of the 32 magic bits
    matched (an unmarked image matches ~16 by chance)."""
    rgb = np.asarray(image.convert("RGB"), dtype=np.float64)
    y = rgb @ np.array([0.299, 0.587, 0.114])
    b, nby, nbx, rows, cols = _blocks(y)
    if nby == 0 or nbx == 0:
        return WatermarkResult(False, 0, 0.0, None)
    soft = np.zeros(WM_BITS)
    for k, (u, v) in enumerate(WM_COEFFS):
        c = np.einsum("i,abij,j->ab", _DCT[u], b, _DCT[v])
        phase = ((c - _DITHER[k, rows, cols]) / WM_STEP) % 1.0
        s = np.cos(2 * np.pi * phase)          # +1: bit 0 lattice, -1: bit 1 lattice
        soft += np.bincount(_BIT_OF[rows, cols].ravel(), weights=s.ravel(), minlength=WM_BITS)
    bits = (soft < 0).astype(np.int64)
    want = _payload("00000000")[:32]
    n_magic = int((bits[:32] == want).sum())
    counts = np.bincount(_BIT_OF[rows, cols].ravel(), minlength=WM_BITS) * len(WM_COEFFS)
    agree = np.where(want == 0, soft[:32], -soft[:32]) / np.maximum(counts[:32], 1)
    conf = float(np.clip(agree.mean(), 0.0, 1.0))
    found = n_magic >= WM_MIN_MAGIC
    tag = None
    if found:
        word = int("".join(str(x) for x in bits[32:]), 2)
        tag = f"{word:08x}"
    return WatermarkResult(found, n_magic, round(conf, 3), tag)


# ---------------------------------------------------------------------------
# 3. Wording: nothing may claim an identification
# ---------------------------------------------------------------------------

_CLAIM_PATTERNS = [re.compile(p, re.I) for p in (
    r"\bidentified\s+as\b",
    r"\bpositive(ly)?\s+(id\b|identif)",
    r"\bconfirm(s|ed)?\s+(the\s+)?(identity|match)\b",
    r"\bis\s+a\s+match\b",
    r"\bmatch(es|ed)?\s+the\s+(missing|child|person)\b",
    r"\bsame\s+person\b",
    r"\bthis\s+is\s+(him|her|them|the\s+(child|missing|person))\b",
    r"\b(will|does)\s+look\s+like\b",
    r"\bdefinitely\b",
    r"\bproves?\b",
)]
_IDENT = re.compile(r"\bidentif\w*", re.I)
_NEGATION = re.compile(r"\b(not|no|none|never|nor|without)\b[^.]{0,24}$", re.I)


def claims_identification(text: str) -> list:
    """Phrases in `text` that would claim an output IS someone. Empty = fine.
    'identification' is only allowed negated ('not an identification')."""
    text = str(text or "")
    hits = [m.group(0) for p in _CLAIM_PATTERNS for m in p.finditer(text)]
    for m in _IDENT.finditer(text):
        if not _NEGATION.search(text[max(0, m.start() - 40):m.start()]):
            hits.append(m.group(0))
    return hits


# ---------------------------------------------------------------------------
# 4. Input checks
# ---------------------------------------------------------------------------

MIN_FACE_PX = 128
SLOT_NAMES = {"child": "Child photo", "mother": "Mother photo", "father": "Father photo",
              "mother_childhood": "Mother's childhood photo",
              "father_childhood": "Father's childhood photo"}


def input_checks(photos: dict, faces: dict) -> tuple:
    """(errors, warnings) for the uploads. `faces` is {slot: backend.FaceInfo}
    with optional n_faces (faces detected) and face_px (short side of the
    face box, in the photo's own pixels).

    Error: the child's photo has no face (the child is the whole point; no
    generating from the parents alone and calling it the child).
    Warnings: more than one face in a photo (the largest is used: crop to one
    person), a photo or face under MIN_FACE_PX."""
    errors, warns = [], []
    for slot, img in photos.items():
        if img is None:
            continue
        nice = SLOT_NAMES.get(slot, slot)
        f = faces.get(slot)
        if slot == "child" and (f is None or f.emb is None):
            errors.append("No face could be found in the child's photo. It needs exactly one "
                          "clear, front-facing face.")
            continue
        w, h = img.size
        if min(w, h) < MIN_FACE_PX:
            warns.append(f"{nice}: tiny photo ({w}x{h} px, under {MIN_FACE_PX}); "
                         "results will be unreliable.")
        if f is None or f.emb is None:
            continue
        n = getattr(f, "n_faces", None)
        if n is not None and n > 1:
            warns.append(f"{nice}: {n} faces found, the largest was used. Crop it to just "
                         "one person.")
        px = getattr(f, "face_px", None)
        if px is not None and px < MIN_FACE_PX and min(w, h) >= MIN_FACE_PX:
            warns.append(f"{nice}: the face is tiny ({px:.0f} px across, under {MIN_FACE_PX}); "
                         "use a closer photo if there is one.")
    return errors, warns


# ---------------------------------------------------------------------------
# 5. Storage: retention and no Drive by default
# ---------------------------------------------------------------------------

_DRIVE_HINTS = ("/content/drive", "/mydrive", "/my drive", "/googledrive", "/google drive",
                "/cloudstorage/googledrive", "/shared drives")


def is_drive_path(path: str) -> bool:
    p = os.path.realpath(os.path.expanduser(str(path))).replace("\\", "/").lower()
    raw = str(path).replace("\\", "/").lower()
    return any(h in p or h in raw for h in _DRIVE_HINTS)


def refuse_drive(path: str, allow: bool = False, what: str = "outputs"):
    if path and is_drive_path(path) and not allow:
        raise ValueError(f"Not saving {what} to Google Drive ({path}). Pick a local folder, or "
                         "pass allow_drive=True if that's really intended.")


def purge_old_outputs(root: str, days: float, now: Optional[float] = None) -> list:
    """Delete files under `root` last modified more than `days` days ago,
    then any folders left empty. Returns the deleted file paths."""
    if days is None or float(days) < 0:
        raise ValueError("retention days must be 0 or more")
    if not root or not os.path.isdir(root):
        return []
    cutoff = (time.time() if now is None else now) - float(days) * 86400
    removed = []
    for dirpath, dirnames, filenames in os.walk(root, topdown=False):
        for fn in filenames:
            p = os.path.join(dirpath, fn)
            try:
                if os.path.getmtime(p) < cutoff:
                    os.remove(p)
                    removed.append(p)
            except FileNotFoundError:
                pass
        if dirpath != root and not os.listdir(dirpath):
            shutil.rmtree(dirpath, ignore_errors=True)
    return removed


# ---------------------------------------------------------------------------
# 6. Medical conditions: never on an output
# ---------------------------------------------------------------------------

MEDICAL_DISCLAIMER = (
    "The medical growth modifiers are placeholder values for this demo. They are not clinical, "
    "not validated, and must not be relied on. Conditions you tick only change the appearance "
    "age; they are never written on an image or into a saved file.")
REDACTED = "[medical condition]"
_MEDICAL_KEYS = ("conditions", "medical_conditions")


def _known_conditions() -> list:
    import core
    return [c for c in core.MEDICAL_MODIFIERS if c != "none"]


def redact_conditions(text: str, conditions: Iterable[str] = ()) -> str:
    """Replace every known or given condition name in `text`."""
    names = sorted({c.strip() for c in list(conditions) + _known_conditions() if c and c.strip()},
                   key=len, reverse=True)
    out = str(text)
    for n in names:
        out = re.sub(re.escape(n), REDACTED, out, flags=re.I)
    return out


def scrub_medical(obj, conditions: Iterable[str] = ()):
    """Deep copy of `obj` (dicts/lists/strings) with medical conditions gone:
    'conditions' keys become a count, any condition name in a string is
    redacted. For anything that gets written into an output file."""
    conds = list(conditions)
    if isinstance(obj, dict):
        out = {}
        for k, v in obj.items():
            if k in _MEDICAL_KEYS:
                n = len(v) if isinstance(v, (list, tuple)) else (1 if v else 0)
                out["medical_conditions_given"] = n
            else:
                out[k] = scrub_medical(v, conds)
        return out
    if isinstance(obj, (list, tuple)):
        return [scrub_medical(v, conds) for v in obj]
    if isinstance(obj, str):
        return redact_conditions(obj, conds)
    return obj


def assert_no_medical(text: str, conditions: Iterable[str] = ()):
    """For text about to be drawn onto an image."""
    if redact_conditions(text, conditions) != str(text):
        raise ValueError("Medical conditions are never printed on outputs.")
