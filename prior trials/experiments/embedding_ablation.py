"""
Does the face embedding actually do anything?

A fair question, raised after noticing that a group photo of white actors, prompted
"South Asian", produced South Asian teenagers — i.e. ethnicity came entirely from
text. If age is also text-driven (it is) and ethnicity is text-driven, what is the
ArcFace embedding contributing?

This settles it by ablation instead of argument. Same seed, same prompt, three
different conditioning vectors:

    REAL    the child's actual ArcFace embedding
    ZERO    a 512-d zero vector (what a missing parent gets)
    RANDOM  a random unit vector

If all three produce similar faces, the embedding is decorative and the pipeline is
an expensive text-to-image prompt. If REAL differs from ZERO/RANDOM, it is doing
work — and the similarity numbers say how much.

Paste as notebook cells after Phase 2 setup has run.
"""

# =============================================================================
# BLOCK 1 — what is actually being fed in?
# =============================================================================
# Shows the input image AND the aligned 112x112 crop ArcFace actually sees. These
# are different things, and the difference matters: on a group photo the detector
# returns several faces and stage_a_input_acquisition silently takes faces[0].

def show_what_arcface_sees(image, label):
    """Render the input alongside every face detected in it, marking which one
    faces[0] picks — i.e. which identity the pipeline is actually conditioning on."""
    img_bgr = cv2.imread(image) if isinstance(image, str) else image
    faces = face_app.get(img_bgr)

    if not faces:  # tight crops often fail detection; mirror load_face_embedding's retry
        h, w = img_bgr.shape[:2]
        s = max(1.0, 320.0 / min(h, w))
        up = cv2.resize(img_bgr, (int(w * s), int(h * s)), interpolation=cv2.INTER_CUBIC)
        pad = int(0.3 * min(up.shape[:2]))
        img_bgr = cv2.copyMakeBorder(up, pad, pad, pad, pad, cv2.BORDER_REPLICATE)
        faces = face_app.get(img_bgr)

    n = len(faces)
    fig, axes = plt.subplots(1, n + 1, figsize=(3 * (n + 1), 3.4))
    if n == 0:
        axes = [axes]
    axes[0].imshow(img_bgr[:, :, ::-1])
    axes[0].set_title(f"{label}\nfull image — {n} face(s) detected", fontsize=9)
    axes[0].axis("off")

    for i, f in enumerate(faces):
        crop = face_align.norm_crop(img_bgr, landmark=f.kps, image_size=112)
        axes[i + 1].imshow(crop[:, :, ::-1])
        used = "  <-- USED (faces[0])" if i == 0 else ""
        axes[i + 1].set_title(f"face[{i}] 112x112{used}", fontsize=9,
                              color="red" if i == 0 else "black")
        axes[i + 1].axis("off")
    plt.tight_layout()
    plt.show()

    if n > 1:
        print(f"  !! {n} faces detected. The pipeline conditions on faces[0] only, and")
        print(f"     insightface does not guarantee a stable ordering — this is a poor")
        print(f"     test input for anything identity-related.")
    return faces


print("=" * 70)
print("WHAT THE PIPELINE IS ACTUALLY CONDITIONING ON")
print("=" * 70)
print("\n--- the synthetic smoke-test input (insightface bundled sample) ---")
show_what_arcface_sees(sample_img, "sample_img")

_fid = sorted(complete)[0]
_role = "D" if "D" in complete[_fid] else "S"
print(f"\n--- a real TSKinFace child ({_fid}) ---")
show_what_arcface_sees(complete[_fid][_role], f"{_fid} child")


# =============================================================================
# BLOCK 2 — the ablation
# =============================================================================

FAMILY_ID = sorted(complete)[0]
SEEDS = [11111, 22222, 33333]
TARGET_AGE, CURRENT_AGE = 18, 10
ETHNICITY = "White/Caucasian"   # set to match the family you picked
RUN_ID = time.strftime("%Y%m%d-%H%M%S")

fam = complete[FAMILY_ID]
child_role = "D" if "D" in fam else "S"
gender = "female" if child_role == "D" else "male"

child_emb = load_face_embedding(fam[child_role])
prompt = build_prompt(TARGET_AGE, ETHNICITY, gender)

rng = np.random.default_rng(0)
random_vec = rng.normal(size=FACE_EMBED_DIM).astype(np.float32)
random_vec /= np.linalg.norm(random_vec)

CONDITIONS = [
    ("REAL   (child embedding)", child_emb),
    ("ZERO   (512-d zeros)", np.zeros(FACE_EMBED_DIM, dtype=np.float32)),
    ("RANDOM (random unit vec)", random_vec),
]

print(f"\nFamily {FAMILY_ID}   prompt: {prompt}\n")

def gen_with_embedding(emb, seed):
    """Bypass the fusion MLP and feed a raw embedding straight to IP-Adapter, so the
    only variable is the conditioning vector itself."""
    t = torch.from_numpy(emb).float().to("cuda")
    if t.norm() > 0:
        t = t / t.norm()
    pos = t.view(1, 1, 1, -1).to(dtype=torch.float16)
    stacked = torch.cat([torch.zeros_like(pos), pos], dim=0)
    gen = torch.Generator(device="cuda").manual_seed(seed)
    return pipe(
        prompt=prompt, negative_prompt=FORENSIC_NEGATIVE_PROMPT,
        ip_adapter_image_embeds=[stacked], num_inference_steps=20,
        guidance_scale=7.0, generator=gen,
    ).images[0]


def identity_similarity(pil, ref_emb):
    bgr = cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)
    e = load_face_embedding(bgr, allow_precropped_fallback=False)
    return None if e is None else float(np.dot(e, ref_emb))


results, rows = {}, []
for label, emb in CONDITIONS:
    imgs = [gen_with_embedding(emb, s) for s in SEEDS]
    results[label] = imgs
    sims = [identity_similarity(im, child_emb) for im in imgs]
    ok = [s for s in sims if s is not None]
    # Age measured separately — ArcFace is age-invariant, so identity similarity cannot
    # tell us whether the face looks the target age. Observed: a grey-haired ~60-year-old
    # scored 0.356 against the real child, i.e. the identity metric was perfectly happy.
    est_ages = [estimate_apparent_age(im) for im in imgs]
    aged_ok = [a for a in est_ages if a is not None]
    rows.append({
        "conditioning": label,
        "mean sim to real child": round(sum(ok) / len(ok), 4) if ok else float("nan"),
        "per-seed sim": [round(s, 3) if s is not None else None for s in sims],
        "est_age": est_ages,
        "mean_est_age": round(sum(aged_ok) / len(aged_ok), 1) if aged_ok else None,
    })
    print(f"  {label}: sim={rows[-1]['mean sim to real child']}  "
          f"est_age={est_ages} (target {TARGET_AGE})")

print("\n" + "=" * 70)
print("ABLATION RESULT")
print("=" * 70)
ab = pd.DataFrame(rows)
with pd.option_context("display.max_colwidth", None):
    display(ab)
ab.to_csv(f"outputs/{RUN_ID}_embedding_ablation.csv", index=False)

real = ab.loc[0, "mean sim to real child"]
zero = ab.loc[1, "mean sim to real child"]
rand = ab.loc[2, "mean sim to real child"]
margin = real - max(zero, rand)
print(f"\nREAL beats the best null baseline by {margin:+.4f}")
if margin < 0.05:
    print("=> The embedding is contributing little or nothing. The pipeline is")
    print("   effectively a text-to-image prompt with extra steps. Investigate")
    print("   ip_adapter_scale, and whether the FaceID adapter is actually engaged.")
else:
    print("=> The embedding IS doing work — REAL is meaningfully closer to the child")
    print("   than zero/random conditioning on the same seeds and prompt.")

# Look at them — the numbers alone won't show WHAT changed.
fig, axes = plt.subplots(len(CONDITIONS), len(SEEDS) + 1,
                         figsize=(3.5 * (len(SEEDS) + 1), 3.5 * len(CONDITIONS)))
fig.suptitle(f"Embedding ablation — {FAMILY_ID}. If rows look alike, the embedding does nothing.",
             fontweight="bold")
for r, (label, _) in enumerate(CONDITIONS):
    axes[r][0].imshow(_for_display(fam[child_role]))
    axes[r][0].set_title("REAL child\n(reference)", fontsize=9)
    axes[r][0].axis("off")
    for c, im in enumerate(results[label]):
        axes[r][c + 1].imshow(im)
        axes[r][c + 1].set_title(f"{label.split()[0]}  seed={SEEDS[c]}", fontsize=9)
        axes[r][c + 1].axis("off")
        im.save(f"outputs/{RUN_ID}_ablate_{label.split()[0]}_s{SEEDS[c]}.png")
plt.tight_layout()
plt.savefig(f"outputs/{RUN_ID}_embedding_ablation.png")
plt.show()
print(f"Saved to outputs/{RUN_ID}_embedding_ablation.*")
