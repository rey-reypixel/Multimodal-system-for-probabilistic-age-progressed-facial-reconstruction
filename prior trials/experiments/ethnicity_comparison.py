"""
Ethnicity-conditioning experiment, across multiple families.

Paste these blocks into notebook cells AFTER the notebook's Phase 2 setup has run
(needs: complete, fusion_mlp, pipe, load_face_embedding, build_prompt,
stage_a_input_acquisition, stage_d_heritability_weighting, _for_display, etc).

Why this lives outside the notebook: the ethnicity question needs to be answered
across several families of different apparent ethnicity, not one. Running that as a
parameterised script beats copy-pasting a cell and editing a constant each time.
"""

# =============================================================================
# BLOCK 1 — contact sheet. Browse families and pick visually different ones.
# =============================================================================
# Deliberately NOT auto-classifying ethnicity. Automated racial classification is
# unreliable, and building one here would add a second thing to be wrong about on
# top of the problem we are trying to fix. A human picks, from the actual images.

BROWSE_N = 24
BROWSE_START = 0  # bump to page through more

fam_ids = sorted(complete)[BROWSE_START:BROWSE_START + BROWSE_N]
cols = 8
rows = (len(fam_ids) + cols - 1) // cols

fig, axes = plt.subplots(rows, cols, figsize=(2 * cols, 2.4 * rows))
fig.suptitle(f"TSKinFace children — families {BROWSE_START}-{BROWSE_START + len(fam_ids) - 1} "
             f"of {len(complete)}. Pick IDs to test.", fontweight="bold")
for ax, fid in zip(axes.flat, fam_ids):
    role = "D" if "D" in complete[fid] else "S"
    ax.imshow(_for_display(complete[fid][role]))
    ax.set_title(fid, fontsize=8)
    ax.axis("off")
for ax in axes.flat[len(fam_ids):]:
    ax.axis("off")
plt.tight_layout()
plt.show()
print(f"Total families: {len(complete)}")


# =============================================================================
# BLOCK 2 — run the three ethnicity variants across several families.
# =============================================================================
# The single-family result cannot settle this. SD1.5 skews toward light-skinned
# faces when ethnicity is unspecified, so "omit the label" could score well on a
# white family for entirely the wrong reason. Testing across families of different
# apparent ethnicity is what separates "this works" from "this happened to work".

COMPARE_FAMILIES = ["FMD-1"]      # <-- put your picked IDs here, e.g. ["FMD-1", "FMS-42", ...]
SEEDS = [11111, 22222]            # held fixed across variants AND families
TARGET_AGE, CURRENT_AGE = 18, 10

VARIANTS = [
    ("A: wrong label", "East Asian"),
    ("B: correct label", "White/Caucasian"),
    ("C: omitted", None),
]


def identity_similarity(generated_pil, reference_emb):
    """Cosine between a generated image's face embedding and a reference. Both are
    L2-normalised so the dot product IS the cosine. None if no face was found —
    itself a meaningful result (a generation too malformed for ArcFace to parse)."""
    bgr = cv2.cvtColor(np.array(generated_pil), cv2.COLOR_RGB2BGR)
    emb = load_face_embedding(bgr, allow_precropped_fallback=False)
    return None if emb is None else float(np.dot(emb, reference_emb))


def run_variant(fam, child_role, ethnicity, seeds):
    """One ethnicity setting, one image per seed, everything else held fixed."""
    child_emb, m_emb, m_present, f_emb, f_present = stage_a_input_acquisition(
        fam[child_role], fam["M"], fam["F"]
    )
    gender = "female" if child_role == "D" else "male"
    prompt = build_prompt(TARGET_AGE, ethnicity, gender)
    demo = torch.from_numpy(demographic_encoding(ethnicity or "Mixed/Other", gender)).to("cuda")
    age_gap = stage_b_temporal_medical_warping(CURRENT_AGE, TARGET_AGE, "none")

    child_t = torch.from_numpy(child_emb).float().to("cuda")
    blend, _ = stage_d_heritability_weighting(m_emb, m_present, f_emb, f_present, alpha=0.5)
    parent_t = torch.from_numpy(blend).float().to("cuda")
    gap_t = torch.tensor([age_gap], dtype=torch.float32, device="cuda")

    with torch.no_grad():
        fused = fusion_mlp(child_t, parent_t, gap_t, demo)
        pos = fused.view(1, 1, 1, -1).to(dtype=torch.float16)
        stacked = torch.cat([torch.zeros_like(pos), pos], dim=0)

    imgs = []
    for s in seeds:
        gen = torch.Generator(device="cuda").manual_seed(s)
        imgs.append(pipe(
            prompt=prompt, negative_prompt=FORENSIC_NEGATIVE_PROMPT,
            ip_adapter_image_embeds=[stacked], num_inference_steps=20,
            guidance_scale=7.0, generator=gen,
        ).images[0])
    return imgs, prompt


RUN_ID = time.strftime("%Y%m%d-%H%M%S")
all_rows, all_imgs = [], {}

for fid in COMPARE_FAMILIES:
    fam = complete[fid]
    child_role = "D" if "D" in fam else "S"
    ref = {
        "child": load_face_embedding(fam[child_role]),
        "mother": load_face_embedding(fam["M"]),
        "father": load_face_embedding(fam["F"]),
    }
    print(f"\n=== {fid} ({ROLE_NAMES[child_role]}) ===")

    for label, eth in VARIANTS:
        imgs, prompt = run_variant(fam, child_role, eth, SEEDS)
        all_imgs[(fid, label)] = imgs
        sims = {w: [identity_similarity(im, e) for im in imgs] for w, e in ref.items()}

        def _mean(v):
            ok = [x for x in v if x is not None]
            return sum(ok) / len(ok) if ok else float("nan")

        # Apparent age, measured separately from identity. ArcFace is age-INVARIANT by
        # design, so sim_child says nothing about whether the aging is right — a 60-year-old
        # version of the correct person scores high. These two columns answer different
        # questions and neither substitutes for the other.
        est_ages = [estimate_apparent_age(im) for im in imgs]
        aged_ok = [a for a in est_ages if a is not None]

        all_rows.append({
            "family": fid,
            "variant": label,
            "sim_child": round(_mean(sims["child"]), 4),
            "sim_mother": round(_mean(sims["mother"]), 4),
            "sim_father": round(_mean(sims["father"]), 4),
            "est_age": [a for a in est_ages],
            "mean_est_age": round(sum(aged_ok) / len(aged_ok), 1) if aged_ok else None,
            "age_err_vs_target": round(sum(abs(a - TARGET_AGE) for a in aged_ok) / len(aged_ok), 1) if aged_ok else None,
            "faces_found": f"{sum(x is not None for x in sims['child'])}/{len(imgs)}",
        })
        print(f"  {label:20s} sim_child={_mean(sims['child']):.4f}  "
              f"est_age={est_ages} (target {TARGET_AGE})")

scores = pd.DataFrame(all_rows)
print("\n" + "=" * 78)
print("IDENTITY SIMILARITY — higher = generated face closer to the real person")
print("=" * 78)
with pd.option_context("display.max_colwidth", None):
    display(scores)
scores.to_csv(f"outputs/{RUN_ID}_ethnicity_multi.csv", index=False)

# Which variant wins on average, and does it win CONSISTENTLY across families?
# A variant that wins overall but loses on some families has not actually settled
# anything — that pattern means the result is family-dependent, not a default.
pivot = scores.pivot(index="family", columns="variant", values="sim_child")
print("\nsim_child by family and variant:")
display(pivot)
print(f"\nMean across families:\n{pivot.mean().round(4).to_string()}")
wins = pivot.idxmax(axis=1).value_counts()
print(f"\nPer-family winner counts:\n{wins.to_string()}")
if len(pivot) > 1 and wins.iloc[0] < len(pivot):
    print("\n!! No variant wins on every family — the effect is family-dependent.")
    print("   Do not pick a global default from this; investigate what differs.")


# =============================================================================
# BLOCK 3 — look at them. Numbers alone are not enough here.
# =============================================================================
for fid in COMPARE_FAMILIES:
    fam = complete[fid]
    child_role = "D" if "D" in fam else "S"
    n_cols = len(SEEDS) + 1
    fig, axes = plt.subplots(len(VARIANTS), n_cols, figsize=(3.5 * n_cols, 3.5 * len(VARIANTS)))
    fig.suptitle(f"{fid} — leftmost column is the REAL child", fontweight="bold")
    for r, (label, _) in enumerate(VARIANTS):
        axes[r][0].imshow(_for_display(fam[child_role]))
        axes[r][0].set_title("REAL child", fontsize=9)
        axes[r][0].axis("off")
        for c, im in enumerate(all_imgs[(fid, label)]):
            axes[r][c + 1].imshow(im)
            axes[r][c + 1].set_title(f"{label}\nseed={SEEDS[c]}", fontsize=9)
            axes[r][c + 1].axis("off")
            im.save(f"outputs/{RUN_ID}_{fid}_{label.split(':')[0]}_s{SEEDS[c]}.png")
    plt.tight_layout()
    plt.savefig(f"outputs/{RUN_ID}_{fid}_ethnicity.png")
    plt.show()

print(f"Saved to outputs/{RUN_ID}_*")
