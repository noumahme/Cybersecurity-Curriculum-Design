"""
Tests the claim the data actually supports:

  H (mean-sense coverage): the 20 cross-topic statements are semantically
  CENTRAL -- their average cosine similarity to the remaining corpus is higher
  than that of random statements / random 20-statement sets.

Identity used: for L2-normalized embeddings, a statement's average similarity
to the rest of the corpus is exactly (x . sum(X) - 1)/(N-1), i.e. proportional
to its cosine to the global centroid. So "appears in all 7 topics -> generic
-> central -> high average relatedness" is the geometric story.

For honesty, the script also reports the union-sense (thresholded set
coverage), where the same 20 do NOT beat random -- both numbers belong in the
paper together.

"""

import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
import matplotlib
import matplotlib.pyplot as plt


if __name__ == "__main__":
    NUM_PERMUTATIONS = 10000
    DEGREE_THRESHOLD = 0.5      # for the per-seed degree observation
    UNION_THRESHOLD = 0.5       # for the honest union-coverage contrast
    SEED = 0

    parent_ids = [
        "K0674", "K0675", "K0676", "K0677", "K0678", "K0679", "K0680",
        "K0681", "K0682", "K0683", "K0684", "K0710", "K0751", "K0752",
        "K0791", "K0812", "K0915", "K0983", "K1014", "T1020"
    ]
    EXCEL_FILE_PATH = 'Dataset.xlsx'
    ID_COLUMN_NAME = 'ID'
    TEXT_COLUMN_NAME = 'Statement'

    print(f"\n[1/4] Loading data from '{EXCEL_FILE_PATH}'...")
    df = pd.read_excel(EXCEL_FILE_PATH)
    statements = df[TEXT_COLUMN_NAME].tolist()
    statement_ids = df[ID_COLUMN_NAME].tolist()
    missing = [p for p in parent_ids if p not in set(statement_ids)]
    if missing:
        raise SystemExit(f"parent ids not in file: {missing}")

    print(f"\n[2/4] Generating embeddings...")
    model = SentenceTransformer('BAAI/bge-large-en-v1.5')
    emb = model.encode(statements, convert_to_tensor=True, show_progress_bar=True)
    X = torch.nn.functional.normalize(emb.to(torch.float32), p=2, dim=1).cpu().numpy()
    id2row = {sid: r for r, sid in enumerate(statement_ids)}
    rows_core = np.array([id2row[p] for p in parent_ids])
    N = len(statement_ids)

    print(f"\n[3/4] Centrality / relatedness tests...")
    # ---- mean relatedness: avg cosine of each statement to all others ----
    S = X.sum(axis=0)
    mean_rel = (X @ S - 1.0) / (N - 1)

    rng = np.random.default_rng(SEED)
    core_set_mean = float(mean_rel[rows_core].mean())
    perm = np.array([mean_rel[rng.choice(N, 20, replace=False)].mean()
                     for _ in range(NUM_PERMUTATIONS)])
    p_mean = float((perm >= core_set_mean).mean())
    core_pct = np.array([(mean_rel < mean_rel[r]).mean() * 100 for r in rows_core])

    print(f"MEAN RELATEDNESS (avg cosine to remaining corpus):")
    print(f"  Core-20 set mean = {core_set_mean:.4f}")
    print(f"  Random-20 sets   = {perm.mean():.4f} ± {perm.std():.4f} "
          f"({NUM_PERMUTATIONS} permutations)")
    print(f"  permutation p(random >= core) = "
          f"{p_mean if p_mean > 0 else 1.0/NUM_PERMUTATIONS:.6f}"
          + ("  (none of the permutations reached the core value)" if p_mean == 0 else ""))
    print(f"  per-seed centrality percentiles: min={core_pct.min():.0f}th "
          f"median={np.median(core_pct):.0f}th max={core_pct.max():.0f}th")

    # ---- per-seed degree (empirical observation, may go either way) ----
    sim_full = X @ X.T
    deg = (sim_full >= DEGREE_THRESHOLD).sum(axis=1) - 1
    print(f"\nPER-SEED DEGREE (# statements within {DEGREE_THRESHOLD}):")
    print(f"  Core-20 mean = {deg[rows_core].mean():.0f}   corpus mean = {deg.mean():.0f}   "
          f"corpus median = {np.median(deg):.0f}")

    # ---- honest contrast: union-sense (thresholded set) coverage ----
    def union_cov(rows, t=UNION_THRESHOLD):
        rows = np.asarray(rows)
        pool = np.setdiff1d(np.arange(N), rows)
        return float((sim_full[np.ix_(pool, rows)].max(axis=1) >= t).mean() * 100)

    rand_union = np.array([union_cov(rng.choice(N, 20, replace=False))
                           for _ in range(300)])
    core_union = union_cov(rows_core)
    print(f"\nUNION COVERAGE @ {UNION_THRESHOLD} (for honest contrast):")
    print(f"  Core-20 = {core_union:.1f}%   Random-20 = {rand_union.mean():.1f}% "
          f"± {rand_union.std():.1f}%")

    print("\nPaper-ready summary:")
    print(f"  'The 20 cross-topic statements are semantically central: their mean")
    print(f"   similarity to the remaining corpus ({core_set_mean:.3f}) exceeds that of")
    print(f"   random 20-statement sets ({perm.mean():.3f} ± {perm.std():.3f}; permutation")
    print(f"   p < {max(p_mean, 1.0/NUM_PERMUTATIONS):.4g}). Owing to their mutual redundancy, however, they do")
    print(f"   not maximize thresholded set coverage ({core_union:.0f}% vs {rand_union.mean():.0f}% random);")
    print(f"   spanning the corpus requires region-stratified anchors.'")

    print(f"\n[4/4] Figure...")
    fig, ax = plt.subplots(1, 2, figsize=(12.5, 4.6))
    a = ax[0]
    a.hist(mean_rel, bins=50, color="lightgray", label="all statements")
    for r in rows_core:
        a.axvline(mean_rel[r], color="tab:blue", alpha=.55, lw=1)
    a.axvline(np.median(mean_rel), color="k", ls=":", label="corpus median")
    a.set_xlabel("mean cosine to remaining corpus"); a.set_ylabel("# statements")
    a.set_title("Core 20 are semantically central"); a.legend(); a.grid(alpha=.3)

    a = ax[1]
    a.hist(perm, bins=50, color="tab:red", alpha=.7,
           label=f"random-20 set means ({NUM_PERMUTATIONS})")
    a.axvline(core_set_mean, color="tab:blue", lw=3, label="Core-20 set mean")
    a.set_xlabel("set-level mean relatedness"); a.set_ylabel("# permutations")
    a.set_title(f"Permutation test (p < {max(p_mean, 1.0/NUM_PERMUTATIONS):.4g})")
    a.legend(); a.grid(alpha=.3)

    fig.tight_layout()

    fig.savefig(
    "semantic_centrality_bge.jpg",
    dpi=300,
    format="jpg",
    pil_kwargs={
        "quality": 85,
        "subsampling": 0
    }
    )

    print("Saved semantic_centrality_bge.jpg")