# Semantic Core & Coverage Analysis

> Validate a frequency-selected set of "core" statements as the **semantic center** of a corpus, then organize every remaining statement around that core as a flat, interactive **star graph** — with full coverage accounting and per-core visual views.

This repository accompanies an analysis of a corpus of **2,280** one-sentence statements partitioned into **7 categories**. A frequency analysis identified **20 statements that appear across all 7 categories** (the *core set*). Two questions are answered here:

1. **Is the core set semantically meaningful?** → A permutation test shows the 20 statements are *semantically central*: closer, on average, to the rest of the corpus than random selections (replicated across two encoders, robust to anisotropy).
2. **How do the remaining statements relate to the core?** → Each of the other 2,260 statements is attached directly to its single most similar core statement, producing 20 independent hubs, a 100%-coverage table, and an interactive radial view per core.

---

## Repository structure

```
.
├── Dataset.xlsx                  # input: columns ID, Statement
├── semantic_centrality_test.py   # Result 1: permutation test for centrality
├── bge_anisotropy_diagnostic.py  # Result 1: cross-encoder + centering robustness
├── star_graph.py                 # Result 2: star graph, coverage table, HTML views
└── outputs/                      # generated figures, tables, and HTML
```

---

## Installation

```bash
pip install numpy pandas torch sentence-transformers scikit-learn matplotlib openpyxl scipy
```

GPU is used automatically if available (`torch.cuda`); CPU works for this corpus size.

---

## Data format

A single Excel file `Dataset.xlsx` with two columns:

| ID | Statement |
|----|-----------|
| K0674 | *full statement text …* |
| K0675 | *full statement text …* |
| … | … |

The 20 core IDs are listed in each script (`parent_ids`); edit them to match your data:

```python
parent_ids = ["K0674","K0675","K0676","K0677","K0678","K0679","K0680",
              "K0681","K0682","K0683","K0684","K0710","K0751","K0752",
              "K0791","K0812","K0915","K0983","K1014","T1020"]
```

Switch encoders anywhere via the `MODEL` variable
(`sentence-transformers/all-mpnet-base-v2` or `BAAI/bge-large-en-v1.5`).

---

## Usage

### 1 · Semantic centrality (Result 1)

```bash
python semantic_centrality_test.py     # permutation test + figure
python bge_anisotropy_diagnostic.py    # cross-encoder + centering robustness
```

**What it does.** For L2-normalized embeddings, a statement's mean similarity to the rest of the corpus is

```
mean_relatedness(x) = ( <x, Σy> − 1 ) / (N − 1)
```

which is proportional to its projection onto the corpus centroid — i.e. *centrality*. The script computes the core set's mean relatedness, draws 10,000 random 20-statement sets, and reports the permutation *p*-value. Selection used **category labels only**; the test uses **embeddings only**, so a positive result is a genuine cross-modal validation, not a tautology.

**Outputs:** `semantic_centrality.png`, plus a console summary line ready for a paper.

### 2 · Star graph + per-core HTML views (Result 2)

```bash
python star_graph.py
```

**What it does.** Assigns every one of the 2,260 remaining statements to the **single nearest** core statement (max cosine). This yields a flat hub-and-spoke structure — 20 independent anchors, each surrounded by its assigned statements, anchors never linked to each other. A multi-level hierarchy is deliberately avoided: cosine similarity is **not transitive**, so chaining parent→child→grandchild accumulates semantic drift; direct attachment keeps every edge an honest, directly-measured similarity.

**Outputs:**

| File | Description |
|------|-------------|
| `star_edges.xlsx` | Every statement, its assigned core, and the similarity |
| `coverage_summary.xlsx` | Per-core coverage table (percentages sum to 100%) |
| `star_overview.png` | All 20 hubs in one figure |
| `star_<ID>.html` | **Interactive radial view, one per core** (see below) |

---

## The interactive per-core view (`star_<ID>.html`)

Open any `star_<ID>.html` in a browser — no server needed, fully self-contained.

- The **core statement** sits at the center (blue).
- Its **assigned statements** ("children") radiate around it.
- **Radial distance and color encode similarity** — stronger matches sit closer to the center and are brighter.
- **Hover** any node to read its full statement text and exact similarity.

This makes each core's cluster directly inspectable: how many statements it absorbs, how tightly they cohere, and which are only weakly attached. By default one HTML is generated per core; set `FOCUS_SEEDS = ["K0677", "K0751"]` to limit it to specific cores.

---

## Coverage table

`coverage_summary.xlsx` (also printed to console) shows that the 20 cores partition the entire pool:

| Anchor | Statement (abbrev.) | # assigned | Coverage % | Mean sim. | Min sim. |
|--------|---------------------|-----------:|-----------:|----------:|---------:|
| K0677 | *…* | — | — | — | — |
| K0751 | *…* | — | — | — | — |
| … | … | … | … | … | … |
| **Total** | **20 cores cover all remaining** | **2,260** | **100.0** | — | — |

Coverage % proves **completeness** (every statement is placed); the **mean/min similarity** columns show **strength** (dense, coherent clusters vs. anchors absorbing a diffuse tail).

---

## Results

**Semantic centrality (BAAI/bge-large-en-v1.5).** The core set's mean relatedness is **0.6223**, lying outside the entire null distribution of 10,000 random sets (**permutation _p_ = 1×10⁻⁴**); per-statement centrality percentiles span the 41st–100th with a **median at the 84th**. The result **replicates under `all-mpnet-base-v2`** and is **robust to mean-centering** (subtracting the global mean to remove the anisotropic shared component; the core's median percentile remains **96th**, _p_ = 1×10⁻⁴). The core's centrality therefore reflects genuine semantic overlap with the corpus, not merely the shared vocabulary every statement carries.

**Structured coverage.** Direct nearest-anchor attachment organizes all 2,260 remaining statements under the 20 cores — **100% coverage by construction** — with per-anchor similarity statistics quantifying how strongly each cluster coheres.

---

## Notes & scope

- **Centrality is a mean-sense property.** The core is close *on average* to everything; it does not *span* the corpus (covering every distinct region), which would require a different, region-stratified selection.
- **Thresholds are encoder-dependent.** `bge-large` is markedly more anisotropic (mean off-diagonal cosine ≈ 0.589) than `mpnet`; report similarities as **percentiles**, not absolute cosines, when comparing across models.
- **Full-coverage partition has no similarity floor**, so the weakest attachments may be only loosely related — consult the `min_similarity` column / edge color when interpreting them.

---

## License

MIT — see [LICENSE](LICENSE).