"""
star_graph.py
-------------
Flat hub-and-spoke structure (no hierarchy, no depth, no chaining).

Each of the 2260 remaining statements attaches DIRECTLY to the single core seed
it is most semantically similar to. Result: 20 independent root nodes, each
surrounded by its directly-attached statements. Every edge is statement->seed,
similarity measured directly, so every edge weight is honest by construction.
The 20 roots are never connected to each other.

Outputs:
  star_edges.xlsx        - full edge list: statement, assigned seed, similarity
  star_overview.png      - all 20 hubs in one figure (big picture)
  star_<SEED>.html       - interactive radial view: one seed centered, its
                           attached statements around it, text on hover, edge
                           length/color = similarity. Built for FOCUS_SEEDS.

Run from the folder containing Dataset.xlsx. Set MODEL per encoder.
"""

import json
import numpy as np
import pandas as pd
import torch
from sentence_transformers import SentenceTransformer
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def assign_nearest(sim_full, root_rows, pool_rows):
    """Each pool statement -> (nearest root index, similarity)."""
    s = sim_full[np.ix_(pool_rows, root_rows)]
    return s.argmax(1), s.max(1)


def render_focus_html(seed_id, seed_text, members, out_path):
    """
    members: list of dicts {id, text, sim}. Self-contained HTML radial graph,
    seed in center, members on a ring (radius ~ 1-sim), hover shows text.
    """
    nodes = [{"id": seed_id, "text": seed_text, "sim": 1.0, "seed": True}]
    for m in members:
        nodes.append({"id": m["id"], "text": m["text"], "sim": m["sim"], "seed": False})
    payload = json.dumps(nodes)
    html = """<!DOCTYPE html><html><head><meta charset="utf-8">
<style>
 body{margin:0;font-family:system-ui,Arial,sans-serif;background:#fff}
 #info{position:fixed;top:8px;left:8px;max-width:46%;background:#111;color:#fff;
   padding:8px 10px;border-radius:6px;font-size:12px;line-height:1.35;opacity:.94;display:none}
 #title{position:fixed;top:8px;right:8px;background:#1f77b4;color:#fff;padding:6px 10px;
   border-radius:6px;font-size:13px;font-weight:600}
 svg{width:100vw;height:100vh;display:block}
 .edge{stroke-opacity:.45}
 .node circle{cursor:pointer;stroke:#fff;stroke-width:1.2}
 .node text{font-size:9px;fill:#333;pointer-events:none}
</style></head><body>
<div id="title">__SEEDID__ &mdash; __NMEMB__ attached</div>
<div id="info"></div>
<svg id="c"></svg>
<script>
const data = __PAYLOAD__;
const svg = document.getElementById('c');
const W = window.innerWidth, H = window.innerHeight, cx=W/2, cy=H/2;
svg.setAttribute('viewBox', `0 0 ${W} ${H}`);
const info = document.getElementById('info');
const seed = data.find(d=>d.seed);
const members = data.filter(d=>!d.seed).sort((a,b)=>b.sim-a.sim);
const maxR = Math.min(W,H)*0.46, minR = Math.min(W,H)*0.12;
// similarity range for color/length
const sims = members.map(m=>m.sim);
const lo = Math.min(...sims), hi = Math.max(...sims);
const norm = s => (hi>lo)?(s-lo)/(hi-lo):1;
function color(s){const t=norm(s);const r=Math.round(220-180*t),g=Math.round(80+90*t),b=Math.round(80+100*t);return `rgb(${r},${g},${b})`;}
let edgesHTML='', nodesHTML='';
members.forEach((m,i)=>{
  const ang = (i/members.length)*2*Math.PI - Math.PI/2;
  const rad = maxR - (maxR-minR)*norm(m.sim);     // higher sim -> closer to center
  const x = cx + rad*Math.cos(ang), y = cy + rad*Math.sin(ang);
  m._x=x; m._y=y;
  edgesHTML += `<line class="edge" x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="${color(m.sim)}" stroke-width="${0.6+2.2*norm(m.sim)}"/>`;
});
members.forEach(m=>{
  nodesHTML += `<g class="node"><circle cx="${m._x}" cy="${m._y}" r="${4+5*norm(m.sim)}" fill="${color(m.sim)}"
     data-t="${encodeURIComponent(m.text)}" data-i="${m.id}" data-s="${m.sim.toFixed(3)}"></circle></g>`;
});
// seed in center
nodesHTML += `<g class="node"><circle cx="${cx}" cy="${cy}" r="13" fill="#1f77b4"
   data-t="${encodeURIComponent(seed.text)}" data-i="${seed.id}" data-s="1.000"></circle>
   <text x="${cx+15}" y="${cy+4}">${seed.id}</text></g>`;
svg.innerHTML = edgesHTML + nodesHTML;
svg.querySelectorAll('circle').forEach(c=>{
  c.addEventListener('mouseenter',e=>{
    info.style.display='block';
    info.innerHTML = `<b>${c.dataset.i}</b> (sim ${c.dataset.s})<br>${decodeURIComponent(c.dataset.t)}`;
  });
  c.addEventListener('mouseleave',()=>{info.style.display='none';});
});
</script></body></html>"""
    html = (html.replace("__PAYLOAD__", payload)
                .replace("__SEEDID__", str(seed_id))
                .replace("__NMEMB__", str(len(members))))
    with open(out_path, "w") as f:
        f.write(html)


if __name__ == "__main__":
    MODEL = 'BAAI/bge-large-en-v1.5'   # or 'sentence-transformers/all-mpnet-base-v2'
    FOCUS_SEEDS = None     # None = all 20 get an HTML; or a list e.g. ["K0677","K0751"]
    SEED = 0

    parent_ids = [
        "K0674", "K0675", "K0676", "K0677", "K0678", "K0679", "K0680",
        "K0681", "K0682", "K0683", "K0684", "K0710", "K0751", "K0752",
        "K0791", "K0812", "K0915", "K0983", "K1014", "T1020"
    ]
    EXCEL_FILE_PATH = 'Dataset.xlsx'

    print(f"\n[1/4] Loading '{EXCEL_FILE_PATH}'...")
    df = pd.read_excel(EXCEL_FILE_PATH)
    statements = df['Statement'].tolist()
    statement_ids = df['ID'].tolist()
    id_to_text = dict(zip(statement_ids, statements))
    missing = [p for p in parent_ids if p not in set(statement_ids)]
    if missing:
        raise SystemExit(f"core ids not in file: {missing}")

    print(f"\n[2/4] Embedding ({MODEL})...")
    model = SentenceTransformer(MODEL)
    emb = model.encode(statements, convert_to_tensor=True, show_progress_bar=True)
    X = torch.nn.functional.normalize(emb.to(torch.float32), p=2, dim=1).cpu().numpy()
    id2row = {sid: r for r, sid in enumerate(statement_ids)}
    N = len(statement_ids)
    sim_full = X @ X.T
    rows_core = np.array([id2row[p] for p in parent_ids])
    pool = np.setdiff1d(np.arange(N), rows_core)

    print(f"\n[3/4] Assigning every statement to nearest seed...")
    nearest, edge_sim = assign_nearest(sim_full, rows_core, pool)

    # edge list + per-seed grouping
    rows_out, groups = [], {p: [] for p in parent_ids}
    for j, prow in enumerate(pool):
        seed_id = parent_ids[nearest[j]]
        sid = statement_ids[prow]
        rows_out.append({"statement_id": sid, "statement": id_to_text[sid],
                         "assigned_seed": seed_id, "similarity": round(float(edge_sim[j]), 4)})
        groups[seed_id].append({"id": sid, "text": id_to_text[sid], "sim": float(edge_sim[j])})
    out = pd.DataFrame(rows_out).sort_values(["assigned_seed", "similarity"],
                                             ascending=[True, False])
    out.to_excel("BGE Embedding Results/star_edges.xlsx", index=False)
    sizes = {p: len(groups[p]) for p in parent_ids}
    print(f"  coverage: {len(pool)}/{len(pool)} (100%)")
    print(f"  per-seed attachment counts: {sizes}")
    print(f"  saved star_edges.xlsx ({len(out)} rows)")

    print(f"\n[4/4] Rendering graphs...")
    # static overview: 20 hubs on a grid, members as a small surrounding cloud
    ncol = 5
    nrow = int(np.ceil(len(parent_ids) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow))
    for ax, pid in zip(axes.ravel(), parent_ids):
        mem = sorted(groups[pid], key=lambda m: -m["sim"])
        ax.scatter([0], [0], s=180, c="tab:blue", zorder=3)
        if mem:
            ang = np.linspace(0, 2 * np.pi, len(mem), endpoint=False)
            r = 1.0 - (np.array([m["sim"] for m in mem]) - min(m["sim"] for m in mem)) / \
                (max(1e-9, max(m["sim"] for m in mem) - min(m["sim"] for m in mem)) + 1e-9) * 0.6
            xs, ys = r * np.cos(ang), r * np.sin(ang)
            for x, y, m in zip(xs, ys, mem):
                ax.plot([0, x], [0, y], lw=0.4, c="tab:red", alpha=.4, zorder=1)
            ax.scatter(xs, ys, s=14, c=[m["sim"] for m in mem], cmap="viridis", zorder=2)
        ax.set_title(f"{pid}  (n={len(mem)})", fontsize=9)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-1.2, 1.2); ax.set_ylim(-1.2, 1.2)
    for ax in axes.ravel()[len(parent_ids):]:
        ax.axis("off")
    fig.tight_layout();
    fig.savefig(
    "BGE Embedding Results/star_overview.jpg",
    dpi=300,
    format="jpg",
    pil_kwargs={
        "quality": 85,
        "subsampling": 0
    }
    )
    print("  saved star_overview.png")

    # interactive per-seed HTML
    focus = parent_ids if FOCUS_SEEDS is None else FOCUS_SEEDS
    for pid in focus:
        render_focus_html(pid, id_to_text[pid], groups[pid], f"star_{pid}.html")
    print(f"  saved {len(focus)} interactive views: star_<seed>.html")

    # ------------------------------------------------------------------ #
    # coverage summary table: each seed, its share of the corpus (sums to 100%)
    # ------------------------------------------------------------------ #
    total = len(pool)
    summary_rows = []
    for pid in parent_ids:
        mem = groups[pid]
        n = len(mem)
        sims = [m["sim"] for m in mem]
        summary_rows.append({
            "seed_id": pid,
            "seed_statement": id_to_text[pid],
            "statements_covered": n,
            "coverage_pct": round(n / total * 100, 2),
            "mean_similarity": round(float(np.mean(sims)), 4) if sims else 0.0,
            "min_similarity": round(float(np.min(sims)), 4) if sims else 0.0,
        })
    summary = pd.DataFrame(summary_rows).sort_values("coverage_pct", ascending=False)

    # total row to make the 100% / full-coverage point explicit
    total_row = pd.DataFrame([{
        "seed_id": "TOTAL",
        "seed_statement": f"{len(parent_ids)} seeds cover all remaining statements",
        "statements_covered": int(summary["statements_covered"].sum()),
        "coverage_pct": round(summary["coverage_pct"].sum(), 2),
        "mean_similarity": round(float(np.average(
            summary["mean_similarity"], weights=summary["statements_covered"])), 4),
        "min_similarity": round(float(summary["min_similarity"].min()), 4),
    }])
    summary_out = pd.concat([summary, total_row], ignore_index=True)
    summary_out.to_excel("BGE Embedding Results/coverage_summary.xlsx", index=False)

    print("\n================ COVERAGE SUMMARY ================")
    print(f"{'seed':>7s} {'n':>5s} {'cov%':>7s} {'mean_sim':>9s}  statement")
    for _, r in summary.iterrows():
        txt = r["seed_statement"][:54]
        print(f"{r['seed_id']:>7s} {r['statements_covered']:5d} {r['coverage_pct']:7.2f} "
              f"{r['mean_similarity']:9.4f}  {txt}")
    print(f"{'TOTAL':>7s} {int(summary['statements_covered'].sum()):5d} "
          f"{summary['coverage_pct'].sum():7.2f}")
    print(f"  -> {total} of {total} remaining statements assigned (100% coverage)")
    print("  saved coverage_summary.xlsx")