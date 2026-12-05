"""Run the full study: EDA figures, model comparison, and discovery-aware re-ranking.

Usage:  python scripts/run_experiments.py --data data --out results
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from discovery_recsys.data import load_dataset  # noqa: E402
from discovery_recsys.metrics import (intra_list_diversity, long_tail_share, ndcg_at_k,  # noqa: E402
                                      novelty_at_k, recall_at_k, self_information)
from discovery_recsys.models import ImplicitALS, ItemKNN, Popularity, TagContent  # noqa: E402
from discovery_recsys.rerank import explorer_scores, rerank  # noqa: E402

K = 10


def bootstrap_ci(x: np.ndarray, n: int = 2000, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x)), replace=True).mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def evaluate_lists(lists: dict[int, list[int]], ds, info, is_head) -> pd.DataFrame:
    rows = []
    for u, recs in lists.items():
        rel = ds.test[u]
        rows.append({"user": u,
                     "recall": recall_at_k(recs, rel, K),
                     "ndcg": ndcg_at_k(recs, rel, K),
                     "novelty": novelty_at_k(recs, info, K),
                     "ild": intra_list_diversity(recs, ds.tag_matrix, K),
                     "long_tail": long_tail_share(recs, is_head, K)})
    return pd.DataFrame(rows).set_index("user")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()
    out = Path(args.out); figs = out / "figures"; figs.mkdir(parents=True, exist_ok=True)

    ds = load_dataset(args.data)
    users = sorted(ds.test)
    pop = np.asarray((ds.train > 0).sum(axis=0)).ravel()
    info = self_information(pop, ds.n_users)
    order = np.argsort(-pop)
    head_n = int(0.2 * ds.n_items)
    is_head = np.zeros(ds.n_items, dtype=bool); is_head[order[:head_n]] = True
    print(f"users={ds.n_users} items={ds.n_items} train nnz={ds.train.nnz} test users={len(users)}")

    # ---------------- EDA ----------------
    plays_share = np.sort(np.asarray(ds.train.sum(axis=0)).ravel())[::-1]
    cum = np.cumsum(plays_share) / plays_share.sum()
    top20_share = cum[head_n - 1]
    expl = explorer_scores(ds.train, info)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.6))
    ax[0].plot(np.arange(1, ds.n_items + 1) / ds.n_items * 100, cum * 100, color="#1DB954")
    ax[0].axvline(20, ls="--", c="grey")
    ax[0].set_xlabel("% of artists (most listened first)"); ax[0].set_ylabel("% of listening (log plays)")
    ax[0].set_title(f"Long tail: top 20% of artists = {top20_share:.0%} of listening")
    raw_nov = np.asarray(ds.train @ info).ravel() / np.asarray(ds.train.sum(axis=1)).ravel().clip(1e-9)
    ax[1].hist(raw_nov[np.isfinite(raw_nov)], bins=40, color="#1DB954")
    ax[1].set_xlabel("mean novelty of a user's own history (bits)"); ax[1].set_ylabel("users")
    ax[1].set_title("Users differ a lot in how exploratory they are")
    fig.tight_layout(); fig.savefig(figs / "eda_long_tail_and_explorers.png", dpi=150); plt.close(fig)

    # ---------------- Base models ----------------
    models = [Popularity(), ItemKNN(k=100), TagContent(), ImplicitALS(factors=64, reg=0.1, alpha=10, iterations=12)]
    seen = {u: ds.train[u].indices for u in users}
    base_tables, fitted = {}, {}
    for m in models:
        t0 = time.time()
        m.fit(ds.train, tag_matrix=ds.tag_matrix)
        lists = {u: rerank(m.score(u), seen[u], info, ds.tag_matrix, lam=0.0, k=K) for u in users}
        base_tables[m.name] = evaluate_lists(lists, ds, info, is_head)
        base_tables[m.name].attrs["coverage"] = len({i for r in lists.values() for i in r}) / ds.n_items
        print(f"{m.name}: fitted+evaluated in {time.time() - t0:.1f}s")
        fitted[m.name] = m

    summary = []
    for name, t in base_tables.items():
        lo, hi = bootstrap_ci(t.ndcg.to_numpy())
        summary.append({"model": name, "NDCG@10": t.ndcg.mean(), "NDCG 95% CI": f"[{lo:.3f}, {hi:.3f}]",
                        "Recall@10": t.recall.mean(), "Novelty (bits)": t.novelty.mean(),
                        "Diversity (ILD)": t.ild.mean(), "Long-tail share": t.long_tail.mean(),
                        "Catalog coverage": t.attrs["coverage"]})
    summary = pd.DataFrame(summary)
    summary.to_csv(out / "model_comparison.csv", index=False)
    best_other = max((n for n in base_tables if n != "ImplicitALS"), key=lambda n: base_tables[n].ndcg.mean())
    w = wilcoxon(base_tables["ImplicitALS"].ndcg, base_tables[best_other].ndcg)

    # ---------------- Discovery-aware re-ranking (on both learned base models) ----------------
    stats = {
        "n_users": ds.n_users, "n_items": ds.n_items, "n_test_users": len(users),
        "top20_share_of_listening": float(top20_share),
        "als_vs_itemknn_ndcg_wilcoxon_p": float(w.pvalue), "best_baseline": best_other,
        "rerank": {},
    }
    grid = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
    for base_name in ("ItemKNN", "ImplicitALS"):
        model = fitted[base_name]
        base_scores = {u: model.score(u) for u in users}
        curves, tables = {"global": [], "personalised": []}, {}
        for lam in grid:
            for mode in ("global", "personalised"):
                # personalised: lam_u = 2 * lam * explorer_u, so the average exploration weight matches lam
                lists = {u: rerank(base_scores[u], seen[u], info, ds.tag_matrix,
                                   lam=(lam if mode == "global" else min(1.0, 2 * lam * expl[u])), k=K)
                         for u in users}
                t = evaluate_lists(lists, ds, info, is_head)
                tables[(mode, lam)] = t
                curves[mode].append({"lam": lam, "ndcg": t.ndcg.mean(), "novelty": t.novelty.mean(),
                                     "ild": t.ild.mean(), "long_tail": t.long_tail.mean()})
                print(f"{base_name:11s} {mode:12s} lam={lam:.1f} ndcg={t.ndcg.mean():.4f} novelty={t.novelty.mean():.2f}")
        curves = {k: pd.DataFrame(v) for k, v in curves.items()}
        pd.concat([v.assign(mode=k) for k, v in curves.items()]).to_csv(out / f"rerank_sweep_{base_name}.csv", index=False)

        fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
        for mode, c in (("global", "#535353"), ("personalised", "#1DB954")):
            d = curves[mode]
            ax[0].plot(d.novelty, d.ndcg, "o-", color=c, label=f"{mode} exploration weight")
            ax[1].plot(d.long_tail, d.ndcg, "o-", color=c, label=mode)
        ax[0].set_xlabel("mean novelty of top-10 (bits)"); ax[0].set_ylabel("NDCG@10")
        ax[0].set_title(f"{base_name}: accuracy vs. novelty"); ax[0].legend(frameon=False)
        ax[1].set_xlabel("share of long-tail artists in top-10"); ax[1].set_ylabel("NDCG@10")
        ax[1].set_title(f"{base_name}: accuracy vs. long-tail exposure")
        fig.tight_layout(); fig.savefig(figs / f"tradeoff_{base_name}.png", dpi=150); plt.close(fig)

        g, p = tables[("global", 0.3)], tables[("personalised", 0.3)]
        base = tables[("global", 0.0)]
        seg = pd.cut(pd.Series(expl[users], index=users), [-0.01, 1 / 3, 2 / 3, 1.0],
                     labels=["mainstream", "middle", "explorer"])
        by_seg = pd.DataFrame({
            "ndcg_change_global": (g.ndcg - base.ndcg).groupby(seg, observed=True).mean(),
            "ndcg_change_personalised": (p.ndcg - base.ndcg).groupby(seg, observed=True).mean(),
            "novelty_gain_global": (g.novelty - base.novelty).groupby(seg, observed=True).mean(),
            "novelty_gain_personalised": (p.novelty - base.novelty).groupby(seg, observed=True).mean(),
        })
        by_seg.to_csv(out / f"segments_{base_name}.csv")
        fig, ax = plt.subplots(figsize=(6, 3.6))
        x = np.arange(len(by_seg)); wdt = 0.38
        ax.bar(x - wdt / 2, by_seg["ndcg_change_global"], wdt, color="#535353", label="global")
        ax.bar(x + wdt / 2, by_seg["ndcg_change_personalised"], wdt, color="#1DB954", label="personalised")
        ax.axhline(0, c="k", lw=0.8); ax.set_xticks(x); ax.set_xticklabels(by_seg.index)
        ax.set_ylabel("NDCG@10 change vs. no re-ranking")
        ax.set_title(f"{base_name}: who pays for discovery? (avg. weight 0.3)")
        ax.legend(frameon=False); fig.tight_layout(); fig.savefig(figs / f"segments_{base_name}.png", dpi=150); plt.close(fig)

        stats["rerank"][base_name] = {
            "base": {"ndcg": float(base.ndcg.mean()), "novelty": float(base.novelty.mean()), "long_tail": float(base.long_tail.mean())},
            "global_0.3": {"ndcg": float(g.ndcg.mean()), "novelty": float(g.novelty.mean()), "long_tail": float(g.long_tail.mean())},
            "personalised_0.3": {"ndcg": float(p.ndcg.mean()), "novelty": float(p.novelty.mean()), "long_tail": float(p.long_tail.mean())},
            "wilcoxon_ndcg_p": float(wilcoxon(p.ndcg, g.ndcg).pvalue),
            "wilcoxon_novelty_p": float(wilcoxon(p.novelty, g.novelty).pvalue),
            "segments": by_seg.round(4).to_dict(orient="index"),
        }

    (out / "stats.json").write_text(json.dumps(stats, indent=2))
    print(summary.to_string(index=False))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
