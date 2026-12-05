# Familiar or new? Personalized discovery in music recommendation

A small research project on a question every music recommender has to answer: **how much new music should
we show each listener?** Showing only familiar artists is accurate but repetitive. Pushing discovery to
everyone helps some people and annoys others.

My Ph.D. research studies how people learn and change their behavior with AI guidance, and how much guidance
helps versus creates reliance. This project applies the same lens to recommendation. **Should the amount
of exploration a recommender pushes depend on how exploratory the listener already is?**

## What is in here

* **Exploratory data analysis** of real listening data (HetRec 2011 Last.fm-2k): 1,892 users, 17,632 artists,
  92,834 user-artist play counts, 186,479 tag assignments.
* **Four recommenders**, all implemented from scratch with NumPy/SciPy:
  * popularity baseline;
  * item-kNN (cosine, top-100 neighbors);
  * a tag-based content model (TF-IDF over listener tags);
  * implicit-feedback matrix factorization (weighted ALS, Hu, Koren & Volinsky, 2008).
* **Beyond-accuracy evaluation:**
  * NDCG@10 and Recall@10;
  * novelty (self-information);
  * intra-list diversity over tags;
  * long-tail share and catalog coverage.
* **Discovery-aware re-ranking.** A greedy re-ranker trades off relevance against novelty and diversity. It
  can use a *global* exploration weight, or a *personalized* one set from each user's own listening history
  (the "explorer score").
* **Statistics.**
  * Bootstrap 95% confidence intervals.
  * Paired Wilcoxon signed-rank tests across users.
  * A per-segment analysis of *who* pays the accuracy cost of discovery.

## Results (offline, per-user 80/20 holdout, 1,874 test users)

| Model | NDCG@10 | NDCG 95% CI | Recall@10 | Novelty (bits) | Diversity (ILD) | Long-tail share | Catalog coverage |
|:--|--:|:--|--:|--:|--:|--:|--:|
| Popularity | 0.080 | [0.074, 0.086] | 0.070 | 2.44 | 0.738 | 0.000 | 0.001 |
| ItemKNN | **0.201** | [0.192, 0.210] | 0.163 | 5.17 | 0.765 | 0.205 | 0.196 |
| TagContent | 0.078 | [0.073, 0.083] | 0.072 | 7.50 | 0.498 | 0.365 | 0.151 |
| ImplicitALS | 0.187 | [0.180, 0.194] | **0.168** | 4.77 | **0.795** | 0.002 | 0.093 |

![Long tail and explorer distribution](results/figures/eda_long_tail_and_explorers.png)

**1. Listening is extremely concentrated, and listeners differ a lot.** The top 20% of artists account for
82% of (log) listening. At the same time, the average novelty of users' own histories spans a wide range.
One-size-fits-all discovery is unlikely to be right for everyone.

**2. Matrix factorization is accurate but almost never leaves the head.** ALS is close to item-kNN on accuracy
(item-kNN is higher on NDCG, Wilcoxon p < 0.001). However, only 0.2% of ALS's top-10 are long-tail artists, versus
20.5% for item-kNN. ALS reaches less than half of item-kNN's catalog coverage.

**3. Personalizing the exploration weight helps, but it depends on the base model.** I compared a global weight λ
with a personalized weight λ_u = 2λ · explorer_u. Both have the same *average* exploration budget.

![Trade-off curves, ALS](results/figures/tradeoff_ImplicitALS.png)

* **On ALS, personalization wins on both axes.** At an average weight of 0.3, the personalized version has
  *higher* accuracy (NDCG 0.180 vs. 0.175, p < 1e-7) *and* higher novelty (5.20 vs. 5.04 bits, p < 1e-24).
  Its whole accuracy-novelty curve sits above the global one.
* **On item-kNN, there is no free lunch.** Personalization buys more novelty and long-tail exposure (32.8% vs.
  28.1% long-tail share), but at lower NDCG (0.185 vs. 0.192). At equal novelty, the two curves are close.
  See `results/figures/tradeoff_ItemKNN.png`.

**4. Personalization protects mainstream listeners.** With ALS, a global exploration weight costs
mainstream listeners 0.025 NDCG. The personalized weight costs them only 0.004. The extra novelty goes to
explorers instead, whose novelty gain triples (0.96 vs. 0.31 bits). See
`results/figures/segments_ImplicitALS.png` and `results/segments_*.csv`.

### Limitations and next steps

* Offline evaluation on held-out play counts only rewards finding *known* favorites. It cannot measure
  whether a new artist was enjoyed. That needs an online A/B test or a user study.
* The data is from 2011, covers artists rather than tracks or sessions, and has no timestamps for plays.
  So the explorer score is a static trait, not a session-level state.
* Hyperparameters were set once and not tuned. A proper validation split would make the model comparison
  stronger.
* Next steps:
  * learn λ_u from feedback instead of a fixed rule, framed as a contextual bandit;
  * use text or LLM embeddings of artist descriptions in place of tags;
  * test session-level exploration.

## Run it

```bash
pip install -r requirements.txt
python scripts/download_data.py      # fetches hetrec2011-lastfm-2k from GroupLens into data/
python scripts/run_experiments.py    # ~1 minute on a laptop; writes results/ and figures
python -m pytest -q tests
```

## Layout

```
src/discovery_recsys/
  data.py      loading, per-user holdout split, leakage-safe tag TF-IDF
  models.py    Popularity, ItemKNN, TagContent, ImplicitALS
  metrics.py   NDCG, recall, novelty, intra-list diversity, long-tail share
  rerank.py    discovery-aware re-ranking and explorer scores
scripts/       data download and the full experiment
results/       CSVs, stats.json, figures
tests/         unit tests for metrics and re-ranking
```

## Data

HetRec 2011 Last.fm-2k, released by GroupLens for the 2nd Workshop on Information Heterogeneity and Fusion in
Recommender Systems (HetRec 2011) at ACM RecSys 2011. The data is not redistributed here; the download script
fetches it from the original source.

## Author

Ilke Kas, Ph.D. candidate, Case Western Reserve University · [ilke-kas.github.io](https://ilke-kas.github.io/)
