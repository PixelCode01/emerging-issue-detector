"""How well does the pipeline recover known issues?

eval/tickets.csv has 94 hand-written tickets: six issues, each phrased many
different ways (typos, different words for the same problem, short and long),
plus chit-chat and one-off questions labelled "noise". This runs them
through the same steps as /analyze (embed, drop chatter, HDBSCAN, merge) and
compares the clusters with the labels.

    python eval/evaluate.py

For each issue it reports the cluster holding most of its tickets, the share
of the issue's tickets in that cluster (recall) and the share of that
cluster's tickets that belong to the issue (precision). Overall scores are the
adjusted Rand index and adjusted mutual information over all tickets, with
noise counted as its own group.
"""
import csv
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.metrics import adjusted_mutual_info_score, adjusted_rand_score

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from clustering import NOISE, cluster_embeddings, embed, is_chatter  # noqa: E402


def run(path=Path(__file__).with_name("tickets.csv")):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    texts = [r["text"] for r in rows]
    truth = [r["issue"] for r in rows]

    vectors = embed(texts)
    content = [i for i, t in enumerate(texts) if not is_chatter(t)]
    labels = [NOISE] * len(texts)
    for i, label in zip(content, cluster_embeddings(vectors[content])):
        labels[i] = label

    sizes = Counter(labels)
    print(f"{len(texts)} tickets, {len(sizes) - (NOISE in sizes)} clusters, {sizes.get(NOISE, 0)} marked noise\n")
    print(f"{'issue':<10} {'tickets':>7} {'cluster':>7} {'recall':>7} {'precision':>9}")
    for issue in sorted(set(truth) - {"noise"}):
        idx = [i for i, t in enumerate(truth) if t == issue]
        found = Counter(labels[i] for i in idx if labels[i] != NOISE)
        if not found:
            print(f"{issue:<10} {len(idx):>7} {'-':>7} {0:>7.0%} {'-':>9}")
            continue
        cluster, hits = found.most_common(1)[0]
        print(f"{issue:<10} {len(idx):>7} {cluster:>7} {hits / len(idx):>7.0%} {hits / sizes[cluster]:>9.0%}")

    noise = [i for i, t in enumerate(truth) if t == "noise"]
    kept = sum(labels[i] != NOISE for i in noise)
    lost = sum(labels[i] == NOISE for i, t in enumerate(truth) if t != "noise")
    print(f"\nnoise tickets put in a cluster: {kept} of {len(noise)}")
    print(f"issue tickets marked noise:     {lost} of {len(texts) - len(noise)}")

    for i, t in enumerate(truth):
        if (t == "noise") != (labels[i] == NOISE):
            print(f"  {t:>9} -> {'noise' if labels[i] == NOISE else 'cluster %d' % labels[i]}: {texts[i]}")

    groups = ["noise" if label == NOISE else str(label) for label in labels]
    ari = adjusted_rand_score(truth, groups)
    ami = adjusted_mutual_info_score(truth, groups)
    print(f"adjusted Rand index {ari:.2f}, adjusted mutual information {ami:.2f}")
    return ari, ami


if __name__ == "__main__":
    np.set_printoptions(precision=2)
    run()
