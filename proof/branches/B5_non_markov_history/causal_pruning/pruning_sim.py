"""Instrument a deterministic dependency DAG. Each edit starts from a versioned snapshot."""
from collections import Counter
import json
import math
import os
from pathlib import Path
import sys
import uuid

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "core"))
from benchmark_views import frozen_config
from inverse_id_schema import protocol_hash


def visit(root, edges, counts):
    seen, pending = {root}, [root]
    while pending:
        node = pending.pop()
        counts["enumerate_node"] += 1
        for other in edges[node]:
            counts["enumerate_edge"] += 1
            if other not in seen:
                seen.add(other)
                pending.append(other)
    return seen


class Graph:
    def __init__(self, parents, constants=(), node_cost=32):
        self.parents = tuple(tuple(ps) for ps in parents)
        self.constants = frozenset(constants)
        self.node_cost = node_cost
        self.children = [[] for _ in parents]
        for i, inputs in enumerate(self.parents):
            if any(p >= i or p < 0 for p in inputs):
                raise ValueError("invalid topological numbering")
            for p in inputs:
                self.children[p].append(i)
        self.index_cost = len(parents) + sum(map(len, self.parents))

    def evaluate(self, node, local_input, get, counter):
        counter["node_work"] += self.node_cost
        counter["read_parent"] += len(self.parents[node])
        if node in self.constants:
            return 0
        return (local_input + sum((k+1)*get(p) for k, p in enumerate(self.parents[node]))) % 1009

    def baseline(self, payload, q=None):
        counter = Counter()
        if q is None:
            nodes = range(len(payload))
        else:
            nodes = sorted(visit(q, self.parents, counter))
            counter["order"] += len(nodes)*math.ceil(math.log2(max(1,len(nodes))))
        cache = {}
        for i in nodes:
            cache[i] = self.evaluate(i, payload[i], cache.__getitem__, counter)
            counter["write_cache"] += 1
        return cache, counter

    def revise(self, original, snapshot, edit, new_value, query, *, version, cutoff=True, audit_all=False):
        cached_graph, cached_version, cache = snapshot
        if cached_graph is not self or cached_version != version:
            raise ValueError("stale cache or graph; rebuild snapshot")
        counts = Counter()
        if audit_all:
            for i in range(len(original)):
                if self.evaluate(i, original[i], cache.__getitem__, counts) != cache[i]:
                    raise ValueError("cache audit failed")
                counts["compare"] += 1
        fwd = visit(edit, self.children, counts)
        bwd = visit(query, self.parents, counts)
        cone = sorted(fwd & bwd)
        counts["intersection_and_sort"] += min(len(fwd), len(bwd)) + len(cone)*math.ceil(math.log2(max(1,len(cone))))
        overlay = {}
        changed = set()
        def lookup(parent):
            return overlay[parent] if parent in overlay else cache[parent]
        for i in cone:
            counts["enumerate_node"] += 1
            if cutoff and i != edit:
                counts["dirty_parent_check"] += len(self.parents[i])
                if not any(p in changed for p in self.parents[i]):
                    continue
            value = self.evaluate(i, new_value if i == edit else original[i], lookup, counts)
            counts["compare"] += 1
            if value != cache[i]:
                changed.add(i)
                overlay[i] = value
                counts["write_cache"] += 1
        return overlay.get(query, cache[query]), counts, len(cone)


def sparse_graph(n, rng):
    parents = []
    for i in range(n):
        start = i//8 * 8
        pool = np.arange(start,i)
        count = min(len(pool), int(rng.integers(1,4)))
        parents.append(sorted(map(int, rng.choice(pool, count, replace=False))))
    return Graph(parents, constants=range(3,n,8))


def measure(graph, rng, trials, local=True, audit_all=False):
    n = len(graph.parents)
    payload = rng.integers(1,50,n).tolist()
    cache, _ = graph.baseline(payload)
    total = Counter()
    categories = Counter()
    worst, matches = None, 0
    for j in range(trials):
        edit = int(rng.integers(n))
        query = (min(edit//8*8+7,n-1) if local and j%2 else int(rng.integers(n))) if local else n-1
        if not local:
            edit = 0
        new = payload.copy()
        new[edit] += 1
        full, fc = graph.baseline(new)
        ancestors, bc = graph.baseline(new, query)
        pred, cc, cone = graph.revise(payload, (graph,0,cache), edit, new[edit], query,
                                      version=0, audit_all=audit_all)
        nocut, nc, _ = graph.revise(payload,(graph,0,cache),edit,new[edit],query,version=0,
                                    cutoff=False,audit_all=audit_all)
        correct = pred == nocut == full[query] == ancestors[query]
        assert correct
        matches += correct
        incremental = sum(cc.values())
        gain = 1-incremental/sum(bc.values())
        if worst is None or gain < worst["fraction_vs_ancestors"]:
            worst = dict(edit=edit, query=query, fraction_vs_ancestors=gain)
        total.update(full=sum(fc.values()), ancestor=sum(bc.values()), online=incremental,
                     without_cutoff=sum(nc.values()),
                     nodes_cut=cc["node_work"]//graph.node_cost, nodes_uncut=nc["node_work"]//graph.node_cost,
                     cone=cone)
        categories.update(cc)
    online = total["online"] + graph.index_cost
    return {"queries":trials,"exact_matches":matches,"nodes":n,"index_build":graph.index_cost,
            "online_costs":dict(categories),"total_costs":dict(total),"cone_fraction":total["cone"]/(trials*n),
            "early_cutoff_extra_savings":total["nodes_uncut"]-total["nodes_cut"],
            "net_vs_full":1-online/total["full"],"net_vs_query_ancestors":1-online/total["ancestor"],
            "cold_vs_full":1-(total["online"]/trials+graph.index_cost)/(total["full"]/trials),
            "cold_vs_query_ancestors":1-(total["online"]/trials+graph.index_cost)/(total["ancestor"]/trials),
            "worst_query":worst}


def controls():
    g = Graph([[],[0],[0],[1,2]], constants=[1])
    old = [0,0,0,0]
    cache, _ = g.baseline(old)
    q, _, _ = g.revise(old,(g,1,cache),0,1,3,version=1)
    assert q == 2 and cache[3] == 0
    altered = Graph([[],[0],[0],[1]], constants=[1])
    rebuilt, _ = altered.baseline([1,0,0,0])
    assert rebuilt[3] != q
    for graph, version in ((g,2),(altered,1)):
        try:
            graph.revise(old,(g,1,cache),0,1,3,version=version)
        except ValueError:
            continue
        raise AssertionError("accepted a stale cache")
    return {"diamond_unchanged_parent":cache[1],"diamond_wrong_global_stop":cache[3],
            "diamond_true_query":q,"missing_edge_query":rebuilt[3],"stale_versions_rejected":2}


def main():
    config = frozen_config()
    sizes, trials = (32,128,512), 128
    seeds = {}
    for seed in config["seeds"]:
        rng = np.random.default_rng(seed)
        sparse = {str(n):measure(sparse_graph(n,rng),rng,trials) for n in sizes}
        chain = measure(Graph([[]]+[[j-1] for j in range(1,128)]),rng,4,local=False)
        audited = measure(sparse_graph(512,rng),rng,16,audit_all=True)
        assert sparse["512"]["net_vs_full"] >= .70 and chain["net_vs_full"] < 0
        assert audited["net_vs_full"] <= 0
        assert sum(row["early_cutoff_extra_savings"] for row in sparse.values()) > 0
        seeds[str(seed)] = {"sparse":sparse,"full_dependency_chain":chain,
                            "expensive_selector":audited}
    all_cases = [row for s in seeds.values() for row in [*s["sparse"].values(),
                                                         s["full_dependency_chain"],s["expensive_selector"]]]
    result = {"run_id":os.environ.get("RESYMBOL_RUN_ID") or uuid.uuid4().hex,
              "schema_version":config["schema_version"],"protocol_hash":protocol_hash(),
              "seed":42,"seed_results":seeds,
              "exact_match_rate":sum(r["exact_matches"] for r in all_cases)/sum(r["queries"] for r in all_cases),
              "controls":controls(),
              "split_summary":{"query_pairs_per_sparse_graph":trials,"independent_graph_seeds":config["seeds"]}}
    (HERE/"metrics.json").write_text(json.dumps(result,indent=2,allow_nan=False)+"\n",encoding="utf-8")
    print("Exact queries:", sum(r["queries"] for s in seeds.values() for r in s["sparse"].values()))


if __name__ == "__main__":
    main()
