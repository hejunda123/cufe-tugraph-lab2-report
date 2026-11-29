import json, random, time, collections
import numpy as np
from neo4j import GraphDatabase
from gensim.models import Word2Vec

URI = 'bolt://127.0.0.1:7687'
AUTH = ('admin', '73@TuGraph')
OUT = '/mnt/d/wsl-tugraph/lab2b/results.json'

t0 = time.time()
driver = GraphDatabase.driver(URI, auth=AUTH)
with driver.session(database='default') as s:
    ids = [r[0] for r in s.run('MATCH (p:person) RETURN p.id')]
    rel = [(r[0], r[1], r[2]) for r in s.run('MATCH (a:person)-[t:trust]->(b:person) RETURN a.id, b.id, t.rating')]
print('loaded %d nodes, %d edges (%.1fs)' % (len(ids), len(rel), time.time() - t0))

N = len(ids)
idx = {v: i for i, v in enumerate(ids)}

# ---------- weighted PageRank on positive trust edges ----------
pos = [(a, b, w) for a, b, w in rel if w > 0]
src = np.array([idx[a] for a, b, w in pos], dtype=np.int64)
dst = np.array([idx[b] for a, b, w in pos], dtype=np.int64)
wts = np.array([float(w) for a, b, w in pos])
wsum = np.bincount(src, weights=wts, minlength=N)

d = 0.85
pr = np.full(N, 1.0 / N)
for it in range(60):
    dangling = pr[wsum == 0].sum()
    contrib = np.where(wsum[src] > 0, pr[src] * d * wts / wsum[src], 0.0)
    new = np.bincount(dst, weights=contrib, minlength=N) + (1 - d) / N + d * dangling / N
    diff = np.abs(new - pr).sum()
    pr = new
    if diff < 1e-12:
        break
print('weighted PageRank done in %d iters (%.1fs)' % (it + 1, time.time() - t0))
order = np.argsort(-pr)
top_pr = [[ids[i], round(float(pr[i]), 8)] for i in order[:20]]
print('top5:', top_pr[:5])

# ---------- LPA on undirected neighbourhood ----------
adj = collections.defaultdict(list)      # out-neighbours, used by node2vec
und = collections.defaultdict(set)       # symmetric neighbourhood, used by LPA
for a, b, w in rel:
    adj[a].append(b)
    und[a].add(b)
    und[b].add(a)
labels = {v: v for v in ids}
random.seed(42)
for it in range(20):
    changed = 0
    for v in ids:
        cnt = collections.Counter(labels[u] for u in und.get(v, ()))
        if not cnt:
            continue
        best = max(cnt.values())
        cands = [l for l, c in cnt.items() if c == best]
        pick = random.choice(cands)
        if pick != labels[v]:
            labels[v] = pick
            changed += 1
    if changed == 0:
        break
size = collections.Counter(labels.values())
print('LPA: %d communities, largest=%d' % (len(size), max(size.values())))

# ---------- Louvain (modularity) as reference ----------
import networkx as nx
G = nx.Graph()
for a, b, w in rel:
    if w > 0:
        if G.has_edge(a, b):
            G[a][b]['weight'] = max(G[a][b]['weight'], w)
        else:
            G.add_edge(a, b, weight=w)
lcomms = nx.community.louvain_communities(G, weight='weight', seed=42)
modularity = nx.community.modularity(G, lcomms, weight='weight')
louv = {}
for ci, c in enumerate(lcomms):
    for v in c:
        louv[v] = ci
louv_size = collections.Counter(louv.values())
print('Louvain: %d communities, modularity=%.4f, largest=%d'
      % (len(louv_size), modularity, max(louv_size.values())))

# ---------- node2vec ----------
p, q = 1.0, 1.0
walk_len, walks_per_node = 30, 5
random.seed(42)

def biased_walk(start):
    walk = [start]
    prev = cur = start
    for _ in range(walk_len - 1):
        nbrs = adj.get(cur, [])
        if not nbrs:
            break
        prev_set = set(adj.get(prev, []))
        w = []
        for n in nbrs:
            if n == prev:
                w.append(1.0 / p)
            elif n in prev_set:
                w.append(1.0)
            else:
                w.append(1.0 / q)
        tot = sum(w)
        r = random.random() * tot
        acc = 0.0
        nxt = nbrs[-1]
        for n, wi in zip(nbrs, w):
            acc += wi
            if r <= acc:
                nxt = n
                break
        walk.append(nxt)
        prev, cur = cur, nxt
    return [str(x) for x in walk]

t1 = time.time()
walks = []
for v in ids:
    for _ in range(walks_per_node):
        walks.append(biased_walk(v))
model = Word2Vec(sentences=walks, vector_size=64, window=5, min_count=1, sg=1,
                 workers=4, epochs=5, seed=42, negative=5)
E = np.zeros((N, 64), dtype=np.float32)
for i, v in enumerate(ids):
    E[i] = model.wv[str(v)]
print('node2vec: %d walks, trained (%.1fs)' % (len(walks), time.time() - t1))

norm = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
sim = norm @ norm.T
np.fill_diagonal(sim, -1)
top3 = np.argsort(-sim, axis=1)[:, :3]
similar = {v: [ids[j] for j in top3[idx[v]]] for v in ids}

# ---------- write back ----------
rows = [{'id': ids[i], 'pr': float(pr[i]), 'cm': int(labels[ids[i]]),
         'sim': ','.join('U%d' % x for x in similar[ids[i]]), 'lv': int(louv.get(ids[i], -1))} for i in range(N)]
with driver.session(database='default') as s:
    for k in range(0, len(rows), 500):
        s.run('UNWIND $rows AS row MATCH (p:person {id: row.id}) '
              'SET p.pagerank = row.pr, p.community = row.cm, p.similar = row.sim, p.louvain = row.lv',
              rows=rows[k:k + 500])
print('write-back done')
driver.close()

res = {
    'nodes': N, 'edges': len(rel), 'positive': len(pos), 'negative': len(rel) - len(pos),
    'pagerank_top20': top_pr,
    'community_count': len(size),
    'community_top10': [[int(k), int(v)] for k, v in size.most_common(10)],
    'louvain_count': len(louv_size),
    'louvain_modularity': round(float(modularity), 4),
    'louvain_top10': [[int(k), int(v)] for k, v in louv_size.most_common(10)],
    'similar_examples': {('U%d' % v): ['U%d' % x for x in similar[v]] for v in ids[:8]},
    'params': {'damping': d, 'p': p, 'q': q, 'walk_len': walk_len,
               'walks_per_node': walks_per_node, 'dim': 64, 'epochs': 5},
}
json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('saved', OUT, 'elapsed %.1fs' % (time.time() - t0))
