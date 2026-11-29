import json, random, time, collections
import numpy as np
from neo4j import GraphDatabase
from gensim.models import Word2Vec

URI = 'bolt://127.0.0.1:7687'
AUTH = ('admin', '73@TuGraph')
OUT = '/mnt/d/wsl-tugraph/lab2/results.json'

t0 = time.time()
driver = GraphDatabase.driver(URI, auth=AUTH)
with driver.session(database='default') as s:
    ids = [r[0] for r in s.run('MATCH (p:person) RETURN p.id')]
    pairs = [(r[0], r[1]) for r in s.run('MATCH (a:person)-[:friend]->(b:person) RETURN a.id, b.id')]
print('loaded %d nodes, %d directed edges (%.1fs)' % (len(ids), len(pairs), time.time() - t0))

N = len(ids)
idx = {v: i for i, v in enumerate(ids)}
src = np.array([idx[a] for a, b in pairs], dtype=np.int64)
dst = np.array([idx[b] for a, b in pairs], dtype=np.int64)
deg = np.bincount(src, minlength=N).astype(np.float64)

# ---------------- 1. PageRank ----------------
d = 0.85
pr = np.full(N, 1.0 / N)
for it in range(50):
    dangling = pr[deg == 0].sum()
    with np.errstate(divide='ignore', invalid='ignore'):
        contrib = np.where(deg[src] > 0, pr[src] * d / deg[src], 0.0)
    new = np.bincount(dst, weights=contrib, minlength=N) + (1 - d) / N + d * dangling / N
    diff = np.abs(new - pr).sum()
    pr = new
    if diff < 1e-10:
        break
print('PageRank done in %d iters (%.1fs)' % (it + 1, time.time() - t0))
order = np.argsort(-pr)
top_pr = [[ids[i], round(float(pr[i]), 8)] for i in order[:20]]
print('top5 pagerank:', top_pr[:5])

# ---------------- 2. Label Propagation ----------------
adj = collections.defaultdict(list)
for a, b in pairs:
    adj[a].append(b)
labels = {v: v for v in ids}
random.seed(42)
comms = 1
for it in range(20):
    changed = 0
    for v in ids:
        cnt = collections.Counter(labels[u] for u in adj.get(v, []))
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
comm_size = collections.Counter(labels.values())
comms = len(comm_size)
print('LPA: %d communities after %d iters, largest=%d' % (comms, it + 1, max(comm_size.values())))
top_comms = comm_size.most_common(10)

# ---------------- 3. Node2Vec (biased random walk + skip-gram) ----------------
p, q = 1.0, 1.0
walk_len, walks_per_node = 30, 5
random.seed(42)

def biased_walk(start):
    walk = [start]
    prev = start
    cur = start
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
print('walks: %d (%.1fs)' % (len(walks), time.time() - t1))

model = Word2Vec(sentences=walks, vector_size=64, window=5, min_count=1, sg=1,
                 workers=4, epochs=5, seed=42, negative=5)
dim = 64
E = np.zeros((N, dim), dtype=np.float32)
for i, v in enumerate(ids):
    E[i] = model.wv[str(v)]
print('node2vec trained (%.1fs)' % (time.time() - t1))

# cosine similarity, top3 neighbours
norm = E / (np.linalg.norm(E, axis=1, keepdims=True) + 1e-12)
sim = norm @ norm.T
np.fill_diagonal(sim, -1)
top3 = np.argsort(-sim, axis=1)[:, :3]
similar = {}
for i, v in enumerate(ids):
    similar[v] = [ids[j] for j in top3[i]]

# ---------------- 4. write results back ----------------
rows = [{'id': ids[i], 'pr': float(pr[i]), 'cm': int(labels[ids[i]]),
         'sim': ','.join('U%d' % x for x in similar[ids[i]])} for i in range(N)]
with driver.session(database='default') as s:
    ok = True
    try:
        for k in range(0, len(rows), 500):
            s.run('UNWIND $rows AS row MATCH (p:person {id: row.id}) '
                  'SET p.pagerank = row.pr, p.community = row.cm, p.similar = row.sim',
                  rows=rows[k:k + 500])
        print('write-back via UNWIND OK')
    except Exception as e:
        ok = False
        print('UNWIND failed:', str(e)[:150], '-> fallback per-row')
        for r in rows:
            s.run('MATCH (p:person {id: $id}) SET p.pagerank=$pr, p.community=$cm, p.similar=$sim',
                  id=r['id'], pr=r['pr'], cm=r['cm'], sim=r['sim'])
        print('write-back per-row OK')

driver.close()

res = {
    'nodes': N, 'edges_directed': len(pairs),
    'pagerank_top20': top_pr,
    'community_count': comms,
    'community_top10': [[int(k), int(v)] for k, v in top_comms],
    'similar_examples': {('U%d' % v): ['U%d' % x for x in similar[v]] for v in ids[:10]},
    'params': {'p': p, 'q': q, 'walk_len': walk_len, 'walks_per_node': walks_per_node,
               'dim': dim, 'window': 5, 'sg': 1, 'epochs': 5, 'negative': 5},
}
json.dump(res, open(OUT, 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('saved', OUT, 'elapsed %.1fs' % (time.time() - t0))
