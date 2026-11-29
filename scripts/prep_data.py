import os

SRC = r'D:\wsl-tugraph\facebook_combined.txt'
OUT = os.path.join(os.path.dirname(__file__), '..', 'data')
OUT = os.path.abspath(OUT)
os.makedirs(OUT, exist_ok=True)

edges = []
nodes = set()
with open(SRC, encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        a, b = map(int, line.split())
        edges.append((a, b))
        nodes.add(a)
        nodes.add(b)

nodes = sorted(nodes)
with open(os.path.join(OUT, 'person.csv'), 'w', encoding='utf-8', newline='') as f:
    f.write('id,name\n')
    for n in nodes:
        f.write('%d,U%d\n' % (n, n))

with open(os.path.join(OUT, 'friend.csv'), 'w', encoding='utf-8', newline='') as f:
    for a, b in edges:
        f.write('%d,%d\n' % (a, b))
        f.write('%d,%d\n' % (b, a))

print('nodes=%d undirected_edges=%d directed_edges=%d' % (len(nodes), len(edges), len(edges) * 2))
