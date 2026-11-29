import os

SRC = r'D:\wsl-tugraph\bitcoinotc.csv'
OUT = r'D:\wsl-tugraph\lab2b'
os.makedirs(OUT, exist_ok=True)

rows = []
nodes = set()
with open(SRC, encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        a, b, r, t = line.split(',')
        a, b, r = int(a), int(b), int(r)
        t = int(float(t))
        rows.append((a, b, r, t))
        nodes.add(a)
        nodes.add(b)

nodes = sorted(nodes)
pos = sum(1 for _, _, r, _ in rows if r > 0)
print('nodes=%d edges=%d positive=%d negative=%d' % (len(nodes), len(rows), pos, len(rows) - pos))

with open(os.path.join(OUT, 'person.csv'), 'w', encoding='utf-8', newline='') as f:
    f.write('id,name\n')
    for n in nodes:
        f.write('%d,U%d\n' % (n, n))

with open(os.path.join(OUT, 'trust.csv'), 'w', encoding='utf-8', newline='') as f:
    for a, b, r, t in rows:
        f.write('%d,%d,%d,%d\n' % (a, b, r, t))
print('written to', OUT)
