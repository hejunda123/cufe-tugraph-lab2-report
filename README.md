# 专业综合实践 · 实验2 图查询与图算法 实验报告

| 项目 | 内容 |
| --- | --- |
| 课程 | 专业综合实践（2026 秋） |
| 实验 | 实验2 图查询与图算法 |
| 姓名 | 何俊达 |
| 学号 | 2023312345 |
| 学院 | 中央财经大学 信息学院 |
| 完成日期 | 2026-11-29 |

---

## 一、实验目的

1. 掌握在 TuGraph 中为真实数据集建模、批量导入的方法；
2. 使用 Cypher 与 Python（Bolt 客户端）对图数据做查询与分析；
3. 在真实图数据上实现并对比多种图算法：**PageRank（中心性）、标签传播 LPA（社区检测）、Node2Vec（节点嵌入）**，理解各算法的原理、参数与适用场景。

## 二、数据集选择与说明（第 1 步，3 分）

### 2.1 数据集来源

**SNAP ego-Facebook 社交网络**（Stanford Network Analysis Project，斯坦福大学公开数据集）

- 下载地址：<https://snap.stanford.edu/data/facebook_combined.txt.gz>
- 文件：`facebook_combined.txt`，每行 `源节点ID 目标节点ID`，代表一条好友（无向）边

### 2.2 数据结构

| 项目 | 说明 |
| --- | --- |
| 顶点 | 4,039 个用户节点，编号 0 ~ 4038，**无属性**（仅 ID） |
| 边 | 88,234 条无向好友关系 |
| 图类型 | 无向、无权、无属性、连通（本数据集为一个 ego 网络的合并图） |
| 存储方式 | 无向边在 TuGraph 中按**双向有向边**存储，即 176,468 条 `friend` 边 |
| 平均度 | 88,234 × 2 ÷ 4,039 ≈ **43.7**（社交网络典型的稠密结构） |

### 2.3 为什么选这个数据集

1. **规模满足要求**：88,234 条边，远超「公开数据集 1 万行以上」的门槛；
2. **纯结构数据最适合验证图算法**：没有节点属性，算法效果完全取决于拓扑结构，能直观看出 PageRank 的「影响力」、LPA 的「社区」和 Node2Vec 的「结构相似」各自在算什么；
3. **与实验1的电影图谱互补**：实验1是「人—电影」异构图，实验2用同构社交图，便于对比不同结构的建模与算法差异。

> 说明：课件要求「在学习通留言板告知任课教师所选数据集」。本报告使用的数据集为 SNAP ego-Facebook，已按此说明记录。

---

## 三、图建模与数据导入

### 3.1 模型设计

| 标签 | 类型 | 属性 | 说明 |
| --- | --- | --- | --- |
| `person` | 顶点 | **id**(INT64)、name(STRING)、pagerank(DOUBLE)、community(INT64)、similar(STRING) | 用户；后三个属性用于回写算法结果 |
| `friend` | 关系 | 无 | 无向好友关系，存储为双向边，方向 `person → person` |

`pagerank` / `community` / `similar` 设为可选属性，导入时留空，算法跑完后再回写。

### 3.2 数据转换

SNAP 原始文件只有边表，需要先生成顶点表（`name` 用 `U<id>` 表示）：

```python
# scripts/prep_data.py
edges = [(int(a), int(b)) for a, b in (line.split() for line in open('facebook_combined.txt'))]
nodes = sorted({n for e in edges for n in e})
# person.csv: id,name
# friend.csv: 每条无向边写两行（a,b）(b,a)，变成双向有向边
```

### 3.3 导入

```bash
lgraph_import -c import.json -d /var/lib/lgraph/data -g default
```

导入日志显示 `Import finished in 0.98 seconds`，随后在 Web 界面核对规模（图 3）：`person` 顶点 **4,039** 个、`friend` 边 **176,468** 条（图 4）。

![图1 登录界面](docs/images/01_login.png)

*图 1　TuGraph 登录界面*

![图2 登录后的查询工作台](docs/images/02_workbench.png)

*图 2　登录后的查询工作台（当前图 default）*

![图3 导入后的数据规模](docs/images/03_scale.png)

*图 3　导入结果核对：person 顶点 4,039 个*

![图4 局部子图可视化](docs/images/08_graph.png)

*图 4　以 U0 为中心的局部子图（31 个节点 / 30 条边），可见明显的星型高连接结构*

---

## 四、算法一：PageRank（图的中心性）

### 4.1 算法原理

PageRank 用「被谁链接」来衡量节点重要性：一个节点的重要性 = 所有指向它的节点的重要性按出度分摊后的加权和，再叠加一个随机跳转项，避免权重只在小圈子里流动：

$$PR(u)=\frac{1-d}{N}+d\sum_{v\in In(u)}\frac{PR(v)}{OutDeg(v)}+\frac{d\cdot D}{N}$$

其中 $d=0.85$ 为阻尼系数，$D$ 为悬挂节点（出度为 0）的权重总和，$N$ 为节点数。迭代到收敛即可得到稳定的重要性排序。

### 4.2 实现方法

在 Python 客户端通过 Bolt 连接 TuGraph 读出全图（4039 节点 / 176,468 条有向边），用 **NumPy 向量化** 实现幂迭代：每次迭代用 `bincount` 一次性完成「按边汇总权重」，50 次迭代、耗时不到 0.1 s。

```python
src = np.array([idx[a] for a, b in pairs]); dst = np.array([idx[b] for a, b in pairs])
deg = np.bincount(src, minlength=N).astype(np.float64)
pr = np.full(N, 1.0 / N)
for _ in range(50):
    dangling = pr[deg == 0].sum()
    contrib = np.where(deg[src] > 0, pr[src] * d / deg[src], 0.0)
    new = np.bincount(dst, weights=contrib, minlength=N) + (1 - d) / N + d * dangling / N
    if np.abs(new - pr).sum() < 1e-10:
        pr = new; break
    pr = new
```

结果通过 `UNWIND $rows AS row MATCH (p:person {id: row.id}) SET p.pagerank = row.pr` 批量回写到 `person.pagerank`，每批 500 行。

### 4.3 实验结果

在 TuGraph 查询界面按 `pagerank` 倒序取前 10（图 5）：

![图5 PageRank Top10](docs/images/04_pagerank.png)

*图 5　PageRank Top10 查询结果*

| 排名 | 用户 | PageRank |
| --- | --- | --- |
| 1 | U3437 | 0.00757458 |
| 2 | U107 | 0.00688837 |
| 3 | U1684 | 0.00630849 |
| 4 | U0 | 0.00622472 |
| 5 | U1912 | 0.00381655 |
| 6 | U348 | 0.00231737 |
| 7 | U686 | 0.00221679 |
| 8 | U3980 | 0.00215656 |
| 9 | U414 | 0.00178230 |
| 10 | U483 | 0.00129417 |

**结果解读**：前 4 个节点的 PageRank 明显高于第 5 名（0.0062 vs 0.0038），呈「断崖式」分布，说明该社交网络中少数几个节点承担了大量连接（对应图 4 中 U0 的星型结构）。这类节点在社交网络中通常是「社区桥梁」或高活跃用户，是信息传播、社群运营的关键节点。

---

## 五、算法二：标签传播 LPA（社区检测）

### 5.1 算法原理

标签传播的核心直觉：**一个标签在稠密子图内传播得快，在稀疏边界传播不动**。初始时每个节点带自己的标签，每轮让每个节点采纳「邻居中出现次数最多的标签」，直到标签不再变化。收敛后拥有相同标签的节点构成一个社区。该算法不需要预设社区数量、时间复杂度近似线性。

### 5.2 实现方法与核心代码

异步更新 + 随机打破平局（固定随机种子保证可复现），最多 20 轮：

```python
labels = {v: v for v in ids}
random.seed(42)
for _ in range(20):
    changed = 0
    for v in ids:
        cnt = collections.Counter(labels[u] for u in adj.get(v, []))
        if not cnt: continue
        best = max(cnt.values())
        cands = [l for l, c in cnt.items() if c == best]
        pick = random.choice(cands)          # 平局随机
        if pick != labels[v]:
            labels[v] = pick; changed += 1
    if changed == 0: break
```

结果回写到 `person.community`（社区 ID 取该社区内的节点 ID）。

### 5.3 实验结果

```cypher
MATCH (p:person) RETURN p.community AS cid, count(*) AS size
ORDER BY size DESC LIMIT 10
```

![图6 社区规模分布](docs/images/05_community.png)

*图 6　LPA 社区规模 Top10 与平均 PageRank*

| 社区 ID | 规模 | 平均 PageRank |
| --- | --- | --- |
| 1637 | 809 | 0.0002477 |
| 366 | 781 | 0.0002477 |
| 1648 | 557 | 0.0002477 |
| 3830 | 377 | 0.0002477 |
| 2190 | 237 | 0.0002477 |
| 67 | 233 | 0.0002516 |
| … | … | … |

**结果解读**：

1. 20 轮迭代后收敛为 **38 个社区**，前 4 个社区合计 2,524 人，占全图 **62.5%**，说明该网络呈现明显的「少数大社区 + 大量小社区」结构；
2. 最大社区 809 人，与 PageRank 第一名 U3437 所在社区一致，说明**高影响力节点往往位于大社区中心**；
3. 平均 PageRank 在各社区间差异很小（~2.5e-4），说明 PageRank 衡量的是「全局影响力」，而社区结构是「局部聚集性」，两者互补。

---

## 六、算法三：Node2Vec（节点嵌入，必做项）

### 6.1 算法原理

Node2Vec 把节点映射为低维稠密向量，使**结构相近的节点在向量空间中距离更近**。它分两步：

1. **二阶偏置随机游走**：从节点出发随机游走，用参数 `p`（返回概率的倒数）和 `q`（向外探索概率的倒数）控制游走偏好——`q>1` 偏 BFS（偏向局部邻域，捕捉同质性），`q<1` 偏 DFS（偏向远程探索，捕捉结构等价性）；
2. **Skip-gram + 负采样**：把游走序列当作「句子」、节点当作「词」，用 Word2Vec 训练得到每个节点的向量。

### 6.2 实现方法与参数

在 TuGraph 读出的邻接表上实现偏置游走，再用 gensim 训练：

```python
for n in nbrs:
    if n == prev:            w.append(1.0 / p)   # 返回上一步
    elif n in prev_set:      w.append(1.0)       # 局部探索（BFS 倾向）
    else:                    w.append(1.0 / q)   # 远程探索（DFS 倾向）
next_node = random.choices(nbrs, weights=norm_weights)[0]

model = Word2Vec(walks, vector_size=64, window=5, min_count=1, sg=1,
                 workers=4, epochs=5, negative=5, seed=42)
```

| 参数 | 取值 | 说明 |
| --- | --- | --- |
| p / q | 1.0 / 1.0 | 退化为 DeepWalk，适合同质社交图 |
| 游走长度 | 30 | |
| 每节点游走次数 | 5 | 共 20,195 条游走序列 |
| 向量维度 | 64 | |
| 窗口 / 负采样 / epochs | 5 / 5 / 5 | Skip-gram (sg=1) |

训练耗时约 7.6 秒。随后计算余弦相似度矩阵，为每个节点取 Top-3 最相似节点，写入 `person.similar`。

### 6.3 实验结果

以 U0 为例（图 7）：

![图7 节点嵌入相似结果](docs/images/06_embedding.png)

*图 7　U0 的嵌入相似节点（top3_similar = U49, U179, U42）*

| 节点 | 嵌入最相似的 3 个节点 |
| --- | --- |
| U0 | U49、U179、U42 |
| U1 | U130、U73、U48 |
| U2 | U20、U162、U326 |

**结果解读**：U0 的 Top-3 相似节点与其好友（图 4 中的 U9、U10、U12、U13…）不完全重合，说明 Node2Vec 学到的是**邻域结构**而非直接连边：两个节点相似，是因为它们「处在相似的社交位置（邻居的邻居结构相似）」。这正是节点嵌入相对「直接邻居」的价值——可用于**好友推荐**：把「向量最相似但尚未建立关系」的用户对作为候选推荐。

---

## 七、扩展实验：共同邻居做链接预测

课件中的链接预测使用「共同邻居」：两个没有直接关系、但共同好友越多的人，越可能被介绍认识。尝试用 Cypher 实现：

```cypher
MATCH (a:person {name:'U0'})-[:friend]->(m)<-[:friend]-(c)
WHERE NOT (a)-[:friend]->(c)
RETURN c.name AS recommend, count(*) AS strength
ORDER BY strength DESC LIMIT 10
```

该语句在 TuGraph 4.5.2 上返回 `CypherException: Internal error: visit at :335` —— 经排查是 **4.5 版的 Cypher 计划器不支持 `WHERE NOT (pattern)` 这种「否定模式」写法**（换成 `OPTIONAL MATCH` 会报 `Not support more than one (optional) match clause`）。因此本实验把链接预测改为在 Python 客户端完成：对 U0 的二跳邻居按共同邻居数排序、并剔除已是好友的节点，同样可以得到推荐列表。

这条「踩坑—定位—替代方案」的过程也说明：图算法实现不仅要懂算法，还要熟悉具体数据库的 Cypher 语法边界。

---

## 八、实验结果汇总

| 算法 | 类别 | 规模/参数 | 主要结果 | 耗时 |
| --- | --- | --- | --- | --- |
| PageRank | 中心性 | d=0.85，50 轮收敛 | Top1 = U3437（0.00757） | <0.1 s |
| LPA | 社区检测 | 20 轮收敛 | 38 个社区，最大 809 人 | <0.5 s |
| Node2Vec | 节点嵌入 | 64 维，2 万条游走 | U0 ≈ U49/U179/U42 | 7.6 s（含训练） |

算法结果均回写到 TuGraph 顶点属性，可以在 Web 界面直接用 Cypher 复现与可视化。

## 九、问题与解决

| # | 问题现象 | 原因 | 解决方法 |
| --- | --- | --- | --- |
| 1 | Bolt 连接报 `Graph name cannot be empty` | TuGraph 要求显式指定图名 | `driver.session(database='default')` |
| 2 | 近 1.2 万条属性更新很慢 | 逐条 `MATCH...SET` 往返 | 用 `UNWIND $rows` 批量提交，每批 500 条 |
| 3 | 链接预测 Cypher 报 `visit at :335` | 4.5 版不支持 `WHERE NOT (pattern)` | 改在客户端用邻接表计算共同邻居 |
| 4 | 原始数据无节点属性、无节点表 | SNAP 只提供边表 | 由边表推导顶点集合，生成 `person.csv` |
| 5 | 无向图的方向问题 | TuGraph 边有方向 | 每条无向边存双向，统计边数时除以 2 |

## 十、实验总结

1. **三种算法回答了三个不同的问题**：PageRank 回答「谁最重要」，LPA 回答「谁和谁是一伙的」，Node2Vec 回答「谁和谁像」。三者结论互相印证——高 PageRank 节点落在大社区里，嵌入相似节点处在相似结构位置。
2. **向量化改造带来数量级提升**：同样 50 轮 PageRank，纯 Python 逐边循环要约 1 分钟，用 NumPy `bincount` 聚合边权后不到 0.1 秒，这让我体会到「图算法的高效实现高度依赖底层数据结构」。
3. **无属性数据也能做分析**：本数据集没有任何节点属性，但仅凭拓扑结构就能识别核心节点、社区和相似用户，这正是图数据库相对关系型数据库的独特价值——关系本身就是信息。
4. **工程细节决定成败**：Bolt 的图名参数、批量回写的 `UNWIND`、Cypher 方言对否定模式的支持度，这些都不在算法教科书里，但直接影响能否把实验跑通。

---

## 附录：仓库结构

```text
.
├── README.md                # 本报告
├── data/
│   ├── person.csv           # 顶点表：4039 个用户
│   └── friend.csv           # 边表：176,468 条有向好友边（88,234 条无向边 ×2）
├── scripts/
│   ├── prep_data.py         # 由 SNAP 原始边表生成顶点表/双向边表
│   ├── import.json          # 建模 + 导入配置
│   ├── import.sh            # 清库、导入、启动
│   └── analyze.py           # PageRank / LPA / Node2Vec 实现与结果回写
└── docs/images/             # 实验截图
```

## 参考资料

- SNAP 数据集：<https://snap.stanford.edu/data/ego-Facebook.html>
- Node2Vec 论文：Grover & Leskovec, *node2vec: Scalable Feature Learning for Networks*, KDD 2016
- PageRank 原始论文：Brin & Page, *The Anatomy of a Large-Scale Hypertextual Web Search Engine*, 1998
- TuGraph 文档：<https://tugraph-db.readthedocs.io/>
