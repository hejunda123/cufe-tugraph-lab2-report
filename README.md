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

1. 掌握在 TuGraph 中为带权、带符号的真实数据集建模与批量导入的方法；
2. 使用 Cypher 与 Python（Bolt）对图做查询与分析；
3. 在真实数据上实现并对比多种图算法：**加权 PageRank（中心性）、标签传播 LPA 与 Louvain（社区检测）、Node2Vec（节点嵌入）**。

## 二、数据集（第 1 步，3 分）

### 数据集

**Bitcoin OTC 比特币场外交易信任网络（soc-sign-bitcoinotc）**——一个**带符号、带权重、带时间戳**的有向信任评价网络。

### 来源

- 发布方：斯坦福大学 **SNAP**（Stanford Network Analysis Project）公开数据集
- 主页：<https://snap.stanford.edu/data/soc-sign-bitcoinotc.html>
- 数据文件：`soc-sign-bitcoinotc.csv`，共 35,592 行
- 学术出处：Kumar, Spezzano, Subrahmanian, Faloutsos, *Edge Weight Prediction in Weighted Signed Networks*, ICDM 2016（该数据集正是为「带符号带权网络的边权预测」而发布）

### 功能

记录比特币 OTC（Bitcoin OTC，一个场外交易平台）上用户之间的**互评信任关系**：每次交易后，用户可以给交易对手打一个 **−10 到 +10** 的信任分。基于这张图可以做四类分析：

1. **信任/声誉排名**：谁是被社区最广泛信任的「靠谱交易者」（加权 PageRank）；
2. **反欺诈与风险识别**：负分边（不信任）集中的节点往往是诈骗/违约高风险用户；
3. **社区划分**：交易圈子是否形成相对独立的社群（LPA / Louvain）；
4. **相似用户与信任预测**：把用户嵌入到低维空间后，用向量相似度推荐潜在可信交易对手（Node2Vec）。

### 结构

| 项目 | 说明 |
| --- | --- |
| 图类型 | **有向、带权、带符号**（权重可取负值）的信任评价图 |
| 顶点 | **5,881 个用户**，编号 1–6005（不连续）；无其他属性 |
| 边 | **35,592 条**评价记录，其中 **正分 32,029 条**、**负分 3,563 条** |
| 边属性 | `rating` ∈ [−10, +10] 的整数；`ts` Unix 时间戳（2010-11-08 ~ 2016-01-25，跨度约 5 年） |
| 度分布 | 平均出度 ≈ **6.05**；平均评分 **1.012**（整体偏正面，但有约 10% 的负向评价） |
| 无向化后 | 取正分边并合并重复：**5,573 个节点 / 18,591 条边**，为强社区结构（见第五节） |

> 与讨论区其他同学所选数据集的差异：讨论区已出现的 Amazon Review、Enron Email、Twitch-DE、Musae-Twitch、MathOverflow、soc-Epinions1、OpenFlights、Gowalla、DBLP、Wiki-Vote、email-Eu-core、LastFM Asia、ego-Facebook 均为**无符号、无权（或缺时间戳）**的图；本数据集是其中唯一的**带符号 + 带权重 + 带时间**的信任网络，算法设计（负权处理、加权传播）也与它们不同。

---

## 三、图建模与数据导入

| 标签 | 类型 | 属性 | 说明 |
| --- | --- | --- | --- |
| `person` | 顶点 | **id**(INT64)、name(STRING)、pagerank(DOUBLE)、community(INT64)、louvain(INT64)、similar(STRING) | 平台用户；后四个属性用于回写算法结果 |
| `trust` | 关系 | rating(INT64)、ts(INT64) | 用户 → 用户的信任评价（有向） |

SNAP 原始文件为 `源节点,目标节点,评分,时间戳` 四列，转换为 `person.csv`（5,881 行）与 `trust.csv`（35,592 行）后导入：

```bash
lgraph_import -c import.json -d /var/lib/lgraph/data -g default
```

导入后在 Web 界面核对（图 3、图 4）：`person` 顶点 **5,881** 个、`trust` 边 **35,592** 条，评分均值 **1.012**、最大 **10**、最小 **−10**。

![图1 登录界面](docs/images/01_login.png)

*图 1　TuGraph 登录界面*

![图2 查询工作台](docs/images/02_workbench.png)

*图 2　登录后的查询工作台*

![图3 顶点规模](docs/images/03_persons.png)

*图 3　person 顶点 5,881 个*

![图4 边规模与评分区间](docs/images/04_edge_stats.png)

*图 4　trust 边 35,592 条，评分均值 1.012，区间 [−10, 10]*

![图5 子图可视化](docs/images/09_graph.png)

*图 5　以 PageRank 第一名 U35 为中心的局部子图*

---

## 四、算法一：加权 PageRank（中心性）

### 原理

经典 PageRank 只数边、不看强度。本数据集每条边带有 −10~+10 的信任分，因此采用**加权 PageRank**，让高信任分传递更多权重：

$$PR(u)=\frac{1-d}{N}+d\sum_{v\in In(u)}\frac{w(v,u)}{\sum_{v\to x}w(v,x)}PR(v)+\frac{d\cdot D}{N}$$

其中 $w(v,u)$ 取评分的正值部分（负分边的含义是「不信任」，不参与正向声望传播，另作统计），$D$ 为悬挂节点权重，$d=0.85$。

### 实现

```python
pos = [(a, b, w) for a, b, w in rel if w > 0]          # 只保留正分边
wsum = np.bincount(src, weights=wts, minlength=N)      # 每个节点的加权出度
for _ in range(60):
    dangling = pr[wsum == 0].sum()
    contrib = np.where(wsum[src] > 0, pr[src] * d * wts / wsum[src], 0.0)
    new = np.bincount(dst, weights=contrib, minlength=N) + (1 - d) / N + d * dangling / N
    if np.abs(new - pr).sum() < 1e-12: pr = new; break
    pr = new
```

### 结果

![图6 加权 PageRank Top10](docs/images/05_pagerank.png)

*图 6　加权 PageRank Top10*

| 排名 | 用户 | PageRank | 排名 | 用户 | PageRank |
| --- | --- | --- | --- | --- | --- |
| 1 | U35 | 0.01580552 | 6 | U4172 | 0.00691143 |
| 2 | U2642 | 0.01327817 | 7 | U2028 | 0.00681833 |
| 3 | U1 | 0.00905335 | 8 | U1018 | 0.00585881 |
| 4 | U7 | 0.00879057 | 9 | U1953 | 0.00583353 |
| 5 | U1810 | 0.00750562 | 10 | U2125 | 0.00520556 |

**解读**：U35 的 PageRank 是第 3 名的 1.7 倍，是名副其实的「信任中心」；前 10 名的 PageRank 之和约 0.096，是均匀分布（1/5881≈0.00017）的 **560 倍**，说明信任高度集中——这符合场外交易「声誉靠长期积累、少数老玩家垄断信任」的实际情况。

---

## 五、算法二：社区检测（LPA 与 Louvain 对比）

### 5.1 标签传播 LPA

原理：每个节点初始带自己的标签，每轮采纳邻居中出现最多的标签，收敛后同标签即为同社区。

在**对称化邻域**（把入边、出边都算作邻居）上跑 20 轮：

```python
und[a].add(b); und[b].add(a)          # 无向化
for _ in range(20):
    for v in ids:
        cnt = collections.Counter(labels[u] for u in und.get(v, ()))
        best = max(cnt.values())
        pick = random.choice([l for l, c in cnt.items() if c == best])
        ...
```

结果（图 7）：**7 个社区，最大社区 5,843 人（占 99.4%）**。

![图7 LPA 社区分布](docs/images/06_lpa.png)

*图 7　LPA 的社区规模分布：一个巨型社区 + 若干碎片*

**这是一个值得记录的负面结果**：LPA 在稠密图上会「一个标签吃掉全图」。原因是标签一旦在某个高连通核内统一，就会沿稠密边迅速扩散到全图，算法没有模块度约束来阻止这种坍缩。

### 5.2 Louvain（模块度优化）对照

为了验证「是算法问题还是数据真的没有社区」，用 Louvain 在同一张正分无向图上做模块度最大化：

```python
comms = nx.community.louvain_communities(G, weight='weight', seed=42)
modularity = nx.community.modularity(G, comms, weight='weight')
```

结果（图 8）：**47 个社区，模块度 Q = 0.5492**，最大社区 886 人。

![图8 Louvain 社区分布](docs/images/07_louvain.png)

*图 8　Louvain 的 47 个社区（Q=0.5492）*

| Louvain 社区 | 规模 | 平均 PageRank |
| --- | --- | --- |
| 0 | 886 | 0.000198 |
| 25 | 799 | 0.000152 |
| 11 | 619 | 0.000206 |
| 3 | 553 | 0.000190 |
| 14 | 475 | 0.000156 |

> 表中 `louvain = -1` 的 308 个节点只出现在负分边中，无法进入正分无向图，单独保留。

**结论**：Q = 0.5492 属于**强社区结构**（一般 Q>0.3 即认为社区明显）。也就是说——**数据本身有清晰的社区，是 LPA 无法把它找出来**。这直接说明：社区检测不仅取决于图，也高度依赖算法对模块度的处理方式；实践中应先看模块度指标，再决定用哪种算法。

---

## 六、算法三：Node2Vec（节点嵌入，必做项）

### 原理与实现

二阶偏置随机游走（p、q 控制 BFS/DFS 倾向）+ Skip-gram 负采样。本实验取 p=q=1（退化为 DeepWalk，适合同质网络）：

- 游走：每节点 5 条、每条 30 步，共 **29,405 条**序列
- 训练：`Word2Vec(vector_size=64, window=5, sg=1, negative=5, epochs=5)`，耗时 4.8 秒
- 结果：每个节点 64 维向量，计算余弦相似度后取 Top-3 写入 `person.similar`

### 结果

以 PageRank 第一名 U35 为例（图 9）：

![图9 U35 的嵌入相似节点](docs/images/08_embedding.png)

*图 9　U35 的向量、社区归属与 Top-3 相似节点*

| 节点 | PageRank | LPA 社区 | Louvain 社区 | Top-3 相似节点 |
| --- | --- | --- | --- | --- |
| U35 | 0.0158055 | 76 | 11 | U4080、U2428、U2448 |
| U1 | — | — | — | U505、U511、U5418 |
| U2 | — | — | — | U758、U5929、U170 |

**解读**：U35 的相似用户并不是它的直接交易对手，而是**处在相似信任位置**的节点（邻居的邻居结构相似）。这对业务的意义是：当 U35 这类高信任节点出现时，可以顺着向量最近邻去发现「同类可靠用户」，用于冷启动阶段的可信对手推荐。

---

## 七、实验结果汇总

| 算法 | 类别 | 参数 | 结果 | 耗时 |
| --- | --- | --- | --- | --- |
| 加权 PageRank | 中心性 | d=0.85，正分边加权，60 轮 | Top1 = U35（0.01581） | 0.7 s |
| LPA | 社区检测 | 对称邻域，20 轮 | **7 个社区，最大占 99.4%（坍缩）** | <1 s |
| Louvain | 社区检测 | 模块度优化，weight=rating | **47 个社区，Q=0.5492** | 2 s |
| Node2Vec | 节点嵌入 | 64 维，29,405 条游走 | U35 ≈ U4080/U2428/U2448 | 4.8 s |

所有结果（pagerank / community / louvain / similar）均回写到 TuGraph 顶点属性，可在 Web 界面直接用 Cypher 复现。

## 八、问题与解决

| # | 问题 | 原因 | 解决 |
| --- | --- | --- | --- |
| 1 | Bolt 连接报 `Graph name cannot be empty` | TuGraph 要求显式图名 | `driver.session(database='default')` |
| 2 | LPA 社区几乎全并成一个 | LPA 无模块度约束，稠密图上标签会坍缩 | 增加 Louvain 对照，用模块度验证社区客观存在 |
| 3 | 负权边让 PageRank 出现负值/不收敛 | PageRank 的权重语义要求非负 | 正向传播只用正分边，负分边单独统计（3,563 条） |
| 4 | 1.1 万条属性回写慢 | 逐条 `MATCH...SET` 往返 | `UNWIND $rows` 批量提交，每批 500 条 |
| 5 | 节点 ID 不连续（1–6005 但只有 5881 个） | 原始数据存在被删除/未出现的账号 | 建模时按实际出现的 ID 生成顶点表，不假设连续 |

## 九、实验总结

1. **加权让 PageRank 更贴近业务**：不加权时「谁和谁都交易过一次」的节点会虚高；用信任分加权后，排名靠前的是真正被广泛给出高分的交易者。
2. **社区检测要看指标，不能只看算法**：LPA 给出「7 个社区」的表象，Louvain 的 Q=0.55 才揭示了真实结构。这让我认识到，**负结果本身也是结论**——它能说明「图有结构，是算法不适用」。
3. **带符号网络是图数据库的天然场景**：正负边、时间戳如果放进关系型数据库，需要额外的边表与自连接；而在 TuGraph 里，负分边就是一条普通边，用 `WHERE r.rating < 0` 即可直接筛出「不信任」子图。
4. **嵌入结果要和业务对齐**：Node2Vec 找到的相似用户不是好友，而是「结构位置相近」的人，这个差异决定了它适合做推荐候选而不是社交关系补全。

---

## 附录：仓库结构

```text
.
├── README.md
├── data/
│   ├── person.csv        # 5,881 个用户
│   └── trust.csv         # 35,592 条信任评价（含 rating、ts）
├── scripts/
│   ├── prep_data.py      # SNAP 原始 csv → 顶点表/边表
│   ├── import.json       # 建模 + 导入配置（边带 rating、ts 属性）
│   ├── import.sh         # 清库、导入、启动
│   └── analyze.py        # 加权 PageRank / LPA / Louvain / Node2Vec
└── docs/images/          # 实验截图
```

## 参考资料

- 数据集主页：<https://snap.stanford.edu/data/soc-sign-bitcoinotc.html>
- Kumar et al., *Edge Weight Prediction in Weighted Signed Networks*, ICDM 2016
- Node2Vec：Grover & Leskovec, KDD 2016
- TuGraph 文档：<https://tugraph-db.readthedocs.io/>
