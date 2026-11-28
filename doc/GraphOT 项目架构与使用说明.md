# GraphOT 项目架构与使用说明

`GraphOT_team` 是一套二维空间转录组的参考驱动解卷积实现。它接收空间 spot 的表达和邻接图，以及带类型标签的单细胞参考，估计每个 spot 的细胞类型组成。它还可以联合编码两张切片，用跨切片的相似 spot 约束两张切片在表达表示空间中的分布。当前工作区的完整示例是模拟切片 S2 和 S3。 [示例 notebook](../GraphOT_team/T2_run_on_simulation_data.ipynb) · [主程序](../GraphOT_team/model.py)

## 1. 它能完成什么任务

| 任务 | 输入 | 产出 |
|---|---|---|
| spot 级细胞类型解卷积 | 空间 spot 表达、预建图、同基因空间的有标签参考细胞 | 每张空间切片一张 `spot × cell_type` 表，列值是归一化的类型分数。 |
| 学习空间表示 | spot 表达与空间邻接，另可配置表达图或图像图分支 | 每个 spot 的低维表示和重构表达，可用于展示或下游探索。 |
| 跨切片表示对齐 | 两张或多张切片和候选表示 | MNN 锚点、MMD 对齐损失和更新后的共同表示。对齐发生在表达特征空间。 |
| 二维结果展示 | `spot_id`、XY 坐标和预测类型分数 | 按类型着色的二维空间分布图。模拟数据自带比例，可做回归检查。 |

例如，已保存的 S2 结果中，spot `0_S2` 的 `L4` 分数约为 `0.3969`，`L2/3 IT` 约为 `0.2351`，其余五类合计约为 `0.3680`。这些分数由 OT 权重按类平均后归一化得到。它们与实际细胞比例的偏差可以用带组成真值的数据检验。 [S2 结果](../GraphOT_team/results/S2_cluster_score.csv) · [类型分数计算](../GraphOT_team/model.py#L24)

## 2. 输入数据与目录

| 对象 | 样例形状 | 主要字段 |
|---|---|---|
| S2 模拟切片 | `490 × 320` | `X` 表达，`obsm['spatial']` 为 `490 × 2` 的 XY 坐标，`obsp['adj_t']` 为空间邻接。 |
| S3 模拟切片 | `490 × 320` | 与 S2 相同。两张切片分别保存 `obsm['proportion']`，每行七列模拟比例。 |
| 单细胞参考 | `10,260 × 320` | `X` 表达，`obs['cell_subclass']` 为七个细胞类型，`obsp['adj_f']` 为参考表达邻接。 |

`AnnData.X` 的行对应 `obs_names` 中的 spot 或细胞，列对应 `var_names` 中的基因。换输入时需要保证空间与参考的基因集合和顺序一致。图的行列必须与同一个对象的节点顺序一致，切片之间的 spot ID 也要全局可区分。样例里的参考表达图以稀疏格式存储，模型入口会将其稠密化。 [AnnData 笔记](../GraphOT_team/study/notes/02_AnnData.md) · [输入准备代码](../GraphOT_team/model.py#L424)

| 入口或文件 | 职责 |
|---|---|
| `T2_run_on_simulation_data.ipynb` | 加载 AnnData、配置模型、运行两阶段训练、绘制比例并用模拟真值打分。 [Notebook](../GraphOT_team/T2_run_on_simulation_data.ipynb) |
| `model.py` | `GraphOT()` 组织训练和推理，`GraphsEncoder` 实现图自编码器，`get_mlp_ot()` 把传输计划汇总为类型表。 [模型](../GraphOT_team/model.py) |
| `utils.py` | 提供单切片建图、跨切片邻居和锚点、MMD、比例图等工具。示例主入口直接使用 H5AD 已存的邻接。 [工具函数](../GraphOT_team/utils.py) |
| `ot_utils.py` | 构造嵌入间的距离代价，调用 POT 的 Sinkhorn，返回参考细胞与目标 spot 的匹配权重。 [求解器](../GraphOT_team/ot_utils.py) |
| `data/simulation/`、`results/`、`study/notes/` | 分别存放模拟输入、已保存的示例输出和团队学习笔记。 [示例输出](../GraphOT_team/results/S3_cluster_score.csv) · [模型详解](../GraphOT_team/study/notes/03_Cell23与GraphOT模型详解.md) |

## 3. 模型如何工作

```text
S2 和 S3 的表达与各自的空间图 ─┐
                                 ├─ 共享图编码器 → 初始表示 → 第一次 OT
带标签的单细胞表达与参考表达图 ─┘                 │             │
                                                 │             └─ 初始类型分数
                                     两张切片的表示 → MNN 锚点
                                                 │
                                     按锚点做 MMD 对齐训练
                                                 │
                                     重新编码 → 第二次 OT → 最终类型分数
```



### 图自编码器

每个 spot 是一个节点，边指定它能从哪些邻居聚合表达信息。示例使用两层 GCN 编码，特征维度从 `320` 到 `512` 再到 `50`，然后用两层 GCN 解码回表达空间。训练以表达重构为主，另加入真图上下文与打乱表达的对比损失，以及利用物理距离的正则。空间、表达、图像是可选图分支，多分支时模型代码含注意力融合。默认 notebook 的空间 spot 使用空间图，单细胞参考使用它自己的表达图。参考细胞由共享编码器转换成表示，在这条入口的预训练和对齐循环中没有独立的单细胞重构损失。 [图自编码器](../GraphOT_team/model.py#L243) · [预训练循环](../GraphOT_team/model.py#L553)

### 最优传输与按类型汇总

模型默认用参考细胞与 spot 的 50 维表示计算相关距离，用带熵正则的 Sinkhorn 得到 `参考细胞 × spot` 权重。对每个 spot，按参考标签分组，计算每类参考细胞的平均运输权重，再逐 spot 归一化。两侧边缘质量均匀分配给参考细胞和目标 spot，大矩阵分支在各分块内各自设定这两个边缘。两次 OT 调用在梯度训练之外执行，第一次和最终结果写入相同文件名，最终写入覆盖初始结果。 [OT 调用和输出](../GraphOT_team/model.py#L24) · [Sinkhorn 与分块](../GraphOT_team/ot_utils.py) · [OT 推导笔记](../GraphOT_team/study/notes/05_第一次OT解卷积原理.md)

### 跨切片 MNN 和 MMD

MNN 找两个方向上互相进入近邻列表的 spot，把它们作为跨切片锚点。MMD 用核函数比较锚点两侧的表示分布，损失随训练反传到共享图编码器。一条关键细节是示例传入 `use_rep_anchor='deconvolution'`，H5AD 本身已有该 `obsm` 字段，而当前 `get_mlp_ot()` 只写 CSV。锚点因此会使用已有的 H5AD 表示。缺少指定表示时，代码在目标侧回退到 `embedding`，新数据最好显式指定双方都有的表示。MMD 调整特征分布，共同物理坐标和三维跨层边需要另外构建。 [锚点入口](../GraphOT_team/utils.py#L75) · [表示选择](../GraphOT_team/utils.py#L369) · [MMD 训练](../GraphOT_team/model.py#L789) · [对齐笔记](../GraphOT_team/study/notes/07_GCN自编码器训练与S2S3的MMD对齐.md)

## 4. 如何运行和核对输出

1. 在 `GraphOT_team` 目录打开 notebook，使用装有 CPU 版 PyTorch、PyTorch Geometric、AnnData、Scanpy 和 POT 等依赖的 Python 环境。Notebook 使用 `./data/simulation/` 与 `./results/` 相对路径。 [CPU 环境笔记](../GraphOT_team/study/notes/01_Conda_CPU环境搭建与运行.md) · [依赖清单](../GraphOT_team/requirements.txt)
2. 从头按顺序运行，观察 `Pretraining`、`Identifying anchors`、`Aligning by anchors` 和 `Updating ot`。如果要保留现有示例结果，将 `result_path` 和评分单元格里的 CSV 路径一起改到新的输出目录。
3. 核对两张 CSV 的 `spot_id` 唯一且与对应 H5AD 对齐，列名等于参考标签集合，各行有限、非负，非空行和约等于 1。随项目已有的两张 CSV 各有 490 行和 7 个类型列，已核对行和为 1，ID 与对应 H5AD 的行序一致。返回的 AnnData 还提供 `obsm['embedding']` 和 `obsm['reconstruct']` 等字段。
4. 末尾评分单元格把预测与 `obsm['proportion']` 比较。由于模拟真值的列名未随字段保存，当前代码在 `7!` 种对应里选 Pearson 最高的一种，并假定双方行序一致。这种分数适合观察示例能否工作。新数据应预先确定 ID 和类型字典，逐项对齐后评测。 [Notebook 的历史评分](../GraphOT_team/T2_run_on_simulation_data.ipynb)

## 5. 在三维项目中的用途

优先复用 AnnData 输入输出约定、共享图编码、参考匹配和按类型汇总的思路。把二维 S2/S3 作为小规模检查数据。Deep-STARmap 的表达和坐标先转成三维伪 spot，再在统一的物理坐标中建图。本仓库的 notebook 已覆盖二维模拟数据，厚组织三维坐标、伪 spot 真值和跨深度图由新流程实现。 [三维实施方案](Deep-STARmap%20小鼠脑三维解卷积实施方案.md)

规模改造时重点看两类分配。图端有稠密的空间、参考、锚点或 MMD 距离矩阵，OT 端即使走分块仍会保存 `参考细胞数 × spot 数` 的累加表。当前 `GraphOT()` 和默认 POT 路径以 CPU 为主，notebook 中的 `gpu` 变量不会把模型迁到 GPU。新实现可以让编码直接消费稀疏边表，按类型原型缩小参考，并单独核对全局流式求解的数值结果。 [锚点邻接分配](../GraphOT_team/utils.py#L408) · [OT 累加表](../GraphOT_team/ot_utils.py#L126)




对，你理解的主流程是对的。**GraphOT 用共享的 GCN 编码器，把 spot 和参考细胞的基因表达映射到低维空间，再在这个空间里用 OT 做软匹配。** 这里有两个不同的优化问题。训练网络时，Adam 更新的是编码器和解码器的权重。做 OT 时，Sinkhorn 求的是参考细胞和 spot 之间的匹配权重。当前代码里的 OT 在训练阶段结束后单独求解，梯度到此为止。 [模型训练](/home/aier/data/projects/CWL/GraphOT_team/model.py:641) · [OT 调用](/home/aier/data/projects/CWL/GraphOT_team/model.py:24)

## 1. GCN 是什么？

**GCN（图卷积网络）让每个节点在更新自己的表示时，聚合图上邻居的信息。** 假设三个 spot 连成 `A—B—C`。更新 B 时，一层 GCN 会把 B 自己和 A、C 的表达向量做加权汇总，再用可训练的权重转换成新特征。更新 A 时，一层能直接用到 B，两层就能沿着 B 间接用到 C。

在当前示例里，**spot 用空间邻接图，参考细胞用预建的表达邻接图，两边共享同一组编码权重**。输入都是 320 维基因表达，经过 `320 → 512 → 50` 的两层 GCN 后，每个节点得到一个 50 维 latent。我也核对了样例里的参考图，边都连在同一类型的细胞之间，因此参考侧的邻接本身也带有类型信息。 [编码器](/home/aier/data/projects/CWL/GraphOT_team/model.py:243) · [参考图输入](/home/aier/data/projects/CWL/GraphOT_team/model.py:445)

```mermaid
flowchart LR
    X["Spot 表达和空间图"] --> E["共享 GCN 编码器"]
    R["参考细胞表达和参考图"] --> E
    E --> ZS["Spot latent"]
    E --> ZR["参考细胞 latent"]
    ZS --> D["GCN 解码器"]
    D --> H["重构 Spot 表达"]
    H --> L["与原表达比较，计算 MSE"]
    ZS --> OT["OT 软匹配"]
    ZR --> OT
    OT --> P["按参考标签汇总类型分数"]
```

## 2. Encoder 和 decoder 怎么训练？

最直接的目标是 **用 50 维 latent 尽量重构原来的 320 维表达**。编码器把表达压缩成 \(z\)，解码器再沿图做两层 GCN，把 \(z\) 转回 320 维的 \(\hat X\)。训练用 `MSE(X, X_hat)` 比较原表达和重构表达。例如某个 spot 的两个基因原本是 `[4, 2]`，模型重构为 `[3, 2]`，这两个值的均方误差就是 `0.5`。反向传播会同时更新编码和解码的卷积权重。 [空间分支的解码器](/home/aier/data/projects/CWL/GraphOT_team/model.py:316) · [重构损失](/home/aier/data/projects/CWL/GraphOT_team/model.py:576)

当前 S2/S3 示例一共用到四项损失：

| 损失 | 代码在比较什么 | 给模型的训练信号 |
|---|---|---|
| **表达重构 MSE** | 原始 spot 表达与 decoder 重构出的表达 | latent 要保留足够的表达信息，decoder 要能把它还原。 |
| **局部对比损失 BCE** | 图保持原样。用正确放置的表达做正样本，用在 spot 之间打乱的表达做负样本。判别器比较它们与真实局部邻域摘要的匹配程度 | latent 要反映节点与真实邻域的关系。 |
| **空间正则** | 对 spot 对计算归一化空间距离 \(d_s\) 和 latent 距离 \(d_z\)，惩罚项是 \((1-d_z)d_s\) 的平均 | 两点在空间上很远、在 latent 里却挤在一起时，惩罚更大。 |
| **跨切片 MMD** | 用互为近邻的 spot 找到 S2/S3 锚点，再比较两组锚点 latent 的分布 | 让两张切片中相应区域的表示更可比。第二阶段才加入。 |

第一阶段把 S2、S3 各自的 `MSE + 1.0 × BCE + 0.9 × 空间正则` 加起来，用 Adam 更新模型。第二阶段保留这些项，再加 `1.0 × MMD`。**两轮训练的 loss 都由空间切片贡献。** 参考细胞会用同一个编码器生成 latent 供 OT 使用。这个示例里，模拟 spot 的真实比例用于最后的评估。 [第一阶段损失](/home/aier/data/projects/CWL/GraphOT_team/model.py:553) · [第二阶段损失](/home/aier/data/projects/CWL/GraphOT_team/model.py:789)

## 3. latent 是不是最关键的？

**它是关键因素之一，因为它决定 OT 看到的代价矩阵。** 当前代码用每个参考细胞与每个 spot 的 latent 计算相关距离。给定代价、两边的质量约束和熵正则后，Sinkhorn 就按既定目标求匹配。如果编码器把两种细胞区分所需的信息压掉了，OT 看到的两类匹配代价就会很接近。反过来，即使 latent 合适，**距离选法、参考质量怎么分配，以及最后按类型怎么汇总**也会改变输出。当前实现是先对同类型参考细胞的运输权重取平均，再对每个 spot 归一化。 [代价与 Sinkhorn](/home/aier/data/projects/CWL/GraphOT_team/ot_utils.py:33) · [类型汇总](/home/aier/data/projects/CWL/GraphOT_team/model.py:74)

所以这里要区分两种“学得好”。**重构好**，说明 50 维表示配合 decoder 能恢复表达。**解卷积好**，还要求这个表示里的距离能反映 spot 的真实细胞组成。比如少数几个 marker 基因对区分两类细胞很重要，它们即使在整体 MSE 里所占很小，也可能明显影响 OT 的匹配结果。这就是为什么要同时看重构 loss 和有真值的比例误差。