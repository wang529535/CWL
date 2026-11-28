# Deep-STARmap 厚组织三维细胞类型解卷积 Baseline

## Codex 开发说明书 v0.3

> **本版重要修正**
>
> -   **不使用 MMD，不实现 MMD，也不把 MMD 作为待研究分支。**
> -   **OT 不作为编码器的训练目标，不通过 OT loss
>     反向传播更新网络参数。**
> -   **主模型更新为 Hybrid Encoder：Spot 与 Reference 共享表达
>     MLP；只有 Spot 分支额外使用残差式空间 GCN；两分支使用共享
>     Decoder。**
> -   共享参数不等于潜在空间天然对齐。必须通过双分支表达重构、梯度检查、嵌入诊断和架构消融验证其可比性。
> -   增加 Shared MLP、Hybrid Encoder、Independent Encoder
>     三种必做架构对照；可选探索基于单细胞表达 KNN 图的共享 GCN。
> -   编码器采用自监督 / 结构约束式训练，优先考虑表达重构 MSE、局部对比
>     BCE、空间正则等目标；具体 loss
>     组合、采样方式和权重通过消融实验验证。
> -   **OT / Sinkhorn 只在训练完成后用于解卷积推理**：利用训练好的 Spot
>     与 Reference 表示计算匹配代价，求解运输计划并得到细胞比例。
> -   Pseudo-spot 的真实细胞比例只用于验证和测试，不能进入主模型训练。
> -   完成代码后，必须主动设计并执行四类实验：解卷积准确度、编码器架构消融、3D
>     相对 2D 的增益、计算规模与资源上限。

------------------------------------------------------------------------

# 0. 给 Codex 的任务说明

请先检查当前工作目录、已有代码和数据组织，再开始实现。不要假设数据文件名、矩阵方向、坐标单位、表达预处理方式或数据样本数量。

## 0.1 必须遵守的研究约束

1.  **完全排除 MMD。** 不实现 MMD，不设计 MMD loss，不花时间寻找 MMD
    的两个分布，也不要把 MMD 写入配置、训练流程或实验分支。
2.  **OT 不是训练目标。** 不允许使用 OT cost、Sinkhorn transport cost 或
    transport plan 对 Spot Encoder / Reference Encoder 反向传播。OT
    只用于训练完成后的解卷积推理。
3.  **训练目标由表达重构和空间结构约束构成。** 重点参考本说明书第 7
    节中的表达重构 MSE、局部对比
    BCE、空间正则。可以提出其他合理目标，但必须解释生物学/统计学动机，并通过消融实验判断是否有效。
4.  **Pseudo-spot 真值隔离。** `P_true` 只能进入独立评测模块。训练
    Dataset、Model、Loss、Optimizer 的接口中不应传入
    `true_proportions`、细胞类型计数或其派生量。
5.  **Reference 标签的用途要区分清楚。**
    原始单细胞细胞类型标签可以用于按细胞类型构造 Reference expression
    profiles；这不等于把 Pseudo-spot 的真实比例用于训练。
6.  不生成稠密 `N × N` 邻接矩阵；空间图使用稀疏 `edge_index` / CSR /
    邻接表。
7.  不生成 Spot ×
    所有原始参考细胞的巨大匹配矩阵。第一版按细胞类型聚合参考表达，当前先预测
    19 个细胞主类。
8.  支持 CPU 和 CUDA；显存不足时支持小样本、分批和较小 hidden
    dimension。
9.  不覆盖或删除已有代码、数据和环境。优先新建独立目录/分支。
10. 固定并记录随机种子、配置、数据划分、代码版本、运行日志、CPU RAM、GPU
    显存和运行时间。
11. **主模型必须采用共享表达编码器 + Spot 专属残差 GCN + 共享
    Decoder。** 不得在没有记录的情况下改成两套完全独立的编码器。
12. Spot 与 Reference
    必须使用相同基因顺序及可比较的表达预处理；若表达尺度不兼容，先报告并分析，不得静默地用不同预处理掩盖问题。
13. 必须验证 Reference 分支确实获得训练梯度；共享 MLP 和共享 Decoder
    应同时由 Spot 与 Reference 两条重构路径训练。
14. 必须完成第 7.7
    节的编码器架构消融，并记录各方案参数量、训练预算和随机种子。

## 0.2 预期交付物

-   数据读取、质控和数据划分；
-   Reference expression profile 构造；
-   Pseudo-spot 构造，且真值与训练输入物理隔离；
-   稀疏 2D / 3D 空间图；
-   共享 Expression Encoder（MLP）；
-   Spot 专属残差 Spatial GCN；
-   Spot / Reference 共享 Decoder；
-   Shared MLP、Hybrid Encoder、Independent Encoder 架构消融；
-   表达重构、局部对比、空间正则等训练 loss；
-   训练完成后的 OT / Sinkhorn 解卷积模块（不参与训练反向传播）；
-   四类实验的自动化配置、运行脚本和结果汇总；
-   README、配置文件、单元测试和可复现运行命令；
-   实验报告，明确记录有效结果、失败实验、资源瓶颈和未解决问题。

------------------------------------------------------------------------

# 1. 项目目标与问题定义

我们的目标是：

> 在真实应用中没有 Spot
> 细胞组成标签可供训练的情况下，利用单细胞参考表达谱和厚组织块的三维空间结构，学习具有表达信息与空间结构信息的表示，再通过
> OT 将真实 Spot 与参考细胞类型匹配，估计每个 Spot
> 中不同细胞类型的组成比例。

Deep-STARmap 用于构造有 Ground Truth
的模拟训练/评测基准。它同时提供单细胞表达、三维坐标和细胞类型标签，因此可以构造
Pseudo-spot，并在模型预测后用隐藏的真实比例评价解卷积结果。

**本项目不是训练一个只在 Deep-STARmap
随机测试集上表现好的监督比例预测器。**
我们要建立一个可迁移的三维空间解卷积框架，并进一步研究其在真实组织上的适配能力。

## 1.1 当前数据属于哪种 3D

当前 Deep-STARmap 小鼠脑数据属于**厚组织块体积测量型 3D（volumetric
3D）**：

-   同一块厚组织内部直接获得细胞表达与 XYZ 坐标；
-   Z 方向是组织内部的深度采样，不是多张独立二维切片配准后拼接；
-   第一版直接使用 XYZ 建立空间关系，不实现多切片配准。

## 1.2 输入与输出

-   `X_spot ∈ R^(N×G)`：N 个 Pseudo-spot / 测量 Spot 的基因表达；
-   `R_spot ∈ R^(N×3)`：Spot 的 XYZ 坐标；
-   `S_ref ∈ R^(C×G)`：C 种参考细胞类型的参考表达谱；
-   `A`：Spot 空间图，实际使用稀疏边表示；
-   `P_hat ∈ R^(N×C)`：每个 Spot 的细胞类型比例预测。

每行比例满足：

$$
\hat p_{ic}\geq 0,\qquad \sum_{c=1}^{C}\hat p_{ic}=1
$$

真实组织应用中通常没有 `P_true`；Deep-STARmap Pseudo-spot 才能提供评测用
`P_true`。

------------------------------------------------------------------------

# 2. 数据集事实与第一版范围

根据当前大创申报书，Deep-STARmap 小鼠脑数据记录如下：

  项目             申报书记录
  ---------------- ------------------------------------
  数据类型         单细胞分辨率厚组织块三维空间数据
  基因数           1,017
  细胞主类         19
  细胞亚类         137
  Z 方向采样层数   208
  Z 层距           约 0.70 μm
  组织厚度         约 150 μm（208 × 0.70 ≈ 145.6 μm）
  空间信息         XYZ、逐细胞主类/亚类标签

第一版只预测 **19 个细胞主类**；137 个亚类留作后续扩展。

Codex 必须检查实际数据文件的
shape、矩阵方向、字段、坐标单位、缺失值、标签编码、样本数量和表达值类型。如果实际数据与申报书不一致，以实际数据为准，并在
`RECONNAISSANCE.md` 中记录差异。

------------------------------------------------------------------------

# 3. 核心原则：真实比例只用于评测

## 3.1 Pseudo-spot 的两类信息

**模型训练和推理可以使用：**

-   聚合后的基因表达；
-   Pseudo-spot 的 XYZ 质心；
-   由坐标构造的空间邻接图；
-   参考细胞类型表达谱。

**只能用于评测的信息：**

-   Pseudo-spot 中原始细胞类型计数；
-   由计数计算的真实比例 `P_true`。

例如，一个 Pseudo-spot 由 10 个细胞构成，其中 6 个 A 类、4 个 B 类：

$$
P_{\mathrm{true}}=[0.6,0.4]
$$

该比例保存到独立的 evaluation target 文件。训练过程不得读取它。

## 3.2 禁止标签泄漏

主 baseline 禁止：

-   用 `P_true` 计算 MSE、KL、交叉熵或其他训练 loss；
-   用 `P_true` 更新 GCN / MLP / Decoder；
-   用 Test 标签选择 OT 边缘分布、调参或做 Early Stopping；
-   把真实比例、细胞计数或其派生特征拼接进模型输入。

Validation 真值可用于有限的超参数和模型选择；Test
真值只用于最终评价。若希望进行严格无标签模型选择，应另设不依赖比例真值的选择准则。

**正确定位：真实比例是 benchmark ground truth，不是主方法的 training
supervision。**

------------------------------------------------------------------------

# 4. 数据划分：Reference / Train / Validation / Test

申报书写出了 Reference、Validation、Test，但没有充分明确无标签 Training
Pseudo-spot 的构造。实现时必须补齐。

推荐流程：

1.  读取原始细胞坐标，检查坐标尺度和组织边界。
2.  优先按空间区域划分 Train / Validation / Test blocks；可设置空间
    buffer，减少边界邻接泄漏。
3.  从训练区域中留出一部分细胞作为 Reference
    cells；剩余训练区域细胞用于构造 Training Pseudo-spots。
4.  Validation / Test Pseudo-spots 分别只由各自空间区域的细胞构造。
5.  一个原始细胞在一个 split
    内最多分配一次；不同集合之间不得复用原始细胞。
6.  每个集合单独建图，不允许 Train、Validation、Test
    之间通过图边传播信息。
7.  Reference cells 不得出现在任何 Pseudo-spot 中。

如果只有一个组织样本，这种划分只支持**同一组织内部的空间区域泛化**，不能声称验证了跨动物或跨样本泛化。如果有多个独立动物/样本，额外设计
leave-one-sample-out 测试。

## 4.1 Reference Set

按细胞类型聚合 Reference cells，第一版计算每个主类的平均表达：

$$
S_c=\frac{1}{n_c}\sum_{j:y_j=c}x_j
$$

得到
`S_ref ∈ R^(C×G)`。检查每类参考细胞数量；稀有类型数量不足时记录，不要静默丢弃类别。

Reference 的标签只用于构造类别参考谱，不得用于给 Training Pseudo-spot
生成监督比例。

------------------------------------------------------------------------

# 5. Pseudo-spot 构造：先实现可复现的简化版本

第一版先实现申报书中的简化构造方案，后续再研究更真实的物理 Spot 模拟。

## 5.1 初始规则

1.  在同一空间区域内，根据 XYZ 邻近关系聚合每 K 个细胞；
2.  Pseudo-spot 表达由 K 个细胞的表达聚合得到；
3.  Pseudo-spot 坐标取这 K 个细胞坐标的质心；
4.  真实比例由 K 个细胞的类型计数计算，但只写入评测文件。

如果输入为原始 count：

$$
x_i^{\mathrm{pseudo}}=\sum_{j\in\mathcal C_i}x_j
$$

$$
r_i^{\mathrm{pseudo}}=\frac{1}{K}\sum_{j\in\mathcal C_i}r_j
$$

$$
p_{ic}^{\mathrm{true}}=\frac{1}{K}\sum_{j\in\mathcal C_i}\mathbb{1}(y_j=c)
$$

如果输入已是归一化或 log 表达，不得直接把 log 值当原始 counts
相加。先检查数据处理流程，并明确 Pseudo-spot 聚合与归一化的先后顺序。

## 5.2 构造器要求

-   `K` 必须是配置项；
-   聚合必须空间局部化；
-   每个原始细胞在一个 split 内最多使用一次；
-   固定随机种子；
-   保存每个 Pseudo-spot 对应的原始 cell IDs；
-   表达、质心坐标、split ID、spot ID 单独保存；
-   `P_true` 与训练输入分开存储；
-   预处理结果可缓存。

第一版可采用确定性的空间近邻贪心分组。后续再研究固定物理捕获区域、Spot
直径、细胞密度和测序噪声模拟。

**当前 K-cell 聚合只是 baseline
数据构造方式，不应宣称为最终真实平台模拟器。**

------------------------------------------------------------------------

# 6. 三维空间图构建

## 6.1 图结构

以 Pseudo-spot 质心为节点，通过三维空间 KNN 或 radius
邻域建稀疏图。K、radius 等参数必须配置化。

必须检查坐标物理尺度：

-   申报书记录层内体素约 0.32 μm；
-   Z 层距约 0.70 μm；
-   检查 XYZ 是否已经是 μm，还是像素/体素索引；
-   如果单位不同，先换算到物理尺度；
-   不得未经检查就把原始 XYZ 当成各向同性坐标。

将 `scale_x`、`scale_y`、`scale_z` 放入配置并在日志中打印。

## 6.2 稀疏实现

-   使用 `edge_index`、CSR 或邻接表；
-   不生成稠密 `N×N` 矩阵；
-   明确是否对称化、是否添加 self-loop；
-   记录节点数、边数、平均度、最大度、连通分量数和跨 Z 层边比例。

## 6.3 预留 2D / 3D 对照

至少支持以下图模式：

-   `2d_xy`：只使用 XY 坐标建立图；
-   `3d_xyz`：使用 XYZ 坐标建立图。

后续可增加：

-   `z_flatten`：将 Z 压平后建图；
-   `z_shuffle`：打乱 Z 坐标/层序；
-   `same_layer_only`：只保留同层边；
-   `random_neighbor`：随机邻居下界。

2D 与 3D 对照必须使用完全相同的
Pseudo-spot、数据划分、模型主体和训练预算；主要区别只应是空间图构造方式，以便尽可能单独测量第三维信息的增量价值。

------------------------------------------------------------------------

# 7. 模型结构与训练目标：自监督表示学习，不使用 OT 训练

这是本 baseline 的核心设计。

## 7.1 主模型：共享表达编码器 + Spot 专属残差 GCN（Hybrid Encoder）

### 设计动机

Spot 和 Single-cell Reference
都包含同一组基因的表达特征，但二者拥有不同的结构信息：

-   Spot 有组织中的物理 XYZ 坐标，可以构建空间邻接图；
-   当前第一版 Reference 是按细胞类型聚合得到的 19 个参考表达谱，没有与
    Spot 对应的物理空间坐标；
-   单细胞之间可以另外构建表达相似性图，但这种图表达的是转录相似性，不是物理邻接关系，不能直接等同于
    Spot 空间图。

因此，第一版不强迫两种数据经过完全相同的
GCN，也不采用两套完全独立、缺乏共同约束的编码器。主模型采用：

**共享表达特征提取 + Spot 专属空间信息增强。**

这样，两个分支先通过同一套参数提取基因表达特征；只有 Spot 分支进一步通过
GCN 聚合物理空间邻域信息。

### 主模型结构

输入：

-   `X_spot ∈ R^(N×G)`：Training Pseudo-spot 表达；
-   `S_ref ∈ R^(C×G)`：按细胞类型聚合的 Reference expression profiles；
-   `A_spot`：Spot 的稀疏物理空间图。

首先使用同一个 MLP Expression Encoder：

$$
H_{\mathrm{spot}}=E_\phi(X_{\mathrm{spot}})
$$

$$
H_{\mathrm{ref}}=E_\phi(S_{\mathrm{ref}})
$$

这里两次调用使用完全相同的参数 $\phi$，不是复制两套权重。

然后只在 Spot 分支增加空间 GCN：

$$
Z_{\mathrm{spot}}
=
H_{\mathrm{spot}}+
G_\theta(H_{\mathrm{spot}},A_{\mathrm{spot}})
$$

Reference 分支不做物理空间图卷积：

$$
Z_{\mathrm{ref}}=H_{\mathrm{ref}}
$$

其中：

-   `E_phi`：Spot 与 Reference 共享的表达 MLP；
-   `G_theta`：只处理 Spot 的残差式空间 GCN，输入稀疏图；
-   `Z_spot`、`Z_ref`：维度相同，供后续 OT 计算匹配代价。

GCN 输出维度必须与 `H_spot`
一致，才能进行残差相加。可将残差分支的缩放系数做成配置项，但必须记录具体实现和初始化方式。

### 共享 Decoder

使用同一个 Decoder 重构两个分支：

$$
\hat X_{\mathrm{spot}}=D_\psi(Z_{\mathrm{spot}})
$$

$$
\hat S_{\mathrm{ref}}=D_\psi(Z_{\mathrm{ref}})
$$

这意味着：

-   Spot Encoder 分支通过 Spot 表达重构获得训练信号；
-   Reference 分支通过 Reference 表达重构获得训练信号；
-   两个分支共享 Expression Encoder 和 Decoder 的参数；
-   Spot 专属 GCN 通过 Spot 分支的重构及空间损失获得梯度。

第一版应优先实现共享
Decoder。若检查数据后发现两种表达存在明显且无法通过合理预处理解决的尺度差异，再将独立
Decoder 作为额外消融，不得直接替换主模型而不报告。

### 必须注意：共享参数不等于严格的潜在空间对齐

共享 Expression Encoder 和共享 Decoder
为两个分支提供了共同的表达特征基础和重构约束，但**不能从数学上保证两个分支的
latent 完全对齐，也不能保证 OT 距离一定具有生物学意义**。

必须检查：

-   Spot / Reference 两个分支各自的表达重构误差；
-   两个分支的 embedding norm、分布范围和 pairwise cosine similarity；
-   Reference 不同细胞类型之间是否仍有区分度；
-   Spot embedding 是否出现塌缩或过度平滑；
-   OT 代价矩阵是否有合理的动态范围，而不是接近常数；
-   预测比例是否出现所有 Spot 都趋向相同组成的现象。

不能只因为输出维度相同或网络参数共享，就宣称两个 latent 已经对齐。

### 表达预处理前提

Spot 与 Reference 必须：

1.  使用相同的基因集合和基因排列顺序；
2.  明确 raw counts、normalized counts、log expression 的处理流程；
3.  使用可比较的归一化和变换；
4.  检查 Pseudo-spot 聚合表达与 Reference 平均表达的数值尺度；
5.  分别记录两个分支的表达分布和重构误差。

如果两个分支的表达尺度差异很大，先检查 Pseudo-spot
聚合与归一化顺序，不要仅靠增加网络层数解决。

### Reference 的第一版表示粒度

第一版继续使用按 19 个细胞主类聚合得到的平均表达谱：

$$
S_c=\frac{1}{n_c}\sum_{j:y_j=c}x_j
$$

将 19 个参考谱输入共享 Expression Encoder：

$$
Z_{\mathrm{ref}}=E_\phi(S_{\mathrm{ref}})
$$

不要为了使用 GCN 而强行给 19 个平均参考谱建立 KNN 图；19
个类别原型节点太少，表达图的邻接关系可能缺乏稳定意义。

后续可以探索 Cell-level Reference：先对 Reference cells
逐个编码，再按细胞类型聚合 latent：

$$
z_c^{\mathrm{ref}}
=
\frac{1}{n_c}\sum_{j:y_j=c}E_\phi(x_j)
$$

由于 MLP 是非线性的，通常有：

$$
E_\phi\left(\frac{1}{n_c}\sum_jx_j\right)
\neq
\frac{1}{n_c}\sum_jE_\phi(x_j)
$$

因此，Prototype-level 与 Cell-level Reference
应作为不同表示方案单独比较，不要混为同一个实现。第一版先完成
Prototype-level。

## 7.2 Loss A：双分支表达重构 MSE（Expression Reconstruction）

主模型分别重构 Spot 和 Reference 表达：

$$
Z_{\mathrm{spot}}
=
E_\phi(X_{\mathrm{spot}})
+
G_\theta(E_\phi(X_{\mathrm{spot}}),A_{\mathrm{spot}})
$$

$$
Z_{\mathrm{ref}}=E_\phi(S_{\mathrm{ref}})
$$

$$
\hat X_{\mathrm{spot}}=D_\psi(Z_{\mathrm{spot}})
$$

$$
\hat S_{\mathrm{ref}}=D_\psi(Z_{\mathrm{ref}})
$$

总重构目标：

$$
\mathcal L_{\mathrm{rec}}
=
\lambda_s\operatorname{MSE}(X_{\mathrm{spot}},\hat X_{\mathrm{spot}})
+
\lambda_r\operatorname{MSE}(S_{\mathrm{ref}},\hat S_{\mathrm{ref}})
$$

其中 $\lambda_s,\lambda_r$
为可配置权重。实现时应先分别计算两个分支按样本和基因平均的重构误差，再组合，避免仅因
Spot 数量远多于 Reference 类别数，就让 Spot 分支在总 loss
中完全占据主导。

作用：

-   要求 Spot latent 保留足够的表达信息；
-   要求 Reference latent 保留细胞类型参考表达信息；
-   让共享 Expression Encoder 和共享 Decoder
    都从两个数据分支获得训练信号；
-   避免 Reference Encoder 只有前向输出、却没有有效训练梯度的问题。

需要 Codex 检查：

-   MSE 应在 raw counts、normalized counts 还是 log-normalized
    expression 上计算；
-   两个分支的表达预处理是否可比较；
-   高表达基因是否会主导 MSE；
-   是否需要按基因标准化、加权或使用其他重构分布；
-   $\lambda_s,\lambda_r$ 的量级是否合理；
-   两个分支的重构误差是否都随训练正常下降。

\*\*必须分别记录 Spot reconstruction loss 和 Reference reconstruction
loss，不能只记录一个合并值。

## 7.3 Loss B：局部对比 BCE（Local Contrastive BCE）

利用空间图定义正负样本对：

-   正样本：真实空间邻域中的 Spot pair；
-   负样本：空间上不相邻、距离足够远的 Spot pair。

让判别器根据两个 Spot 的 latent 表示判断它们是否属于局部邻域：

$$
s_{ij}=D_{\mathrm{pair}}(z_i,z_j)
$$

$$
\mathcal L_{\mathrm{local}}
=\operatorname{BCEWithLogits}(s_{ij},y_{ij})
$$

其中邻居对 `y_ij=1`，非邻居对 `y_ij=0`。

作用：让 latent 不仅保存表达信息，还能反映节点与真实空间邻域的关系。

需要 Codex 自行设计并记录： - 正样本如何从 KNN / radius graph 采样； -
负样本如何采样，如何避免采到实际上仍是近邻的点； - 正负样本比例； -
是否采用 hard negative； - 是否需要按空间区域或深度分层采样。

不要构造所有节点对的完整 `N×N` 标签矩阵，应采用在线或预缓存的 pair
sampling。

## 7.4 Loss C：空间正则（Spatial Regularization）

参考申报书/现有讨论中的形式：对 Spot pair 计算归一化空间距离 $d_s$
和归一化 latent 距离 $d_z$，对空间上相距较远、但 latent
中过于接近的点施加惩罚：

$$
\mathcal L_{\mathrm{spatial}}
=\mathbb E_{(i,j)}
\left[(1-d_z(i,j))d_s(i,j)\right]
$$

其中 $d_s,d_z$ 应被合理归一化到可比较范围。直观上，两个 Spot
在真实空间中越远，如果 latent 表示却越接近，惩罚就越大。

需要 Codex 明确： - $d_s$ 使用 2D 还是 3D 物理距离； - $d_z$ 使用 cosine
distance、欧氏距离还是其他定义； - 距离归一化方式； - pair
如何采样，避免 O(N²)； - 该正则是否与局部对比 BCE 存在重复或冲突。

注意：空间正则不能简单地强迫所有空间邻近点拥有相同
latent，也不能抹掉真实组织中不同细胞类型的边界。必须通过可视化和消融检查其行为。

## 7.5 允许 Codex 自行设计的其他训练目标

以上三个 loss 是优先考虑的起点，不是不可更改的最终答案。Codex
可以在检查数据后提出其他合理目标，例如：

-   防止 latent collapse 的 variance / covariance regularization；
-   masked gene reconstruction 或 denoising reconstruction；
-   对 Reference Encoder 有明确梯度路径的 reference reconstruction；
-   合理的局部一致性或表达结构保持目标。

但必须遵守：

1.  **不实现 MMD。**
2.  **不把 OT / Sinkhorn 代价放进训练 loss。**
3.  不使用 Pseudo-spot 真实比例或其派生信息。
4.  每个新增 loss 都要说明解决什么问题、输入是什么、梯度更新哪些模块。
5.  不要为了堆 loss 而堆
    loss；先建立最小可用组合，再通过消融验证新增项是否有增益。

可将总目标写成：

$$
\mathcal L_{\mathrm{train}}
=\lambda_{\mathrm{rec}}\mathcal L_{\mathrm{rec}}
+\lambda_{\mathrm{local}}\mathcal L_{\mathrm{local}}
+\lambda_{\mathrm{spatial}}\mathcal L_{\mathrm{spatial}}
+\sum_k\lambda_k\mathcal L_k^{\mathrm{optional}}
$$

权重不能凭感觉固定。先做 loss
数值量级检查，再通过小规模搜索或逐项消融确定。

## 7.6 训练阶段明确禁止 OT 反向传播

训练流程应当是：

1.  输入 Training Pseudo-spot expression、Spot 空间图，以及由独立
    Reference cells 构造的 19 个 Reference prototypes；
2.  使用同一套 Expression Encoder 分别得到 `H_spot` 和 `H_ref`；
3.  仅在 Spot 分支使用残差 GCN，得到 `Z_spot`；Reference 分支直接使用
    `Z_ref = H_ref`；
4.  使用同一个 Decoder 分别重构 Spot expression 和 Reference
    expression；
5.  根据 Spot 空间邻居关系计算局部对比 BCE；
6.  计算 Spot 空间正则和其他经论证的辅助 loss；
7.  反向传播，更新共享 Expression Encoder、Spot 专属 GCN、共享 Decoder
    和 Pair Discriminator 等参数；
8.  训练完成后冻结模型。

必须通过梯度检查确认：

-   Spot reconstruction loss 能更新共享 Expression Encoder、Spot GCN
    和共享 Decoder；
-   Reference reconstruction loss 能更新共享 Expression Encoder 和共享
    Decoder；
-   Reference reconstruction loss 不应更新 Spot 专属 GCN；
-   局部对比和空间正则只作用于 Spot 分支及其相关参数。

**训练期间不调用 OT 来更新编码器。** 不要用"可微 Sinkhorn"作为理由把 OT
加回训练目标。

## 7.7 编码器架构消融：共享还是独立？

这是本版新增的重点实验。目的不是预先证明 Hybrid Encoder
最好，而是通过受控实验回答：表达编码器是否应该共享？Spot 专属空间 GCN
是否带来增益？完全独立的双编码器是否值得？

必须实现以下三种架构，统一使用相同的数据划分、Reference prototypes、Spot
图、loss 定义、OT 推理设置和训练预算。

### A. Shared MLP：共享表达编码器，不使用 GCN

$$
Z_{\mathrm{spot}}=E_\phi(X_{\mathrm{spot}})
$$

$$
Z_{\mathrm{ref}}=E_\phi(S_{\mathrm{ref}})
$$

两分支共享 Expression Encoder 和 Decoder，不增加 Spot GCN。

为尽可能隔离 GCN 的贡献，架构 A 与主模型 B 的局部对比
BCE、空间正则定义和采样规则保持一致，只是不执行 GCN 特征聚合。这样 A
仍可能通过图定义的 loss 学习空间关系，但没有 GCN message passing。

另可增加一个 `expression_only`
版本，同时关闭局部对比和空间正则，作为不使用空间信息的下界；该版本不是三种必做架构之一。

### B. Hybrid Encoder：共享 MLP + Spot 专属残差 GCN（主模型）

$$
H_{\mathrm{spot}}=E_\phi(X_{\mathrm{spot}})
$$

$$
Z_{\mathrm{spot}}=H_{\mathrm{spot}}+G_\theta(H_{\mathrm{spot}},A_{\mathrm{spot}})
$$

$$
Z_{\mathrm{ref}}=E_\phi(S_{\mathrm{ref}})
$$

Spot / Reference 共享 Expression Encoder 和 Decoder；只有 Spot
分支使用空间 GCN。该方案是当前推荐主模型。

### C. Independent Encoder：独立 Spot GCN + Reference MLP

$$
Z_{\mathrm{spot}}=E_{\theta_s}^{\mathrm{GCN}}(X_{\mathrm{spot}},A_{\mathrm{spot}})
$$

$$
Z_{\mathrm{ref}}=E_{\theta_r}^{\mathrm{MLP}}(S_{\mathrm{ref}})
$$

Spot 与 Reference 编码器不共享参数，但输出维度相同，并优先使用同一个
Decoder 分别重构两类表达，以提供共同的表达重构约束。

注意：即使使用共享 Decoder，独立编码器的 latent
也不保证严格对齐。必须做与 Hybrid 相同的嵌入诊断和 OT
输出检查。如果独立编码器没有稳定的共同表示依据，不得仅凭其训练 loss
下降就认为它优于 Hybrid。

### 比较时如何控制变量

  因素          控制要求
  ------------- ---------------------------------------------
  输入基因      完全相同的基因集合和顺序
  表达预处理    相同且可比较
  Pseudo-spot   同一批数据、同一构造结果
  Reference     同一套 Reference cells 和 19 个类别原型
  数据划分      完全相同
  图结构        A / B / C 使用同一份 Spot graph
  Loss          使用相同定义、采样规则和权重
  Optimizer     相同优化器及基础超参数
  训练预算      相同 epoch / 更新次数和 Early Stopping 规则
  随机性        相同 seed 列表，至少多个 seed 重复
  OT            相同代价函数、正则参数和边缘分布设置

还必须记录各架构的参数量。B / C 的参数量可能高于
A；尽可能增加参数量接近的宽度控制实验，若无法匹配，必须在报告中明确参数量差异，不能把所有性能差异都归因于参数共享。

### 结果必须回答

1.  B 相比 A 是否有增益？这反映在相同空间辅助 loss 下，Spot GCN
    特征聚合是否提供额外价值。
2.  B 相比 C
    是否更稳定或更准确？这反映共享表达编码器与独立编码器的差异。
3.  A / B / C 的 Spot 和 Reference 重构误差是否都正常？
4.  哪种架构的 Reference 类别区分度更好？
5.  哪种架构的 OT cost matrix 更有动态范围，预测比例是否更容易塌缩？
6.  准确度、参数量、训练时间和显存开销之间如何权衡？

### 可选探索：共享 GCN + 不同语义的图

可以额外探索同一套 GCN 参数分别处理：

-   Spot 的物理空间邻接图；
-   Cell-level Reference 的表达相似性 KNN / SNN 图。

但必须注意：

-   表达相似性图不等于物理空间图；
-   当前 19 个平均 Reference prototypes 不适合直接构建有充分意义的 KNN
    图；
-   该实验需要使用 Cell-level Reference，先逐细胞编码，再按细胞类型聚合
    embedding；
-   它改变了 Reference 的表示粒度，因此属于可选研究分支，不应与 A / B /
    C 的主架构消融混为同一个控制变量实验。

### 必须输出的诊断

对每个架构至少输出：

-   Spot / Reference 分支的 reconstruction loss 曲线；
-   两分支 embedding norm 和分布范围；
-   Spot 与 Reference embedding 的 pairwise cosine similarity 分布；
-   Reference 类别原型之间的距离矩阵或相似度热图；
-   latent collapse 诊断；
-   OT cost matrix 的统计量和热图；
-   最终比例预测的类别分布、Spot 间差异和准确度指标。

如果共享架构表现不佳，应先分析是表达预处理、重构目标、空间 GCN 还是
latent 对齐诊断出了问题，不要未经消融就直接换成独立编码器。

# 8. 训练完成后的 OT 解卷积推理

OT 在这里是一个**后处理/推理阶段的匹配求解器**，不是网络训练目标。

## 8.1 推理流程

1.  用训练好的共享 Expression Encoder 得到待测 Spot 的表达表示；
2.  用 Spot 专属残差 GCN 结合待测 Spot 的空间图得到 `Z_spot`；
3.  将各细胞类型 Reference profiles 输入同一个共享 Expression
    Encoder，得到 `Z_ref`；
4.  计算 Spot 与参考类型之间的代价矩阵，例如：

$$
C_{ic}=1-\cos(z_i^{\mathrm{spot}},z_c^{\mathrm{ref}})
$$

5.  在不计算梯度的情况下运行 Sinkhorn / OT；
6.  将运输计划按 Spot 行归一化，得到比例估计：

$$
\hat p_{ic}=
\frac{\Pi_{ic}}{\sum_{c'}\Pi_{ic'}}
$$

输出 `P_hat ∈ R^(N×C)`。

## 8.2 OT 边缘分布必须谨慎设计

申报书没有充分说明 OT 的 Spot 端边缘分布 `a`、Reference/type 端边缘分布
`b` 的具体取值及生物学依据。

Codex 必须： - 把 `a`、`b` 的构造方式配置化； -
记录它们是否隐含全局细胞类型比例先验； - 不得使用 Test 的真实比例来设定
`b`； - 比较至少一种合理的边缘分布方案；若条件允许，比较 balanced OT 与
unbalanced OT； - 检查 OT 是否把结果过度拉向指定的全局类别比例； -
在报告中明确该选择的假设与局限。

Smoke test 可以使用临时边缘分布验证代码，但必须标记为
provisional，不能把它当成已经验证的最终生物学设定。

## 8.3 OT 推理不等于每个新 Spot 都要重新训练

对一个已经训练好的组织模型，新增 Spot 可以直接前向编码并进行 OT
推理，不需要每来一个 Spot 就更新网络参数。

换一个组织时，是否需要重新训练或无监督适配，是后续迁移研究问题；不能把"每个
Spot 都更新参数"作为默认流程。

------------------------------------------------------------------------

# 9. 四个必须完成的实验目标

代码构建完成后，Codex 不应停留在 smoke
test。必须自行设计、执行并汇总以下四类实验。

## 实验一：解卷积后细胞比例的准确度（Deconvolution Accuracy）

**研究问题：** 不使用 Pseudo-spot
真实比例训练的情况下，模型能否准确估计每个 Spot 的细胞组成？

### 实验设计

1.  使用训练集 Pseudo-spot 训练 Encoder / Decoder；
2.  冻结训练好的网络；
3.  在 Validation / Test Pseudo-spot 上得到 latent；
4.  使用 OT / Sinkhorn 进行解卷积；
5.  最后才读取 `P_true`，计算预测误差。

### 必须报告的指标

-   Overall MAE；
-   Overall RMSE；
-   每个细胞类型的 MAE / RMSE；
-   每个 Spot 的组成误差；
-   Pearson / Spearman 相关性；
-   可选 Jensen--Shannon divergence。

明确指标是 macro average、micro average 还是按 Spot 平均，不要混用。

### 必须做的分析

-   哪些细胞类型容易预测，哪些类型困难；
-   稀有细胞类型是否明显更差；
-   不同 Spot 混合复杂度下的误差；
-   不同深度位置的误差；
-   预测比例是否出现过度平滑、类别塌缩或极端偏置。

### 建议对照

在时间允许时，至少增加简单基线： - 基于参考表达谱的非负最小二乘 /
constrained least squares； - 不使用空间图的表达匹配版本； - 简单的
nearest-reference / cosine matching。

对照的目的不是堆模型，而是判断 GCN、空间 loss 和 OT
各自是否带来实际增益。

------------------------------------------------------------------------

## 实验二：编码器架构消融（Encoder Architecture Ablation）

**研究问题：** Spot 和 Reference 是否应该共享表达编码器？Spot 专属 GCN
是否能提供额外增益？两套独立编码器是否值得增加参数量？

按第 7.7 节实现并比较：

-   A：Shared MLP，不使用 GCN；
-   B：Hybrid Encoder，共享表达 MLP + Spot 专属残差 GCN + 共享 Decoder；
-   C：Independent Encoder，Spot GCN 与 Reference MLP 参数独立，优先共享
    Decoder。

### 实验要求

1.  三种架构使用相同 Pseudo-spot、Reference、数据划分、Spot graph、loss
    定义、OT 设置和训练预算。
2.  使用相同的 seed 列表进行重复实验。
3.  记录参数量、训练时间、显存峰值、Spot / Reference reconstruction
    loss。
4.  检查两分支 latent 的 norm、分布、cosine similarity、Reference
    类型区分度和 OT cost matrix。
5.  报告整体及分类别 MAE / RMSE，比较不同架构的预测稳定性。
6.  若参数量不能完全匹配，明确报告差异；不能把参数量变化造成的增益直接归因于共享/独立编码器设计。

### 必须回答

-   Hybrid 相比 Shared MLP 是否有稳定增益？
-   Hybrid 相比 Independent Encoder 是否更稳定、更准确或更节省参数？
-   是否存在重构误差下降但 OT 匹配质量变差的情况？
-   共享参数是否真的带来更可比较的 Spot / Reference
    表示，还是仅仅让两个分支使用了相同权重？

本实验不使用 `P_true` 训练；Validation
真值只按既定规则用于模型选择，Test 真值仅用于最终报告。

------------------------------------------------------------------------

## 实验三：三维相比二维的增量价值（3D Spatial Gain）

**研究问题：** 使用 XYZ 三维空间关系，相比只使用 XY
二维空间关系，是否能提高解卷积准确度？提升出现在哪些场景？第三维是否提供了二维无法获得的有效信息？

### 核心公平对照

使用同一批 Pseudo-spot、同一
Reference、相同训练/验证/测试划分、相同模型结构、相同训练预算和相同随机种子，分别训练：

-   **2D baseline：** GCN 使用 XY 图；
-   **3D baseline：** GCN 使用 XYZ 图。

主要区别只应是图的空间构建方式。不要同时改变网络深度、隐藏维度、loss
组合和训练预算，否则无法判断增益来自哪里。

### 必须报告

-   2D 与 3D 的 MAE / RMSE；
-   每个细胞类型的 2D vs 3D 误差；
-   绝对误差变化；
-   相对改善百分比；
-   多个随机种子下的均值和标准差；
-   训练时间和显存开销变化。

例如：

$$
\Delta\mathrm{MAE}=\mathrm{MAE}_{2D}-\mathrm{MAE}_{3D}
$$

$$
\mathrm{RelativeGain}
=\frac{\mathrm{MAE}_{2D}-\mathrm{MAE}_{3D}}
{\mathrm{MAE}_{2D}}\times100\%
$$

正值表示 3D 误差更低。

### 必须进一步分析"什么时候 3D 有用"

不要只给出一个全局平均分。请根据数据设计分层分析，例如：

-   Z 方向细胞组成变化明显的区域 vs Z 方向变化较弱的区域；
-   深度边界附近 vs 组织内部相对均质区域；
-   跨 Z 层邻居较多的 Spot vs 几乎没有跨层邻居的 Spot；
-   不同细胞类型在 Z 方向的分布梯度。

### 重要消融

至少尝试： - 3D 正常 XYZ； - Z flatten； - Z shuffle； - 只保留同层边。

这些实验用于判断性能提升是否确实来自有意义的 Z
信息，而不是随机图结构或其他实现差异。

**最终要回答：第三维是否提升准确度、平均提升多少、在哪些组织空间结构下提升最明显、是否值得付出额外计算成本。**

------------------------------------------------------------------------

## 实验四：大规模计算局限与本地资源上限（Scalability & Resource Limits）

**研究问题：** 在 RTX 5060 Laptop GPU、约 8 GB
显存的本地环境中，这套方法能处理多大规模的数据？瓶颈究竟来自哪里？如果数据规模继续扩大，应该优先优化哪个模块？

### 实验设计

逐步增加 Pseudo-spot
数量。具体规模根据实际数据量确定，可按近似倍增方式扫描，例如：

-   约 1k Spots；
-   约 2k Spots；
-   约 4k Spots；
-   约 8k Spots；
-   约 16k Spots；
-   继续增加，直到完整数据或资源上限。

不要为了达到预设数字而伪造数据；如果实际数据量不足，使用实际可用规模并说明。

### 每个规模必须记录

  类别       记录内容
  ---------- -----------------------------------------------
  数据规模   Spot 数、节点数、图边数、平均度
  模型规模   hidden dimension、参数量、batch size
  显存       GPU peak allocated / reserved memory
  内存       CPU RAM 峰值
  时间       数据预处理、建图、单 epoch、推理、OT 求解耗时
  吞吐       Spots/sec 或 batches/sec
  稳定性     是否 OOM、是否数值不稳定、是否训练发散
  精度       在可评测规模上记录 MAE / RMSE，避免只追求吞吐

### 必须区分的瓶颈

分别测量： 1. 原始表达矩阵读取与预处理； 2. Pseudo-spot 构造； 3. KNN /
radius 建图； 4. GCN 前向与反向传播； 5. Decoder 与各项 loss； 6. OT /
Sinkhorn 推理。

重点判断： - 是图边和图消息传递占用资源，还是模型激活占用资源； -
是否因为全图训练导致显存增长； - OT 运输计划是否成为内存瓶颈； -
哪些步骤受 GPU 加速，哪些主要受 CPU / RAM 限制。

### 上限探索要求

-   找到本地设备能够稳定完成端到端流程的最大 Spot 规模；
-   找到最大可训练规模和最大可推理规模，二者分开报告；
-   对 OOM 或运行时间不可接受的规模记录失败原因；
-   不要只记录最终失败，要记录失败前最后一个成功规模；
-   逐项尝试降低 hidden dimension、batch
    size、邻居数或采用子图采样，观察上限变化；
-   如果采用分块 OT，必须说明它与全局 OT
    的差异，因为分块可能改变全局运输约束，不能直接视为等价。

### 最终资源报告

输出一张规模---时间---显存---RAM 表，以及： - 最大稳定运行规模； -
最主要的时间瓶颈； - 最主要的显存瓶颈； - 可行的工程优化方向； -
迁移到大显存 GPU 后最值得扩大或重新测试的实验。

------------------------------------------------------------------------

# 10. 本地 5060 笔记本工程约束

目标设备为 RTX 5060 Laptop GPU，显存约 8
GB。第一阶段目标是跑通并摸清资源边界，不是一次性跑完所有大规模实验。

必须： - 稀疏图，不存 `N×N` dense adjacency； - Reference
按细胞类型聚合； - OT 只在 `N_spot × C` 的类型级代价矩阵上求解； -
预处理结果缓存； - 支持
`max_cells`、`max_pseudospots`、`K`、`hidden_dim`、`batch_size`、`num_neighbors`
配置； - CPU fallback； - AMP 可选，但先确保重构 loss 和 Sinkhorn
的数值稳定； - 记录 wall time、CPU RAM、GPU peak memory； -
不得为省显存静默改变算法或丢弃图边。

建议运行顺序：

1.  数据检查：打印 shape、dtype、坐标范围、标签分布、缺失值；
2.  小样本预处理：Reference 和 Pseudo-spot；
3.  图检查：2D/3D 节点数、边数、度分布、跨层边比例；
4.  模型 smoke test：检查所有中间张量 shape；
5.  梯度检查：确认重构、局部对比、空间正则的梯度流向预期模块；
6.  Hybrid Encoder smoke test：确认 Spot / Reference 共享参数、Spot GCN
    只作用于 Spot；
7.  双分支梯度检查：确认两个 reconstruction loss 都能更新预期模块；
8.  小规模训练：少量 epoch，保存 checkpoint 和
    TensorBoard，并分别记录两分支 reconstruction loss；
9.  小规模 OT 推理：确认比例输出非负、有限、每行归一化；
10. 小规模评测；
11. 执行架构消融、准确度、2D/3D 和资源规模实验，逐步扩大规模。

------------------------------------------------------------------------

# 11. 建议代码结构

可按已有项目结构调整，不要为了符合目录树大规模重构：

``` text
project/
├── configs/
│   ├── data.yaml
│   ├── graph_2d.yaml
│   ├── graph_3d.yaml
│   ├── model_hybrid.yaml
│   ├── model_shared_mlp.yaml
│   ├── model_independent.yaml
│   ├── losses.yaml
│   └── ot_inference.yaml
├── src/
│   ├── data/
│   │   ├── loader.py
│   │   ├── qc.py
│   │   ├── split.py
│   │   ├── pseudospot.py
│   │   └── reference.py
│   ├── graph/
│   │   └── build_graph.py
│   ├── models/
│   │   ├── shared_expression_encoder.py
│   │   ├── spatial_refinement.py
│   │   ├── hybrid_encoder.py
│   │   ├── independent_encoders.py
│   │   ├── decoder.py
│   │   └── deconvolution.py
│   ├── losses/
│   │   ├── reconstruction.py
│   │   ├── local_contrast.py
│   │   └── spatial_regularization.py
│   ├── solvers/
│   │   └── sinkhorn.py
│   ├── training/
│   │   └── train.py
│   ├── inference/
│   │   └── deconvolve.py
│   └── evaluation/
│       ├── metrics.py
│       ├── accuracy_experiment.py
│       ├── encoder_ablation.py
│       ├── spatial_gain_experiment.py
│       └── scalability_experiment.py
├── scripts/
│   ├── inspect_data.py
│   ├── prepare_data.py
│   ├── run_smoke_test.py
│   ├── train.py
│   ├── infer.py
│   └── run_experiments.py
├── tests/
├── outputs/
└── README.md
```

------------------------------------------------------------------------

# 12. 最低验收标准（Definition of Done）

## 数据与划分

-   [ ] 能读取数据并输出概况；
-   [ ] 表达、坐标、标签正确对应；
-   [ ] Reference / Train / Validation / Test 无原始细胞重叠；
-   [ ] Pseudo-spot 可复现，原始 cell IDs 可追溯；
-   [ ] 训练输入不包含真实比例；
-   [ ] 真实比例单独保存，只有评测代码可以读取。

## 图与模型

-   [ ] 稀疏 3D 图和 XY 2D 对照图可运行；
-   [ ] Spot / Reference 使用同一套 Expression Encoder 参数；
-   [ ] 只有 Spot 分支使用残差式空间 GCN；
-   [ ] Spot / Reference 使用共享 Decoder；
-   [ ] GCN、MLP、Decoder 输出维度正确；
-   [ ] Spot reconstruction loss 能更新共享 Encoder、Spot GCN 和共享
    Decoder；
-   [ ] Reference reconstruction loss 能更新共享 Encoder 和共享
    Decoder，但不更新 Spot GCN；
-   [ ] Reference 分支有明确且有效的训练梯度路径；
-   [ ] 表达重构 MSE 可运行；
-   [ ] 局部对比 BCE 可运行；
-   [ ] 空间正则可运行，且 pair sampling 不产生 O(N²) 张量；
-   [ ] Sinkhorn 在推理阶段数值稳定；
-   [ ] OT 不参与训练 loss，不对编码器反向传播；
-   [ ] 不存在稠密 `N×N` 邻接矩阵。

## 四类实验

-   [ ] 完成 Shared MLP、Hybrid Encoder、Independent Encoder
    三种架构对照；
-   [ ] 完成细胞比例准确度评测，输出整体和分类别指标；
-   [ ] 完成 2D vs 3D 对照，报告增益及分层结果；
-   [ ] 完成 Z flatten / Z shuffle / same-layer-only 中至少两项消融；
-   [ ] 完成规模扫描，报告最大稳定运行规模；
-   [ ] 分别报告预处理、建图、训练、推理和 OT 的资源开销；
-   [ ] 记录失败规模与瓶颈原因。
-   [ ] 输出各架构参数量、双分支重构误差、latent 诊断和 OT cost 诊断。

## 工程复现

-   [ ] 提供配置和完整运行命令；
-   [ ] 固定并记录 seed；
-   [ ] 保存 checkpoint、预测比例、指标和运行日志；
-   [ ] README 写清环境、数据路径、运行步骤和限制；
-   [ ] 输出一份实验总结，明确哪些结论有数据支持，哪些仍是假设。

------------------------------------------------------------------------

# 13. 尚未明确、需要 Codex 自主分析并报告的事项

以下事项不应被静默地用默认值掩盖：

1.  **表达预处理：** raw counts、normalized counts、log expression
    实际使用哪一种？Pseudo-spot 应在哪个阶段聚合？
2.  **共享表示是否足够：** Shared Expression Encoder + Spot GCN + shared
    Decoder 能否形成稳定、可比较的 Spot / Reference
    latent？必须用双分支重构、梯度检查、embedding 诊断和 A / B / C
    架构消融回答，不能仅凭参数共享作结论。
3.  **Reference 表示粒度：** Prototype-level 的 19
    个平均表达谱是否足够？Cell-level embedding
    聚合是否能保留更多细胞类型内异质性？
4.  **局部对比采样：** 正负样本定义、负样本距离阈值、采样比例如何选择？
5.  **空间正则：** 空间距离和 latent 距离如何归一化？是否与局部 BCE
    冗余或冲突？
6.  **Loss 权重：** 各 loss 的数值量级、权重选择和消融结果是什么？
7.  **OT 边缘分布：** `a`、`b`
    如何定义？是否隐含全局细胞类型先验？是否需要 unbalanced OT？
8.  **坐标单位：** XYZ 是物理单位还是像素/体素索引？各向异性如何处理？
9.  **Pseudo-spot 参数：** K
    的选择依据是什么？第一版只作为可扫描超参数。
10. **数据独立性：**
    是否有多个独立动物/组织样本？若只有一个，结论限定为同一组织内部空间泛化。
11. **真实组织迁移：**
    新组织是否有对应参考谱？预训练参数冻结推理与无监督适配应作为不同实验。

# 14. 给 Codex 的执行优先级

### P0 --- 代码与数据侦察

-   检查当前工作区和 Deep-STARmap 文件结构；
-   检查是否有可参考的 GraphOT 模型结构或已有自编码 /
    空间对比代码，但不要实现 MMD；
-   输出 `RECONNAISSANCE.md`，记录数据
    shape、坐标单位、标签分布、表达预处理和未决问题。

### P1 --- 数据管线

-   完成数据读取、空间划分、Reference、Pseudo-spot；
-   确保真实比例与训练输入分离；
-   缓存预处理结果。

### P2 --- 模型与训练目标

-   完成稀疏 3D / 2D 图；
-   优先实现 Hybrid Encoder：共享 Expression MLP + Spot 专属残差 GCN +
    共享 Decoder；
-   实现双分支表达重构 MSE、局部对比 BCE、空间正则；
-   检查 Spot / Reference 两条重构路径的梯度；
-   实现 Shared MLP、Hybrid Encoder、Independent Encoder 三种架构配置；
-   完成架构消融所需的参数量、loss、latent 和 cost matrix 诊断；
-   完成梯度、数值和表示塌缩检查；
-   **不要实现 MMD，不要使用 OT loss。**

### P3 --- OT 推理解卷积

-   冻结训练好的 Encoder；
-   计算 Spot 与 Reference embedding；
-   使用 Sinkhorn / OT 得到细胞比例；
-   检查边缘分布假设和输出有效性；
-   确认 OT 阶段没有梯度回传到网络。

### P4 --- 四类实验

-   实验一：解卷积准确度；
-   实验二：Shared MLP / Hybrid / Independent Encoder 架构消融；
-   实验三：2D vs 3D 增量价值；
-   实验四：大规模计算上限与瓶颈。

### P5 --- 汇总交付

-   输出全部配置、日志、checkpoint、预测结果和指标；
-   生成 `EXPERIMENT_REPORT.md`；
-   报告最大稳定规模、3D
    增益、比例预测准确度、架构消融结果、失败实验和下一步建议。

> **第一阶段的成功标准不是某个 loss
> 降得很低，而是建立一条训练目标清楚、Spot / Reference
> 表示有明确训练依据、没有比例标签泄漏、OT
> 只用于推理、能够公平比较编码器架构与
> 2D/3D、并能测量资源上限的完整实验链路。**
