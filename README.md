# CWL · Deep-STARmap 三维细胞类型解卷积

本仓库实现 [baseline v0.3](doc/Deep_STARmap_3D_Deconvolution_Baseline_Codex_v0.3.md)。用小鼠脑厚组织的单细胞计数和 XYZ 坐标生成伪 spot，按 19 个主类预测细胞比例。训练通过共享表达 MLP、Spot 专属残差 GCN 和共享 Decoder 学习表示。Sinkhorn 使用冻结的表示进行推理。验证和测试的比例真值存放在独立评测文件。

5060 上的正式对照与规模扫描见 [实验报告](doc/EXPERIMENT_REPORT.md)。
Visium 尺寸的伪 spot、跨片近邻与优化版的结果见 [后续实验报告](doc/伪Spot近邻与规模实验报告.md)。
接入自己的数据时，见 [迁移到其他数据集](#迁移到其他数据集)。

## 环境

在仓库根目录用 uv 安装锁定的 Python 3.12 和依赖。CUDA 版使用 PyTorch 2.8 的 cu128 构建。

```bash
uv sync --locked --extra cuda
uv run --locked --extra cuda starmap check-device --device cuda
uv run --locked --extra cuda pytest -q
```

CPU 环境将命令里的 `--extra cuda` 和 `--device cuda` 换成 `--extra cpu` 和 `--device cpu`。在同一台机器并存两套环境时，可对 CPU 命令设置 `UV_PROJECT_ENVIRONMENT=outputs/.cpu-venv`。如果系统由 ROS 启动脚本设置了另一个 Python 版本的 `PYTHONPATH`，用 `env -u PYTHONPATH uv …` 避免其插件进入项目环境。

## 数据和运行

准备归档 [Zenodo 16783355](https://doi.org/10.5281/zenodo.16783355) 的小鼠脑主样本和生物学重复，每套需要表达和空间 CSV。默认路径为 `data/raw/deep_starmap/`。数据来源及字段见 [数据集说明](doc/Deep-STARmap%20小鼠脑数据集说明.md)。

```bash
cache="$(uv run --locked --extra cuda starmap prepare)"
replicate="$(uv run --locked --extra cuda starmap prepare --sample replicate --reference-cache "$cache")"

uv run --locked --extra cuda starmap run --cache "$cache" --config configs/smoke.toml \
  --device cuda --max-spots 300 --out outputs/smoke

uv run --locked --extra cuda starmap experiments --cache "$cache" \
  --device cuda --out outputs/experiments

uv run --locked --extra cuda starmap scale --cache "$cache" --query-cache "$replicate" \
  --config configs/scale.toml --device cuda --out outputs/scale
```

输出目录须为新路径。预处理缓存含数据 SHA-256、划分规则、细胞行号和阶段资源统计。训练保存配置、随机种子、参数量、两分支重构、梯度诊断和 checkpoint，实验输出含 TensorBoard、预测、指标、图表和峰值资源。重跑前可用 `git rev-parse HEAD` 对照运行清单中的 commit。

`starmap train` 可单独训练。对独立重复的推理复用主样本的冻结 checkpoint、参考原型及 OT 设置，再通过单独的评测入口打分。将以下示例 checkpoint 路径里的 `CHOSEN_LOSS` 替换为 `frozen_protocol.json` 中的 `loss`。

```bash
uv run --locked --extra cuda starmap infer --cache "$replicate" --split test --device cuda \
  --checkpoint outputs/experiments/fits/CHOSEN_LOSS/seed-17/checkpoint.pt \
  --frozen-ot outputs/experiments/frozen_ot.json --out outputs/replicate-predictions

uv run --locked --extra cuda starmap evaluate --cache "$replicate" --split test \
  --predictions outputs/replicate-predictions/prediction.npz --out outputs/replicate-evaluation
```

## 实验约定

- **数据。** 每套样本通过发布原始行号连接表达和坐标，物理坐标按 `(0.32, 0.32, 0.70) µm` 换算。主样本先按贯穿 Z 的 XY 空间块划分，使用 40 µm 的 XY 缓冲。19 类参考细胞从训练空间块按类留出，各类先取平均原始计数。每个伪 spot 在同一空间块内用距锚点 125 µm 内的 10 个细胞形成，成员只用一次。Spot 先聚合原始计数，再和参考谱分别做同规则的库大小归一化与 `log1p`。
- **图和训练。** KNN 对称化后以稀疏 CSR 保存，GCN 聚合包括 self-loop，逐行归一化。默认 12 近邻。分批编码动态读取目标节点的完整一跳邻居。局部对比从边上采正对，从远端非邻居取负对。空间正则只处理采样点对。表达重构使用分支各自的均值。
- **模型选择。** 对四组损失及五种 OT 设置比较主样本验证 MAE，冻结后比较三种编码器、XY/XYZ、局部 Z 置换及按 25 µm 深度带去除跨带边。XY 仅使用投影坐标，等价于压平 Z。图条件也决定空间辅助损失的配对。平衡 OT 固定全局类别运输量，半松弛 OT 保持 spot 质量并允许参考侧偏离先验。表达 NNLS 使用归一化线性计数作为基准。
- **资源。** 扫描逐渐扩大的真实训练区域，训练端使用固定验证集。独立重复用于推理扫描。每档单独进程记录建图、首轮、后续训练、编码、Sinkhorn、评测的耗时和峰值，失败保留子进程日志。预处理为整块缓存，只需执行一次。训练支持 `--batch-size`，独立推理支持 `--inference-batch-size`，OT 始终保持同一查询的全局运输约束。
- **复现。** 到老师的机器先用同一 Git commit、锁文件、数据哈希和固定配置复跑原有规模，再扩大资源档。路径、设备、线程数、批大小和模型宽度均可配置。

`data/`、运行产物和旧 GraphOT 的副本保留在本地。原始数据复用时引用数据 DOI 与 [Deep-STARmap 论文](https://doi.org/10.1038/s41592-025-02867-0)。

## 真实尺寸伪 spot 与直接比例求解

`configs/visium.toml` 以 55 µm 直径、100 µm 中心间距和 10 µm 切片厚度生成非空伪 spot。表达计数缓存为稀疏矩阵。直接比例求解读取原始计数与参考谱，默认逐点拟合比例。在同一批点上，`--strength 0.001` 可启用跨片邻居约束。

```bash
main="$(uv run --locked --extra cuda starmap prepare --config configs/visium.toml)"
replicate="$(uv run --locked --extra cuda starmap prepare --config configs/visium.toml \
  --sample replicate --reference-cache "$main")"
uv run --locked --extra cuda starmap fit-proportions --config configs/visium.toml \
  --cache "$replicate" --device cuda --out outputs/visium-proportions
uv run --locked --extra cuda starmap evaluate --cache "$replicate" --split test \
  --predictions outputs/visium-proportions/prediction.npz --out outputs/visium-evaluation
```

复跑对照和压力测试时，先用**默认配置**准备原始固定 10 细胞的主样本缓存。资源压力测试使用真实单细胞读数作为输入，衡量容量与耗时。

```bash
baseline="$(uv run --locked --extra cuda starmap prepare)"
uv run --locked --extra cuda starmap spatial-experiments --cache "$baseline" \
  --device cuda --out outputs/spatial-comparison
uv run --locked --extra cuda starmap spatial-experiments --scale-only --cache "$baseline" \
  --device cuda --out outputs/spatial-scale
```

旧神经模型可用 `starmap infer --prediction-only --inference-batch-size 8192` 跳过全量表达重构诊断并分批编码，最后对同一批查询统一求解最优传输。

## 迁移到其他数据集

建议先跑 `starmap fit-proportions`。它直接用新数据的表达与匹配的单细胞参考谱估计细胞比例，无需预训练权重。现有 `starmap prepare` 读取 Deep-STARmap 的 CSV。接入 AnnData、Xenium、Visium 或其他格式时，先用针对该格式的脚本生成下列缓存，再复用建图、比例求解和评测。

### 准备表达、坐标和参考谱

- **已有真实混合 spot**时，直接使用每个点的原始基因计数和坐标。**输入是空间单细胞数据**时，如果要评测解卷积，按目标平台的 spot 形状、尺寸和间距聚合细胞计数，并由成员标签计算真实比例。连续切片先配准，再使用同一坐标系。先划分参考、验证和测试区域，再构造各自的伪点。
- 取查询和参考的**共有基因**，按同一套唯一基因 ID 排序，计数矩阵的列顺序必须完全相同。保留原始非负计数，归一化由程序完成。对齐基因后，过滤总计数为零的查询点，并同步过滤对应的坐标和 ID。
- 从有类型注释、与目标组织匹配的单细胞数据构建参考。每种类型取原始计数的均值作为参考表达谱，并记录参与计算的细胞数。类别由新参考决定，例如可以使用 40 类。评测时参考细胞应与用于构造测试伪点的细胞分开。

以下路径以 `data/processed/my-dataset/` 为缓存根目录。设 `N` 是查询点数，`G` 是共有基因数，`C` 是参考类型数。

| 路径 | 内容 |
|---|---|
| `inputs/test.npz` | `xyz` 为 `(N, 3)` 微米坐标，`spot_ids` 为 `(N,)` 的唯一点位 ID，`genes` 为 `(G,)` 的有序基因 ID。只有平面坐标时补 `z=0`。 |
| `inputs/test_counts.npz` | `(N, G)` 非负计数矩阵，用 `scipy.sparse.save_npz` 保存 CSR。小数据也可把密集 `counts` 直接写进 `inputs/test.npz`。 |
| `inputs/reference.npz` | `counts` 为密集 `(C, G)` 类型平均计数，`genes` 与查询一致，`types` 为 `(C,)` 唯一类型名，`sizes` 为 `(C,)` 参考细胞数。 |
| `targets/test.npz`（评测时需要） | `proportions` 为 `(N, C)` 真值比例，逐行非负且和为 1。另存 `spot_ids` 和 `types`，评测会按 ID 和类型名对齐。 |

转换脚本可以用下面的方式写入缓存。示例中的变量由你的数据读取和基因对齐步骤提供，字符串数组用 NumPy 字符串类型保存。

```python
from pathlib import Path

import numpy as np
from scipy import sparse

inputs = Path("data/processed/my-dataset/inputs")
inputs.mkdir(parents=True, exist_ok=True)
genes = np.asarray(shared_gene_ids, dtype=str)
np.savez(inputs / "test.npz", xyz=np.asarray(spot_xyz_um, dtype=np.float64),
         spot_ids=np.asarray(spot_ids, dtype=str), genes=genes)
sparse.save_npz(inputs / "test_counts.npz", sparse.csr_matrix(spot_counts, dtype=np.float32))
np.savez(inputs / "reference.npz", counts=np.asarray(reference_means, dtype=np.float32),
         genes=genes, types=np.asarray(reference_types, dtype=str),
         sizes=np.asarray(reference_cell_counts, dtype=np.int64))
```

### 运行预测并比较空间信息

```bash
cache=data/processed/my-dataset
uv run --locked --extra cuda starmap fit-proportions --cache "$cache" \
  --split test --device auto --out outputs/my-dataset-expression
```

默认 `--strength 0`，逐点按表达拟合。预测保存在 `prediction.npz`，包括比例、点位 ID、类型名和坐标。若要用空间邻居，先写一份配置，例如以下是 **配准切片中心间距为 5 µm** 的例子。用 `--config /path/to/my-graph.toml --strength 0.01` 运行，示例中的约束强度应在验证集上选择。

```toml
[graph]
mode = "3d_adjacent_slices"
layer_um = 5.0
num_neighbors = 12
```

单张切片可用 `2d_xy`。连续切片的二维对照用 `2d_within_slice`，三维组用 `3d_adjacent_slices`，两组共用同一个缓存。让 `z` 按物理层位编码，`layer_um` 对应规律层中心间距，缺片保留实际间隔。有连续三维坐标的体积数据可用 `3d_xyz`，按需要设置微米单位的 `radius_um`。设置 `--out` 为每次运行的新目录。

有真值时，可用相同格式创建 `inputs/validation.npz`、`inputs/validation_counts.npz` 和 `targets/validation.npz`，先跑 `--split validation` 选近邻和约束强度，冻结参数后再评测测试集。真实未知组成的 spot 可直接输出预测。

```bash
uv run --locked --extra cuda starmap evaluate --cache "$cache" --split test \
  --predictions outputs/my-dataset-expression/prediction.npz --out outputs/my-dataset-metrics
```

### 继续用神经模型

如果要用原来的 GCN 和最优传输流程，按同样格式增加训练集 `inputs/train.npz` 和 `inputs/train_counts.npz`。用新参考和新基因面板重新训练，推理读取 checkpoint 中的模型和建图配置。只有在基因顺序、类型字典和 `reference.npz` 都与原 checkpoint 匹配时，才直接复用该 checkpoint。

```bash
uv run --locked --extra cuda starmap train --cache "$cache" --config /path/to/my-graph.toml \
  --device auto --out outputs/my-dataset-model
uv run --locked --extra cuda starmap infer --cache "$cache" --split test \
  --checkpoint outputs/my-dataset-model/checkpoint.pt --prediction-only \
  --device auto --out outputs/my-dataset-neural
```

## 开源许可

CWL 的原创代码及配套文档采用 [MIT License](LICENSE)。可使用、修改和再分发，复制全部或实质部分时须保留版权和许可声明。

第三方数据、代码和依赖沿用各自的许可。Deep-STARmap 数据的授权和引用方式见 [数据集说明](doc/Deep-STARmap%20小鼠脑数据集说明.md)。
