# Deep-STARmap 小鼠脑数据集说明

项目使用 Sui 等人发布的 Deep-STARmap 小鼠脑三维空间转录组。每个细胞有一行基因计数、一组三维位置和一组作者给出的细胞类型标签。主样本适合在笔记本上开发数据流程，独立重复样本可在配置冻结后检验跨组织块表现。两套数据在本项目的 `data/raw/deep_starmap/`。 [原论文](https://doi.org/10.1038/s41592-025-02867-0) · [Zenodo 记录 16783355](https://doi.org/10.5281/zenodo.16783355)

## 1. 样本与文件

论文对约 150 µm 厚的小鼠脑冠状组织块做原位转录计数，测量面板包含 1,017 个基因。归档包括 Deep-STARmap 转录数据、Deep-RIBOmap 翻译数据和人皮肤样本。这里使用小鼠脑 Deep-STARmap 的四类文件，主样本和生物学重复各一套，合计约 1.114 GB。具体归档版本发布于 2025 年 9 月 15 日，采用 CC BY 4.0，复用时注明作者、论文和具体数据 DOI。 [论文与扩展数据 7](https://www.nature.com/articles/s41592-025-02867-0) · [NLM 数据目录和许可](https://datasetcatalog.nlm.nih.gov/dataset?q=0002092341)

| 项目 | 主样本 | 独立重复样本 |
|---|---:|---:|
| 细胞数 | 198,675 | 184,311 |
| 基因列数 | 1,017 | 1,017 |
| FuseMap 主类 / 亚类 | 19 / 137 | 19 / 137 |
| 原始 z 取值 | 1–208 | 2–206 |
| 有细胞的 z 平面数 | 208 | 205 |
| 用 0.70 µm 平面间距估算的细胞中心 z 跨度 | 144.9 µm | 142.8 µm |
| `Harmony_labels` | 22 个标签 | 无该列 |
| 每细胞总计数中位数 / P95 | 90 / 226 | 104 / 277 |
| 每细胞检出基因数中位数 / P95 | 41 / 89 | 44 / 105 |
| 表达矩阵中零值比例 | 95.52% | 95.07% |

下面简称两套文件名的前缀为 `Brain_Deep_STARmap_` 和 `Brain_Deep_STARmap_replicate_`。拼接前缀和表中后缀即可得到完整文件名。[本地归档清单](../data/raw/deep_starmap/zenodo-16783355.json)

| 文件后缀 | 内容 | 主样本 / 独立重复大小 |
|---|---|---:|
| `expression_matrix.csv` | 每个细胞一行、每个基因一列，数值是作者分割细胞并分配检测信号后发布的非负整数计数。两套基因名及顺序一致，文件没有细胞 ID 列。 | 404.35 / 375.16 MB |
| `spatial.csv` | 每个细胞一行，有 `x`、`y`、`z` 和类型标签。无细胞 ID 列。 | 16.90 / 10.29 MB |
| `X_umap.csv` | 一列导出行号和两列 UMAP 坐标，用于观察表达空间的聚类。 | 5.40 / 5.00 MB |
| `FUSEmap_embedding.csv` | 一列导出行号和 64 列 FuseMap 表示，适合复核原注释或做探索。 | 154.10 / 142.80 MB |

八个文件的大小和 MD5 都与发布记录一致。两套表达和空间表以及对应的两套嵌入行数分别对齐，计数表中没有全零细胞或全零基因列。原样保留的 `zenodo-16783355.json` 包含下载链接、字节数和发布者提供的 MD5，重下单个文件时可取其中的 `files[].links.self`。 [Zenodo 文件清单](https://zenodo.org/api/records/16783355)

做伪 spot 时先用表达和空间表，UMAP 与 FuseMap 表示用于探索。 [主样本表达](../data/raw/deep_starmap/Brain_Deep_STARmap_expression_matrix.csv) · [主样本坐标与标签](../data/raw/deep_starmap/Brain_Deep_STARmap_spatial.csv) · [重复样本表达](../data/raw/deep_starmap/Brain_Deep_STARmap_replicate_expression_matrix.csv) · [重复样本坐标与标签](../data/raw/deep_starmap/Brain_Deep_STARmap_replicate_spatial.csv)

## 2. 坐标、标签和行序

**物理坐标。** `x/y/z` 都是整数值写成浮点文本，两份表都没有重复的完整 xyz 三元组。主样本的 x、y 范围是 `210–13912`、`7–12990`，重复样本为 `2–12986`、`4–12991`。作者方法给出成像体素 `0.32 × 0.32 × 0.70 µm`，结合表中的整数坐标与论文报告的体积，可在本项目中采用 `xyz_um = xyz_raw × (0.32, 0.32, 0.70)` 作为物理尺度约定，同时保留原始坐标。用 `max(z) - min(z)` 算的是已观测细胞中心的跨度。每个样本有自己的原点，z 表示成像深度，脑区边界和皮层分层另需解剖依据。 [作者方法的成像标定](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326170/) · [作者成像处理代码](https://zenodo.org/records/16783355/files/Imaging%20processing%20code.zip)

**标签。** `FUSEmap_main_level` 用于首轮 19 类解卷积，`FUSEmap_sub_level` 用于 137 个亚类的进阶实验。两个样本的亚类到主类映射一致，所选两列均无空值。主样本中数量最多的是 `Telencephalon projecting excitatory neurons`（45,592），较少的是 `Vascular and leptomeningeal cells`（1,449）。重复样本同一兴奋性主类有 42,113 个细胞，最少的是 `Ependymal cells`（1,034）。`Harmony_labels` 是主样本的另一套计算注释，可用于比较注释差异。首轮固定用同一套 FuseMap 字典，保证跨样本列语义一致。作者用空间脑图谱作为参考进行计算注释，聚合得到的比例真值对应这些发布标签。 [作者的注释方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC11326170/)

**行序。** 表达和空间两张核心表都没有发布细胞 ID。按同一样本的发布原始行序，用从零开始的行号生成 `main:0`、`replicate:0` 这样的本地 ID。读入后先核对行数，再把 ID 加到每张表。排序、筛选或拼样本时保留同一映射。UMAP 和 FuseMap 表的第一列是连续的导出行号，读取时用作索引，特征从第二列开始。公开分析 notebook 也按原始行号连接。两套本地文件按行配对后，`GFAP`、`MBP`、`P2RY12` 在各自对应的细胞类型中，平均计数均高于其余细胞，这是行序对齐的附加检查。由于缺少独立 ID，只对单个原始文件重新排序后，不能仅凭两表恢复对应关系。 [公开的同数据读取示例](https://github.com/Yuanzihui0810/GeoSVG3D/blob/main/real_data/STAGATE_zero_imputation_DeepSTARmap.ipynb)

## 3. 快速读取并聚合伪 spot

从项目根目录运行以下 Python 示例，只需要 NumPy。它读取主样本的坐标与标签，按物理坐标选取一个局部 XY 区域并保留全部 z，再按原始行号从表达表取出同一批细胞。示例用 `80 × 80 × 25 µm` 的体素生成三个结果，分别是伪 spot 基因计数、细胞中心及细胞类型比例。切换 `block = 'replicate'` 可读取独立重复。

```python
import csv
from itertools import compress
from pathlib import Path

import numpy as np

root = Path('data/raw/deep_starmap')
block = 'main'
prefix = 'Brain_Deep_STARmap_' + ('replicate_' if block == 'replicate' else '')
label_col = 'FUSEmap_main_level'

with (root / f'{prefix}spatial.csv').open(newline='') as f:
    rows = list(csv.DictReader(f))
xyz_raw = np.array([[float(r[k]) for k in ('x', 'y', 'z')] for r in rows])
xyz_um = xyz_raw * np.array([0.32, 0.32, 0.70])
types = np.array(sorted({r[label_col] for r in rows}))

xy = xyz_um[:, :2]
median_xy = np.median(xy, axis=0)
center = xy[np.argmin(np.sum((xy - median_xy) ** 2, axis=1))]
keep = (np.abs(xy - center) <= 180).all(axis=1)
raw_rows = np.flatnonzero(keep)
cell_ids = [f'{block}:{i}' for i in raw_rows]
labels = np.array([rows[i][label_col] for i in raw_rows])

with (root / f'{prefix}expression_matrix.csv').open(newline='') as f:
    genes = next(csv.reader(f))
    counts = np.loadtxt(compress(f, keep), delimiter=',', dtype=np.int32, ndmin=2)
assert counts.shape == (len(cell_ids), len(genes))

voxels = np.floor(xyz_um[keep] / [80, 80, 25]).astype(np.int32)
voxel_keys, inverse = np.unique(voxels, axis=0, return_inverse=True)
n = np.bincount(inverse)
spot_counts = np.zeros((len(n), len(genes)), dtype=np.int64)
np.add.at(spot_counts, inverse, counts)
spot_xyz = np.zeros((len(n), 3))
np.add.at(spot_xyz, inverse, xyz_um[keep])
spot_xyz /= n[:, None]
type_counts = np.zeros((len(n), len(types)), dtype=np.int64)
np.add.at(type_counts, (inverse, np.searchsorted(types, labels)), 1)
truth = type_counts / n[:, None]

assert np.array_equal(spot_counts.sum(axis=0), counts.sum(axis=0))
assert np.allclose(truth.sum(axis=1), 1)
print(f'{block}: {len(cell_ids)} 细胞，{len(voxel_keys)} 个体素，'
      f'{np.count_nonzero(n >= 3)} 个体素至少有 3 个细胞')
print('spot 表达、三维质心、比例:', spot_counts.shape, spot_xyz.shape, truth.shape)
```

该示例已在两套本地文件上运行。主样本窗口取到 1,637 个细胞并聚成 139 个体素，重复样本取到 1,463 个细胞并聚成 162 个体素。两次聚合都通过逐基因计数守恒和比例行和检查。

正式实验先划分细胞，再在每个划分内独立执行聚合。为每个 spot 保存稳定 ID、成员 `cell_id`、细胞数、计数、质心、类型字典和真值。此例中的 `inverse` 将每个已选择细胞映射到一个体素，`voxel_keys` 提供稳定的三维格点编号。伪 spot 的表达按基因累加原始计数，真值按成员细胞个数计算，后续再按方法需要做文库归一化或 `log1p`。 [项目实施方案](Deep-STARmap%20小鼠脑三维解卷积实施方案.md)

相同网格用于整块坐标、暂不划分和过滤细胞时，主样本有 13,239 个非空体素，重复样本有 13,119 个。要求每个体素至少 3 个细胞后，分别剩 12,751 个和 12,664 个，细胞数中位数分别为 15 和 14。这是当前网格尺寸下的规模参考，正式实验的 spot 数随空间划分、质控和网格原点变化。

## 4. 用于三维解卷积实验

1. **读入和质控。** 计数 CSV 适合按块读入再转 CSR。处理后的 AnnData 用 `obs_names` 保存样本和原始行号构成的 ID，`var_names` 保存基因，`obs` 保存样本、标签和计数质控指标，`obsm['spatial_raw']` 与 `obsm['spatial_um']` 保存两种坐标。保留原始计数供伪 spot 聚合。对比两套数据的文库大小、检测基因数和深度覆盖，以便解释跨样本误差。
2. **参考与测试。** 在主样本按互斥空间块分出参考、训练、验证和测试细胞，从参考计算类型表达谱，从其余各份独立构造伪 spot。若用单细胞标签估计组成真值，先从模型输入中移除这些查询标签。发布的 FuseMap 向量和 UMAP 可用于探索和核验，首轮模型用表达计数和物理坐标，以免把作者用于注释的表示带入比较。
3. **空间对照。** 固定同一批伪 spot 的表达和真值，分别从 XY、真实 XYZ 和打乱后的 z 建图。用同一模型和类字典输出，按 `spot_id × type_id` 配对计算误差。`z` 的权重需要在坐标已统一到微米后再调整。
4. **独立重复。** 冻结主样本上选定的基因、类型字典、聚合、建图和模型配置后，单独读入重复样本并构造其体素与图，再用主样本参考预测独立重复。两块的物理坐标独立，不在块间加空间边。重复样本的结果按自身真值评估。

该数据是靶向面板，提供每个细胞在所测基因上的计数。伪 spot 将已测细胞的表达合成为混合数据，适合比较组成估计与空间图。真实低分辨率平台的捕获效率和背景噪声要用相应的平台数据验证。 [数据论文](https://doi.org/10.1038/s41592-025-02867-0) · [现有 GraphOT 的输入和输出](GraphOT%20项目架构与使用说明.md)
