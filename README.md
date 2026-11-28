# CWL · Deep-STARmap 三维细胞类型解卷积

本仓库实现 [baseline v0.3](doc/Deep_STARmap_3D_Deconvolution_Baseline_Codex_v0.3.md)。用小鼠脑厚组织的单细胞计数和 XYZ 坐标生成伪 spot，按 19 个主类预测细胞比例。训练通过共享表达 MLP、Spot 专属残差 GCN 和共享 Decoder 学习表示。Sinkhorn 使用冻结的表示进行推理。验证和测试的比例真值存放在独立评测文件。

5060 上的正式对照与规模扫描见 [实验报告](doc/EXPERIMENT_REPORT.md)。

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
