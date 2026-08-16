# V9 Clean：原生16槽光谱完整注意力

## 从哪里开始

V9 当前公开入口使用原生16槽光谱 Q/K。旧 rank-24 版本已冻结到 `06_历史冻结/v9_rank24_softmax_v4_20260816`，旧结果和 checkpoint 仍留在原结果目录，不能用于当前模型续训。

运行顺序：

1. 打开 `00_实验设置.py`，只检查 ICVL 缓存路径和本地资源设置。
2. 运行 `01_验收V9结构与合同.py`，先检查模型结构、concat、Value 隔离、初始化和 CPU 前后向。
3. 有 CUDA 时运行 `02_验收真实ICVL_BF16.py`，只做一次真实数据 BF16 显存/梯度检查，不创建优化器。
4. 运行 `03_训练第十项.py`，从 scratch 开始；续训只允许读取 V9 自己的 `last.pt`。
5. 运行 `04_查看本地训练.py`，只读查看 checkpoint 和 `training_completed.json`。
6. 运行 `05_查看TensorBoard.py`，直接打开当前 V9 结果目录的 TensorBoard；训练尚未开始时会明确提示日志不存在。
7. 运行 `06_只读Phi尺度诊断.py`，检查逐像素响应强度、三尺度 $\Phi$ carrier 和 $\Phi$ 对空间 Q/K 的实际影响；该脚本不训练、不创建优化器、不读取 checkpoint。
8. 远端训练由 `07_准备远端上传.py`、`08_上传并提交远端.py`、`09_查看远端训练.py` 依次完成；脚本会自动检查环境、数据和任务身份，不要求手工输入 Slurm 命令。
9. 远端开始训练并产生 event 文件后，运行 `10_查看远端TensorBoard.py`；脚本会自动建立 SSH 隧道并打开浏览器，关闭脚本窗口即断开连接。

需要逐层确认全部卷积、注意力、张量尺寸和空间/光谱对应时，阅读 `V9模型逐层确认.md`，其中有“Phi 编码器到底长什么样”章节。需要审计真实数据流、`x_reference`、raw/relation Phi、空间/光谱归一化轴、光谱残差和物理边界时，阅读 `V9物理对应与尺度审计.md`。

需要理解“为什么图像特征和历史状态在 Attention 前归一化，而 Phi 不直接做 LayerNorm”，以及确认 Phi 是否在 Fine/Middle/Coarse Q/K 中仍然可见时，运行 `06_只读Phi尺度诊断.py`，并阅读物理审计文档中的“归一化与 MAUN 对应关系”章节。

最常见错误是 ICVL 缓存路径不对、缓存不是完整 202 场景、标定 release 被改动，或把旧 checkpoint 放进 V9 结果目录。V9 不兼容旧 checkpoint。

## 最小直觉

光谱窗口中，每个波长有 16 个空间槽位。图像描述为 $D_X$，当前标定描述为 $D_\Phi$，跨阶段光谱 Memory 描述为 $D_H$：

$$
D_X,D_\Phi,D_H\in\mathbb R^{N_w\times121\times16}.
$$

有效像素标定响应的固定 RMS 是 $s_{\Phi,\mathrm{ref}}=0.4090171722974383$。HQS 使用原始 $\Phi$；只有注意力关系路径使用固定单位换算 $\widetilde\Phi=\Phi/s_{\Phi,\mathrm{ref}}$。这不是逐窗口归一化，不会改变波长、空间比例或不同窗口的强弱关系。

光谱内容按整个 `121×16` 窗口做一次 RMS，得到 $\widehat D_X$ 和 $\widehat D_H$。Q/K 先拼接再联合投影：

$$
Q=W_Q[\widehat D_X\Vert D_{\widetilde\Phi}],
$$

$$
K_s=W_{K_s}[\widehat D_X\Vert D_{\widetilde\Phi}],
$$

$$
K_m=W_{K_m}[\widehat D_H\Vert D_{\widetilde\Phi}].
$$

拼接后的尺寸是 $[N_w,121,32]$，投影后回到原生槽宽 $[N_w,121,16]$。Q/K 投影内部没有激活函数。Value 使用同一份 PreNorm 内容，$\Phi$ 不进入 Value：

$$
V_s=\widehat D_X,\qquad V_m=\widehat D_H.
$$

$\Phi$ 只控制关系，不直接写入 Value。原始 $X_t$ 通过残差旁路完整保留。

光谱关系使用标准 scaled-dot-product Softmax。Attention 后做逐像素光谱 FFN：`LayerNorm(121) -> Conv1x1(121→484) -> GELU -> Conv1x1(484→121)`。它只在同一个像素内部处理121个波段，不读取相邻像素。

Self 和 Memory 都计算完整的 $121\times121$ 波长关系。旧 rank-24 版同样计算了完整 $121\times121$ Softmax；本次修复去掉的是24维关系表示身份，不是把低秩 $K^TV$ 算法改成 Softmax。

光谱隐藏状态经过 Attention 和 FFN 两次残差；输出只读取两项更新量，不直接读取完整隐藏状态，因此不会把 $X_t$ 重复写入最终输出。本版没有显式光谱门控或训练期分支尺度监控，这仍是后续消融项。

## 实验身份和边界

- `project_version = v9_clean`
- `experiment_version = v9_eleventh_full121_softmax_slot16_qk_v6_lossc_zerocharb`
- `model_identity = v9_eleventh_strict_full121_softmax_slot16_qk_zerocharb`
- `checkpoint_schema_version = 4`
- `training_purpose = simulation_research_only`
- 5 阶段、patch 256、每轮 2048、200 轮、micro/effective batch 4/4、BF16、Loss C

当前标定清单明确是仿真标定，`formal_training_allowed=false`。固定轮数训练完成只证明程序和训练合同完成，不代表收敛，也不构成正式论文结论。

当前设置使用重新整理后的 Loss C：幅值 0.40、光谱形状 0.20、measurement 0.20、光谱梯度 0.10、空间梯度 0.05、K16 周期相位 0.05。暗区不再单独加权，因为它是幅值误差的子集，单列会重复强调同一类误差。历史 Loss B 仍保留在代码中用于对照；两者 checkpoint 不混用，V9 仍从 scratch 开始。

远端任务上传到独立时间戳目录，结果写入 `remote_single`。旧 V6/V7/V9 结果作为历史证据保留，不在远端包中上传，也不在本次训练中修改。

## 结构合同

模型公开入口是：

```python
from decoder_v9 import build_model
model = build_model(seed=20260729)
```

光谱 Q/K 的三个投影必须是 `Linear(32,16,bias=False)`；不允许出现旧的 `query_image + query_phi`、`self_key_image + self_key_phi` 或 `memory_key_hidden + memory_key_phi` 结构，也不注册自由波长位置嵌入。32 来自同一 `4×4` 窗口内图像16槽和 $\Phi$ 16槽的拼接，输出16维就是原生窗口槽宽，不再称为 rank 潜空间。

空间分支直接构造 `StrictSpatialSpectralStage`，不存在“先构造基础 stage、再转换”的路径。图像和 $\Phi$ 分别使用独立参数的 `StrictCarrierPyramid`，但两边使用完全相同的两级槽位算法：

$$
[B,121,H,W]\rightarrow[B,24,H,W]
\rightarrow[B,48,H/2,W/2]
\rightarrow[B,96,H/4,W/4].
$$

Coarse 的 96 个通道按 `16个原始像素槽位 × 每槽6通道` 排列。每一级顺序固定为“父槽位优先、子槽位其次”，因此图像槽位和 $\Phi$ 槽位始终代表同一个原始像素。Attention 前只有确定性 PixelUnshuffle 和共享 `1×1` 通道投影，不发生跨像素卷积。

完整模型的输入高宽必须能被 32 整除。原因是 Fine 使用 4×4 窗口，Middle 在 $H/2\times W/2$ 上使用 16 槽窗口，Coarse 在 $H/4\times W/4$ 上使用 8×8 窗口；当前固定 patch 256 满足该合同。光谱窗口类本身仍支持高宽不能被4整除的张量，通过右侧/下侧 padding 后精确裁回原尺寸。

空间分支末端的 `spatial_output` 固定为 `Conv2d(24,121,1,bias=False)`。它只把同一像素的24个隐藏通道投影到121波段；空间关系已经由 attention 和 attention 后的 depthwise `3×3` FFN 建立。模型中不保留普通 `3×3 spatial_output`。

训练续训、手动验证和独立测试统一检查 checkpoint schema、项目身份、模型身份和完整 `run_version`。即使旧 checkpoint 的参数名称和形状碰巧相同，也必须拒绝加载。

验收报告写入 `04_检查报告`，训练结果写入 `05_结果`。不要把结果目录中的 checkpoint 当作源码或正式科研证据提交。
