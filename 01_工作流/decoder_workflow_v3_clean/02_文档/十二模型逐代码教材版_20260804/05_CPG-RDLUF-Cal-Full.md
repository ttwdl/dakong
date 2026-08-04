# CPG-RDLUF-Cal-Full：逐代码教材版

[返回公共基础](00_阅读顺序与公共基础.md)

## 1. 这个模型究竟想解决什么

CPG-RDLUF 是本项目在 RDLUF 基础上加入的候选模型。它尝试利用固定 K16 相位关系和标定不确定度，让网络在每个阶段构造受约束的响应修正，同时用局部相位图传播相邻像素的信息。

这里必须区分三种响应：输入网络的固定标定响应、由不确定度限制的阶段响应，以及 RDLGD 内部进一步得到的 learned_operator。它们都具有逐像素 `[B,121,H,W]` 形状，不是 121×121 波长矩阵，也不是重新制造一块随机芯片。

当前模型是9 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

如果某个像素的标定不确定度较高，阶段响应允许在受控范围内做较大修正；不确定度很低的像素则只能轻微变化。局部图再把相同或相邻 K16 相位的特征联系起来，但当前代码只执行一次邻接矩阵乘法。

这个例子只帮助理解数据流，不是实验结果，也不能代替真实训练指标。

## 3. 输入、响应与输出的物理关系

$$
Y\in\mathbb{R}^{B\times1\times H\times W},\qquad
\Phi_{\mathrm{cal}}\in\mathbb{R}^{B\times121\times H\times W}.
$$

网络输出为：

$$
\widehat X\in\mathbb{R}^{B\times121\times H\times W}.
$$

$Y$ 与 $\Phi_{\mathrm{cal}}$ 是并列输入。只有在调用 `physical_initial()`、`forward_operator()`、`adjoint_operator()` 或模型明确的响应条件模块时，它们才在代码中发生运算关系。

## 4. 文献来源和项目适配边界

本项目新增候选，不是已有论文模型。继承 RDLUF 主干，并新增有界响应修正与局部相位图。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`cpg_rdluf.py`。
- 主类：`cpg_rdluf.py::FullCPGRDLUF`。
- 文件内主要类：`HSTFeedForward`, `MixS2SpatialInception`, `MixS2SpectralBranch`, `MixS2Block`, `MixS2StageInteraction`, `MixS2UNetPrior`, `RDLGD`, `LocalPhaseGraph`, `BoundedResponseCorrection`, `FullCPGRDLUF`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `HSTFeedForward` | 是 | `self, feature: Tensor` | `net` |
| `MixS2SpatialInception` | 是 | `self, feature: Tensor` | `branches`, `norm` |
| `MixS2SpectralBranch` | 是 | `self, feature: Tensor, spatial_interaction: Tensor` | `depthwise`, `heads`, `norm`, `output`, `qkv`, `temperature` |
| `MixS2Block` | 是 | `self, feature: Tensor` | `ffn`, `norm_ffn`, `spatial_branch`, `spatial_output`, `spatial_to_spectral`, `spectral_branch`, `spectral_to_spatial` |
| `MixS2StageInteraction` | 是 | `self, feature: Tensor, previous_encoder: Tensor, previous_decoder: Tensor` | `gamma`, `phi`, `previous_decoder`, `previous_encoder` |
| `MixS2UNetPrior` | 是 | `self, cube: Tensor, history: tuple[Tensor, ...] | None=None` | `bottleneck`, `decoder0`, `decoder1`, `down0`, `down1`, `encoder0`, `encoder1`, `fuse0`, `fuse1`, `input`, `interaction0`, `interaction1`, `mixs2_positions`, `output`, `stage_in... |
| `RDLGD` | 是 | `self, measurement: Tensor, cube: Tensor, response: Tensor, metadata: SystemMetadata` | `degradation_residual`, `step_logit` |
| `LocalPhaseGraph` | 是 | `self, feature: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `last_adjacency`, `last_block_count`, `project`, `top_k` |
| `BoundedResponseCorrection` | 是 | `self, calibrated_response: Tensor, uncertainty: Tensor | None, measurement: Tensor, bounds: tuple[float, float]` | `net` |
| `FullCPGRDLUF` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `correctors`, `data_steps`, `decoders`, `graph_encoders`, `graphs`, `priors`, `stages` |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. physical_initial：得到 X0
4. 不确定度与 K16 元数据
5. 有界阶段响应
6. RDLGD 内部：learned_operator
7. 测量残差数据步
8. MixS2 先验
9. LocalPhaseGraph：一次消息传递
10. 五尺度阶段记忆
11. 最终 X_hat

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

## 8. 整体流程图

![CPG-RDLUF-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/05_CPG-RDLUF-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![CPG-RDLUF-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/05_CPG-RDLUF-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `cpg_rdluf.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![CPG-RDLUF-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/05_CPG-RDLUF-Cal-Full_3_张量尺寸.png)

尺寸图默认 $B$ 保持不变，训练块为 $H=W=128$。如果配置改变 patch size，通道数和模块数量不随之改变，空间尺寸按相同下采样比例变化。

## 11. 数据一致性与模型先验怎样分工

物理数据步检查当前重建重新生成的测量是否接近 $Y$：

$$
R_t=Y-A_{\Phi_t}(X_t).
$$

伴随算子再把残差送回 121 波段空间：

$$
G_t=A_{\Phi_t}^{\mathsf T}(R_t).
$$

如果该模型不使用显式展开数据步，物理初值仍提供残差基线或输入特征。学习先验负责空间纹理与光谱结构，但不能被解释成新的标定 release。

## 12. 现有逐代码审校事实完整迁移

下面内容来自上一版逐代码审校文档，并已统一改成多段模型直觉。保留它是为了让旧图勘误、尺寸事实和输出合同不因拆分文档而丢失。

![CPG-RDLUF 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/05_CPG-RDLUF-Cal-Full.png)

### 模型身份与直觉

它在完整 RDLUF 母体上增加两件事：在标定不确定度范围内提出阶段响应，以及在每个物理 $4\times4$ K16 单元内部按响应相似性传播特征。

`CPG-RDLUF-Cal-Full` 是本项目新增候选，不存在同名外部论文。引用时只能引用 RDLUF 母体，并明确图分支和不确定度分支是本项目新增。

### 构造和三种响应

- 源码：[cpg_rdluf.py](../../01_代码/decoder_v3/models/cpg_rdluf.py)
- 9 个 `BoundedResponseCorrection`。
- 9 个母体 `RDLGD`、9 个 MixS2 先验。
- 9 个 `LocalPhaseGraph` 及图编码/解码器。
- 参数量：18,680,355；状态项：1,746。

必须区分：

1. $\Phi_{\mathrm{cal}}$：固定标定 release。
2. $\Phi_t^{\mathrm{stage}}$：不确定度约束的阶段响应。
3. $\widetilde\Phi_t^{\mathrm{RDLGD}}$：母体 RDLGD 在阶段响应上继续得到的内部算子。

### 每阶段准确顺序

```python
response = Phi_cal
cube = physical_initial(Y, response)
for t in 0..8:
    response = Corrector[t](Phi_cal, uncertainty, Y)  # 总从原始标定出发
    cube, learned_operator = RDLGD[t](Y, cube, response)
    cube, history = MixS2Prior[t](cube, history)
    graph_feature = LocalPhaseGraph[t](GraphEncoder[t](cube), Phi_cal, metadata)
    cube = cube + GraphDecoder[t](graph_feature)
```

若存在不确定度：

$$
\Phi_t^{\mathrm{stage}}
=\Pi_{[\Phi_{\min},\Phi_{\max}]}
\left(\Phi_{\mathrm{cal}}+U_{\mathrm{cal}}\odot\tanh(g_t)\right).
$$

若没有不确定度，则阶段响应严格等于 $\Phi_{\mathrm{cal}}$。正则项约束的是这一步实现后的归一化修正，不约束母体 RDLGD 的内部算子。

### 局部图到底怎样计算

每个样本单独处理。代码先按 `phase_origin_rc` 补边，再用 `filter_index_map` 把每个物理 $4\times4$ 单元归并成 16 个相位节点。每个节点同时具有：

- 48 通道场景特征；
- 121 维固定响应向量。

邻接矩阵的真实步骤为：响应向量归一化 → 余弦相似度 → 每节点 top-4 → 有向边与转置边求并集 → 加自环 → 按行和归一化。消息传播只有一次：

$$
F_{\mathrm{mixed}}=A_{\mathrm{row}}F_{\mathrm{node}}.
$$

它不是 $D^{-1/2}AD^{-1/2}$，也没有可配置的 $L$ 层图传播。不同物理 $4\times4$ 单元之间没有边。

### 旧图直接错误

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/05_CPG-RDLUF-Cal-Full.png)

1. 图中的 $\lambda_dD(X)$ 在当前代码中不存在。
2. 图写成对称度归一化，但代码是边集合对称化后按行归一化。
3. 图写“L layers”，代码只有一次 `adjacency @ node_features`。
4. 图把阶段响应直接送入数据步，却没有画出母体 RDLGD 还会产生 `learned_operator`。

### 输出和边界

`corrected_response` 返回最后阶段的 $\Phi_t^{\mathrm{stage}}$；`diagnostics` 同时保存每阶段响应、响应正则和最后母体内部算子。任何一项都不能写成“网络重新标定了芯片”。

---

## 13. `state_dict` 与 checkpoint 为什么容易被改坏

checkpoint 按参数键名和形状恢复。修改 `self` 属性名、把一个 `ModuleList` 改成共享模块、改变阶段数或通道数，都会改变键名或形状。仅修改本教材、图片、局部变量名或中文注释不会改变 checkpoint 合同。

正式加载仍必须使用 `strict=True`。不能用 `strict=False` 把缺失参数悄悄跳过。

## 14. 初学者最容易混淆的地方

- 固定标定响应是相机已知条件，不是第二个待重建场景。
- 学习特征通道不一定对应真实波长。
- 展开阶段不等于 U-Net 尺度。
- 图片中的重复框可能表示多个独立模块，不能自动理解为参数共享。
- `diagnostics` 是运行说明，不是训练已经得到的科研结论。

## 15. 与另外 11 个模型比较时看什么

比较时先看是否显式使用数据一致性，再看先验类型、跨阶段记忆、响应条件方式和辅助监督。参数量大或阶段多都不能单独推出效果更好，必须使用相同数据划分、标定 release、损失和测试协议。

## 16. 文献和科研结论边界

可以准确表述当前代码包含哪些模块、怎样适配固定芯片，以及输入输出合同。不能仅凭结构图声称复现论文全部训练设置，也不能仅凭完整性检查声称模型收敛或优于其他模型。

当前源码 SHA-256：`7067de4d6c2c7ab2efc23f282dcf94f65be14019d495c524852edaff20fda55a`。
