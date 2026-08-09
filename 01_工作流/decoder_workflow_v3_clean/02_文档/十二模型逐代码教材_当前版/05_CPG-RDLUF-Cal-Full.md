> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，不改变模型源码、训练、损失和 checkpoint 参数键。人工数字只用于理解公式，不是训练后结果。
# CPG-RDLUF-Cal-Full：逐代码教材当前版

[返回公共基础](../../README.md) | [公共损失与指标](../../README.md)

本章稳定源码锚点：`cpg_rdluf.py::FullCPGRDLUF.forward`、`cpg_rdluf.py::BoundedResponseCorrection.forward`、`training.py::total_loss`。

## 1. 这个模型究竟想解决什么

CPG-RDLUF 是本项目在 RDLUF 基础上加入的候选模型。它尝试利用固定 K16 相位关系和标定不确定度，让网络在每个阶段构造受约束的响应修正，同时用局部相位图传播相邻像素的信息。

这里必须区分三种响应：输入网络的固定标定响应、由不确定度限制的阶段响应，以及 RDLGD 内部进一步得到的 learned_operator。它们都具有逐像素 `[B,121,H,W]` 形状，不是 121×121 波长矩阵，也不是重新制造一块随机芯片。

当前模型是9 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

如果某个像素的标定不确定度较高，阶段响应允许在受控范围内做较大修正；不确定度很低的像素则只能轻微变化。局部图再把相同或相邻 K16 相位的特征联系起来，但当前代码只执行一次邻接矩阵乘法。

这个例子只帮助理解数据流，不是实验结果，也不能代替真实训练指标。

### 直觉示意图

这张图只帮助建立模型的白话直觉，不表示真实张量、参数、注意力热图或训练结果。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/05_CPG-RDLUF-Cal-Full_0_小白直觉.png]]

技术结构、公式和源码对应关系仍以本章后面的可编辑技术图和当前源码为准。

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

### 图 1：总流程

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/05_CPG-RDLUF-Cal-Full_1_总流程.png]]

先按图中编号读 `总流程`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 11. 数据一致性与模型先验怎样分工

CPG-RDLUF 必须分开三种响应。第一种是固定 $\Phi_{\mathrm{cal}}$；第二种是当前阶段的不确定度受限响应：

$$
\Phi_t^{\mathrm{stage}}
=
\operatorname{project}
\left[
\Phi_{\mathrm{cal}}
+U_{\Phi}\odot\tanh(C_t)
\right],
$$

其中 $U_{\Phi}$ 是标定不确定度。若不确定度不存在，代码直接使用固定响应，修正规则项为零。

第三种响应由母体 RDLGD 在 $\Phi_t^{\mathrm{stage}}$ 上进一步生成：

$$
\Phi_t^{\mathrm{RDLGD}}
=
\operatorname{project}
\left[
\Phi_t^{\mathrm{stage}}
+|\Phi_t^{\mathrm{stage}}|
\odot0.05\tanh(D_t)
\right].
$$

数据更新只使用第三种内部响应：

$$
U_t
=
X_{t-1}
-\eta_t
A_{\Phi_t^{\mathrm{RDLGD}}}^{\mathsf T}
\left[
A_{\Phi_t^{\mathrm{RDLGD}}}(X_{t-1})-Y
\right].
$$

MixS2 先验随后处理 $U_t$。局部 K16 相位图支路始终读取固定 $\Phi_{\mathrm{cal}}$，不是第二或第三种内部响应。阶段修正规则项最终以 $0.01$ 权重加入训练总损失。

## 12. 当前代码关键事实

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

### 当前图分支和响应边界

1. 当前损失和数据更新中不存在额外的 $\lambda_dD(X)$ 项。
2. 邻接边集合先对称化，再对邻接矩阵逐行归一化。
3. 图支路只执行一次 `adjacency @ node_features`，没有可配置的多层消息传递。
4. 不确定度约束的阶段响应进入母体 RDLGD 后，RDLGD 内部还会进一步产生 `learned_operator`；两种运行时响应不能混为一个张量。

### 输出和边界

`corrected_response` 返回最后阶段的 $\Phi_t^{\mathrm{stage}}$；`diagnostics` 同时保存每阶段响应、响应正则和最后母体内部算子。任何一项都不能写成“网络重新标定了芯片”。

---

## 13. `state_dict` 与 checkpoint 为什么容易被改坏

checkpoint 按参数键名和形状恢复。修改 `self` 属性名、把一个 `ModuleList` 改成共享模块、改变阶段数或通道数，都会改变参数兼容性。仅修改本教材、图片、局部变量名或中文注释不会改变 checkpoint 参数键。

正式加载仍必须使用 `strict=True`。不能用 `strict=False` 把缺失参数悄悄跳过。

## 14. 初学者最容易混淆的地方

- 固定标定响应是相机已知条件，不是第二个待重建场景。
- 学习特征通道不一定对应真实波长。
- 展开阶段不等于 U-Net 尺度。
- 图片中的重复框可能表示多个独立模块，不能自动理解为参数共享。
- `diagnostics` 是运行说明，不是训练已经得到的科研结论。

## 15. 与另外 11 个模型比较时看什么

比较时先看是否显式使用数据一致性，再看先验类型、跨阶段记忆、响应条件方式和辅助监督。参数量大或阶段多都不能单独推出效果更好，必须使用相同数据划分、标定 release、损失和测试设置。

## 16. 文献和科研结论边界

可以准确表述当前代码包含哪些模块、怎样适配固定芯片，以及输入输出约定。不能仅凭结构图声称复现论文全部训练设置，也不能仅凭运行检查声称模型收敛或优于其他模型。

当前源码 SHA-256：`7067de4d6c2c7ab2efc23f282dcf94f65be14019d495c524852edaff20fda55a`。

> 本章按真实 `forward()` 顺序阅读：先看总流程，再看每个模块的文字、公式、尺寸和紧跟其后的图。公共物理、七项损失、正式指标和排名公式统一写在 [主 README](../../README.md) 中。

## 逐模块讲透

先不要背模块缩写。每张模块卡都沿同一条因果链阅读：**谁创建 -> 输入从哪里来 -> 内部逐步做什么 -> 输出到哪里 -> 梯度怎样返回 -> checkpoint 保存什么**。

### 1. BoundedResponseCorrection：不确定度约束的阶段响应修正

#### 身份与来源

- **它是什么**：不确定度约束的阶段响应修正。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：本项目新增候选组件。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`self.response_corrections[t]` 每阶段独立。
- **源码锚点**：`cpg_rdluf.py::BoundedResponseCorrection.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：cube、Y、固定 Phi_cal 与 calibration uncertainty。

1. 卷积预测无界 correction。
2. tanh 压到[-1,1]。
3. 乘不确定度形成允许修正。
4. 加到固定响应并投影到物理上下界。

#### 输出、去向与数值约束

- **输出**：阶段响应 `[B,121,H,W]` 与 correction regularizer。
- **输出去向**：阶段响应送入 RDLGD；正则经 diagnostics 进入总损失乘0.01。
- **范围与极端值**：不确定度为0的位置不能修改；固定响应永不被覆盖。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：重建损失和 correction regularizer 都可回传。
- **运行时结果和 checkpoint**：保存 `response_corrections.t.*`；阶段响应本身不保存。
- **训练/推理差异**：推理仍修正响应，但不计算反向；训练读取正则。

#### 初学者最容易误解的地方

这是第二种响应，不是固定响应，也不是 RDLGD 内部 learned_operator。

#### 人工数值例子

不确定度为0.02、tanh输出0.5时，最大加性修正为0.01。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 2：受限响应修正

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/05_CPG-RDLUF-Cal-Full_2_受限响应修正.png]]

先按图中编号读 `受限响应修正`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 图 3：三种响应身份

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/05_CPG-RDLUF-Cal-Full_3_三种响应身份.png]]

先按图中编号读 `三种响应身份`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 2. RDLGD：阶段内进一步响应估计和数据步

#### 身份与来源

- **它是什么**：阶段内进一步响应估计和数据步。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：沿用 RDLUF 母体。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`self.gradient_steps[t]` 每阶段独立。
- **源码锚点**：`cpg_rdluf.py::RDLGD.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：cube、Y 与已经受不确定度约束的阶段响应。

1. 再预测相对正负5%的内部响应残差。
2. 得到 learned_operator。
3. 计算 Lipschitz 上界并调用 `imaging_physics.py::bounded_step` 得到受限 step。
4. 用普通测量残差执行梯度更新。

#### 输出、去向与数值约束

- **输出**：新 cube 与 learned_operator。
- **输出去向**：cube 进入 MixS2；learned_operator 不进入图支路。
- **范围与极端值**：不存在额外 `lambda_d D(X)` 项。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失经数据步回传。
- **运行时结果和 checkpoint**：保存 RDLGD 参数，运行时算子不保存。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

三种响应必须逐层命名，不能统称 Phi。

#### 人工数值例子

阶段响应是 RDLGD 的输入，learned_operator 是它的内部输出。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 4：RDLGD内部算子

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/05_CPG-RDLUF-Cal-Full_4_RDLGD内部算子.png]]

先按图中编号读 `RDLGD内部算子`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 3. MixS2Block：空间与光谱混合块

#### 身份与来源

- **它是什么**：空间与光谱混合块。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：RDLUF 的 MixS2 先验组件。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每个 CPG-RDLUF 阶段的 `MixS2UNetPrior` 内独立创建；第 0 阶段历史交互参数不参与梯度更新。
- **源码锚点**：`cpg_rdluf.py::MixS2Block.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：特征 `[B,C,h,w]`。

1. 空间 Inception 用多核 depthwise 分支得到空间交互。
2. Q/K 沿空间维归一化。
3. 可训练 temperature 乘光谱 logits。
4. 光谱输出与空间交互融合。
5. FFN 与残差更新。

#### 输出、去向与数值约束

- **输出**：同形状特征。
- **输出去向**：继续 U-Net 编码或解码。
- **范围与极端值**：temperature 无显式正约束；数值增大通常让 softmax 更尖。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：梯度回到 temperature 和空间/光谱卷积。
- **运行时结果和 checkpoint**：保存 `priors.t.*.spectral.temperature` 等。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

temperature 在代码中乘 logits，数学效果更像逆温度。

#### 人工数值例子

logits `[1,0]` 乘 2 后 softmax 从约 `[0.731,0.269]` 变为 `[0.881,0.119]`。 **这个例子只用于理解计算，不是训练后模型输出。**

### 4. MixS2StageInteraction：五尺度跨阶段交互

#### 身份与来源

- **它是什么**：五尺度跨阶段交互。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：RDLUF 的 stage interaction。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每个 CPG-RDLUF 阶段的 `MixS2UNetPrior` 内独立创建；第 0 阶段历史交互参数不参与梯度更新。
- **源码锚点**：`cpg_rdluf.py::MixS2StageInteraction.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：当前尺度特征、上一阶段同尺度 encoder 与 decoder 特征。

1. 在 H、H/2、H/4、H/2、H 五个位置分别执行同类交互。
2. `phi` 深度卷积变换上一 encoder。
3. `gamma` 深度卷积变换上一 decoder。
4. 与当前特征融合。

#### 输出、去向与数值约束

- **输出**：注入历史后的同尺度特征。
- **输出去向**：送入当前阶段 MixS2。
- **范围与极端值**：历史只来自上一阶段五个对应位置，不形成回到第一阶段的循环。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：第2阶段起由最终损失反传；第1阶段无历史，所以相关参数不参与梯度更新。
- **运行时结果和 checkpoint**：保存 `priors.t.interactions.*.phi/gamma.*`。
- **训练/推理差异**：推理同样使用历史。

#### 初学者最容易误解的地方

`phi` 不是物理响应，`gamma` 也不是统一损失权重。

#### 人工数值例子

五个位置对应 H、H/2、H/4、H/2、H。 **这个例子只用于理解计算，不是训练后模型输出。**

### 5. LocalPhaseGraph：K16局部相位图

#### 身份与来源

- **它是什么**：K16局部相位图。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：本项目新增候选图支路。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每阶段图模块独立。
- **源码锚点**：`cpg_rdluf.py::LocalPhaseGraph.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：学习特征与固定 Phi_cal；节点对应4x4 K16的16个物理相位。

1. 按相位聚合节点特征。
2. 用固定响应的相似度选 top_k=4。
3. 边集合对称化。
4. 邻接矩阵逐行归一化。
5. 只执行一次 adjacency @ node_features，再散回空间。

#### 输出、去向与数值约束

- **输出**：图增强特征。
- **输出去向**：与 MixS2 特征融合后产生阶段输出。
- **范围与极端值**：top_k=4 是固定常数；不是对称度归一化，也不是L层消息传递。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：重建损失回到图投影权重；邻接构图依据固定输入响应。
- **运行时结果和 checkpoint**：保存图投影参数；邻接矩阵不单独保存。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

16节点不是121波段，图支路也不读漂移后的响应。

#### 人工数值例子

每个节点只保留4个最相似邻居，随后对称化可能增加实际非零边。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 5：十六相位图与一次消息传递

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/05_CPG-RDLUF-Cal-Full_5_十六相位图与一次消息传递.png]]

先按图中编号读 `十六相位图与一次消息传递`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 图 6：MixS2五尺度历史

前文已经解释五尺度交互如何产生历史特征；这张图把上一阶段的五个对应位置怎样进入当前先验画出来。它仍然是跨阶段点划线，不是把阶段首尾连接成循环。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/05_CPG-RDLUF-Cal-Full_6_MixS2五尺度历史.png]]

先按图中编号读 `MixS2五尺度历史`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 训练损失如何读取本模型输出

最终重建张量由 `ReconstructionOutput.reconstruction` 交给 `objectives.py::normalized_core_loss`，计算公共七项归一化损失。

`stage_outputs` 与 `diagnostics` 是否增加专用损失，必须以 `training.py::total_loss` 对 `CPG-RDLUF-Cal-Full` 的实际分支为准。
### 图 7：正则损失与checkpoint

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/05_CPG-RDLUF-Cal-Full_7_正则损失与checkpoint.png]]

先按图中编号读 `正则损失与checkpoint`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 本章完成后的自检

1. 能否不用模块名本身解释每个模块的职责？
2. 能否说出输入、每个关键中间张量和输出的形状？
3. 能否指出运行时量与 `state_dict` 参数的区别？
4. 能否沿最终损失反向说出梯度路径？
5. 能否指出训练和推理是否存在不同分支？

文档、技术图与代码一致，只能证明当前说明对象明确；不能证明训练已经完成、模型已经收敛或科研结论成立。
