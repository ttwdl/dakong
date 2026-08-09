> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，不改变模型源码、训练、损失和 checkpoint 参数键。人工数字只用于理解公式，不是训练后结果。
# SRNet-Cal-Full：逐代码教材当前版

[返回公共基础](../../README.md) | [公共损失与指标](../../README.md)

本章稳定源码锚点：`srnet.py::FullSRNet.forward`、`srnet.py::SRNetSpectralAttention.forward`。

## 1. 这个模型究竟想解决什么

SRNet 是一次前向通过的编码器—解码器，不是多阶段展开网络。它一方面从原始 Y 和固定响应计算物理初值，另一方面把 Y 与 Phi_cal 分别编码后送入学习分支；学习分支最后预测一个 121 波段残差，加到物理初值上。

反射扩边只用于学习分支，以便三次下采样和上采样能够整齐对齐。物理初值始终使用未扩边的原始输入。光谱注意力会把空间维展平，再建立分头通道关系，不是给每一个像素单独建立一套 121×121 注意力。

当前模型是一次前向编码—解码，不使用展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

物理初值像一张有正确大体亮度但细节粗糙的底稿。SRNet 的双输入编码器学习测量纹理和响应条件，解码器预测需要补上的细节，最后只把这一残差加到底稿上。

这个例子只帮助理解数据流，不是实验结果，也不能代替真实训练指标。

### 直觉示意图

这张图只帮助建立模型的白话直觉，不表示真实张量、参数、注意力热图或训练结果。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/07_SRNet-Cal-Full_0_小白直觉.png]]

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

论文结构适配。保留 SRNet 式编码解码与光谱注意力；输入约定改为测量加固定逐像素响应。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`srnet.py`。
- 主类：`srnet.py::FullSRNet`。
- 文件内主要类：`SpectralAttention`, `SRNetChannelLayerNorm`, `SRNetSpectralAttention`, `SRNetFeedForward`, `SRNetSAMBlock`, `FullSRNet`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `SpectralAttention` | 是 | `self, x: Tensor` | `k`, `q`, `scale`, `v` |
| `SRNetChannelLayerNorm` | 是 | `self, feature: Tensor` | `norm` |
| `SRNetSpectralAttention` | 是 | `self, feature: Tensor` | `heads`, `k`, `k_depthwise`, `output`, `q`, `q_depthwise`, `temperature`, `v`, `v_depthwise` |
| `SRNetFeedForward` | 是 | `self, feature: Tensor` | `branches`, `output` |
| `SRNetSAMBlock` | 是 | `self, feature: Tensor` | `ffn`, `norm_attention`, `norm_ffn`, `spectral_attention` |
| `FullSRNet` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `bottleneck`, `decoder_fusions`, `decoder_upsamples`, `decoders`, `deep_stage`, `encoder_downsamples`, `encoders`, `final_upsample`, `initial_downsample`, `input_fusion`, `measu... |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. 原始 Y
2. 原始 Phi_cal
3. physical_initial：未扩边 X0
4. 学习分支反射扩边
5. Y encoder
6. Phi encoder
7. 三层融合编码
8. 三层注意力解码
9. 预测残差
10. 裁回原尺寸并 + X0

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

### 图 1：总流程

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/07_SRNet-Cal-Full_1_总流程.png]]

先按图中编号读 `总流程`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 11. 数据一致性与模型先验怎样分工

SRNet 没有逐阶段物理数据步。物理初值只在原始、未 padding 的 $Y$ 和 $\Phi_{\mathrm{cal}}$ 上计算：

$$
X_0=\operatorname{physical\_initial}(Y,\Phi_{\mathrm{cal}}).
$$

学习分支分别编码经过反射扩边的 measurement 和 response，再做多尺度光谱注意力：

$$
F
=
\operatorname{SRNet}
\left(
\operatorname{pad}(Y),
\operatorname{pad}(\Phi_{\mathrm{cal}})
\right).
$$

裁回原始尺寸后，输出卷积只预测残差：

$$
\widehat X=X_0+\operatorname{Crop}(\operatorname{OutputConv}(F)).
$$

公共 measurement loss 会在模型外部重新投影 $\widehat X$，但这不等于 SRNet `forward()` 内部存在数据一致性循环。

## 12. 当前代码关键事实

### 直觉与小例子

SRNet 有两条不同用途的路线：学习路线直接编码 $Y$ 和 $\Phi_{\mathrm{cal}}$，物理路线只计算 $X_0$，最后把学习路线预测的修正量加到 $X_0$ 上。

例如输入是 $128\times128$，学习路线先降到 $64\times64$，再经过三个编码尺度到 $8\times8$ 的 256 通道瓶颈；随后对称恢复到原尺寸。物理初值不跟着这条 U 形路线下采样，它一直保留为最终残差基线。

### 来源和当前项目边界

当前结构依据 HyperspecI 中 SRNet 的多尺度光谱注意力思想进行适配。相关成像工作见 *A bioinspired and biocompatible ultraviolet-to-visible spectral imaging system*，[Nature DOI: 10.1038/s41586-024-08109-1](https://doi.org/10.1038/s41586-024-08109-1)。当前代码把输入和输出约定改成固定 K16 芯片的逐像素宽带测量，不应写成论文相机或官方仓库的逐行复现。

### 从哪里开始读源码

- 源码：[srnet.py](../../01_代码/decoder_v3/models/srnet.py)
- 建议顺序：`SRNetSpectralAttention.forward` → `SRNetSAMBlock.forward` → `FullSRNet.__init__` → `FullSRNet.forward`。
- `measurement_embedding` 和 `response_embedding` 是两套独立卷积，分别执行 $1\to32$ 和 $121\to32$。
- 三个 encoder、一个 bottleneck、三个 decoder 都是独立模块，没有跨尺度共享参数。
- 参数量：1,915,311；状态项：139；它不是展开模型，因此阶段数记为 0。

### `forward()` 的真实顺序

```python
检查 Y、Phi_cal 和 metadata
记录原始 H、W
只为学习分支把 Y、Phi_cal 反射补边到 16 的倍数
initial = physical_initial(原始 Y, 原始 Phi_cal)
feature = concat(Conv(Y_work), Conv(Phi_work)) -> 64 -> 32
保存 full_resolution_residual
先下采样一次
依次执行 3 个 encoder，并保存 3 个 skip
进入 256 通道 bottleneck
依次上采样、拼接同尺度 skip、融合并执行 3 个 decoder
最后上采样，并加 full_resolution_residual
输出 121 通道 residual_cube，再裁回原始 H、W
cube = initial + residual_cube
```

学习分支可写为

$$
R_{\theta}=f_{\theta}\!\left(\operatorname{Pad}(Y),
\operatorname{Pad}(\Phi_{\mathrm{cal}})\right),
$$

$$
\widehat X=X_0+\operatorname{Crop}(R_{\theta},H,W).
$$

补边不会改变 $X_0$ 的物理计算，因为 `physical_initial()` 读取的是原始、未补边的输入。

### 光谱注意力到底在什么维度计算

`SRNetSpectralAttention` 先用 $1\times1$ 卷积和逐通道 $3\times3$ 卷积产生 Q、K、V，再拆成多个 head。Q、K 沿空间长度 $HW$ 归一化，得到的是每个 head 内的通道关系矩阵，不是 $HW\times HW$ 的全局空间注意力：

$$
M_h=\operatorname{softmax}\!\left(
\tau_h\,\overline Q_h\overline K_h^{\mathsf T}
\right).
$$

每个 `SRNetSAMBlock` 的顺序是

$$
F'=F+\operatorname{SA}(\operatorname{LN}(F)),
$$

$$
F''=F'+\operatorname{FFN}(\operatorname{LN}(F')).
$$

这里的 LayerNorm 在每一个空间像素位置上沿通道维执行。

### 一般尺寸和 `128×128` 例子

| 位置 | 一般尺寸 | 128 块实例 |
|---|---|---|
| 双输入嵌入后融合 | `[B,32,H,W]` | `[B,32,128,128]` |
| 初始下采样后 | `[B,32,H/2,W/2]` | `[B,32,64,64]` |
| encoder 0 | `[B,32,H/2,W/2]` | `[B,32,64,64]` |
| encoder 1 | `[B,64,H/4,W/4]` | `[B,64,32,32]` |
| encoder 2 | `[B,128,H/8,W/8]` | `[B,128,16,16]` |
| bottleneck | `[B,256,H/16,W/16]` | `[B,256,8,8]` |
| 三次 decoder | 128、64、32 通道 | 16、32、64 像素 |
| 最终上采样 | `[B,32,H,W]` | `[B,32,128,128]` |
| 最终输出 | `[B,121,H,W]` | `[B,121,128,128]` |

### 输出、训练和数据流边界

SRNet 没有 `stage_outputs`，`diagnostics` 只记录双输入、编码解码级数和最终残差融合等结构事实。训练和推理走同一条主链；训练模式只影响 PyTorch 的常规模块状态，本模型没有专门的训练分支。

学习分支直接编码 $Y$ 和 $\Phi_{\mathrm{cal}}$；$X_0$ 不进入带 padding 的学习编码器，只在末尾作为最终残差基线。

SRNet 与其他模型的主要区别是：它既不是显式 9 阶段展开，也不使用 FiLM、图传播或扩散。修改嵌入层、宽度、head 数、模块属性名或上下采样层都会改变 checkpoint 参数键或形状。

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

当前源码 SHA-256：`8f3b30fda5ea9b30eeda63c27a7516b66b18ad07fcd370117ec7f465fec7683f`。

> 本章按真实 `forward()` 顺序阅读：先看总流程，再看每个模块的文字、公式、尺寸和紧跟其后的图。公共物理、七项损失、正式指标和排名公式统一写在 [主 README](../../README.md) 中。

## 逐模块讲透

先不要背模块缩写。每张模块卡都沿同一条因果链阅读：**谁创建 -> 输入从哪里来 -> 内部逐步做什么 -> 输出到哪里 -> 梯度怎样返回 -> checkpoint 保存什么**。

### 1. 双输入编码器：测量流与响应流编码

#### 身份与来源

- **它是什么**：测量流与响应流编码。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：SRNet 当前工程适配主干。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`measurement_embed` 与 `response_embed` 分开注册。
- **源码锚点**：`srnet.py::FullSRNet.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：反射扩边后的 Y `[B,1,h,w]` 与 Phi `[B,121,h,w]`。

1. Y经卷积1->32。
2. Phi经卷积121->32。
3. 拼接成64通道。
4. 融合卷积压回32。
5. 继续多尺度编码。

#### 输出、去向与数值约束

- **输出**：融合特征。
- **输出去向**：进入活动 SAMBlock 编码器。
- **范围与极端值**：padding 只作用学习分支；物理初值读原始未扩边输入。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：最终公共损失经残差分支回传。
- **运行时结果和 checkpoint**：保存两条 embed 与融合卷积参数。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

Y不会生成Phi；它们是两个独立输入。

#### 人工数值例子

两个32通道流拼接后是64通道，而不是153个物理通道。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 2：测量响应双编码

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/07_SRNet-Cal-Full_2_测量响应双编码.png]]

先按图中编号读 `测量响应双编码`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 2. SRNetSpectralAttention：活动光谱注意力

#### 身份与来源

- **它是什么**：活动光谱注意力。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：SRNet 当前主链真正实例化的注意力类。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：各尺度 SAMBlock 内创建，head数随尺度。
- **源码锚点**：`srnet.py::SRNetSpectralAttention.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：归一化后的特征 `[B,C,h,w]`。

1. 1x1和depthwise卷积产生Q/K/V。
2. Q/K沿空间维归一化，V不归一化。
3. 计算通道关系 logits。
4. 乘可训练 temperature 后 softmax。
5. 聚合V并输出投影。

#### 输出、去向与数值约束

- **输出**：同形状特征。
- **输出去向**：残差加入 SAMBlock，再进FFN。
- **范围与极端值**：temperature 无显式正约束。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失回到Q/K/V和temperature。
- **运行时结果和 checkpoint**：保存活动 block 下的 attention 参数。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

文件顶部 `SpectralAttention` 类虽存在，但 FullSRNet 未实例化，不能拿它解释主链。

#### 人工数值例子

temperature增大通常让注意力更尖锐。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 3：活动光谱注意力

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/07_SRNet-Cal-Full_3_活动光谱注意力.png]]

先按图中编号读 `活动光谱注意力`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 3. 物理残差基线：学习残差加物理初值

#### 身份与来源

- **它是什么**：学习残差加物理初值。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：通用残差工程设计。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：在 `FullSRNet.forward` 末尾完成。
- **源码锚点**：`srnet.py::FullSRNet.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：原始Y/Phi算得 X0；学习分支输出 residual_cube。

1. 分别计算X0与学习残差。
2. 裁回原始H,W。
3. 逐元素相加。

#### 输出、去向与数值约束

- **输出**：`X_hat=X0+residual_cube`。
- **输出去向**：进入 ReconstructionOutput 与公共七项损失。
- **范围与极端值**：本模型没有HQS alpha/beta或逐阶段数据更新。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：梯度只更新学习分支；X0由输入算子确定。
- **运行时结果和 checkpoint**：X0不保存，网络卷积参数保存。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

物理初值不是学习编码器的中间层。

#### 人工数值例子

若X0某值1.2、残差-0.1，输出为1.1。 **这个例子只用于理解计算，不是训练后模型输出。**

## 源码中存在，但当前主链未调用

- srnet.py::SpectralAttention：源码中存在，但 FullSRNet.__init__ 没有实例化。

### 图 4：多尺度解码与物理残差

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/07_SRNet-Cal-Full_4_多尺度解码与物理残差.png]]

先按图中编号读 `多尺度解码与物理残差`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 训练损失如何读取本模型输出

最终重建张量由 `ReconstructionOutput.reconstruction` 交给 `objectives.py::normalized_core_loss`，计算公共七项归一化损失。

`stage_outputs` 与 `diagnostics` 是否增加专用损失，必须以 `training.py::total_loss` 对 `SRNet-Cal-Full` 的实际分支为准。
### 图 5：活动非活动类与checkpoint

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/07_SRNet-Cal-Full_5_活动非活动类与checkpoint.png]]

先按图中编号读 `活动非活动类与checkpoint`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 本章完成后的自检

1. 能否不用模块名本身解释每个模块的职责？
2. 能否说出输入、每个关键中间张量和输出的形状？
3. 能否指出运行时量与 `state_dict` 参数的区别？
4. 能否沿最终损失反向说出梯度路径？
5. 能否指出训练和推理是否存在不同分支？

文档、技术图与代码一致，只能证明当前说明对象明确；不能证明训练已经完成、模型已经收敛或科研结论成立。
