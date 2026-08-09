> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，不改变模型源码、训练、损失和 checkpoint 参数键。人工数字只用于理解公式，不是训练后结果。
# DAUHST-SA-Latent-Full：逐代码教材当前版

[返回公共基础](../../README.md) | [公共损失与指标](../../README.md)

本章源码锚点：`dauhst_sa_latent.py::FullDAUHSTSALatent.forward`、`dauhst_sa_latent.py::LatentAttentionPrior.forward`、`imaging_physics.py::hqs_data_update`。

## 1. 这个模型究竟想解决什么

SA-Latent 在完整 DAUHST 的每个阶段后再增加一次 64 通道关系注意力。每阶段仍先完成 HQS 数据更新和完整 HST 先验，然后把 121 波段结果投影到 64 维学习特征空间，建立通道关系，再投影回 121 波段。

64 个 latent channel 是网络学习出的特征基，不对应 64 个真实波长，也不是 LADE-DUN 的扩散潜变量。这个区分决定了图中不能把 64 通道标成传感器波段。

当前模型是9 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

HST 已经完成空间与多尺度光谱整理，latent 注意力再把 121 波段压到 64 个抽象特征中寻找关系。它更像在另一套坐标系中重新组合信息，然后把修正结果送回真实 121 波段空间。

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

本项目新增候选。继承当前 DAUHST，并增加 64 通道适配器和关系注意力；不能写成已有论文模型。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`dauhst_sa_latent.py`。
- 主类：`dauhst_sa_latent.py::FullDAUHSTSALatent`。
- 文件内主要类：`HSTHybridAttention`, `HSTFeedForward`, `HalfShuffleTransformerBlock`, `HSTPrior`, `ResidualBottleneck`, `SpectralAttention`, `HyPaNet`, `FullDAUHST`, `HSTWithAttention`, `LatentAttentionPrior`, `FullDAUHSTSALatent`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `HSTHybridAttention` | 是 | `self, feature: Tensor` | `head_dim`, `heads`, `key_value`, `local_heads`, `nonlocal_heads`, `output`, `query`, `scale`, `window_size` |
| `HSTFeedForward` | 是 | `self, feature: Tensor` | `net` |
| `HalfShuffleTransformerBlock` | 是 | `self, feature: Tensor` | `attention`, `ffn`, `has_local_msa`, `has_nonlocal_msa`, `norm_attention`, `norm_ffn` |
| `HSTPrior` | 是 | `self, cube: Tensor, conditioning: Tensor | None=None` | `bottleneck`, `decoder0`, `decoder1`, `down0`, `down1`, `encoder0`, `encoder1`, `fuse0`, `fuse1`, `input`, `num_blocks`, `output`, `scales`, `up0`, `up1` |
| `ResidualBottleneck` | 是 | `self, x: Tensor` | `body` |
| `SpectralAttention` | 是 | `self, x: Tensor` | `k`, `q`, `scale`, `v` |
| `HyPaNet` | 是 | `self, measurement: Tensor, response: Tensor` | `net`, `stages` |
| `FullDAUHST` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `hypanet`, `priors`, `stages` |
| `HSTWithAttention` | 是 | `self, cube: Tensor, conditioning: Tensor | None=None` | `attention`, `hst` |
| `LatentAttentionPrior` | 是 | `self, cube: Tensor` | `attention`, `blocks`, `input`, `output` |
| `FullDAUHSTSALatent` | 是 | 无 | 无注册属性 |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. physical_initial X0
4. HyPaNet alpha/beta
5. 阶段 t HQS
6. 完整 HSTPrior[t]
7. 121 -> 64 适配器
8. 64 ch 关系注意力
9. 64 -> 121
10. Xt / 9 stage_outputs

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

### 图 1：总流程

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/11_DAUHST-SA-Latent-Full_1_总流程.png]]

先按图中编号读 `总流程`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 11. 数据一致性与模型先验怎样分工

本模型保留完整 DAUHST HQS 数据步：

$$
U_t
=
X_{t-1}+
A_{\Phi_{\mathrm{cal}}}^{\mathsf T}
\left[
\frac{
Y-A_{\Phi_{\mathrm{cal}}}(X_{t-1})
}{
\alpha_t+A_{\Phi_{\mathrm{cal}}}A_{\Phi_{\mathrm{cal}}}^{\mathsf T}
}
\right].
$$

学习先验严格按“HST 在前、64 通道 latent attention 在后”的顺序执行：

$$
H_t=\operatorname{HST}_t(U_t,\beta_t),
$$

$$
X_t
=
H_t+
\operatorname{AdapterOut}_t
\left(
\operatorname{LatentAttention}_t
(\operatorname{AdapterIn}_t(H_t))
\right).
$$

64 个 latent channel 是学习特征，不是 64 个物理波长。

## 12. 当前代码关键事实

### 直觉与小例子

它保留完整九阶段 DAUHST，在每个阶段的完整 HST 后追加一个 64 通道学习适配器，再把适配器结果加回 HST 输出。

“64 通道 latent”只表示网络内部把 121 波段暂时投影成 64 个学习特征基。它们不是 64 个物理波长，也不是 LADE-DUN 的扩散 token。

### 模型来源边界

DAUHST 母体来自 NeurIPS 2022 的 DAUHST；`LatentAttentionPrior` 是本项目新增候选。不存在一篇名为 “DAUHST-SA-Latent” 的既有论文，因此可以说“基于 DAUHST 的项目候选”，不能说“复现了某篇 SA-Latent 论文”。

### 构造和参数共享

- 源码：[dauhst_sa_latent.py](../../01_代码/decoder_v3/models/dauhst_sa_latent.py)
- 阅读顺序：`HSTPrior` → `LatentAttentionPrior` → `HSTWithAttention.forward` → `FullDAUHST.forward`。
- 只有一份 `HyPaNet`，由九阶段共享。
- `self.priors` 中有 9 个独立 `HSTWithAttention`。
- 每个阶段拥有自己的一套完整 HST 和 64 通道 adapter，阶段间不共享。
- 参数量：12,323,229；状态项：764；阶段数：9。

### 每个阶段的准确顺序

```python
updated_t = hqs_data_update(X_(t-1), Y, Phi_cal, alpha_t)
condition_t = 把 beta_t 扩成 [B,1,H,W]
hst_t = HSTPrior[t](updated_t, condition_t)
latent_t = Conv1x1_121_to_64(hst_t)
latent_t = 64通道关系注意力(latent_t)
latent_t = 两个ResidualBottleneck(latent_t)
delta_t = Conv1x1_64_to_121(latent_t)
X_t = hst_t + delta_t
```

所以流程严格是

$$
X_{t-1}
\xrightarrow{\mathrm{HQS}}
Z_t
\xrightarrow{\mathrm{HST}_t}
H_t
\xrightarrow{\mathrm{Adapter}_t}
X_t.
$$

不是先 adapter 再 HST，也不是用 adapter 替换 HST。

### 64 通道关系注意力

设投影特征为 $L_t\in\mathbb{R}^{B\times64\times H\times W}$，Q、K、V 都从它产生并展平空间。Q、K 沿空间维归一化，得到 $64\times64$ 的通道关系：

$$
M_t=\operatorname{softmax}\!\left(
\overline Q_t\overline K_t^{\mathsf T}s
\right),
$$

$$
X_t=H_t+W_o\!\left(
\operatorname{RB}_2(\operatorname{RB}_1(L_t+M_tV_t))
\right).
$$

这里的“latent”是普通二维特征图 `[B,64,H,W]`，不会执行扩散加噪或反向采样。

### 尺寸和输出

| 位置 | 一般尺寸 | 128 块实例 |
|---|---|---|
| HQS 输出 | `[B,121,H,W]` | `[B,121,128,128]` |
| 完整 HST 输出 | `[B,121,H,W]` | `[B,121,128,128]` |
| latent 投影 | `[B,64,H,W]` | `[B,64,128,128]` |
| 通道注意力矩阵 | `[B,64,64]` | `[B,64,64]` |
| 阶段输出 | `[B,121,H,W]` | `[B,121,128,128]` |

`stage_outputs` 有 9 项；当前统一训练损失对最终 `cube` 计算核心损失，并不会因为列表存在就自动给这 9 项全部添加中间监督。`diagnostics` 记录阶段数、HQS 和 HyPaNet 输出类型。

### 当前阶段编号与修改边界

$X_0$ 进入第 1 阶段，第 $t$ 阶段输出 $X_t$，直到 $X_9$。每一阶段的固定顺序都是 HQS → 完整 HST → 64 通道 adapter。64 通道是学习特征，不是物理波段或扩散变量。修改 adapter 通道数、残差块数、阶段属性名或 HST 结构都会改变 checkpoint。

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

当前源码 SHA-256：`50dea3f7e2a22cfe01fe3b2a801fdf7da66b6ae762200df546d753203fe0164b`。

> 本章按真实 `forward()` 顺序阅读：先看总流程，再看每个模块的文字、公式、尺寸和紧跟其后的图。公共物理、七项损失、正式指标和排名公式统一写在 [主 README](../../README.md) 中。

## 逐模块讲透

先不要背模块缩写。每张模块卡都沿同一条因果链阅读：**谁创建 -> 输入从哪里来 -> 内部逐步做什么 -> 输出到哪里 -> 梯度怎样返回 -> checkpoint 保存什么**。

### 1. HyPaNet：样本自适应超参数预测网络

#### 身份与来源

- **它是什么**：样本自适应超参数预测网络。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：DAUHST 论文结构中的超参数估计思想；当前项目把输入换成固定 K16 测量与标定响应摘要。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：主模型 `self.hypanet` 一份，9阶段共享。
- **源码锚点**：`dauhst_sa_latent.py::HyPaNet.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：`measurement` 为 `[B,1,H,W]`；`response.mean(dim=1, keepdim=True)` 为 `[B,1,H,W]`；二者拼成 `[B,2,H,W]`。

1. `Conv 1x1, 2->64 + ReLU` 得 `[B,64,H,W]`。
2. `Conv 3x3, stride=2, 64->64 + ReLU` 得 `[B,64,ceil(H/2),ceil(W/2)]`。
3. `AdaptiveAvgPool2d(1)` 得 `[B,64,1,1]`。
4. `Conv 1x1, 64->64 + ReLU` 保持 `[B,64,1,1]`。
5. 末层 `Conv 1x1, 64->2T + Softplus`，展平并加 `1e-6`，再拆成两组 `[B,T]`。

#### 输出、去向与数值约束

- **输出**：第一组是每阶段 `alpha`，第二组是每阶段 `beta`；它们是当前样本的运行时预测值。
- **输出去向**：`alpha_t` 进入 HQS 分母；`beta_t` 扩成 `[B,1,H,W]` 后条件化阶段先验。完整 121 通道响应仍进入物理初值和 HQS。
- **范围与极端值**：Softplus 加 `1e-6` 使两组值严格为正；没有上界。响应均值只是预测摘要，不会替代完整响应。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失可沿 HQS 路径回到 `alpha_t`，也可沿先验条件路径回到 `beta_t`，两条路径最终都更新 `hypanet.*`。
- **运行时结果和 checkpoint**：运行时 `alpha/beta` 不写入 `state_dict`；保存的是 `hypanet.net.*` 的卷积权重与偏置。
- **训练/推理差异**：训练和推理都执行相同预测路径；训练多一步反向传播与参数更新。

#### 初学者最容易误解的地方

不要把 HyPaNet 当成 HST、物理算子、噪声估计器或标定响应生成器。

#### 人工数值例子

若 `T=9`，末层输出 18 个数。假设某像素的残差反投影为 2、法向项为 1，`alpha=0.1` 时修正约 `2/1.1=1.818`，`alpha=10` 时约 `2/11=0.182`。这是人工例子，不是训练后结果。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 2：HyPaNet逐层

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/11_DAUHST-SA-Latent-Full_2_HyPaNet逐层.png]]

先按图中编号读 `HyPaNet逐层`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 2. HSTPrior：三尺度重建先验

#### 身份与来源

- **它是什么**：三尺度重建先验。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：DAUHST 的 HST U-Net 先验。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每个阶段的 `HSTWithAttention.hst` 各自创建一份，阶段之间不共享参数。
- **源码锚点**：`dauhst_sa_latent.py::HSTPrior.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：`updated [B,121,H,W]` 与 `beta_map [B,1,H,W]` 拼成 122 通道。

1. 反射补齐到 4 的倍数。
2. 输入卷积 122->48。
3. 编码 48@H、96@H/2、192@H/4。
4. 两次转置卷积上采样并分别拼接 e1、e0。
5. 输出卷积 48->121，加到 padded cube 后裁回 HxW。

#### 输出、去向与数值约束

- **输出**：阶段重建 `X_t [B,121,H,W]`。
- **输出去向**：加入 `stage_outputs`，并作为下一阶段 cube。
- **范围与极端值**：两条跳连的空间尺寸必须严格相同；只在末尾裁剪。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失经当前与后续阶段回到 `priors.t.*`。
- **运行时结果和 checkpoint**：保存 `priors.t.input/encoder/down/bottleneck/up/fuse/decoder/output.*`。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

48/96/192 是特征通道，不是波段数量。

#### 人工数值例子

128 输入经过 128、64、32、64、128 五个位置。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 3：完整HST母体

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/11_DAUHST-SA-Latent-Full_3_完整HST母体.png]]

先按图中编号读 `完整HST母体`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 3. HSTWithAttention：HST后追加注意力的组合先验

#### 身份与来源

- **它是什么**：HST后追加注意力的组合先验。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：本项目新增候选，保留完整DAUHST母体。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每阶段一个，参数独立。
- **源码锚点**：`dauhst_sa_latent.py::HSTWithAttention.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：HQS结果与beta条件图。

1. 先完整执行HSTPrior。
2. 再把121波段结果送入LatentAttentionPrior。

#### 输出、去向与数值约束

- **输出**：阶段cube。
- **输出去向**：stage_outputs与下一阶段。
- **范围与极端值**：注意力不能替代HST，也不能插到HST之前。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失经过两部分回传。
- **运行时结果和 checkpoint**：保存每阶段hst与attention参数。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

与DAUHST共享结构形式，不共享参数对象。

#### 人工数值例子

阶段顺序固定为HQS->HST->latent attention。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 4：121到64适配器

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/11_DAUHST-SA-Latent-Full_4_121到64适配器.png]]

先按图中编号读 `121到64适配器`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 4. LatentAttentionPrior：64通道潜特征关系注意力

#### 身份与来源

- **它是什么**：64通道潜特征关系注意力。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：本项目新增候选。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每阶段独立adapter与attention。
- **源码锚点**：`dauhst_sa_latent.py::LatentAttentionPrior.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：HST输出 `[B,121,H,W]`。

1. adapter 121->64。
2. 残差瓶颈提取64通道特征。
3. Q/K沿空间维归一化。
4. 可训练scale乘64x64关系logits并softmax。
5. 聚合V后映回121并残差相加。

#### 输出、去向与数值约束

- **输出**：`[B,121,H,W]`。
- **输出去向**：成为阶段输出。
- **范围与极端值**：64是学习通道，不是64个物理波长；scale无显式范围。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失回到adapter、QKV和scale。
- **运行时结果和 checkpoint**：保存 `priors.t.attention.*` 与adapter参数。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

64x64关系矩阵不是121波段关系矩阵。

#### 人工数值例子

每个样本产生64x64运行时关系，矩阵本身不进checkpoint。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 5：64通道关系注意力

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/11_DAUHST-SA-Latent-Full_5_64通道关系注意力.png]]

先按图中编号读 `64通道关系注意力`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 阶段、尺寸和跨阶段关系

前面的模块已经解释单阶段内部计算；这一节只说明阶段之间如何传递结果，不把阶段循环误画成 U-Net 尺度循环。

### 图 6：九阶段尺寸与独立参数

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/11_DAUHST-SA-Latent-Full_6_九阶段尺寸与独立参数.png]]

先按图中编号读 `九阶段尺寸与独立参数`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 训练损失如何读取本模型输出

最终重建张量由 `ReconstructionOutput.reconstruction` 交给 `objectives.py::normalized_core_loss`，计算公共七项归一化损失。

`stage_outputs` 与 `diagnostics` 是否增加专用损失，必须以 `training.py::total_loss` 对 `DAUHST-SA-Latent-Full` 的实际分支为准。
### 图 7：梯度与checkpoint

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/11_DAUHST-SA-Latent-Full_7_梯度与checkpoint.png]]

先按图中编号读 `梯度与checkpoint`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 本章完成后的自检

1. 能否不用模块名本身解释每个模块的职责？
2. 能否说出输入、每个关键中间张量和输出的形状？
3. 能否指出运行时量与 `state_dict` 参数的区别？
4. 能否沿最终损失反向说出梯度路径？
5. 能否指出训练和推理是否存在不同分支？

文档、技术图与代码一致，只能证明当前说明对象明确；不能证明训练已经完成、模型已经收敛或科研结论成立。
