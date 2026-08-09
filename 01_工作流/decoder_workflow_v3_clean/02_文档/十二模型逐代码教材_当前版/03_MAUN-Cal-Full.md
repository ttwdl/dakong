> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，不改变模型源码、训练、损失和 checkpoint 参数键。人工数字只用于理解公式，不是训练后结果。
# MAUN-Cal-Full：逐代码教材当前版

[返回公共基础](../../README.md) | [公共损失与指标](../../README.md)

本章源码锚点：`maun.py::FullMAUN.forward`、`maun.py::HyPaNet.forward`、`maun.py::CSFormerPrior.forward`、`imaging_physics.py::hqs_data_update`。

## 1. 这个模型究竟想解决什么

MAUN 在展开重建中加入了类似加速优化的动量。普通阶段只从上一阶段结果出发，MAUN 还观察前后两次结果的差值，再由通道注意力决定哪些变化值得继续沿用。它的目标不是盲目把步子迈大，而是让不同光谱通道拥有不同的动量强度。

每个阶段的 CSFormer 先验使用三种空间尺度，三个尺度始终保持 40 个通道，只把空间分辨率变为 H、H/2、H/4。跨阶段信息通过上一阶段的中间结果进入注意力模块。

当前模型是19 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

如果连续两个阶段都把某个波段的桌面区域向正确亮度方向修正，动量模块可以保留一部分趋势；如果另一个波段出现来回振荡，通道注意力可以压低它的动量。之后仍要通过 HQS 数据更新检查这一预测是否符合测量。

这个例子只帮助理解数据流，不是实验结果，也不能代替真实训练指标。

### 直觉示意图

这张图只帮助建立模型的白话直觉，不表示真实张量、参数、注意力热图或训练结果。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/03_MAUN-Cal-Full_0_小白直觉.png]]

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

论文结构适配。保留多阶段、FISTA 式动量与 CSFormer 先验；固定芯片响应替代原始相机设置。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`maun.py`。
- 主类：`maun.py::FullMAUN`。
- 文件内主要类：`HSTFeedForward`, `CrossStageWindowAttention`, `CSFormerBlock`, `CSFormerPrior`, `ChannelAttentionMomentum`, `HyPaNet`, `FullMAUN`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `HSTFeedForward` | 是 | `self, feature: Tensor` | `net` |
| `CrossStageWindowAttention` | 是 | `self, feature: Tensor, memory: Tensor` | `current_key_value`, `memory_key_value`, `output`, `query`, `scale`, `value_fusion`, `window_size` |
| `CSFormerBlock` | 是 | `self, feature: Tensor, memory: Tensor | None` | `cross_stage_attention`, `ffn`, `norm_current`, `norm_ffn`, `norm_memory` |
| `CSFormerPrior` | 是 | `self, current: Tensor, cross_phase: Tensor` | `coarse`, `cross_input`, `down_cross0`, `down_cross1`, `down_current0`, `down_current1`, `fine`, `fuse0`, `fuse1`, `input`, `middle`, `output`, `scales`, `up0`, `up1` |
| `ChannelAttentionMomentum` | 是 | `self, difference: Tensor` | `attention`, `refine` |
| `HyPaNet` | 是 | `self, measurement: Tensor, response: Tensor` | `net`, `stages` |
| `FullMAUN` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `csformer`, `hypanet`, `momentum`, `stages` |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. physical_initial：X0
4. HyPaNet：两组输出
5. 仅使用 alpha_t
6. 阶段起点：X 或动量预测
7. HQS 数据更新：Ut
8. 独立 CSFormerPrior[t]
9. Xt
10. 18 个独立动量模块

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

### 图 1：总流程

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/03_MAUN-Cal-Full_1_总流程.png]]

先按图中编号读 `总流程`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 11. 数据一致性与模型先验怎样分工

MAUN 把进入第 $t$ 阶段 HQS 的起点记为 $S_t$。HyPaNet 预测的 $\alpha_t>0$ 进入：

$$
U_t
=
S_t+
A_{\Phi_{\mathrm{cal}}}^{\mathsf T}
\left[
\frac{
Y-A_{\Phi_{\mathrm{cal}}}(S_t)
}{
\alpha_t+A_{\Phi_{\mathrm{cal}}}A_{\Phi_{\mathrm{cal}}}^{\mathsf T}
}
\right].
$$

CSFormer 同时读取当前数据更新 $U_t$ 和上一阶段保存的 cross-phase：

$$
X_t=\operatorname{CSFormer}_t(U_t,C_{t-1}).
$$

下一阶段起点不是固定 FISTA 标量，而是通道注意力修正后的阶段差值：

$$
S_{t+1}
=
X_t+
\operatorname{Momentum}_t(X_t-X_{t-1}).
$$

HyPaNet 的第二组 19 个输出在当前 `forward()` 中被丢弃，不能写成 HST 的 $\beta_t$ 条件。

## 12. 当前代码关键事实

### 直觉与小例子

MAUN 一方面把上一阶段的 HQS 结果作为跨阶段参考，另一方面用相邻输出的差值形成动量起点，让后续阶段带着“前进趋势”继续更新。

### 来源和当前实现

来源是 Hu 等人的 *MAUN: Memory-Augmented Deep Unfolding Network for Hyperspectral Image Reconstruction*，IEEE/CAA Journal of Automatica Sinica 2024，[DOI](https://doi.org/10.1109/JAS.2024.124362)。当前项目保留 19 阶段、HQS、CSFormer 和通道注意力动量，替换物理算子。

### 构造和参数归属

- 源码：[maun.py](../../01_代码/decoder_v3/models/maun.py)
- 1 个 `HyPaNet`。
- 19 个独立 `CSFormerPrior`。
- 18 个独立 `ChannelAttentionMomentum`，只连接相邻阶段。
- 参数量：11,283,367；状态项：1,368；阶段数：19。

### `forward()` 逐句解释

```python
cube = physical_initial(Y, Phi_cal)
start = previous_output = cross_phase = cube
alphas, unused = HyPaNet(Y, Phi_cal)
for t in 0..18:
    updated = HQS(start, Y, Phi_cal, alpha_t)
    next_cross_phase = updated
    cube = CSFormerPrior[t](updated, cross_phase)
    if t < 18:
        start = cube + Momentum[t](cube - previous_output)
        previous_output = cube
        cross_phase = next_cross_phase
```

当前 MAUN 的一个容易忽略的事实是：`HyPaNet` 仍按 DAUHST 式接口输出两组正参数，但代码写成 `alphas, _ = ...`，第二组没有参与计算。

动量公式是

$$
S_{t+1}=X_t+M_t(X_t-X_{t-1}).
$$

`cross_phase` 保存的是上一阶段 HQS 后的 `updated`，不是上一阶段最终输出，也不是传感器新测量。

### 三尺度的真实尺寸

当前 `CSFormerPrior` 的三个尺度全部保持 40 通道：

| 位置 | 一般尺寸 | 128 训练块 |
|---|---|---|
| fine | `[B,40,H,W]` | `[B,40,128,128]` |
| middle | `[B,40,H/2,W/2]` | `[B,40,64,64]` |
| coarse | `[B,40,H/4,W/4]` | `[B,40,32,32]` |

`CrossStageWindowAttention` 对当前流和记忆流分别生成 key/value，但共用当前流生成的 query。两个注意力结果拼接后用 $1\times1$ 卷积融合。

### 当前通道与 HyPaNet 边界

`down_current0`、`down_current1`、两条 memory downsample 和两个 transpose convolution 都保持 40 通道，只改变空间尺寸。HyPaNet 虽然产生两组阶段量，但当前 `FullMAUN.forward` 只读取第一组 $\alpha_t$；第二组输出仍保留在模块结构和 checkpoint 参数中。

### 输出和修改警告

返回 19 个 `stage_outputs`。修改 `BASE_CHANNELS`、阶段数、动量模块数量或 `csformer` 属性名称都会让旧 checkpoint 无法严格加载。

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

当前源码 SHA-256：`f72ecdef7c09e7518eda03931dfd6825b4c3e7bce92a401e18d4f58bffe8d9e0`。

> 本章按真实 `forward()` 顺序阅读：先看总流程，再看每个模块的文字、公式、尺寸和紧跟其后的图。公共物理、七项损失、正式指标和排名公式统一写在 [主 README](../../README.md) 中。

## 逐模块讲透

先不要背模块缩写。每张模块卡都沿同一条因果链阅读：**谁创建 -> 输入从哪里来 -> 内部逐步做什么 -> 输出到哪里 -> 梯度怎样返回 -> checkpoint 保存什么**。

### 1. HyPaNet：样本自适应超参数预测网络

#### 身份与来源

- **它是什么**：样本自适应超参数预测网络。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：DAUHST 论文结构中的超参数估计思想；当前项目把输入换成固定 K16 测量与标定响应摘要。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`FullMAUN.self.hypanet` 全 19 阶段共享。
- **源码锚点**：`maun.py::HyPaNet.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：`measurement` 为 `[B,1,H,W]`；`response.mean(dim=1, keepdim=True)` 为 `[B,1,H,W]`；二者拼成 `[B,2,H,W]`。

1. `Conv 1x1, 2->64 + ReLU` 得 `[B,64,H,W]`。
2. `Conv 3x3, stride=2, 64->64 + ReLU` 得 `[B,64,ceil(H/2),ceil(W/2)]`。
3. `AdaptiveAvgPool2d(1)` 得 `[B,64,1,1]`。
4. `Conv 1x1, 64->64 + ReLU` 保持 `[B,64,1,1]`。
5. 末层 `Conv 1x1, 64->2T + Softplus`，展平并加 `1e-6`，再拆成两组 `[B,T]`。

#### 输出、去向与数值约束

- **输出**：输出 19 个 alpha 和 19 个第二组值；当前 forward 只读取 alpha，第二组被丢弃。
- **输出去向**：alpha 进入 HQS；第二组没有运行时去向，但末层对应参数仍在 checkpoint。
- **范围与极端值**：Softplus 加 `1e-6` 使两组值严格为正；没有上界。响应均值只是预测摘要，不会替代完整响应。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失可沿 HQS 路径回到 `alpha_t`，也可沿先验条件路径回到 `beta_t`，两条路径最终都更新 `hypanet.*`。
- **运行时结果和 checkpoint**：运行时 `alpha/beta` 不写入 `state_dict`；保存的是 `hypanet.net.*` 的卷积权重与偏置。
- **训练/推理差异**：训练和推理都执行相同预测路径；训练多一步反向传播与参数更新。

#### 初学者最容易误解的地方

不要因为第二组当前未用就删除末层通道；这会改变 state_dict 形状。

#### 人工数值例子

当 `T=19` 时末层输出 38 个正数，前 19 个作为 alpha，后 19 个当前不进入 forward 后续计算。这是结构计数例子，不是训练后的参数值。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 2：HyPaNet与未使用第二组

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/03_MAUN-Cal-Full_2_HyPaNet与未使用第二组.png]]

先按图中编号读 `HyPaNet与未使用第二组`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 2. ChannelAttentionMomentum：学习式阶段动量

#### 身份与来源

- **它是什么**：学习式阶段动量。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：MAUN 的跨阶段差值修正。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`self.momentum_modules[0..17]`，从第2阶段起使用。
- **源码锚点**：`maun.py::ChannelAttentionMomentum.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：`difference = X_t-X_{t-1}`，形状 `[B,121,H,W]`。

1. 全局池化差值。
2. 通道 MLP/卷积产生权重。
3. 权重调制原差值。

#### 输出、去向与数值约束

- **输出**：动量修正 `[B,121,H,W]`。
- **输出去向**：与当前输出相加形成下一阶段 `start`。
- **范围与极端值**：不是固定 FISTA 标量；修正随样本与通道变化。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：后续阶段损失回到动量模块。
- **运行时结果和 checkpoint**：保存 `momentum_modules.*` 参数。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

`previous_output` 是上一阶段输出，`cross_phase` 是先验内部记忆，两者不是同一个对象。

#### 人工数值例子

若某波段差值为 0.2、通道权重为 0.5，则该位置修正贡献为 0.1。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 3：学习式动量

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/03_MAUN-Cal-Full_3_学习式动量.png]]

先按图中编号读 `学习式动量`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 3. CSFormerPrior：三尺度跨阶段先验

#### 身份与来源

- **它是什么**：三尺度跨阶段先验。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：MAUN 的 CSFormer。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`self.priors[t]`，19 份独立。
- **源码锚点**：`maun.py::CSFormerPrior.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：当前 HQS 结果 `[B,121,H,W]` 与上一阶段 cross-phase 状态。

1. 输入映射到 40 通道。
2. 尺度0 40@H。
3. 下采样后尺度1仍40@H/2。
4. 再次下采样后尺度2仍40@H/4。
5. 上采样融合并输出121通道，同时产生 next_cross_phase。

#### 输出、去向与数值约束

- **输出**：阶段 cube 与新的跨阶段状态。
- **输出去向**：cube 进入输出/下一阶段，状态进入下一阶段 CSFormer。
- **范围与极端值**：三个尺度始终40通道，只改变空间尺寸。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：当前与后续阶段损失均可反传。
- **运行时结果和 checkpoint**：保存 `priors.t.*`。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

不要套用普通 U-Net 的 40->80->160 通道规则。

#### 人工数值例子

128 输入的三个尺度为 128、64、32，通道全为40。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 4：CSFormer三尺度

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/03_MAUN-Cal-Full_4_CSFormer三尺度.png]]

先按图中编号读 `CSFormer三尺度`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 阶段、尺寸和跨阶段关系

前面的模块已经解释单阶段内部计算；这一节只说明阶段之间如何传递结果，不把阶段循环误画成 U-Net 尺度循环。

### 图 5：十九阶段记忆与尺寸

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/03_MAUN-Cal-Full_5_十九阶段记忆与尺寸.png]]

先按图中编号读 `十九阶段记忆与尺寸`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 训练损失如何读取本模型输出

最终重建张量由 `ReconstructionOutput.reconstruction` 交给 `objectives.py::normalized_core_loss`，计算公共七项归一化损失。

`stage_outputs` 与 `diagnostics` 是否增加专用损失，必须以 `training.py::total_loss` 对 `MAUN-Cal-Full` 的实际分支为准。
### 图 6：梯度与checkpoint

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/03_MAUN-Cal-Full_6_梯度与checkpoint.png]]

先按图中编号读 `梯度与checkpoint`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 本章完成后的自检

1. 能否不用模块名本身解释每个模块的职责？
2. 能否说出输入、每个关键中间张量和输出的形状？
3. 能否指出运行时量与 `state_dict` 参数的区别？
4. 能否沿最终损失反向说出梯度路径？
5. 能否指出训练和推理是否存在不同分支？

文档、技术图与代码一致，只能证明当前说明对象明确；不能证明训练已经完成、模型已经收敛或科研结论成立。
