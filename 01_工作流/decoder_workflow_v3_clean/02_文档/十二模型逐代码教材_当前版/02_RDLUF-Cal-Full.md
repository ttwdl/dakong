> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，不改变模型源码、训练、损失和 checkpoint 参数键。人工数字只用于理解公式，不是训练后结果。
# RDLUF-Cal-Full：逐代码教材当前版

[返回公共基础](../../README.md) | [公共损失与指标](../../README.md)

本章源码锚点：`rdluf.py::FullRDLUF.forward`、`rdluf.py::RDLGD.forward`、`imaging_physics.py::bounded_step`。

## 1. 这个模型究竟想解决什么

RDLUF 把每个展开阶段拆成两个职责清楚的部分。RDLGD 负责根据测量残差做物理更新，MixS2 U-Net 负责在空间和光谱两个方向整理更新后的立方体。它比基础 DAUHST 更强调跨阶段的多尺度历史，而不是让每一阶段完全忘记前一阶段内部看到了什么。

历史不是只保存最终的 121 波段结果。先验网络会保存编码端和解码端的五个尺度特征，下一阶段在对应尺度通过 StageInteraction 注入。每个阶段仍拥有独立的 RDLGD 和 MixS2 先验参数，所以“使用历史”不等于“九个阶段共享同一个网络”。

当前模型是9 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

如果第一阶段在半分辨率尺度发现一条连续边缘，第二阶段不必仅从 X1 重新推断这条边缘。它还可以直接接收第一阶段该尺度的编码和解码特征，再结合新的测量残差继续修正。

这个例子只帮助理解数据流，不是实验结果，也不能代替真实训练指标。

### 直觉示意图

这张图只帮助建立模型的白话直觉，不表示真实张量、参数、注意力热图或训练结果。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/02_RDLUF-Cal-Full_0_小白直觉.png]]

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

论文结构适配。保留 RDLUF 的可学习梯度更新与跨阶段 MixS2 先验；成像算子、响应输入和元数据改为当前固定标定设置。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`rdluf.py`。
- 主类：`rdluf.py::FullRDLUF`。
- 文件内主要类：`HSTFeedForward`, `MixS2SpatialInception`, `MixS2SpectralBranch`, `MixS2Block`, `MixS2StageInteraction`, `MixS2UNetPrior`, `RDLGD`, `FullRDLUF`。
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
| `FullRDLUF` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `data_steps`, `priors`, `stages` |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. physical_initial：得到 X0
4. 阶段 t 独立 RDLGD[t]
5. 测量残差与伴随
6. 独立 MixS2Prior[t]
7. 五尺度历史：送往 t+1
8. Xt / stage_outputs
9. 最终 X_hat

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

### 图 1：总流程

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/02_RDLUF-Cal-Full_1_总流程.png]]

先按图中编号读 `总流程`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 11. 数据一致性与模型先验怎样分工

第 $t$ 阶段的 RDLGD 先从固定响应重新估计一个受限的内部响应。令网络输出为 $D_t$：

$$
\delta_t=0.05\tanh(D_t),
$$

$$
\Phi_t^{\mathrm{learned}}
=
\operatorname{project}
\left[
\Phi_{\mathrm{cal}}
+|\Phi_{\mathrm{cal}}|\odot\delta_t
\right].
$$

`step_logit` 先通过 `bounded_step()`，得到满足 Lipschitz 上界的有效步长 $\eta_t$。数据更新为：

$$
U_t
=
X_{t-1}
-\eta_t
A_{\Phi_t^{\mathrm{learned}}}^{\mathsf T}
\left[
A_{\Phi_t^{\mathrm{learned}}}(X_{t-1})-Y
\right].
$$

然后当前阶段独立的 MixS2 U-Net 读取 $U_t$ 和上一阶段五尺度历史：

$$
(X_t,H_t)=\operatorname{MixS2Prior}_t(U_t,H_{t-1}).
$$

每一阶段都从固定 $\Phi_{\mathrm{cal}}$ 重新计算内部响应，不把上一阶段响应继续传给下一阶段。

## 12. 当前代码关键事实

### 直觉与小例子

RDLUF 在每个阶段先估计“固定响应仍可能剩下一点模型误差”，再做显式梯度更新，最后用 MixS2 U-Net 清理空间和光谱误差。

这里的内部响应只服务当前计算。它不是重新测量芯片，也不能替代标定 release。

### 来源和当前边界

来源是 Dong 等人的 *Residual Degradation Learning Unfolding Framework with Mixing Priors Across Spectral and Spatial for Compressive Spectral Imaging*，CVPR 2023，[CVF 论文页](https://openaccess.thecvf.com/content/CVPR2023/html/Dong_Residual_Degradation_Learning_Unfolding_Framework_With_Mixing_Priors_Across_Spectral_CVPR_2023_paper.html)。当前代码迁移 RDLGD、MixS2 和跨阶段记忆思想，物理算子换成固定 K16 宽带积分。

### 构造函数和共享关系

- 源码：[rdluf.py](../../01_代码/decoder_v3/models/rdluf.py)
- `data_steps`：9 个独立 `RDLGD`。
- `priors`：9 个独立 `MixS2UNetPrior`。
- 每个先验内部有 5 个 MixS2 位置和 5 个跨阶段交互模块。
- 第一阶段没有历史，因此第一阶段 `stage_interactions` 参数设置为 `requires_grad=False`，不参与梯度更新。
- 参数量：16,455,393；状态项：1,656。

### 精确主链

```python
cube = physical_initial(Y, Phi_cal)
history = None
for t in 0..8:
    cube, learned_response = RDLGD[t](Y, cube, Phi_cal)
    cube, history = MixS2UNetPrior[t](cube, history)
    保存 cube
```

RDLGD 先计算

$$
\Delta_t=0.05\tanh\!\left(f_t([Y,\Phi_{\mathrm{cal}}])\right),
$$

$$
\widetilde\Phi_t
=\Pi_{[\Phi_{\min},\Phi_{\max}]}
\left(\Phi_{\mathrm{cal}}+|\Phi_{\mathrm{cal}}|\odot\Delta_t\right).
$$

然后使用 $\widetilde\Phi_t$ 做有界梯度步：

$$
Z_t=X_{t-1}-\eta_tA_{\widetilde\Phi_t}^{\mathsf T}
\left(A_{\widetilde\Phi_t}(X_{t-1})-Y\right).
$$

每个阶段都从固定 $\Phi_{\mathrm{cal}}$ 重新估计 $\widetilde\Phi_t$，不会把上一阶段的响应继续累积。

### MixS2 尺寸和记忆

| 位置 | 128 训练块尺寸 | 历史来源 |
|---|---|---|
| `e0` | `[B,48,128,128]` | 上阶段 `e0` 和 `d0` |
| `e1` | `[B,96,64,64]` | 上阶段 `e1` 和 `d1` |
| bottleneck | `[B,192,32,32]` | 上阶段 bottleneck |
| `d1` | `[B,96,64,64]` | 上阶段 `e1` 和 `d1` |
| `d0` | `[B,48,128,128]` | 上阶段 `e0` 和 `d0` |

MixS2 的空间分支是四路 Inception，光谱分支在通道轴上计算注意力；两者相互调制，再经过 FFN。跨阶段记忆不是第二次曝光，只是上一阶段网络内部特征。

### 当前阶段关系

九个阶段只按 `1→2→…→9` 执行一次，不存在第九阶段回到第一阶段的循环。每个阶段都有独立的 `RDLGD` 和 MixS2 先验参数；跨阶段传递的是五尺度运行时特征，不是共享同一个阶段模块。

### 输出和不能宣称的结论

`diagnostics["last_learned_operator"]` 是最后一个阶段的内部算子。它不能被称为真实标定结果，也不能证明单张测量能够唯一反演芯片响应。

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

当前源码 SHA-256：`791b826de20176c5d1c26562b470fc1ba0779a87249b044095e500e49254f5d5`。

> 本章按真实 `forward()` 顺序阅读：先看总流程，再看每个模块的文字、公式、尺寸和紧跟其后的图。公共物理、七项损失、正式指标和排名公式统一写在 [主 README](../../README.md) 中。

## 逐模块讲透

先不要背模块缩写。每张模块卡都沿同一条因果链阅读：**谁创建 -> 输入从哪里来 -> 内部逐步做什么 -> 输出到哪里 -> 梯度怎样返回 -> checkpoint 保存什么**。

### 1. RDLGD：响应依赖的数据梯度模块

#### 身份与来源

- **它是什么**：响应依赖的数据梯度模块。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：RDLUF 展开模块的项目适配。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`self.gradient_steps[t]`，每阶段一份。
- **源码锚点**：`rdluf.py::RDLGD.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：当前 cube、Y、固定响应与 metadata。

1. 用 cube 与固定响应拼接预测响应残差。
2. `tanh` 将相对修正限制到约正负5%并投影物理边界。
3. 由 learned_response 计算 Lipschitz 上界和受限步长。
4. 用该响应执行前向残差与伴随梯度。

#### 输出、去向与数值约束

- **输出**：更新 cube 与 `learned_response [B,121,H,W]`。
- **输出去向**：cube 进入 MixS2；响应只在本阶段数据步使用。
- **范围与极端值**：`step_logit` 经 sigmoid 和 `0.99*2/L` 限制，原始 -2 不是步长。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失经数据步回到 `step_logit` 与响应估计卷积。
- **运行时结果和 checkpoint**：保存 `gradient_steps.t.step_logit` 与 response_estimator 参数；learned_response 本身不保存。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

本模型没有 DAUHST 式 alpha/beta。

#### 人工数值例子

若 L=4、logit=-2，实际步长约 0.059。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 2：RDLGD响应与受限步长

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/02_RDLUF-Cal-Full_2_RDLGD响应与受限步长.png]]

先按图中编号读 `RDLGD响应与受限步长`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 2. MixS2Block：空间与光谱混合块

#### 身份与来源

- **它是什么**：空间与光谱混合块。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：RDLUF 的 MixS2 先验组件。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每个阶段的 `MixS2UNetPrior` 在各尺度创建。
- **源码锚点**：`rdluf.py::MixS2Block.forward`。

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

### 图 3：MixS2空间光谱块

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/02_RDLUF-Cal-Full_3_MixS2空间光谱块.png]]

先按图中编号读 `MixS2空间光谱块`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 3. MixS2StageInteraction：五尺度跨阶段交互

#### 身份与来源

- **它是什么**：五尺度跨阶段交互。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：RDLUF 的 stage interaction。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每阶段先验内的 `interactions`；第一阶段相关参数不参与梯度更新。
- **源码锚点**：`rdluf.py::MixS2StageInteraction.forward`。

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

### 图 4：五尺度历史交互

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/02_RDLUF-Cal-Full_4_五尺度历史交互.png]]

先按图中编号读 `五尺度历史交互`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 阶段、尺寸和跨阶段关系

前面的模块已经解释单阶段内部计算；这一节只说明阶段之间如何传递结果，不把阶段循环误画成 U-Net 尺度循环。

### 图 5：参数约束与名称辨析

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/02_RDLUF-Cal-Full_5_参数约束与名称辨析.png]]

先按图中编号读 `参数约束与名称辨析`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 训练损失如何读取本模型输出

最终重建张量由 `ReconstructionOutput.reconstruction` 交给 `objectives.py::normalized_core_loss`，计算公共七项归一化损失。

`stage_outputs` 与 `diagnostics` 是否增加专用损失，必须以 `training.py::total_loss` 对 `RDLUF-Cal-Full` 的实际分支为准。
### 图 6：输出损失与checkpoint

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/02_RDLUF-Cal-Full_6_输出损失与checkpoint.png]]

先按图中编号读 `输出损失与checkpoint`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 本章完成后的自检

1. 能否不用模块名本身解释每个模块的职责？
2. 能否说出输入、每个关键中间张量和输出的形状？
3. 能否指出运行时量与 `state_dict` 参数的区别？
4. 能否沿最终损失反向说出梯度路径？
5. 能否指出训练和推理是否存在不同分支？

文档、技术图与代码一致，只能证明当前说明对象明确；不能证明训练已经完成、模型已经收敛或科研结论成立。
