> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，不改变模型源码、训练、损失和 checkpoint 参数键。人工数字只用于理解公式，不是训练后结果。
# HerosNet-Cal-Full：逐代码教材当前版

[返回公共基础](../../README.md) | [公共损失与指标](../../README.md)

本章稳定源码锚点：`herosnet.py::FullHerosNet.forward`、`herosnet.py::DGDM.forward`、`training.py::total_loss`。

## 1. 这个模型究竟想解决什么

HerosNet 用八个恢复阶段逐步修正同一个物理初值。每个阶段先由 DGDM 根据当前重建计算更新步长，再让 Recovery Subnet 提取和恢复特征，最后由监督注意力模块同时产生阶段重建与送往下一阶段的特征。

SAM 不是简单的注意力开关。它先从增强后的 32 通道特征产生一个 121 波段残差，加到固定物理初值上得到阶段图像；再由该阶段图像产生门控，调制另一条特征卷积支路，最后还要加回原始特征。最后的特征残差相加是当前公式不可省略的一部分。

当前模型是8 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

可以把八个阶段想成八次复查。每次都以同一张物理底稿 X0 为参照，但阶段特征会继续传递。阶段图像既用于监督，也反过来告诉下一阶段哪些特征位置更值得关注。

这个例子只帮助理解数据流，不是实验结果，也不能代替真实训练指标。

### 直觉示意图

这张图只帮助建立模型的白话直觉，不表示真实张量、参数、注意力热图或训练结果。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/04_HerosNet-Cal-Full_0_小白直觉.png]]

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

论文结构适配。保留多阶段恢复、DGDM 和 SAM；物理初始化与测量算子适配为固定 K16 标定响应。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`herosnet.py`。
- 主类：`herosnet.py::FullHerosNet`。
- 文件内主要类：`DGDM`, `HerosResidualBlock`, `HerosEncoding`, `HerosDecoding`, `SupervisedAttentionModule`, `RecoverySubnet`, `FullHerosNet`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `DGDM` | 是 | `self, cube: Tensor, stage: int` | `channel_attention`, `dynamic_scale`, `stages`, `static_step_logits` |
| `HerosResidualBlock` | 是 | `self, feature: Tensor` | `block1`, `block2` |
| `HerosEncoding` | 是 | `self, feature: Tensor` | `bottleneck_residuals`, `levels` |
| `HerosDecoding` | 是 | `self, encoded: list[Tensor]` | `fusions` |
| `SupervisedAttentionModule` | 是 | `self, feature: Tensor, image: Tensor` | `feature`, `gate`, `image` |
| `RecoverySubnet` | 是 | `self, feature: Tensor` | `decoding`, `encoding` |
| `FullHerosNet` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `dgdm`, `feature_input`, `hfim`, `recovery_subnet`, `stages`, `supervised_attention` |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. 共同输入：physical_initial
4. X0：固定残差基线
5. DGDM[t]：生成更新
6. RecoverySubnet[t]
7. SAM[t]：阶段图像 + 特征
8. 特征送往下一阶段
9. 8 个 stage_outputs
10. 最终 X_hat

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

### 图 1：总流程

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/04_HerosNet-Cal-Full_1_总流程.png]]

先按图中编号读 `总流程`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 11. 数据一致性与模型先验怎样分工

HerosNet 的 DGDM 针对当前 cube 和阶段生成动态 logit，再与阶段静态 logit 合并。`bounded_step(..., per_pixel=True)` 得到逐通道、逐像素的受限步长 $\eta_t$：

$$
U_t
=
X_{t-1}
-\eta_t\odot
A_{\Phi_{\mathrm{cal}}}^{\mathsf T}
\left[
A_{\Phi_{\mathrm{cal}}}(X_{t-1})-Y
\right].
$$

Recovery Subnet 输出增强特征 $F_t$，SAM 以固定物理初值 $X_0$ 为图像残差基线：

$$
X_t=X_0+\operatorname{ImageConv}_t(F_t),
$$

$$
H_t
=
\operatorname{FeatureConv}_t(F_t)
\odot
\sigma\left(\operatorname{GateConv}_t(X_t)\right)
+F_t.
$$

$H_t$ 进入后续 HFIM 历史融合；最后阶段的 hidden 不再被消费，因此对应未用分支设置为 `requires_grad=False`。第 6、7 阶段 $X_t$ 还进入专用辅助损失。

## 12. 当前代码关键事实

### 直觉与小例子

HerosNet 根据当前重建动态决定每个波段的数据步长，再把本阶段特征和以前阶段的 hidden 特征汇总，交给一个 8 阶段共享的恢复网络。

### 来源和适配边界

来源是 Zhang 等人的 *HerosNet: Hyperspectral Explicable Reconstruction and Optimal Sampling Deep Network for Snapshot Compressive Imaging*，CVPR 2022，[CVF 论文页](https://openaccess.thecvf.com/content/CVPR2022/html/Zhang_HerosNet_Hyperspectral_Explicable_Reconstruction_and_Optimal_Sampling_Deep_Network_for_CVPR_2022_paper.html)。原论文还讨论采样设计；当前芯片已经制造和标定，因此当前模型不学习光学 mask。

### 哪些共享，哪些独立

- 源码：[herosnet.py](../../01_代码/decoder_v3/models/herosnet.py)
- `DGDM`：一份模块，内部有 8 个阶段静态参数和当前 cube 的动态通道注意力。
- `feature_input`：8 阶段共享。
- `recovery_subnet`：8 阶段共享。
- `hfim[t]`：每阶段独立；第 1 阶段为 `Identity`。
- `supervised_attention[t]`：8 个独立 SAM。
- 参数量：11,514,477；状态项：232；阶段数：8。

### 精确数据流

```python
cube = physical_initial(Y, Phi_cal)
x0 = cube
hidden_history = []
for t in 0..7:
    step = bounded_step(DGDM(cube,t), Phi_cal, per_pixel=True)
    updated = cube - step * A_T(A(cube)-Y)
    current_feature = feature_input(updated)
    fused = HFIM[t](current_feature 或 历次hidden+current_feature)
    enhanced = shared RecoverySubnet(fused)
    hidden, cube = SAM[t](enhanced, x0)
```

DGDM 输出包含阶段静态项和当前 cube 的 121 通道注意力项。`bounded_step(..., per_pixel=True)` 使用每个像素的局部 Lipschitz 上界：

$$
0<\eta_t<\frac{2}{L(x,y)}.
$$

### Recovery Subnet 和 SAM

Recovery Subnet 的五个编码层宽度为 `32,64,64,128,128`，空间依次为 $H,H/2,H/4,H/8,H/16$。瓶颈有 16 个 `HerosResidualBlock`，每个块含两组双卷积残差。解码器再融合四条同尺度 skip。

SAM 的当前代码是

$$
X_t=X_0+\operatorname{ImageConv}(F_t),
$$

$$
H_t=\operatorname{FeatureConv}(F_t)
\odot\sigma\!\left(\operatorname{GateConv}(X_t)\right)+F_t.
$$

最后一个阶段产生的 hidden 不会再被使用，因此最后一个 SAM 的 `feature` 和 `gate` 分支参数不参与梯度更新；`image` 分支仍负责最终重建。

### 当前 SAM 与共享关系

1. $Y$ 与 $\Phi_{\mathrm{cal}}$ 同时进入 `physical_initial()` 得到 $X_0$。
2. `Feature Conv` 读取增强特征 $F_t$，不读取 $X_0$。
3. hidden 计算末尾必须加回 $F_t$ 残差。
4. `RecoverySubnet` 跨八个阶段共享，但八个 SAM 是相互独立的模块。

### 输出和训练含义

返回 8 个阶段结果。统一损失会使用中间阶段；`diagnostics` 还明确记录共享恢复网络、16 个瓶颈块和最后未使用 hidden 分支不参与梯度更新。结构检查通过不代表 8 阶段已经训练收敛。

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

当前源码 SHA-256：`fb0790b388c598a3f5c04b4e3edf5f4055b02e25b07539e37fa5831f8c6b60f7`。

> 本章按真实 `forward()` 顺序阅读：先看总流程，再看每个模块的文字、公式、尺寸和紧跟其后的图。公共物理、七项损失、正式指标和排名公式统一写在 [主 README](../../README.md) 中。

## 逐模块讲透

先不要背模块缩写。每张模块卡都沿同一条因果链阅读：**谁创建 -> 输入从哪里来 -> 内部逐步做什么 -> 输出到哪里 -> 梯度怎样返回 -> checkpoint 保存什么**。

### 1. DGDM：动态梯度下降模块

#### 身份与来源

- **它是什么**：动态梯度下降模块。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：HerosNet 的 degradation-aware data module 适配。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：主模型只创建一个 `self.dgdm`，其中含8个阶段静态 logit。
- **源码锚点**：`herosnet.py::DGDM.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：cube `[B,121,H,W]` 与阶段编号。

1. 通道注意力把 cube 池化成 `[B,121,1,1]`。
2. 与 `dynamic_scale` 组合成正负动态 logit 修正。
3. 加到当前 `static_step_logits[t]`。
4. `bounded_step(..., per_pixel=True)` 得逐波段逐像素步长。

#### 输出、去向与数值约束

- **输出**：有界 step `[B,121,H,W]`。
- **输出去向**：乘伴随测量残差更新 cube。
- **范围与极端值**：sigmoid 与 Lipschitz 上界共同限制有效步长。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失经数据更新回到 channel_attention、dynamic_scale 与 static logits。
- **运行时结果和 checkpoint**：保存 `dgdm.static_step_logits`、`dgdm.dynamic_scale` 和通道注意力权重。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

静态 logit 不是实际步长，SAM gate 也不是 DGDM 步长。

#### 人工数值例子

某通道动态修正为0时，仍保留该阶段静态 logit。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 2：DGDM静态动态步长

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/04_HerosNet-Cal-Full_2_DGDM静态动态步长.png]]

先按图中编号读 `DGDM静态动态步长`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 2. RecoverySubnet：共享多尺度恢复子网

#### 身份与来源

- **它是什么**：共享多尺度恢复子网。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：HerosNet 恢复主干。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：八个阶段共用同一个 `self.recovery`。
- **源码锚点**：`herosnet.py::RecoverySubnet.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：HFIM 融合后的32通道特征。

1. 五尺度编码。
2. 瓶颈16个残差块。
3. 逐级解码并使用同尺度跳连。

#### 输出、去向与数值约束

- **输出**：增强的32通道特征 `F_t`。
- **输出去向**：同时进入 SAM 的 ImageConv 和 FeatureConv。
- **范围与极端值**：共享意味着各阶段更新同一套权重，不表示运行时特征相同。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：所有阶段路径汇总到共享参数。
- **运行时结果和 checkpoint**：保存 `recovery.*` 一份。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

它不是每阶段八份独立网络。

#### 人工数值例子

同一权重会看到不同阶段的输入分布。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 3：RecoverySubnet五尺度

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/04_HerosNet-Cal-Full_3_RecoverySubnet五尺度.png]]

先按图中编号读 `RecoverySubnet五尺度`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 3. SupervisedAttentionModule：监督注意力输出模块

#### 身份与来源

- **它是什么**：监督注意力输出模块。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：HerosNet 的 SAM。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`self.sams[t]` 每阶段独立；最后阶段未使用 hidden 分支的参数不参与梯度更新。
- **源码锚点**：`herosnet.py::SupervisedAttentionModule.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：增强特征 `F_t [B,32,H,W]` 与物理初值/图像基线 `X0 [B,121,H,W]`。

1. `ImageConv(F_t)` 得121通道残差并与 X0 相加成 X_t。
2. `GateConv(X_t)` 后 sigmoid 得32通道 gate。
3. `FeatureConv(F_t)` 乘 gate。
4. 最后再加回 F_t 得 hidden。

#### 输出、去向与数值约束

- **输出**：重建 `X_t` 与 hidden `H_t`。
- **输出去向**：X_t 加入 stage_outputs；hidden 进入后续 HFIM。
- **范围与极端值**：gate 在0到1；最后 `+F_t` 残差不可省略。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：第6、7阶段重建另有辅助监督；其余通过后续阶段反传。
- **运行时结果和 checkpoint**：保存 `sams.t.image/feature/gate.*`；即使参数不参与梯度更新，也仍保存在 `state_dict` 中。
- **训练/推理差异**：推理仍生成 stage outputs/hidden，训练额外读取第6、7阶段损失。

#### 初学者最容易误解的地方

FeatureConv 读取 F_t，不读取 X0。

#### 人工数值例子

gate=0 时 hidden 仍等于 F_t，而不是全零。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 4：SAM三分支与残差

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/04_HerosNet-Cal-Full_4_SAM三分支与残差.png]]

先按图中编号读 `SAM三分支与残差`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 阶段、尺寸和跨阶段关系

前面的模块已经解释单阶段内部计算；这一节只说明阶段之间如何传递结果，不把阶段循环误画成 U-Net 尺度循环。

### 图 5：八阶段尺寸和共享

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/04_HerosNet-Cal-Full_5_八阶段尺寸和共享.png]]

先按图中编号读 `八阶段尺寸和共享`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 训练损失如何读取本模型输出

最终重建张量由 `ReconstructionOutput.reconstruction` 交给 `objectives.py::normalized_core_loss`，计算公共七项归一化损失。

`stage_outputs` 与 `diagnostics` 是否增加专用损失，必须以 `training.py::total_loss` 对 `HerosNet-Cal-Full` 的实际分支为准。
### 图 6：第六第七阶段辅助损失

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/04_HerosNet-Cal-Full_6_第六第七阶段辅助损失.png]]

先按图中编号读 `第六第七阶段辅助损失`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 本章完成后的自检

1. 能否不用模块名本身解释每个模块的职责？
2. 能否说出输入、每个关键中间张量和输出的形状？
3. 能否指出运行时量与 `state_dict` 参数的区别？
4. 能否沿最终损失反向说出梯度路径？
5. 能否指出训练和推理是否存在不同分支？

文档、技术图与代码一致，只能证明当前说明对象明确；不能证明训练已经完成、模型已经收敛或科研结论成立。
