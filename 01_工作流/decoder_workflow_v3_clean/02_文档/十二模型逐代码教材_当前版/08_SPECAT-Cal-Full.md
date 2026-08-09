> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，不改变模型源码、训练、损失和 checkpoint 参数键。人工数字只用于理解公式，不是训练后结果。
# SPECAT-Cal-Full：逐代码教材当前版

[返回公共基础](../../README.md) | [公共损失与指标](../../README.md)

本章稳定源码锚点：`specat.py::FullSPECAT.forward`、`specat.py::SPECATSpectralAttention.forward`。

## 1. 这个模型究竟想解决什么

SPECAT 使用空间注意力和光谱注意力交替处理特征。每个 FullCAB 内部保存累计空间状态与累计光谱状态，使后续块能够参考同一尺度前面已经提取的两类信息。

累计状态只在当前 FullCAB 内有效。进入下一个尺度后会重新从空状态开始，因此它不是跨整个网络永久传播的全局记忆。光谱注意力的关系矩阵来自归一化后的 KQ 转置，固定响应只调制 value 与空间支路，不替代 query 和 key。

当前模型是一次前向编码—解码，不使用展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

空间分支可以先找到一条边缘，光谱分支再判断这条边缘在不同波段是否一致。第二个块继续读取同尺度第一个块的累计结果；下采样进入新尺度后，则重新建立适合新分辨率的累计状态。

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

论文结构适配。保留累计空间—光谱注意力思想；响应条件和固定芯片输入由本项目重新定义。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`specat.py`。
- 主类：`specat.py::FullSPECAT`。
- 文件内主要类：`ResidualBottleneck`, `WindowSpatialAttention`, `SPECATHierarchicalSpatialAttention`, `SPECATMaskAttention`, `SPECATSpectralAttention`, `CumulativeSpectralSpatialMaskBlock`, `FullCAB`, `FullSPECAT`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `ResidualBottleneck` | 是 | `self, x: Tensor` | `body` |
| `WindowSpatialAttention` | 是 | `self, x: Tensor` | `depthwise`, `head_dim`, `heads`, `norm`, `output`, `qkv`, `scale`, `window_size` |
| `SPECATHierarchicalSpatialAttention` | 是 | `self, feature: Tensor` | `ffn`, `shifted_window_attention`, `window_attention` |
| `SPECATMaskAttention` | 是 | `self, mask: Tensor` | `depthwise` |
| `SPECATSpectralAttention` | 是 | `self, feature: Tensor, mask: Tensor` | `key`, `mask_attention`, `output`, `position`, `query`, `temperature`, `value` |
| `CumulativeSpectralSpatialMaskBlock` | 是 | `self, feature: Tensor, mask: Tensor, cumulative: tuple[Tensor, Tensor] | None` | `ffn`, `spatial`, `spatial_mask`, `spectral` |
| `FullCAB` | 是 | `self, feature: Tensor, mask: Tensor` | `blocks`, `last_cumulative_steps` |
| `FullSPECAT` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `bottleneck`, `decoder`, `down`, `encoder`, `fuse`, `input`, `mask_down`, `mask_input`, `num_blocks`, `output`, `ssm_ab_count`, `stage`, `up` |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. physical_initial：作为残差基线
4. 输入特征与响应 mask
5. FullCAB ×2
6. 下采样
7. FullCAB ×1
8. 上采样 + skip
9. FullCAB ×2
10. 预测残差 + X0

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

### 图 1：总流程

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/08_SPECAT-Cal-Full_1_总流程.png]]

先按图中编号读 `总流程`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 11. 数据一致性与模型先验怎样分工

SPECAT 没有展开阶段，也不调用 `hqs_data_update()` 或 `bounded_step()`。主链先计算：

$$
X_0=\operatorname{physical\_initial}(Y,\Phi_{\mathrm{cal}}),
$$

$$
M_0=\operatorname{MaskInput}(\Phi_{\mathrm{cal}}).
$$

编码器、瓶颈和解码器分别执行 `FullCAB`，响应特征作为条件 mask：

$$
F
=
\operatorname{DecoderCAB}
\left(
\operatorname{Fuse}
[\operatorname{Up}(\operatorname{BottleneckCAB}),
\operatorname{EncoderCAB}],
M_0
\right).
$$

最终只预测相对物理初值的残差：

$$
\widehat X=X_0+\operatorname{OutputConv}(F).
$$

`forward()` 末尾计算的 `projected_measurement` 只放入 diagnostics；真正的公共 measurement loss 仍由 `training.py::total_loss` 在模型外部计算。

## 12. 当前代码关键事实

### 直觉与小例子

SPECAT 让空间分支、光谱分支和固定响应条件在同一个块里协作，并在当前尺度内累计前面块产生的空间状态和光谱状态。

“2-1-2”不是 5 个重建阶段。它表示：全分辨率 encoder 有 2 个累计块，半分辨率 bottleneck 有 1 个，回到全分辨率的 decoder 有 2 个。

### 来源和适配边界

结构思想来自 Yao 等人的 *SPECAT: SPatial-spEctral Cumulative-Attention Transformer for High-Resolution Hyperspectral Image Reconstruction*，CVPR 2024，[CVF 论文页](https://openaccess.thecvf.com/content/CVPR2024/html/Yao_SPECAT_SPatial-spEctral_Cumulative-Attention_Transformer_for_High-Resolution_Hyperspectral_Image_Reconstruction_CVPR_2024_paper.html)。本项目保留空间、光谱、mask 条件和累计注意力思想，输入物理改为固定 K16 标定响应。

### 构造模块与共享关系

- 源码：[specat.py](../../01_代码/decoder_v3/models/specat.py)
- 建议顺序：`WindowSpatialAttention` → `SPECATSpectralAttention` → `CumulativeSpectralSpatialMaskBlock` → `FullCAB` → `FullSPECAT.forward`。
- `encoder`、`bottleneck`、`decoder` 是三个独立 `FullCAB`。
- 五个 `CumulativeSpectralSpatialMaskBlock` 参数互不共享。
- 参数量：1,026,366；状态项：169；不是展开模型。

### `forward()` 逐句对应

```python
initial = physical_initial(Y, Phi_cal)
mask0 = mask_input(Phi_cal)                 # [B,64,H,W]
encoded = encoder(input(initial), mask0)    # 2个块
mask1 = mask_down(mask0)                    # [B,128,H/2,W/2]
bottleneck = bottleneck(down(encoded), mask1) # 1个块
decoded = up(bottleneck)
decoded = fuse(concat(decoded, encoded))
decoded = decoder(decoded, mask0)           # 2个块
cube = initial + output(decoded)
projected_measurement = A_Phi(cube)
把 projected_measurement 放入 diagnostics
```

固定响应在这里有两个用途：一是参与 `physical_initial()`；二是经过 `mask_input` 和 `mask_down` 变成条件特征。代码没有把 $\Phi_{\mathrm{cal}}$ 改写成二值 coded mask。

### 一个累计块内部发生什么

若当前 `FullCAB` 内已有累计状态 $(C_s,C_\lambda)$，则先形成

$$
F_s=F+C_s,
\qquad
F_\lambda=F+C_\lambda.
$$

空间分支包含普通窗口和半窗口错位的两次局部注意力；光谱分支使用

$$
M_\lambda=\operatorname{softmax}\!\left(
\overline K\,\overline Q^{\mathsf T}\tau
\right).
$$

注意源码是 $KQ^{\mathsf T}$，不是图里可随意互换的装饰写法。响应条件调制 value 和空间分支：它不替代 query 或 key。新状态为

$$
C'_s=C_s+S,
\qquad
C'_\lambda=C_\lambda+L,
$$

再用残差瓶颈融合 $F+C'_s+C'_\lambda$。

### 状态重置边界与尺寸

`FullCAB.forward()` 每次都从 `cumulative = None` 开始。因此 encoder 的累计状态不会传给 bottleneck，bottleneck 状态也不会传给 decoder。

| 位置 | 一般尺寸 | 128 块实例 | CAB 块数 |
|---|---|---|---|
| `initial` | `[B,121,H,W]` | `[B,121,128,128]` | - |
| encoder | `[B,64,H,W]` | `[B,64,128,128]` | 2 |
| bottleneck | `[B,128,H/2,W/2]` | `[B,128,64,64]` | 1 |
| decoder | `[B,64,H,W]` | `[B,64,128,128]` | 2 |
| 输出 | `[B,121,H,W]` | `[B,121,128,128]` | - |

窗口尺寸为 $8\times8$。空间尺寸不是 8 的倍数时，窗口分支会补边并在输出时裁回；错位窗口采用反射扩边，尺寸太小时回退到 replicate。

### `diagnostics` 和状态边界

本模型没有 `stage_outputs`。`diagnostics["projected_measurement"]` 保存当前输出重新通过相机算子的结果；当前统一核心损失会按固定物理设置计算一致性，这个诊断张量本身不是额外标签，也不是第二次相机采集。

累计状态只在每个 `FullCAB` 内连续，进入新尺度时重新从 `None` 开始。光谱关系使用归一化后的 $KQ^{\mathsf T}$，固定响应条件只调制 value 和空间分支，不替代 query/key。

修改 CAB 数量、通道、窗口、累计顺序或 mask 分支都会改变结构或 checkpoint；“检查通过”不能证明累计注意力一定优于普通注意力。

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

当前源码 SHA-256：`8f1b2459d1a898e6dfeba4d1d572ee87c4ffedf1db94003458a996bfe44b81a2`。

> 本章按真实 `forward()` 顺序阅读：先看总流程，再看每个模块的文字、公式、尺寸和紧跟其后的图。公共物理、七项损失、正式指标和排名公式统一写在 [主 README](../../README.md) 中。

## 逐模块讲透

先不要背模块缩写。每张模块卡都沿同一条因果链阅读：**谁创建 -> 输入从哪里来 -> 内部逐步做什么 -> 输出到哪里 -> 梯度怎样返回 -> checkpoint 保存什么**。

### 1. SPECATMaskAttention：响应条件mask生成器

#### 身份与来源

- **它是什么**：响应条件mask生成器。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：SPECAT 的响应条件支路。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：从固定响应经过 mask_input 后进入各尺度。
- **源码锚点**：`specat.py::SPECATMaskAttention.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：响应特征与当前尺度匹配。

1. 卷积预测delta。
2. sigmoid限制delta到0到1。
3. 计算 `mask + mask*sigmoid(delta)`。

#### 输出、去向与数值约束

- **输出**：增强mask。
- **输出去向**：调制空间分支和光谱注意力的V。
- **范围与极端值**：若基础mask非负，有效倍率在1到2之间。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失经条件调制回到mask卷积。
- **运行时结果和 checkpoint**：保存mask网络权重；运行时mask不保存。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

mask不替代Q/K，也不是二值物理孔径。

#### 人工数值例子

基础mask=0.4、sigmoid(delta)=0.5时输出0.6。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 2：响应mask

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/08_SPECAT-Cal-Full_2_响应mask.png]]

先按图中编号读 `响应mask`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 2. WindowSpatialAttention：窗口空间注意力

#### 身份与来源

- **它是什么**：窗口空间注意力。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：SPECAT 空间支路。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每个累计块内创建。
- **源码锚点**：`specat.py::WindowSpatialAttention.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：特征 `[B,C,h,w]`。

1. 补齐到窗口倍数。
2. 切窗口。
3. 计算窗口内QK注意力。
4. 固定 `d_head^{-1/2}` 缩放。
5. 恢复并裁回。

#### 输出、去向与数值约束

- **输出**：空间增强特征。
- **输出去向**：与累计空间状态相加/更新。
- **范围与极端值**：scale是Python固定常数，不训练。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失回到Q/K/V卷积。
- **运行时结果和 checkpoint**：保存卷积参数，不保存固定scale。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

窗口注意力只在当前窗口内比较位置。

#### 人工数值例子

窗口8x8时每个窗口含64个空间位置。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 3：窗口空间注意力

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/08_SPECAT-Cal-Full_3_窗口空间注意力.png]]

先按图中编号读 `窗口空间注意力`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 3. SPECATSpectralAttention：响应条件光谱注意力

#### 身份与来源

- **它是什么**：响应条件光谱注意力。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：SPECAT 光谱支路。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每个累计块内创建。
- **源码锚点**：`specat.py::SPECATSpectralAttention.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：feature与mask。

1. Q/K沿空间维归一化。
2. 计算KQ转置的通道关系。
3. 乘可训练temperature。
4. mask只调制V。
5. softmax聚合并输出。

#### 输出、去向与数值约束

- **输出**：光谱增强特征。
- **输出去向**：更新块内累计光谱状态。
- **范围与极端值**：temperature数学效果近似逆温度。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失回到temperature、Q/K/V与mask支路。
- **运行时结果和 checkpoint**：保存attention参数。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

响应条件没有替代query/key。

#### 人工数值例子

同一FullCAB中的第2块会读第1块累计状态。 **这个例子只用于理解计算，不是训练后模型输出。**

### 4. FullCAB：块内累计容器

#### 身份与来源

- **它是什么**：块内累计容器。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：SPECAT 的2-1-2尺度组织。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：encoder有2块、bottleneck1块、decoder2块。
- **源码锚点**：`specat.py::FullCAB.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：当前尺度feature与mask。

1. cumulative初始化None。
2. 每个block读前一block的空间/光谱累计态。
3. 更新并传给同一FullCAB下一块。
4. 离开FullCAB后不返回累计态。

#### 输出、去向与数值约束

- **输出**：当前尺度输出特征。
- **输出去向**：进入下一尺度；累计状态在新尺度重新从None开始。
- **范围与极端值**：2-1-2是块数量，不是5个展开阶段。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失经串联块回传。
- **运行时结果和 checkpoint**：保存各block参数，运行时累计态不保存。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

尺度切换不会携带上一尺度累计对象。

#### 人工数值例子

encoder两块累计一次；bottleneck只有一块，无第二次累计读取。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 4：光谱注意力与累计状态

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/08_SPECAT-Cal-Full_4_光谱注意力与累计状态.png]]

先按图中编号读 `光谱注意力与累计状态`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 阶段、尺寸和跨阶段关系

前面的模块已经解释单阶段内部计算；这一节只说明阶段之间如何传递结果，不把阶段循环误画成 U-Net 尺度循环。

### 图 5：二一二尺度与重置

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/08_SPECAT-Cal-Full_5_二一二尺度与重置.png]]

先按图中编号读 `二一二尺度与重置`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 训练损失如何读取本模型输出

最终重建张量由 `ReconstructionOutput.reconstruction` 交给 `objectives.py::normalized_core_loss`，计算公共七项归一化损失。

`stage_outputs` 与 `diagnostics` 是否增加专用损失，必须以 `training.py::total_loss` 对 `SPECAT-Cal-Full` 的实际分支为准。
### 图 6：训练输出与checkpoint

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/08_SPECAT-Cal-Full_6_训练输出与checkpoint.png]]

先按图中编号读 `训练输出与checkpoint`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 本章完成后的自检

1. 能否不用模块名本身解释每个模块的职责？
2. 能否说出输入、每个关键中间张量和输出的形状？
3. 能否指出运行时量与 `state_dict` 参数的区别？
4. 能否沿最终损失反向说出梯度路径？
5. 能否指出训练和推理是否存在不同分支？

文档、技术图与代码一致，只能证明当前说明对象明确；不能证明训练已经完成、模型已经收敛或科研结论成立。
