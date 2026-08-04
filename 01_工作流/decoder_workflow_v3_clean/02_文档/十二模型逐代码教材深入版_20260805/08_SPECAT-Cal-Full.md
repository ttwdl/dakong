> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，模型源码、训练、损失、参数键和 checkpoint 合同没有改变。人工数字只用于理解公式，不是训练后结果。
# SPECAT-Cal-Full：逐代码教材深入版

[返回公共基础](00_阅读顺序与公共基础.md)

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

## 8. 整体流程图

![SPECAT-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材深入版_20260805/08_SPECAT-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![SPECAT-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材深入版_20260805/08_SPECAT-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `specat.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![SPECAT-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材深入版_20260805/08_SPECAT-Cal-Full_3_张量尺寸.png)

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

![SPECAT 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/08_SPECAT-Cal-Full.png)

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

### `diagnostics` 和旧图审计

本模型没有 `stage_outputs`。`diagnostics["projected_measurement"]` 保存当前输出重新通过相机算子的结果；当前统一核心损失会按固定协议计算物理一致性，这个诊断张量本身不是额外标签，也不是第二次相机采集。

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/08_SPECAT-Cal-Full.png)

旧图的 2-1-2 主体基本正确，但有重要省略：累计状态只在每个 `FullCAB` 内连续，换尺度便重置；光谱关系按归一化后的 $KQ^{\mathsf T}$ 计算；响应只调制 value 和空间分支。新图和本文把这三个边界补齐。

修改 CAB 数量、通道、窗口、累计顺序或 mask 分支都会改变结构或 checkpoint；“检查通过”不能证明累计注意力一定优于普通注意力。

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

当前源码 SHA-256：`8f1b2459d1a898e6dfeba4d1d572ee87c4ffedf1db94003458a996bfe44b81a2`。

## 17. 阅读本章前先建立参数地图

本模型的执行阶段关系是：三尺度 2-1-2 个 CAB 块，不是五个展开阶段。本章以下内容以 `specat.py::FullSPECAT.forward` 为主入口，并与 `protocol.py`、`training.py::total_loss` 交叉核对。先分清输入张量、运行时结果、动态预测量、直接训练参数和固定常数，再读公式。

## 18. 特殊符号与控制量身份证总表

| 名称 | 身份 | 来源 | 形状 | 约束 | 去向 | state_dict / checkpoint |
|---|---|---|---|---|---|---|
| `spatial scale` | 固定常数 | head_dim^(-1/2) | Python float | 不训练 | 缩放窗口空间注意力 logits | `不写入 state_dict` |
| `temperature` | 直接训练参数 | SPECATSpectralAttention | [heads,1,1] | 无显式范围 | 乘光谱 logits，实际像逆温度 | `blocks.*.spectral.temperature` |
| `response mask` | 运行时条件图 | 响应编码后 mask + mask*sigmoid(delta) | 与当前特征尺度匹配 | 若基础 mask 非负，系数为 1 到 2 倍 | 调制 V 和空间分支，不替代 Q/K | `由网络产生，不单独保存` |
| `cumulative states` | 块内运行时记忆 | FullCAB 内逐块累计 | 空间态与光谱态各一份 | 进入新尺度重置为 None | 只连接同一 FullCAB 内的块 | `不写入 checkpoint` |

## 19. 每个控制量从哪里来、走到哪里

### 19.1 `spatial scale`

- 身份：固定常数。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：head_dim^(-1/2)。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：Python float。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：不训练。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：缩放窗口空间注意力 logits。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`不写入 state_dict`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。
- 变小时：影响取决于它进入的是分母、logits、乘法门还是偏置；不能把不同模型的结论互换。
- 变大时：必须先考虑 sigmoid、tanh、Softplus 或 Lipschitz 上界等约束，再讨论最终效果。
- 为零时：零可能表示关闭修正、均匀条件或普通残差路径，也可能因约束函数而永远取不到。
- 排查方法：先在 `__init__()` 找注册位置，再在 `forward()` 找读取点，最后在 `training.py::total_loss` 找是否进入损失。
- 是否随样本变化：先看身份 `固定常数`；动态预测量和运行时张量会随输入变化，直接参数本身不会按样本换一份。
- 是否随阶段变化：若来源中含阶段索引，应分别核对每个实例；共享模块产生不同阶段槽位不等于拥有多份模块参数。
- 原始值与有效值：源码真正使用的约束是 不训练，所以打印约束前数值不能直接代入最终公式。
- 梯度入口：只有 缩放窗口空间注意力 logits 最终连接到训练损失时，梯度才可能回到产生它的可训练模块。
- 梯度例外：被冻结参数、未被读取的输出通道或只记录到 diagnostics 的张量，可能存在于结构中却没有有效梯度。
- 广播含义：标量或 [B,1,1,1] 扩到空间维只表示同一控制值作用于多个像素，不表示网络预测了独立像素值。
- 物理边界：它不会替代固定 `calibrated_response`，除非当前源码明确把受限响应张量送入物理算子。
- 保存边界：`不写入 state_dict` 描述 checkpoint 身份；一次 forward 的临时数值不会因写入日志就成为模型参数。
- 对比实验：若要研究它的作用，应建立新模型版本或消融配置，不能直接删键后继续加载旧 checkpoint。
- 文档边界：这里说明代码机制，不提供训练后统计；当前项目没有可用于报告其真实分布的正式 checkpoint。
- 图中读法：第四图把它放在来源、约束或有效量节点；连到计算框的虚线表示条件，不是主重建张量。
- 最终核对：在源码中搜索精确属性名和类名，不搜索单个希腊字母，因为同名字母可能出现在完全不同的命名空间。

### 19.2 `temperature`

- 身份：直接训练参数。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：SPECATSpectralAttention。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：[heads,1,1]。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：无显式范围。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：乘光谱 logits，实际像逆温度。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`blocks.*.spectral.temperature`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。
- 变小时：影响取决于它进入的是分母、logits、乘法门还是偏置；不能把不同模型的结论互换。
- 变大时：必须先考虑 sigmoid、tanh、Softplus 或 Lipschitz 上界等约束，再讨论最终效果。
- 为零时：零可能表示关闭修正、均匀条件或普通残差路径，也可能因约束函数而永远取不到。
- 排查方法：先在 `__init__()` 找注册位置，再在 `forward()` 找读取点，最后在 `training.py::total_loss` 找是否进入损失。
- 是否随样本变化：先看身份 `直接训练参数`；动态预测量和运行时张量会随输入变化，直接参数本身不会按样本换一份。
- 是否随阶段变化：若来源中含阶段索引，应分别核对每个实例；共享模块产生不同阶段槽位不等于拥有多份模块参数。
- 原始值与有效值：源码真正使用的约束是 无显式范围，所以打印约束前数值不能直接代入最终公式。
- 梯度入口：只有 乘光谱 logits，实际像逆温度 最终连接到训练损失时，梯度才可能回到产生它的可训练模块。
- 梯度例外：被冻结参数、未被读取的输出通道或只记录到 diagnostics 的张量，可能存在于结构中却没有有效梯度。
- 广播含义：标量或 [B,1,1,1] 扩到空间维只表示同一控制值作用于多个像素，不表示网络预测了独立像素值。
- 物理边界：它不会替代固定 `calibrated_response`，除非当前源码明确把受限响应张量送入物理算子。
- 保存边界：`blocks.*.spectral.temperature` 描述 checkpoint 身份；一次 forward 的临时数值不会因写入日志就成为模型参数。
- 对比实验：若要研究它的作用，应建立新模型版本或消融配置，不能直接删键后继续加载旧 checkpoint。
- 文档边界：这里说明代码机制，不提供训练后统计；当前项目没有可用于报告其真实分布的正式 checkpoint。
- 图中读法：第四图把它放在来源、约束或有效量节点；连到计算框的虚线表示条件，不是主重建张量。
- 最终核对：在源码中搜索精确属性名和类名，不搜索单个希腊字母，因为同名字母可能出现在完全不同的命名空间。

### 19.3 `response mask`

- 身份：运行时条件图。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：响应编码后 mask + mask*sigmoid(delta)。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：与当前特征尺度匹配。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：若基础 mask 非负，系数为 1 到 2 倍。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：调制 V 和空间分支，不替代 Q/K。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`由网络产生，不单独保存`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。
- 变小时：影响取决于它进入的是分母、logits、乘法门还是偏置；不能把不同模型的结论互换。
- 变大时：必须先考虑 sigmoid、tanh、Softplus 或 Lipschitz 上界等约束，再讨论最终效果。
- 为零时：零可能表示关闭修正、均匀条件或普通残差路径，也可能因约束函数而永远取不到。
- 排查方法：先在 `__init__()` 找注册位置，再在 `forward()` 找读取点，最后在 `training.py::total_loss` 找是否进入损失。
- 是否随样本变化：先看身份 `运行时条件图`；动态预测量和运行时张量会随输入变化，直接参数本身不会按样本换一份。
- 是否随阶段变化：若来源中含阶段索引，应分别核对每个实例；共享模块产生不同阶段槽位不等于拥有多份模块参数。
- 原始值与有效值：源码真正使用的约束是 若基础 mask 非负，系数为 1 到 2 倍，所以打印约束前数值不能直接代入最终公式。
- 梯度入口：只有 调制 V 和空间分支，不替代 Q/K 最终连接到训练损失时，梯度才可能回到产生它的可训练模块。
- 梯度例外：被冻结参数、未被读取的输出通道或只记录到 diagnostics 的张量，可能存在于结构中却没有有效梯度。
- 广播含义：标量或 [B,1,1,1] 扩到空间维只表示同一控制值作用于多个像素，不表示网络预测了独立像素值。
- 物理边界：它不会替代固定 `calibrated_response`，除非当前源码明确把受限响应张量送入物理算子。
- 保存边界：`由网络产生，不单独保存` 描述 checkpoint 身份；一次 forward 的临时数值不会因写入日志就成为模型参数。
- 对比实验：若要研究它的作用，应建立新模型版本或消融配置，不能直接删键后继续加载旧 checkpoint。
- 文档边界：这里说明代码机制，不提供训练后统计；当前项目没有可用于报告其真实分布的正式 checkpoint。
- 图中读法：第四图把它放在来源、约束或有效量节点；连到计算框的虚线表示条件，不是主重建张量。
- 最终核对：在源码中搜索精确属性名和类名，不搜索单个希腊字母，因为同名字母可能出现在完全不同的命名空间。

### 19.4 `cumulative states`

- 身份：块内运行时记忆。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：FullCAB 内逐块累计。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：空间态与光谱态各一份。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：进入新尺度重置为 None。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：只连接同一 FullCAB 内的块。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`不写入 checkpoint`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。
- 变小时：影响取决于它进入的是分母、logits、乘法门还是偏置；不能把不同模型的结论互换。
- 变大时：必须先考虑 sigmoid、tanh、Softplus 或 Lipschitz 上界等约束，再讨论最终效果。
- 为零时：零可能表示关闭修正、均匀条件或普通残差路径，也可能因约束函数而永远取不到。
- 排查方法：先在 `__init__()` 找注册位置，再在 `forward()` 找读取点，最后在 `training.py::total_loss` 找是否进入损失。
- 是否随样本变化：先看身份 `块内运行时记忆`；动态预测量和运行时张量会随输入变化，直接参数本身不会按样本换一份。
- 是否随阶段变化：若来源中含阶段索引，应分别核对每个实例；共享模块产生不同阶段槽位不等于拥有多份模块参数。
- 原始值与有效值：源码真正使用的约束是 进入新尺度重置为 None，所以打印约束前数值不能直接代入最终公式。
- 梯度入口：只有 只连接同一 FullCAB 内的块 最终连接到训练损失时，梯度才可能回到产生它的可训练模块。
- 梯度例外：被冻结参数、未被读取的输出通道或只记录到 diagnostics 的张量，可能存在于结构中却没有有效梯度。
- 广播含义：标量或 [B,1,1,1] 扩到空间维只表示同一控制值作用于多个像素，不表示网络预测了独立像素值。
- 物理边界：它不会替代固定 `calibrated_response`，除非当前源码明确把受限响应张量送入物理算子。
- 保存边界：`不写入 checkpoint` 描述 checkpoint 身份；一次 forward 的临时数值不会因写入日志就成为模型参数。
- 对比实验：若要研究它的作用，应建立新模型版本或消融配置，不能直接删键后继续加载旧 checkpoint。
- 文档边界：这里说明代码机制，不提供训练后统计；当前项目没有可用于报告其真实分布的正式 checkpoint。
- 图中读法：第四图把它放在来源、约束或有效量节点；连到计算框的虚线表示条件，不是主重建张量。
- 最终核对：在源码中搜索精确属性名和类名，不搜索单个希腊字母，因为同名字母可能出现在完全不同的命名空间。

## 20. 数值变大、变小和为零时怎样理解

不能只看变量原始值。例如 logit 必须先经过 sigmoid，响应残差必须先经过 tanh，HQS alpha 必须先经过 Softplus。真正进入公式的“有效值”与源码中保存的原始参数可能不是同一个数。若本模型明确不存在 HQS alpha/beta，第四张图会直接写不存在，而不是用其他门控量冒名替代。

## 21. state_dict 前缀与 checkpoint 合同

上表最后一列给出稳定前缀。直接训练参数和注册 buffer 会出现在 state_dict；当前样本产生的 attention、残差、alpha/beta 数值通常不会单独保存，但产生它们的卷积或线性层权重会保存。删除“当前 forward 没用到”的注册层也可能改变键名，因此不能仅凭一次输出看起来相同就删模块。

严格加载要求参数名和形状完全一致。本版没有使用 strict=False，也没有迁移或重命名任何模型属性。

## 22. 一次完整执行的逐张量跟踪

1. 输入 measurement 为 [B,1,H,W]，固定 calibrated_response 为 [B,121,H,W]。
2. physical_initial() 若被本模型调用，会同时读取两者，得到 [B,121,H,W]，不是由 measurement 单独生成响应。
3. 模型特有参数或条件分支按身份证表产生当前样本所需的控制量。
4. 数据一致性、卷积主干或注意力模块读取这些量，输出新的 [B,121,H,W] 或中间特征。
5. 多尺度特征只有通道和空间尺度发生变化；物理波段数不能从普通 feature channel 数直接推断。
6. 多阶段模型把当前 X_t 放入 stage_outputs；单主链模型通常只返回最终 cube。
7. diagnostics 只保存训练或审计需要的附加量，不能自动解释为物理测量。
8. 最终 ReconstructionOutput.cube 仍为 [B,121,H,W]。

### 22.1 建议逐行观察的变量

| 观察时刻 | 应记录什么 | 为什么 |
|---|---|---|
| 进入 orward() | Y、Phi 的 shape/dtype/device | 先排除输入合同错误 |
| 物理初值后 | 最小值、最大值、是否有限 | 初值错误会污染所有后续阶段 |
| 参数分支输入 | 拼接通道数 | 防止把响应均值与完整响应混淆 |
| 约束函数前 | 原始 logit 或网络输出 | 区分优化变量与有效控制量 |
| 约束函数后 | 有效范围 | 核对 Softplus、sigmoid、tanh 是否生效 |
| 广播前 | 标量或阶段向量 shape | 判断它是全局、逐样本还是逐波段 |
| 广播后 | 与目标张量的可广播关系 | 防止把广播误解成独立预测 |
| 物理更新前 | measurement residual | 判断数据一致性实际修正方向 |
| 物理更新后 | 新 cube 与旧 cube 的差 | 判断控制量改变了多大步幅 |
| 先验入口 | feature channel 与空间尺寸 | 区分物理波段与学习特征 |
| 注意力前 | Q、K、V 的归一化维度 | 判断 logits 的数学意义 |
| 注意力后 | softmax 所在维度 | 判断每一行究竟对谁归一化 |
| 跳跃连接处 | 两端空间尺寸 | 拼接或相加前必须一致 |
| 跨阶段记忆处 | 来源阶段和目标模块 | 避免把时间记忆画成同阶段残差 |
| stage output 处 | 列表长度与每项 shape | 核对阶段数量和辅助监督 |
| diagnostics 处 | 键名、requires_grad | 返回不等于进入损失 |
| 	otal_loss 前 | cube、target 与辅助量 | 明确最终损失读取哪些对象 |
| backward 后 | 对应参数 grad 是否为 None | 区分冻结、未使用与数值为零 |
| 保存 checkpoint 前 | state_dict 键前缀 | 防止无意改变严格加载合同 |
| 推理结束 | 输出 shape 与有限性 | 结构通过不等于效果优秀 |

### 22.2 看到异常时按什么顺序排查

1. shape 错误先查输入合同，不要先调学习率。
2. 输出 NaN 先查约束前后的数值范围。
3. 某参数 grad is None 时先确认它是否被冻结。
4. 再确认对应运行时量是否被 orward() 读取。
5. 再确认该路径是否进入 	raining.py::total_loss。
6. 若只有某阶段无梯度，检查该阶段输出是否实际参与后续计算。
7. 若只有某些输出通道无梯度，检查输出是否被切片后丢弃。
8. 若 checkpoint 严格加载失败，先比较键名，再比较 shape。
9. 不要用 strict=False 跳过问题，因为这会掩盖模型版本变化。
10. 不要拿结构图中的示意数字替代一次真实 forward 的记录。

### 22.3 不能从一次打印直接推出什么

- 一次 alpha 较小，不能推出所有样本都强依赖测量修正。
- 一次 attention 较尖，不能推出模型已学到正确波段关系。
- 一个 gate 接近 0，不能推出整条记忆支路永远无用。
- 一个参数梯度非零，不能推出训练已经稳定或收敛。
- 输出数值有限，不能推出重建光谱在物理上正确。
- checkpoint 能加载，不能推出它与当前标定 release 匹配。
- validation 指标变好，不能替代独立测试与科研结论验证。
- 文档与源码一致，只说明解释对象明确，不说明论文主张成立。

## 23. 128x128 时怎样核对尺寸

把 =1,H=W=128$ 代入：measurement 是 [1,1,128,128]，响应和重建都是 [1,121,128,128]。若出现一半尺度则是 64x64，四分之一尺度是 32x32，十六分之一尺度是 8x8。第三张图负责列出本模型真实使用的尺度；第四张图只画控制量，不能把标量框误读成空间 feature map。

## 24. 人工数值例子：只理解路径，不代表训练结果

假设某控制量在约束前为 0.5：若它进入 sigmoid，有效值约为 0.622；若进入 tanh，有效值约为 0.462；若作为未约束 bias，则仍为 0.5；若作为 HQS 分母项，还必须与响应法向项相加。相同原始数字经过不同约束会有完全不同作用。

本例由人工指定，没有读取 est.pt，不能用于宣称模型训练后的真实参数分布。

## 25. stage_outputs、diagnostics 与训练损失

判断某个辅助量是否“真的训练到了”，不能只看它是否被返回。必须检查 	raining.py::total_loss 是否读取对应键，以及梯度能否沿该路径回到参数。没有被损失读取的诊断量只用于记录；被冻结参数即使出现在 state_dict 中也不会被优化器更新。

## 26. 第四张参数与条件流图怎样读

![参数与条件流](../../03_资源/十二模型_逐代码教材深入版_20260805/08_SPECAT-Cal-Full_4_参数与条件流.png)

从左向右依次读：来源、约束、有效量、进入的计算、输出或损失。橙色框是参数或条件，蓝色框是物理计算，紫色框是学习模块，绿色框是重建结果，灰色框说明 checkpoint 身份。虚线表示条件输入，不表示额外的主张量流。

## 27. 四张图与源码怎样互相核对

第一张只看完整样本流，第二张展开区别于其他模型的核心模块，第三张核对尺寸与阶段，第四张核对参数身份。任何图片为了可读性都可能省略普通卷积；一旦图、文字与代码冲突，以 $(System.Collections.Hashtable.Source) 和当前冻结源码为准。

## 28. 与其余模型比较时先比较什么

先比较是否显式调用物理数据更新，再比较控制量是样本动态预测还是全局直接训练参数，然后比较阶段是否共享、辅助输出是否进入损失。不要只按“都有 attention”或“都有 beta”归为同一类。

## 29. 初学者最常见的五个误解

1. 把所有 alpha 都当学习率。
2. 把所有 beta 都当噪声或偏置。
3. 把 feature channel 当成物理波段。
4. 把运行时 attention 矩阵当成 checkpoint 参数。
5. 把结构图中的示意数值当成训练后结果。

## 30. 哪些修改会破坏模型或 checkpoint

重命名注册属性、删除看似未用的模块、改变阶段数、改变通道数、改变 head 数、改变参数或 buffer 形状都会改变 state_dict 合同。调整公式顺序、随机数调用或浮点运算顺序即使键名不变，也可能破坏数值等价。本次只新增文档和图片。

## 31. 可以宣称和不能宣称的边界

可以宣称：本文档逐项核对了当前源码中的参数来源、形状、约束和调用路径。不能宣称：人工例子等于训练后参数；结构检查通过等于模型收敛；当前固定 K16 适配等于原论文官方实现的逐行复现；文档更详细等于科研结论已经成立。

### 本章读完后的自检

- 能否指出每个特殊量是输入、临时张量、动态预测、直接参数还是 buffer？
- 能否说出约束前的原始值与进入公式的有效值有什么区别？
- 能否说出它的完整 shape，而不只说“一个参数”？
- 能否指出它进入物理更新、注意力、FiLM、门控还是损失？
- 能否判断当前数值是否会随样本或阶段变化？
- 能否指出 checkpoint 保存的是该量本身还是产生它的网络？
- 能否解释同名字母为什么不能跨模型沿用定义？
- 能否从第四张图返回准确的 Python 类和方法？
- 能否区分“没有该参数”和“参数存在但当前输出未使用”？
- 能否明确人工例子、训练结果与科研结论三者的边界？
