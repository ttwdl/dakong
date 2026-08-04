# SPECAT-Cal-Full：逐代码教材版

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

![SPECAT-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/08_SPECAT-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![SPECAT-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/08_SPECAT-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `specat.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![SPECAT-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/08_SPECAT-Cal-Full_3_张量尺寸.png)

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
