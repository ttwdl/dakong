# DAUHST-SA-121-Full：逐代码教材版

[返回公共基础](00_阅读顺序与公共基础.md)

## 1. 这个模型究竟想解决什么

SA-121 保留 DAUHST 的九阶段结构，但把额外关系注意力直接放在 121 个真实光谱通道上。它不先压缩到 64 维 latent 空间，因此注意力矩阵的行列可以解释为当前 121 个通道之间的学习关系。

Q 和 K 沿展平后的空间维归一化，V 不做同样归一化。关系矩阵由 K 与 Q 的转置乘积得到，softmax 位于最后一个波段关系维度。任何画出的 121×121 热图若不是从 checkpoint 实际导出，都只能标成结构示意。

当前模型是9 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

如果第 30 和第 31 个波段在大量空间位置上表现相近，注意力可能学习到较强联系；但代码结构本身不能证明训练后一定出现这种关系，更不能把示意热图当成材料光谱相关性的实验结果。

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

本项目新增候选。继承当前 DAUHST，并在 121 通道空间加入直接关系注意力。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`dauhst_sa_121.py`。
- 主类：`dauhst_sa_121.py::FullDAUHSTSA121`。
- 文件内主要类：`HSTHybridAttention`, `HSTFeedForward`, `HalfShuffleTransformerBlock`, `HSTPrior`, `HyPaNet`, `FullDAUHST`, `HSTWithAttention`, `Direct121AttentionPrior`, `FullDAUHSTSA121`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `HSTHybridAttention` | 是 | `self, feature: Tensor` | `head_dim`, `heads`, `key_value`, `local_heads`, `nonlocal_heads`, `output`, `query`, `scale`, `window_size` |
| `HSTFeedForward` | 是 | `self, feature: Tensor` | `net` |
| `HalfShuffleTransformerBlock` | 是 | `self, feature: Tensor` | `attention`, `ffn`, `has_local_msa`, `has_nonlocal_msa`, `norm_attention`, `norm_ffn` |
| `HSTPrior` | 是 | `self, cube: Tensor, conditioning: Tensor | None=None` | `bottleneck`, `decoder0`, `decoder1`, `down0`, `down1`, `encoder0`, `encoder1`, `fuse0`, `fuse1`, `input`, `num_blocks`, `output`, `scales`, `up0`, `up1` |
| `HyPaNet` | 是 | `self, measurement: Tensor, response: Tensor` | `net`, `stages` |
| `FullDAUHST` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `hypanet`, `priors`, `stages` |
| `HSTWithAttention` | 是 | `self, cube: Tensor, conditioning: Tensor | None=None` | `attention`, `hst` |
| `Direct121AttentionPrior` | 是 | `self, cube: Tensor` | `k`, `last_attention_shape`, `output`, `q`, `v` |
| `FullDAUHSTSA121` | 是 | 无 | 无注册属性 |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. physical_initial X0
4. HyPaNet alpha/beta
5. 阶段 t HQS
6. 带注意力 HST
7. Direct121：AttentionPrior
8. 121 ch 关系更新
9. Xt
10. 9 个 stage_outputs

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

## 8. 整体流程图

![DAUHST-SA-121-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/12_DAUHST-SA-121-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![DAUHST-SA-121-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/12_DAUHST-SA-121-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `dauhst_sa_121.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![DAUHST-SA-121-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/12_DAUHST-SA-121-Full_3_张量尺寸.png)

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

![DAUHST-SA-121 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/12_DAUHST-SA-121-Full.png)

### 直觉与小例子

它同样保留完整 DAUHST，但在每阶段 HST 后显式计算一个 $121\times121$ 的波段关系矩阵：第 $i$ 行表示第 $i$ 个输出波段怎样汇聚 121 个 value 波段的信息。

这里的 $121\times121$ 是波段关系，不是图像空间的 121 像素乘 121 像素，也不是芯片排布。

### 来源和项目新增边界

九阶段 HQS、HyPaNet 和 HST 来自 DAUHST 的结构适配；`Direct121AttentionPrior` 是本项目新增候选。不能把 “DAUHST-SA-121” 写成已有论文模型，也不能把它的表现当成已有文献结论。

### 构造关系

- 源码：[dauhst_sa_121.py](../../01_代码/decoder_v3/models/dauhst_sa_121.py)
- 阅读顺序：`Direct121AttentionPrior.forward` → `HSTWithAttention.forward` → `FullDAUHST.forward`。
- 一份 `HyPaNet` 由九阶段共享。
- 9 个完整 HST 和 9 个 `Direct121AttentionPrior` 均阶段独立。
- Q、K、V 是三个 121 组逐通道 $3\times3$ 卷积；输出为 $1\times1$ 卷积。
- 参数量：12,153,192；状态项：647；阶段数：9。

### 逐代码数据流

```python
updated_t = HQS(X_(t-1), Y, Phi_cal, alpha_t)
hst_t = HSTPrior[t](updated_t, beta_t_map)
q = depthwise_conv_q(hst_t).flatten(HW)
k = depthwise_conv_k(hst_t).flatten(HW)
v = depthwise_conv_v(hst_t).flatten(HW)
q = normalize(q, dim=spatial)
k = normalize(k, dim=spatial)
attention = softmax(q @ k.T, dim=last_band_relation)
delta = Conv1x1(reshape(attention @ v))
X_t = hst_t + delta
```

公式为

$$
\overline Q_{b,i,:}
=\frac{Q_{b,i,:}}{\lVert Q_{b,i,:}\rVert_2},
\qquad
\overline K_{b,j,:}
=\frac{K_{b,j,:}}{\lVert K_{b,j,:}\rVert_2},
$$

$$
M_{b,i,j}
=\operatorname{softmax}_{j}\!\left(
\overline Q_{b,i,:}\overline K_{b,j,:}^{\mathsf T}
\right),
$$

$$
X_t=H_t+W_o\!\left(M_tV_t\right).
$$

V 不做 L2 归一化。softmax 在最后一个波段关系维度 $j$ 上执行。

### 一般尺寸和 `128×128` 例子

| 张量 | 一般尺寸 | 128 块实例 |
|---|---|---|
| HST 输出 $H_t$ | `[B,121,H,W]` | `[B,121,128,128]` |
| 展平 Q/K/V | `[B,121,HW]` | `[B,121,16384]` |
| 注意力矩阵 $M_t$ | `[B,121,121]` | `[B,121,121]` |
| 注意力输出 | `[B,121,H,W]` | `[B,121,128,128]` |
| 阶段输出 $X_t$ | `[B,121,H,W]` | `[B,121,128,128]` |

`last_attention_shape` 只记录形状，不保存整张注意力矩阵到 `ReconstructionOutput`。因此文档不能假装从 checkpoint 读取了某张具体热图。

### 旧图误导和输出合同

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/12_DAUHST-SA-121-Full.png)

旧图主链大体正确，但对角型 $121\times121$ 热图只是示意。如果不醒目标注，读者会误以为它来自实际 checkpoint。当前审校图完全移除实验热图，只保留代码可证明的运算和形状。

`stage_outputs` 有 9 项；`diagnostics` 只记录阶段数、HQS 和 HyPaNet 输出类型。存在显式注意力矩阵不代表网络必然学到对角、平滑或物理正确的波段关系，必须从训练后的模型实际导出并分析才能下结论。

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

当前源码 SHA-256：`aca1baeb2e351d661f8b44992eac0766df9c426dd7baf9b5fbd1303cef10c68e`。
