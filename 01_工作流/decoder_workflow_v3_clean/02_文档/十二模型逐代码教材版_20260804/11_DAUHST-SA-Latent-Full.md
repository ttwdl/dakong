# DAUHST-SA-Latent-Full：逐代码教材版

[返回公共基础](00_阅读顺序与公共基础.md)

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

## 8. 整体流程图

![DAUHST-SA-Latent-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/11_DAUHST-SA-Latent-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![DAUHST-SA-Latent-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/11_DAUHST-SA-Latent-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `dauhst_sa_latent.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![DAUHST-SA-Latent-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/11_DAUHST-SA-Latent-Full_3_张量尺寸.png)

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

![DAUHST-SA-Latent 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/11_DAUHST-SA-Latent-Full.png)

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

### 旧图直接错误与修改边界

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/11_DAUHST-SA-Latent-Full.png)

旧图在 Stage 2、Stage 3 附近重复或错放 $X_2$、$X_3$，会破坏阶段编号。正确编号始终是 $X_0$ 进入第 1 阶段，第 $t$ 阶段输出 $X_t$，直到 $X_9$。每一阶段都是 HQS → 完整 HST → 64 通道 adapter。

新图不再把 64 通道画成物理波段或扩散变量。修改 adapter 通道数、残差块数、阶段属性名或 HST 结构都会改变 checkpoint。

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

当前源码 SHA-256：`50dea3f7e2a22cfe01fe3b2a801fdf7da66b6ae762200df546d753203fe0164b`。
