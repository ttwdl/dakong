# SRNet-Cal-Full：逐代码教材版

[返回公共基础](00_阅读顺序与公共基础.md)

## 1. 这个模型究竟想解决什么

SRNet 是一次前向通过的编码器—解码器，不是多阶段展开网络。它一方面从原始 Y 和固定响应计算物理初值，另一方面把 Y 与 Phi_cal 分别编码后送入学习分支；学习分支最后预测一个 121 波段残差，加到物理初值上。

反射扩边只用于学习分支，以便三次下采样和上采样能够整齐对齐。物理初值始终使用未扩边的原始输入。光谱注意力会把空间维展平，再建立分头通道关系，不是给每一个像素单独建立一套 121×121 注意力。

当前模型是一次前向编码—解码，不使用展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

物理初值像一张有正确大体亮度但细节粗糙的底稿。SRNet 的双输入编码器学习测量纹理和响应条件，解码器预测需要补上的细节，最后只把这一残差加到底稿上。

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

论文结构适配。保留 SRNet 式编码解码与光谱注意力；输入合同改为测量加固定逐像素响应。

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

## 8. 整体流程图

![SRNet-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/07_SRNet-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![SRNet-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/07_SRNet-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `srnet.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![SRNet-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/07_SRNet-Cal-Full_3_张量尺寸.png)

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

![SRNet 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/07_SRNet-Cal-Full.png)

### 直觉与小例子

SRNet 有两条不同用途的路线：学习路线直接编码 $Y$ 和 $\Phi_{\mathrm{cal}}$，物理路线只计算 $X_0$，最后把学习路线预测的修正量加到 $X_0$ 上。

例如输入是 $128\times128$，学习路线先降到 $64\times64$，再经过三个编码尺度到 $8\times8$ 的 256 通道瓶颈；随后对称恢复到原尺寸。物理初值不跟着这条 U 形路线下采样，它一直保留为最终残差基线。

### 来源和当前项目边界

当前结构依据 HyperspecI 中 SRNet 的多尺度光谱注意力思想进行适配。相关成像工作见 *A bioinspired and biocompatible ultraviolet-to-visible spectral imaging system*，[Nature DOI: 10.1038/s41586-024-08109-1](https://doi.org/10.1038/s41586-024-08109-1)。当前代码把输入和输出合同改成固定 K16 芯片的逐像素宽带测量，不应写成论文相机或官方仓库的逐行复现。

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

### 输出、训练和旧图勘误

SRNet 没有 `stage_outputs`，`diagnostics` 只记录双输入、编码解码级数和最终残差融合等结构事实。训练和推理走同一条主链；训练模式只影响 PyTorch 的常规模块状态，本模型没有专门的训练分支。

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/07_SRNet-Cal-Full.png)

旧图主计算没有画反，但省略了两个关键边界：第一，学习分支直接编码 $Y$ 和 $\Phi_{\mathrm{cal}}$；第二，$X_0$ 只在末尾作为残差基线。旧图若让人以为 $X_0$ 也经过整套 SRNet 编码器，就是错误读法。

SRNet 与其他模型的主要区别是：它既不是显式 9 阶段展开，也不使用 FiLM、图传播或扩散。修改嵌入层、宽度、head 数、模块属性名或上下采样层都会改变 checkpoint 合同。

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

当前源码 SHA-256：`8f3b30fda5ea9b30eeda63c27a7516b66b18ad07fcd370117ec7f465fec7683f`。
