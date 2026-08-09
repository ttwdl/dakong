> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，不改变模型源码、训练、损失和 checkpoint 参数键。人工数字只用于理解公式，不是训练后结果。
# DAUHST-SA-121-Full：逐代码教材当前版

[返回公共基础](../../README.md) | [公共损失与指标](../../README.md)

本章源码锚点：`dauhst_sa_121.py::FullDAUHSTSA121.forward`、`dauhst_sa_121.py::Direct121AttentionPrior.forward`、`imaging_physics.py::hqs_data_update`。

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

### 图 1：总流程

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/12_DAUHST-SA-121-Full_1_总流程.png]]

先按图中编号读 `总流程`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 11. 数据一致性与模型先验怎样分工

本模型先执行与 DAUHST 相同的 HQS 更新：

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

完整 HST 输出 $H_t$ 后，再建立真实的 $121\times121$ 波段关系：

$$
H_t=\operatorname{HST}_t(U_t,\beta_t),
$$

$$
Q_t=\operatorname{normalize}_{HW}(q_t(H_t)),
\qquad
K_t=\operatorname{normalize}_{HW}(k_t(H_t)),
$$

$$
M_t=\operatorname{softmax}(Q_tK_t^{\mathsf T}),
\qquad
M_t\in\mathbb R^{B\times121\times121},
$$

$$
X_t=H_t+o_t(M_tV_t).
$$

当前直接 121 波段注意力没有额外可训练 temperature；图中的关系矩阵只能是结构示意。

## 12. 当前代码关键事实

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

### 注意力示意和输出约定

本章和结构图只说明 $121\times121$ 注意力矩阵的运算与形状，不展示或暗示任何训练后热图。具体关系必须从实际 checkpoint 运行结果中导出。

`stage_outputs` 有 9 项；`diagnostics` 只记录阶段数、HQS 和 HyPaNet 输出类型。存在显式注意力矩阵不代表网络必然学到对角、平滑或物理正确的波段关系，必须从训练后的模型实际导出并分析才能下结论。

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

当前源码 SHA-256：`aca1baeb2e351d661f8b44992eac0766df9c426dd7baf9b5fbd1303cef10c68e`。

> 本章按真实 `forward()` 顺序阅读：先看总流程，再看每个模块的文字、公式、尺寸和紧跟其后的图。公共物理、七项损失、正式指标和排名公式统一写在 [主 README](../../README.md) 中。

## 逐模块讲透

先不要背模块缩写。每张模块卡都沿同一条因果链阅读：**谁创建 -> 输入从哪里来 -> 内部逐步做什么 -> 输出到哪里 -> 梯度怎样返回 -> checkpoint 保存什么**。

### 1. HyPaNet：样本自适应超参数预测网络

#### 身份与来源

- **它是什么**：样本自适应超参数预测网络。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：DAUHST 论文结构中的超参数估计思想；当前项目把输入换成固定 K16 测量与标定响应摘要。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：主模型 `self.hypanet` 一份，9阶段共享。
- **源码锚点**：`dauhst_sa_121.py::HyPaNet.forward`。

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

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/12_DAUHST-SA-121-Full_2_HyPaNet逐层.png]]

先按图中编号读 `HyPaNet逐层`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 2. HSTPrior：三尺度重建先验

#### 身份与来源

- **它是什么**：三尺度重建先验。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：DAUHST 的 HST U-Net 先验。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每个阶段的 `HSTWithAttention.hst` 各自创建一份，阶段之间不共享参数。
- **源码锚点**：`dauhst_sa_121.py::HSTPrior.forward`。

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

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/12_DAUHST-SA-121-Full_3_完整HST母体.png]]

先按图中编号读 `完整HST母体`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 3. HSTWithAttention：HST后追加直接波段注意力

#### 身份与来源

- **它是什么**：HST后追加直接波段注意力。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：本项目新增候选，保留完整DAUHST母体。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每阶段独立。
- **源码锚点**：`dauhst_sa_121.py::HSTWithAttention.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：HQS结果与beta条件。

1. 完整HST。
2. Direct121AttentionPrior。

#### 输出、去向与数值约束

- **输出**：阶段cube。
- **输出去向**：stage_outputs与下一阶段。
- **范围与极端值**：执行顺序不可颠倒。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失经HST与直接注意力回传。
- **运行时结果和 checkpoint**：保存每阶段两部分参数。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

它不是已有独立论文模型名。

#### 人工数值例子

九阶段各有独立QKV卷积。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 4：Depthwise QKV

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/12_DAUHST-SA-121-Full_4_Depthwise QKV.png]]

先按图中编号读 `Depthwise QKV`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 4. Direct121AttentionPrior：直接121波段关系注意力

#### 身份与来源

- **它是什么**：直接121波段关系注意力。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：本项目新增候选。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：每阶段一份。
- **源码锚点**：`dauhst_sa_121.py::Direct121AttentionPrior.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：HST输出 `[B,121,H,W]`。

1. 121组depthwise卷积分别生成Q/K/V。
2. Q/K沿空间维归一化，V不归一化。
3. 计算 `[B,121,121]` logits。
4. 在最后一个波段关系维softmax。
5. 按关系聚合V并残差输出。

#### 输出、去向与数值约束

- **输出**：`[B,121,H,W]`。
- **输出去向**：成为阶段输出。
- **范围与极端值**：当前没有额外可训练temperature。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失回到depthwise Q/K/V。
- **运行时结果和 checkpoint**：保存 `priors.t.attention.query/key/value/output.*`；关系矩阵不保存。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

图中的矩阵只能是结构示意，不能伪装成训练后热图。

#### 人工数值例子

每一行softmax后在121个来源波段上的权重和为1。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 5：121乘121关系与softmax维度

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/12_DAUHST-SA-121-Full_5_121乘121关系与softmax维度.png]]

先按图中编号读 `121乘121关系与softmax维度`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 阶段、尺寸和跨阶段关系

前面的模块已经解释单阶段内部计算；这一节只说明阶段之间如何传递结果，不把阶段循环误画成 U-Net 尺度循环。

### 图 6：九阶段尺寸与独立参数

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/12_DAUHST-SA-121-Full_6_九阶段尺寸与独立参数.png]]

先按图中编号读 `九阶段尺寸与独立参数`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 训练损失如何读取本模型输出

最终重建张量由 `ReconstructionOutput.reconstruction` 交给 `objectives.py::normalized_core_loss`，计算公共七项归一化损失。

`stage_outputs` 与 `diagnostics` 是否增加专用损失，必须以 `training.py::total_loss` 对 `DAUHST-SA-121-Full` 的实际分支为准。
### 图 7：梯度与checkpoint

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/12_DAUHST-SA-121-Full_7_梯度与checkpoint.png]]

先按图中编号读 `梯度与checkpoint`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 本章完成后的自检

1. 能否不用模块名本身解释每个模块的职责？
2. 能否说出输入、每个关键中间张量和输出的形状？
3. 能否指出运行时量与 `state_dict` 参数的区别？
4. 能否沿最终损失反向说出梯度路径？
5. 能否指出训练和推理是否存在不同分支？

文档、技术图与代码一致，只能证明当前说明对象明确；不能证明训练已经完成、模型已经收敛或科研结论成立。
