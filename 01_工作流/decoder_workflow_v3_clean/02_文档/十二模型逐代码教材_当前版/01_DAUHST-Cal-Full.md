> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，不改变模型源码、训练、损失和 checkpoint 参数键。人工数字只用于理解公式，不是训练后结果。
# DAUHST-Cal-Full：逐代码教材当前版

[返回公共基础](../../README.md) | [公共损失与指标](../../README.md)

本章源码锚点：`dauhst.py::FullDAUHST.forward`、`dauhst.py::HyPaNet.forward`、`imaging_physics.py::hqs_data_update`。

## 1. 这个模型究竟想解决什么

DAUHST 不是把一张灰度图直接丢给一个普通卷积网络。它先使用固定标定响应把测量反投影成一个有物理意义的高光谱初值，再把一次数据一致性更新和一次 HST 图像先验交替执行。这样，网络每个阶段都必须同时回答两个问题：当前重建能否重新解释测量，以及当前光谱立方体是否像真实场景。

HST 可以理解为带有 U-Net 尺度结构的光谱 Transformer。浅层保留细小纹理，中层扩大感受野，深层建立更远距离的关系；解码时再通过两条跳跃连接把丢失的空间细节送回来。当前实现中，48 通道尺度只做局部窗口注意力，96 和 192 通道尺度才同时使用局部与非局部注意力。

当前模型是9 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

假设桌面上一条很细的边缘在物理初值中已经大致出现，但部分波段亮度不准。数据更新先利用测量残差纠正整体能量，HST 再利用邻近像素和远距离区域的共同光谱规律修复细节。九个阶段重复的是这种“回到测量检查，再用先验整理”的过程，而不是把第九阶段送回第一阶段形成循环。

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

论文结构适配。保留深度展开、HQS 数据步和 HST 先验思想；原 CASSI 相机模型被替换为本项目固定 K16 芯片的逐像素响应算子。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`dauhst.py`。
- 主类：`dauhst.py::FullDAUHST`。
- 文件内主要类：`HSTHybridAttention`, `HSTFeedForward`, `HalfShuffleTransformerBlock`, `HSTPrior`, `HyPaNet`, `FullDAUHST`, `HSTWithAttention`。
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

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. 测量 Y：[ B,1,H,W ]
2. 固定响应 Phi_cal：[ B,121,H,W ]
3. 物理初值 X0：physical_initial
4. HyPaNet：产生 9 组 alpha/beta
5. 阶段 t 数据更新：hqs_data_update
6. 独立 HSTPrior[t]：图像先验
7. Xt 与 stage_outputs
8. 最终 X_hat：[ B,121,H,W ]

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

### 图 1：总流程

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/01_DAUHST-Cal-Full_1_总流程.png]]

先按图中编号读 `总流程`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 11. 数据一致性与模型先验怎样分工

DAUHST 的第 $t$ 阶段先把上一阶段重建记为 $Z_t$，计算测量残差：

$$
R_t=Y-A_{\Phi_{\mathrm{cal}}}(Z_t).
$$

HyPaNet 预测严格为正的 $\alpha_t$。HQS 更新为：

$$
U_t
=
Z_t+
A_{\Phi_{\mathrm{cal}}}^{\mathsf T}
\left(
\frac{R_t}
{\alpha_t+A_{\Phi_{\mathrm{cal}}}A_{\Phi_{\mathrm{cal}}}^{\mathsf T}}
\right).
$$

同一阶段的 $\beta_t$ 扩展成 `[B,1,H,W]` 条件图，与 $U_t$ 一起进入该阶段独立的 HST：

$$
X_t=\operatorname{HST}_t(U_t,\beta_t).
$$

$\alpha_t$ 进入 HQS 分母，$\beta_t$ 只条件化 HST；二者都不是新的标定响应。

## 12. 当前代码关键事实

### 直觉与小例子

DAUHST 先按物理公式把当前结果拉回测量约束，再让一个三尺度 Transformer 清理空间和光谱错误，重复 9 次。

例如当前结果经过相机算子后比真实测量偏小，HQS 数据步会把这部分残差通过伴随算子送回 121 个波段；HST 再利用图像纹理和波段相关性决定如何修复。

### 论文和本项目边界

结构思想来自 Cai 等人的 *Degradation-Aware Unfolding Half-Shuffle Transformer for Spectral Compressive Imaging*，NeurIPS 2022，[arXiv:2205.10102](https://arxiv.org/abs/2205.10102)。原论文针对 CASSI。当前代码保留 HQS、HyPaNet、Half-Shuffle 注意力、三尺度 HST 和 9 阶段展开，但把物理算子替换为当前固定 K16 逐像素宽带积分。

这叫结构适配，不是原官方代码的逐行复制。

### 源码阅读顺序和模块归属

- 源码：[dauhst.py](../../01_代码/decoder_v3/models/dauhst.py)
- 阅读顺序：`HyPaNet` → `HSTHybridAttention` → `HSTPrior` → `FullDAUHST.forward`
- `self.hypanet`：全模型一份。
- `self.priors`：9 个独立 `HSTPrior`，参数不共享。
- 参数量：11,990,931；状态项：602；阶段数：9。

### `forward()` 逐步执行

```python
检查 Y、Phi_cal 和 metadata
cube = physical_initial(Y, Phi_cal)
alphas, betas = HyPaNet(Y, Phi_cal)
for t in 0..8:
    updated = hqs_data_update(cube, Y, Phi_cal, alpha_t)
    beta_map = 把标量 beta_t 扩展为 [B,1,H,W]
    cube = HSTPrior[t](updated, beta_map)
    保存 cube 到 stage_outputs
返回第9阶段 cube
```

HQS 的当前实现严格是

$$
Z_t=X_{t-1}+A_{\Phi}^{\mathsf T}
\left[
\frac{Y-A_{\Phi}(X_{t-1})}
{\alpha_t+A_{\Phi}A_{\Phi}^{\mathsf T}}
\right],
\qquad \alpha_t>0.
$$

`HyPaNet` 只读取两通道摘要：$Y$ 和 $\Phi_{\mathrm{cal}}$ 的波段均值。它输出 9 个 $\alpha_t$ 和 9 个 $\beta_t$；$\beta_t$ 是 HST 的条件，不是响应修正。

### HST 尺寸

| 位置 | 一般尺寸 | 训练块为 128 时 |
|---|---|---|
| HST 输入 | `[B,122,H,W]` | `[B,122,128,128]` |
| 编码尺度 0 | `[B,48,H,W]` | `[B,48,128,128]` |
| 编码尺度 1 | `[B,96,H/2,W/2]` | `[B,96,64,64]` |
| 瓶颈 | `[B,192,H/4,W/4]` | `[B,192,32,32]` |
| 解码尺度 1 | `[B,96,H/2,W/2]` | `[B,96,64,64]` |
| 解码尺度 0 | `[B,48,H,W]` | `[B,48,128,128]` |
| 阶段输出 | `[B,121,H,W]` | `[B,121,128,128]` |

HST 会先把尺寸补到 4 的整数倍，完成两个下采样和两个上采样后再裁回原尺寸。48 通道块只有 1 个局部头；96 通道块有 1 个局部头和 1 个非局部头；192 通道块有 2 个局部头和 2 个非局部头。

### 当前结构边界

HST 必须完整保留 `e0`、`e1` 两条同尺度拼接跳连，并按“补到 4 的整数倍、两次下采样、两次上采样、裁回原尺寸”的顺序执行。48、96、192 通道尺度的局部头和非局部头数量不同，计算中间尺寸时必须以当前源码和本章尺寸表为准。

### 输出、误解和修改边界

`stage_outputs` 有 9 项；`diagnostics` 记录 `native_hqs` 和 HyPaNet 的两类输出。不要把 9 个阶段理解为同一个 HST 重复运行；代码中是 9 套参数。修改阶段数、HST 通道、模块属性名或注意力头分配都会改变 checkpoint 参数键或形状。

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

当前源码 SHA-256：`b3eb050cec96487493b93196b39849b76d971b1581aa97ad54402400c48198eb`。

> 本章按真实 `forward()` 顺序阅读：先看总流程，再看每个模块的文字、公式、尺寸和紧跟其后的图。公共物理、七项损失、正式指标和排名公式统一写在 [主 README](../../README.md) 中。

## 逐模块讲透

先不要背模块缩写。每张模块卡都沿同一条因果链阅读：**谁创建 -> 输入从哪里来 -> 内部逐步做什么 -> 输出到哪里 -> 梯度怎样返回 -> checkpoint 保存什么**。

### 1. HyPaNet：样本自适应超参数预测网络

#### 身份与来源

- **它是什么**：样本自适应超参数预测网络。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：DAUHST 论文结构中的超参数估计思想；当前项目把输入换成固定 K16 测量与标定响应摘要。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：主模型在 `self.hypanet` 中只创建一份，全部展开阶段共享它。
- **源码锚点**：`dauhst.py::HyPaNet.forward`。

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

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/01_DAUHST-Cal-Full_2_HyPaNet逐层.png]]

先按图中编号读 `HyPaNet逐层`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 2. HQS：物理数据一致性更新

#### 身份与来源

- **它是什么**：物理数据一致性更新。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：半二次分裂展开步骤，本项目调用统一相机算子。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`FullDAUHST.forward` 每阶段调用 `imaging_physics.py::hqs_data_update`。
- **源码锚点**：`imaging_physics.py::hqs_data_update`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：上一阶段 `cube [B,121,H,W]`、`Y [B,1,H,W]`、完整 `Phi_cal [B,121,H,W]`、当前 `alpha_t [B]`。

1. 用 `forward_operator` 得预测测量。
2. 计算 `Y-A_Phi(cube)`。
3. 分母为 `alpha_t + A_Phi A_Phi^T`。
4. 除法后用伴随算子反投影并加回 cube。

#### 输出、去向与数值约束

- **输出**：`updated [B,121,H,W]`。
- **输出去向**：与 `beta_map` 一起进入当前阶段独立 HST。
- **范围与极端值**：`alpha_t>0`，分母中的响应法向项由完整响应逐像素确定。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：最终损失经 `updated` 回到 HyPaNet 与更早阶段。
- **运行时结果和 checkpoint**：HQS 没有自身参数；算子由源码和 metadata 决定。
- **训练/推理差异**：训练与推理公式相同。

#### 初学者最容易误解的地方

不是普通学习率，也不是把 measurement 直接复制 121 次。

#### 人工数值例子

固定其他量时，alpha 越小，测量残差修正越强。 **这个例子只用于理解计算，不是训练后模型输出。**

### 3. HSTPrior：三尺度重建先验

#### 身份与来源

- **它是什么**：三尺度重建先验。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：DAUHST 的 HST U-Net 先验。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`self.priors[0..8]`，九份参数互不共享。
- **源码锚点**：`dauhst.py::HSTPrior.forward`。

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

### 图 3：HST三尺度与跳连

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/01_DAUHST-Cal-Full_3_HST三尺度与跳连.png]]

先按图中编号读 `HST三尺度与跳连`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 4. HalfShuffleTransformerBlock：半混洗注意力块

#### 身份与来源

- **它是什么**：半混洗注意力块。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：DAUHST 的 HS-MSA 与卷积前馈块。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：HST 每个尺度各创建一个块。
- **源码锚点**：`dauhst.py::HalfShuffleTransformerBlock.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：特征 `[B,C,h,w]`，C 为 48、96 或 192。

1. GroupNorm。
2. 局部和可用时的非局部注意力，加残差。
3. 第二次 GroupNorm。
4. 1x1 扩展、depthwise 3x3、1x1 收缩的 FFN，再加残差。

#### 输出、去向与数值约束

- **输出**：形状不变的 `[B,C,h,w]`。
- **输出去向**：送往同尺度下采样、上采样或输出。
- **范围与极端值**：固定缩放为 `48^{-1/2}`；48 通道仅局部头，96/192 同时含局部和非局部头。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：残差连接让梯度可沿恒等支路和注意力/FFN 支路返回。
- **运行时结果和 checkpoint**：保存 query/key_value/output、norm 和 FFN 卷积参数。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

Half-Shuffle 描述的是注意力头分组，不是把一半波段随机打乱。

#### 人工数值例子

C=96 时 2 个头被分成 1 个局部头和 1 个非局部头。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 4：Half-Shuffle局部与非局部注意力

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/01_DAUHST-Cal-Full_4_Half-Shuffle局部与非局部注意力.png]]

先按图中编号读 `Half-Shuffle局部与非局部注意力`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 阶段、尺寸和跨阶段关系

前面的模块已经解释单阶段内部计算；这一节只说明阶段之间如何传递结果，不把阶段循环误画成 U-Net 尺度循环。

### 图 5：九阶段尺寸与共享关系

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/01_DAUHST-Cal-Full_5_九阶段尺寸与共享关系.png]]

先按图中编号读 `九阶段尺寸与共享关系`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 训练损失如何读取本模型输出

最终重建张量由 `ReconstructionOutput.reconstruction` 交给 `objectives.py::normalized_core_loss`，计算公共七项归一化损失。

`stage_outputs` 与 `diagnostics` 是否增加专用损失，必须以 `training.py::total_loss` 对 `DAUHST-Cal-Full` 的实际分支为准。
### 图 6：梯度与checkpoint身份

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/01_DAUHST-Cal-Full_6_梯度与checkpoint身份.png]]

先按图中编号读 `梯度与checkpoint身份`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 本章完成后的自检

1. 能否不用模块名本身解释每个模块的职责？
2. 能否说出输入、每个关键中间张量和输出的形状？
3. 能否指出运行时量与 `state_dict` 参数的区别？
4. 能否沿最终损失反向说出梯度路径？
5. 能否指出训练和推理是否存在不同分支？

文档、技术图与代码一致，只能证明当前说明对象明确；不能证明训练已经完成、模型已经收敛或科研结论成立。
