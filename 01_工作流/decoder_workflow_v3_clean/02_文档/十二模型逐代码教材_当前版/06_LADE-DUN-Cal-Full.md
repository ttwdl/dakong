> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，不改变模型源码、训练、损失和 checkpoint 参数键。人工数字只用于理解公式，不是训练后结果。
# LADE-DUN-Cal-Full：逐代码教材当前版

[返回公共基础](../../README.md) | [公共损失与指标](../../README.md)

本章稳定源码锚点：`lade_dun.py::FullLADEDUN.forward`、`lade_dun.py::LatentDiffusionPrior.forward`、`training.py::total_loss`。

## 1. 这个模型究竟想解决什么

LADE-DUN 把训练分成潜空间预训练和正式展开重建两个阶段。第一阶段先让扩散式潜变量模块学会表示高光谱结构；正式训练时再让指定潜空间参数停止梯度更新，把它作为九阶段展开网络中的先验。

正式阶段包含 GCGAP 数据更新、二维卷积梯度学习器、逐像素学习响应和 Trident 先验。Trident 的五个空间位置依次是 H、H/2、H/4、H/2、H。跨阶段记忆通过门控注入对应尺度，不是把所有历史特征简单相加。

当前模型是9 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

先把潜空间模块理解为先学会一种“高光谱表达语言”。正式重建时，数据步负责忠于测量，梯度学习器负责形成新的立方体，Trident 再用预训练语言整理细节；指定参数停止梯度更新，保证这套语言不会在正式阶段被任意改写。

这个例子只帮助理解数据流，不是实验结果，也不能代替真实训练指标。

### 直觉示意图

这张图只帮助建立模型的白话直觉，不表示真实张量、参数、注意力热图或训练结果。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/06_LADE-DUN-Cal-Full_0_小白直觉.png]]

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

论文结构适配。保留潜空间预训练和展开先验思想；当前项目使用固定芯片算子，并以 Conv2d 实现梯度学习器。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`lade_dun.py`。
- 主类：`lade_dun.py::FullLADEDUN`。
- 文件内主要类：`ResidualBottleneck`, `WindowSpatialAttention`, `ChannelSelfAttention`, `CrossPriorAttention`, `TridentTransformer`, `LADETokenEncoder`, `LADETokenDecoder`, `LADETokenDenoiser`, `LatentDiffusionPrior`, `TridentUNetPrior`, `LADEGCGAP`, `FullLADEDUN`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `ResidualBottleneck` | 是 | `self, x: Tensor` | `body` |
| `WindowSpatialAttention` | 是 | `self, x: Tensor` | `depthwise`, `head_dim`, `heads`, `norm`, `output`, `qkv`, `scale`, `window_size` |
| `ChannelSelfAttention` | 是 | `self, x: Tensor` | `depthwise`, `norm`, `output`, `qkv`, `temperature` |
| `CrossPriorAttention` | 是 | `self, feature: Tensor, prior: Tensor | None` | `head_dim`, `heads`, `key_value`, `output`, `query`, `scale` |
| `TridentTransformer` | 是 | `self, x: Tensor, prior: Tensor | None=None` | `ffn`, `mix`, `prior`, `spatial`, `spatial_to_spectral`, `spectral`, `spectral_to_spatial` |
| `LADETokenEncoder` | 是 | `self, cube: Tensor` | `blocks`, `input`, `input_channels`, `token_mlp` |
| `LADETokenDecoder` | 是 | `self, tokens: Tensor, output_size: tuple[int, int]` | `body` |
| `LADETokenDenoiser` | 是 | `self, noisy: Tensor, condition: Tensor, timesteps: Tensor` | `max_period`, `net` |
| `LatentDiffusionPrior` | 是 | `self, cube: Tensor` | `_last_truth_shape`, `condition_encoder`, `denoiser`, `diffusion_steps`, `inference_steps`, `last_reverse_step_count`, `last_training_timesteps`, `linear_end`, `linear_start`, `... |
| `TridentUNetPrior` | 是 | `self, cube: Tensor, latent: Tensor, history: tuple[Tensor, ...] | None` | `bottleneck`, `decoder0`, `decoder1`, `down0`, `down1`, `encoder0`, `encoder1`, `fuse0`, `fuse1`, `input`, `output`, `stage_gates`, `trident_positions`, `up0`, `up1` |
| `LADEGCGAP` | 是 | `self, measurement: Tensor, cube: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `degradation_learning`, `gradient_learning`, `measurement_residual_fusion` |
| `FullLADEDUN` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `data_steps`, `latent_prior`, `priors`, `stages`, `training_phase` |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. 阶段 A：潜空间预训练
2. 保存 latent checkpoint
3. 让指定潜空间参数停止梯度更新
4. Y + 固定 Phi_cal
5. physical_initial：最小范数初值
6. 9 次 GCGAP
7. GradientLearning：直接产生新 cube
8. TridentPrior：读取不再更新的潜空间参数
9. 门控跨阶段记忆
10. 最终 X_hat

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

### 图 1：总流程

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/06_LADE-DUN-Cal-Full_1_总流程.png]]

先按图中编号读 `总流程`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 11. 数据一致性与模型先验怎样分工

LADE-DUN 不调用 HQS，也没有 DAUHST 式 $\alpha_t,\beta_t$。GCGAP 先预测内部响应：

$$
\Phi_t^{\mathrm{learned}}
=
\operatorname{project}
\left[
\Phi_{\mathrm{cal}}+D_t(Y,\Phi_{\mathrm{cal}})
\right].
$$

然后把预测测量、真实测量和二者残差拼接，得到学习后的单通道融合残差 $R_t^{\mathrm{fused}}$：

$$
R_t^{\mathrm{fused}}
=
F_t\left(
[A_{\Phi_t^{\mathrm{learned}}}(X_{t-1})-Y,
A_{\Phi_t^{\mathrm{learned}}}(X_{t-1}),Y]
\right).
$$

梯度学习器直接输出新的 cube：

$$
U_t
=
G_t\left(
[X_{t-1},
A_{\Phi_t^{\mathrm{learned}}}^{\mathsf T}(R_t^{\mathrm{fused}})]
\right).
$$

代码随后执行 Trident 先验：

$$
(X_t,H_t)=\operatorname{TridentPrior}_t(U_t,Z,H_{t-1}).
$$

这里没有额外的 $X_{t-1}+U_t$ 外部残差相加。$Z$ 是扩散潜变量条件，不能与 HQS 的参数命名空间混用。

## 12. 当前代码关键事实

### 模型直觉

LADE-DUN 先学习一个 16 个 token 的高光谱潜先验；正式重建时只用 $Y$ 和固定响应生成条件 token，经 16 步反向扩散得到先验，再注入 9 个物理展开阶段。

### 来源和两阶段训练

来源是 Wu 等人的 *Latent Diffusion Prior Enhanced Deep Unfolding for Snapshot Spectral Compressive Imaging*，ECCV 2024，[DOI](https://doi.org/10.1007/978-3-031-73414-4_10)。当前代码保留潜 token、条件扩散和 Trident 先验，但替换相机物理算子。

第一阶段 `latent_pretrain` 会使用真值编码器和解码器；第二阶段 `reconstruction` 及推理不把真值送进模型。不要把 `truth_encoder` 误写成推理输入。

### 构造和不参与梯度更新的参数

- 源码：[lade_dun.py](../../01_代码/decoder_v3/models/lade_dun.py)
- 1 个 `LatentDiffusionPrior`。
- 9 个独立 `LADEGCGAP`。
- 9 个独立 `TridentUNetPrior`。
- 第一阶段的五个跨阶段 gate 不参与梯度更新，因为没有上一阶段记忆。
- 瓶颈只有 1 个 prior token，query 不影响单 key softmax，因此对应 query 投影不参与梯度更新。
- 参数量：18,613,235；状态项：1,507。

### 潜空间预训练

真值和条件各有 121 通道，拼接为 242 通道，经 `pixel_unshuffle(4)` 后变成 $242\times16$ 通道，再编码为

$$
z_0\in\mathbb{R}^{B\times16\times256}.
$$

前向扩散为

$$
z_t=\sqrt{\bar\alpha_t}z_0+\sqrt{1-\bar\alpha_t}\,\epsilon.
$$

当前 beta schedule 是在 $\sqrt\beta$ 上等距采样后再平方。推理反向过程执行 16 步后验均值更新，不在每一步额外注入后验方差，因此不是普通随机 DDPM 采样的逐行复制。

### 正式推理与九阶段

```python
cube = physical_initial(Y, Phi_cal)
condition = condition_encoder(cube)          # [B,16,256]
latent = reverse_sample(condition)            # 16步
history = None
for t in 0..8:
    cube, learned_response = LADEGCGAP[t](Y, cube, Phi_cal)
    cube, history = TridentUNetPrior[t](cube, latent, history)
```

`LADEGCGAP` 的响应是

$$
\widetilde\Phi_t=\Pi(\Phi_{\mathrm{cal}}+f_t([Y,\Phi_{\mathrm{cal}}])),
$$

形状仍为 `[B,121,H,W]`。随后把三个单通道量拼接并融合：预测测量与真实测量的差、预测测量、真实测量。伴随回投影后，与当前 cube 拼成 242 通道，交给由 `Conv2d` 构成的梯度学习器。

特别注意：代码返回梯度学习器的输出作为新 cube，没有额外执行 `old_cube + update`。

### Trident 尺寸和 token

| 位置 | 特征尺寸（128 块） | token 数 |
|---|---|---|
| `e0` | `[B,48,128,128]` | 16 |
| `e1` | `[B,96,64,64]` | 4 |
| bottleneck | `[B,192,32,32]` | 1 |
| `d1` | `[B,96,64,64]` | 4 |
| `d0` | `[B,48,128,128]` | 16 |

跨阶段记忆通过

$$
F'_t=F_t+\sigma(g_t([F_t,H_{t-1}]))\odot H_{t-1}
$$

门控注入，不是简单全局相加。

### 当前数据更新和记忆边界

1. `physical_initial()` 只产生物理初值，GCGAP 是后续独立的数据学习器。
2. learned response 的形状是 `[B,121,H,W]`。
3. 梯度学习器全部使用 `Conv2d`。
4. 数据学习器的输出直接成为新的 `cube`，外部不会再执行一次 $X_{t-1}$ 残差相加。
5. Trident 五个空间位置固定为 $H,H/2,H/4,H/2,H$。
6. 跨阶段特征由 sigmoid gate 控制后注入对应尺度。

### 输出和不能推断的结论

`diagnostics` 返回 latent、训练阶段名、反向扩散步数和最后 learned operator。存在 16 步扩散不等于训练已经学到可靠材料先验；这仍需独立实验指标证明。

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

当前源码 SHA-256：`0210409d6e9f44a88e1f531ac17eb398c8330f96bfcb649ac34011284c091fff`。

> 本章按真实 `forward()` 顺序阅读：先看总流程，再看每个模块的文字、公式、尺寸和紧跟其后的图。公共物理、七项损失、正式指标和排名公式统一写在 [主 README](../../README.md) 中。

## 逐模块讲透

先不要背模块缩写。每张模块卡都沿同一条因果链阅读：**谁创建 -> 输入从哪里来 -> 内部逐步做什么 -> 输出到哪里 -> 梯度怎样返回 -> checkpoint 保存什么**。

### 1. LADETokenEncoder：潜变量token编码器

#### 身份与来源

- **它是什么**：潜变量token编码器。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：LADE-DUN 的 latent 表示组件。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：condition encoder 读物理初值；truth encoder 只在潜空间预训练读真值。
- **源码锚点**：`lade_dun.py::LADETokenEncoder.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：cube `[B,121,H,W]`。

1. 卷积提取空间特征。
2. 自适应汇聚形成16个位置。
3. 投影每个 token 到256维。

#### 输出、去向与数值约束

- **输出**：`[B,16,256]` tokens。
- **输出去向**：condition tokens 进入扩散去噪；truth tokens 只用于训练目标。
- **范围与极端值**：16是token数，256是每个token维度，都不是扩散步数。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：重建阶段回到 condition encoder；truth target 在对齐处 detach。
- **运行时结果和 checkpoint**：保存 condition/truth encoder 参数；训练阶段按流程切换是否参与梯度更新。
- **训练/推理差异**：推理不读取真值分支。

#### 初学者最容易误解的地方

16 tokens、256维、16扩散步是三种不同数字。

#### 人工数值例子

一个样本输出16行，每行256个学习特征。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 2：TokenEncoder与16乘256

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/06_LADE-DUN-Cal-Full_2_TokenEncoder与16乘256.png]]

先按图中编号读 `TokenEncoder与16乘256`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 2. LatentDiffusionPrior：潜空间扩散先验

#### 身份与来源

- **它是什么**：潜空间扩散先验。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：LADE-DUN 的扩散先验适配。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：主模型创建一份 diffusion prior。
- **源码锚点**：`lade_dun.py::LatentDiffusionPrior.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：condition tokens；潜预训练时另有 truth tokens。

1. 固定16步 beta schedule。
2. alpha=1-beta，累计 alpha_bar。
3. 训练前向加噪并预测噪声/目标。
4. 重建时从噪声状态按后验均值反向采样。
5. 当前不额外注入后验方差噪声。

#### 输出、去向与数值约束

- **输出**：重建用 latent tokens。
- **输出去向**：按16/4/1 token尺度条件化 Trident。
- **范围与极端值**：beta/alpha/alpha_bar 是注册 buffer，不是 HQS alpha/beta。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：训练按 latent pretrain 与 reconstruction 两个阶段选择路径。
- **运行时结果和 checkpoint**：保存 diffusion buffers 与 denoiser 参数。
- **训练/推理差异**：训练可能读 truth 分支；推理只读条件和反向均值路径。

#### 初学者最容易误解的地方

当前采样并非每步都额外加入随机后验噪声。

#### 人工数值例子

beta=0.01 时 alpha=0.99；alpha_bar 是此前所有 alpha 的乘积。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 3：扩散schedule

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/06_LADE-DUN-Cal-Full_3_扩散schedule.png]]

先按图中编号读 `扩散schedule`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 图 4：反向后验均值采样

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/06_LADE-DUN-Cal-Full_4_反向后验均值采样.png]]

先按图中编号读 `反向后验均值采样`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 3. LADEGCGAP：学习式数据更新器

#### 身份与来源

- **它是什么**：学习式数据更新器。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：LADE-DUN 的 GCGAP 数据模块。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`self.gradient_steps[t]` 每阶段独立。
- **源码锚点**：`lade_dun.py::LADEGCGAP.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：cube、Y、固定响应与 metadata。

1. 预测 `[B,121,H,W]` 逐像素 learned_response。
2. 用 Conv2d 梯度学习器融合 cube、测量残差反投影等信息。
3. 直接把梯度学习器输出作为新 cube。

#### 输出、去向与数值约束

- **输出**：新 cube `[B,121,H,W]`。
- **输出去向**：进入 Trident 先验。
- **范围与极端值**：不是121x121矩阵，不是Conv3d，也没有外部 `cube + delta`。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失经新 cube 回传。
- **运行时结果和 checkpoint**：保存 `gradient_steps.*`。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

名称含 GAP 不代表当前初始化由 GCGAP 产生；物理初值仍由 physical_initial。

#### 人工数值例子

输出和输入同形，但语义是替换后的新 cube。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 5：GCGAP二维数据更新

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/06_LADE-DUN-Cal-Full_5_GCGAP二维数据更新.png]]

先按图中编号读 `GCGAP二维数据更新`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 4. TridentUNetPrior：五位置三叉先验与门控记忆

#### 身份与来源

- **它是什么**：五位置三叉先验与门控记忆。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：LADE-DUN 的学习先验。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`self.priors[t]` 每阶段独立，stage_gates 控制上一阶段记忆。
- **源码锚点**：`lade_dun.py::TridentUNetPrior.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：GCGAP cube、latent tokens、上一阶段五位置 history。

1. H位置处理。
2. 下采样到H/2。
3. 下采样到H/4。
4. 上采样回H/2并融合。
5. 上采样回H并输出。
6. 每个位置用 sigmoid gate 注入对应历史。

#### 输出、去向与数值约束

- **输出**：阶段 cube 与五位置新 history。
- **输出去向**：进入下一阶段或最终输出。
- **范围与极端值**：空间序列是 H,H/2,H/4,H/2,H；第0阶段无历史，其门不参与梯度更新。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：后续损失经门控回传；第0阶段的门不更新。
- **运行时结果和 checkpoint**：保存 `priors.*` 与 `stage_gates.*`。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

跨阶段记忆不是把所有尺度简单全局相加。

#### 人工数值例子

gate sigmoid为0时不注入历史，为1时完整注入对应变换结果。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 6：Trident五位置

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/06_LADE-DUN-Cal-Full_6_Trident五位置.png]]

先按图中编号读 `Trident五位置`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 图 7：阶段门控记忆

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/06_LADE-DUN-Cal-Full_7_阶段门控记忆.png]]

先按图中编号读 `阶段门控记忆`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 训练损失如何读取本模型输出

最终重建张量由 `ReconstructionOutput.reconstruction` 交给 `objectives.py::normalized_core_loss`，计算公共七项归一化损失。

`stage_outputs` 与 `diagnostics` 是否增加专用损失，必须以 `training.py::total_loss` 对 `LADE-DUN-Cal-Full` 的实际分支为准。
### 图 8：潜预训练与重建训练路径

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/06_LADE-DUN-Cal-Full_8_潜预训练与重建训练路径.png]]

先按图中编号读 `潜预训练与重建训练路径`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 本章完成后的自检

1. 能否不用模块名本身解释每个模块的职责？
2. 能否说出输入、每个关键中间张量和输出的形状？
3. 能否指出运行时量与 `state_dict` 参数的区别？
4. 能否沿最终损失反向说出梯度路径？
5. 能否指出训练和推理是否存在不同分支？

文档、技术图与代码一致，只能证明当前说明对象明确；不能证明训练已经完成、模型已经收敛或科研结论成立。
