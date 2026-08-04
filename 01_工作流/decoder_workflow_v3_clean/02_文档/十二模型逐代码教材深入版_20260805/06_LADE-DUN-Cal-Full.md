> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，模型源码、训练、损失、参数键和 checkpoint 合同没有改变。人工数字只用于理解公式，不是训练后结果。
# LADE-DUN-Cal-Full：逐代码教材深入版

[返回公共基础](00_阅读顺序与公共基础.md)

## 1. 这个模型究竟想解决什么

LADE-DUN 把训练分成潜空间预训练和正式展开重建两个阶段。第一阶段先让扩散式潜变量模块学会表示高光谱结构；正式训练时再冻结指定潜空间参数，把它作为九阶段展开网络中的先验。

正式阶段包含 GCGAP 数据更新、二维卷积梯度学习器、逐像素学习响应和 Trident 先验。Trident 的五个空间位置依次是 H、H/2、H/4、H/2、H，没有旧图中的 H/8 或 H/16。跨阶段记忆通过门控注入对应尺度，不是把所有历史特征简单相加。

当前模型是9 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

先把潜空间模块理解为先学会一种“高光谱表达语言”。正式重建时，数据步负责忠于测量，梯度学习器负责形成新的立方体，Trident 再用预训练语言整理细节；冻结参数保证这套语言不会在正式阶段被任意改写。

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
3. 冻结指定潜空间参数
4. Y + 固定 Phi_cal
5. physical_initial：最小范数初值
6. 9 次 GCGAP
7. GradientLearning：直接产生新 cube
8. TridentPrior：读取冻结潜空间参数
9. 门控跨阶段记忆
10. 最终 X_hat

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

## 8. 整体流程图

![LADE-DUN-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材深入版_20260805/06_LADE-DUN-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![LADE-DUN-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材深入版_20260805/06_LADE-DUN-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `lade_dun.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![LADE-DUN-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材深入版_20260805/06_LADE-DUN-Cal-Full_3_张量尺寸.png)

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

![LADE-DUN 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/06_LADE-DUN-Cal-Full.png)

### 模型直觉

LADE-DUN 先学习一个 16 个 token 的高光谱潜先验；正式重建时只用 $Y$ 和固定响应生成条件 token，经 16 步反向扩散得到先验，再注入 9 个物理展开阶段。

### 来源和两阶段训练

来源是 Wu 等人的 *Latent Diffusion Prior Enhanced Deep Unfolding for Snapshot Spectral Compressive Imaging*，ECCV 2024，[DOI](https://doi.org/10.1007/978-3-031-73414-4_10)。当前代码保留潜 token、条件扩散和 Trident 先验，但替换相机物理算子。

第一阶段 `latent_pretrain` 会使用真值编码器和解码器；第二阶段 `reconstruction` 及推理不把真值送进模型。不要把 `truth_encoder` 误写成推理输入。

### 构造和冻结参数

- 源码：[lade_dun.py](../../01_代码/decoder_v3/models/lade_dun.py)
- 1 个 `LatentDiffusionPrior`。
- 9 个独立 `LADEGCGAP`。
- 9 个独立 `TridentUNetPrior`。
- 第一阶段的五个跨阶段 gate 冻结，因为没有上一阶段记忆。
- 瓶颈只有 1 个 prior token，query 不影响单 key softmax，因此对应 query 投影被冻结。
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

### 旧图直接错误

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/06_LADE-DUN-Cal-Full.png)

1. `physical_initial()` 不是 GCGAP 初始化。
2. learned response 是 `[B,121,H,W]`，不是 $121\times121$ 内部矩阵。
3. 梯度学习器是 `Conv2d`，不是 3D CNN。
4. 数据学习器输出不会在外部再与 $X_{t-1}$ 相加。
5. 五个空间位置是 $H,H/2,H/4,H/2,H$，不是 $H,H/2,H/4,H/8,H/16$。
6. 历史是 gate 控制的注入，不是简单的“global memory add”。

### 输出和不能推断的结论

`diagnostics` 返回 latent、训练阶段名、反向扩散步数和最后 learned operator。存在 16 步扩散不等于训练已经学到可靠材料先验；这仍需独立实验指标证明。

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

当前源码 SHA-256：`0210409d6e9f44a88e1f531ac17eb398c8330f96bfcb649ac34011284c091fff`。

## 17. 阅读本章前先建立参数地图

本模型的执行阶段关系是：9 个重建阶段；另有 16 步 latent diffusion schedule。本章以下内容以 `lade_dun.py::FullLADEDUN.forward` 为主入口，并与 `protocol.py`、`training.py::total_loss` 交叉核对。先分清输入张量、运行时结果、动态预测量、直接训练参数和固定常数，再读公式。

## 18. 特殊符号与控制量身份证总表

| 名称 | 身份 | 来源 | 形状 | 约束 | 去向 | state_dict / checkpoint |
|---|---|---|---|---|---|---|
| `diffusion beta_t` | 固定 buffer | 16 步 schedule | [16] | 预设小正数 | 决定前向 latent 加噪强度；不是 HQS beta | `diffusion.betas buffer` |
| `diffusion alpha_t` | 固定 buffer | 1-beta_t | [16] | 0 到 1 | 构成 alpha_cumprod 与后验均值系数 | `diffusion.alphas / alpha_cumprod` |
| `stage_gates` | 直接训练参数 | 跨阶段记忆门，首阶段冻结 | 按阶段和位置的标量参数 | sigmoid 后 0 到 1 | 控制上一阶段记忆注入量 | `stage_gates.*` |
| `temperature` | 直接训练参数 | ChannelSelfAttention | [heads,1,1] | 无显式范围 | 乘 logits，行为近似逆温度 | `priors.*.*.temperature` |
| `latent alignment gamma_1` | 训练日志名称 | training.py::total_loss | 标量权重说明 | 不是 nn.Parameter | 标记 latent 对齐损失项，不是网络统一 gamma | `不写入模型 state_dict` |

## 19. 每个控制量从哪里来、走到哪里

### 19.1 `diffusion beta_t`

- 身份：固定 buffer。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：16 步 schedule。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：[16]。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：预设小正数。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：决定前向 latent 加噪强度；不是 HQS beta。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`diffusion.betas buffer`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。
- 变小时：影响取决于它进入的是分母、logits、乘法门还是偏置；不能把不同模型的结论互换。
- 变大时：必须先考虑 sigmoid、tanh、Softplus 或 Lipschitz 上界等约束，再讨论最终效果。
- 为零时：零可能表示关闭修正、均匀条件或普通残差路径，也可能因约束函数而永远取不到。
- 排查方法：先在 `__init__()` 找注册位置，再在 `forward()` 找读取点，最后在 `training.py::total_loss` 找是否进入损失。
- 是否随样本变化：先看身份 `固定 buffer`；动态预测量和运行时张量会随输入变化，直接参数本身不会按样本换一份。
- 是否随阶段变化：若来源中含阶段索引，应分别核对每个实例；共享模块产生不同阶段槽位不等于拥有多份模块参数。
- 原始值与有效值：源码真正使用的约束是 预设小正数，所以打印约束前数值不能直接代入最终公式。
- 梯度入口：只有 决定前向 latent 加噪强度；不是 HQS beta 最终连接到训练损失时，梯度才可能回到产生它的可训练模块。
- 梯度例外：被冻结参数、未被读取的输出通道或只记录到 diagnostics 的张量，可能存在于结构中却没有有效梯度。
- 广播含义：标量或 [B,1,1,1] 扩到空间维只表示同一控制值作用于多个像素，不表示网络预测了独立像素值。
- 物理边界：它不会替代固定 `calibrated_response`，除非当前源码明确把受限响应张量送入物理算子。
- 保存边界：`diffusion.betas buffer` 描述 checkpoint 身份；一次 forward 的临时数值不会因写入日志就成为模型参数。
- 对比实验：若要研究它的作用，应建立新模型版本或消融配置，不能直接删键后继续加载旧 checkpoint。
- 文档边界：这里说明代码机制，不提供训练后统计；当前项目没有可用于报告其真实分布的正式 checkpoint。
- 图中读法：第四图把它放在来源、约束或有效量节点；连到计算框的虚线表示条件，不是主重建张量。
- 最终核对：在源码中搜索精确属性名和类名，不搜索单个希腊字母，因为同名字母可能出现在完全不同的命名空间。

### 19.2 `diffusion alpha_t`

- 身份：固定 buffer。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：1-beta_t。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：[16]。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：0 到 1。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：构成 alpha_cumprod 与后验均值系数。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`diffusion.alphas / alpha_cumprod`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。
- 变小时：影响取决于它进入的是分母、logits、乘法门还是偏置；不能把不同模型的结论互换。
- 变大时：必须先考虑 sigmoid、tanh、Softplus 或 Lipschitz 上界等约束，再讨论最终效果。
- 为零时：零可能表示关闭修正、均匀条件或普通残差路径，也可能因约束函数而永远取不到。
- 排查方法：先在 `__init__()` 找注册位置，再在 `forward()` 找读取点，最后在 `training.py::total_loss` 找是否进入损失。
- 是否随样本变化：先看身份 `固定 buffer`；动态预测量和运行时张量会随输入变化，直接参数本身不会按样本换一份。
- 是否随阶段变化：若来源中含阶段索引，应分别核对每个实例；共享模块产生不同阶段槽位不等于拥有多份模块参数。
- 原始值与有效值：源码真正使用的约束是 0 到 1，所以打印约束前数值不能直接代入最终公式。
- 梯度入口：只有 构成 alpha_cumprod 与后验均值系数 最终连接到训练损失时，梯度才可能回到产生它的可训练模块。
- 梯度例外：被冻结参数、未被读取的输出通道或只记录到 diagnostics 的张量，可能存在于结构中却没有有效梯度。
- 广播含义：标量或 [B,1,1,1] 扩到空间维只表示同一控制值作用于多个像素，不表示网络预测了独立像素值。
- 物理边界：它不会替代固定 `calibrated_response`，除非当前源码明确把受限响应张量送入物理算子。
- 保存边界：`diffusion.alphas / alpha_cumprod` 描述 checkpoint 身份；一次 forward 的临时数值不会因写入日志就成为模型参数。
- 对比实验：若要研究它的作用，应建立新模型版本或消融配置，不能直接删键后继续加载旧 checkpoint。
- 文档边界：这里说明代码机制，不提供训练后统计；当前项目没有可用于报告其真实分布的正式 checkpoint。
- 图中读法：第四图把它放在来源、约束或有效量节点；连到计算框的虚线表示条件，不是主重建张量。
- 最终核对：在源码中搜索精确属性名和类名，不搜索单个希腊字母，因为同名字母可能出现在完全不同的命名空间。

### 19.3 `stage_gates`

- 身份：直接训练参数。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：跨阶段记忆门，首阶段冻结。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：按阶段和位置的标量参数。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：sigmoid 后 0 到 1。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：控制上一阶段记忆注入量。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`stage_gates.*`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。
- 变小时：影响取决于它进入的是分母、logits、乘法门还是偏置；不能把不同模型的结论互换。
- 变大时：必须先考虑 sigmoid、tanh、Softplus 或 Lipschitz 上界等约束，再讨论最终效果。
- 为零时：零可能表示关闭修正、均匀条件或普通残差路径，也可能因约束函数而永远取不到。
- 排查方法：先在 `__init__()` 找注册位置，再在 `forward()` 找读取点，最后在 `training.py::total_loss` 找是否进入损失。
- 是否随样本变化：先看身份 `直接训练参数`；动态预测量和运行时张量会随输入变化，直接参数本身不会按样本换一份。
- 是否随阶段变化：若来源中含阶段索引，应分别核对每个实例；共享模块产生不同阶段槽位不等于拥有多份模块参数。
- 原始值与有效值：源码真正使用的约束是 sigmoid 后 0 到 1，所以打印约束前数值不能直接代入最终公式。
- 梯度入口：只有 控制上一阶段记忆注入量 最终连接到训练损失时，梯度才可能回到产生它的可训练模块。
- 梯度例外：被冻结参数、未被读取的输出通道或只记录到 diagnostics 的张量，可能存在于结构中却没有有效梯度。
- 广播含义：标量或 [B,1,1,1] 扩到空间维只表示同一控制值作用于多个像素，不表示网络预测了独立像素值。
- 物理边界：它不会替代固定 `calibrated_response`，除非当前源码明确把受限响应张量送入物理算子。
- 保存边界：`stage_gates.*` 描述 checkpoint 身份；一次 forward 的临时数值不会因写入日志就成为模型参数。
- 对比实验：若要研究它的作用，应建立新模型版本或消融配置，不能直接删键后继续加载旧 checkpoint。
- 文档边界：这里说明代码机制，不提供训练后统计；当前项目没有可用于报告其真实分布的正式 checkpoint。
- 图中读法：第四图把它放在来源、约束或有效量节点；连到计算框的虚线表示条件，不是主重建张量。
- 最终核对：在源码中搜索精确属性名和类名，不搜索单个希腊字母，因为同名字母可能出现在完全不同的命名空间。

### 19.4 `temperature`

- 身份：直接训练参数。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：ChannelSelfAttention。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：[heads,1,1]。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：无显式范围。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：乘 logits，行为近似逆温度。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`priors.*.*.temperature`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。
- 变小时：影响取决于它进入的是分母、logits、乘法门还是偏置；不能把不同模型的结论互换。
- 变大时：必须先考虑 sigmoid、tanh、Softplus 或 Lipschitz 上界等约束，再讨论最终效果。
- 为零时：零可能表示关闭修正、均匀条件或普通残差路径，也可能因约束函数而永远取不到。
- 排查方法：先在 `__init__()` 找注册位置，再在 `forward()` 找读取点，最后在 `training.py::total_loss` 找是否进入损失。
- 是否随样本变化：先看身份 `直接训练参数`；动态预测量和运行时张量会随输入变化，直接参数本身不会按样本换一份。
- 是否随阶段变化：若来源中含阶段索引，应分别核对每个实例；共享模块产生不同阶段槽位不等于拥有多份模块参数。
- 原始值与有效值：源码真正使用的约束是 无显式范围，所以打印约束前数值不能直接代入最终公式。
- 梯度入口：只有 乘 logits，行为近似逆温度 最终连接到训练损失时，梯度才可能回到产生它的可训练模块。
- 梯度例外：被冻结参数、未被读取的输出通道或只记录到 diagnostics 的张量，可能存在于结构中却没有有效梯度。
- 广播含义：标量或 [B,1,1,1] 扩到空间维只表示同一控制值作用于多个像素，不表示网络预测了独立像素值。
- 物理边界：它不会替代固定 `calibrated_response`，除非当前源码明确把受限响应张量送入物理算子。
- 保存边界：`priors.*.*.temperature` 描述 checkpoint 身份；一次 forward 的临时数值不会因写入日志就成为模型参数。
- 对比实验：若要研究它的作用，应建立新模型版本或消融配置，不能直接删键后继续加载旧 checkpoint。
- 文档边界：这里说明代码机制，不提供训练后统计；当前项目没有可用于报告其真实分布的正式 checkpoint。
- 图中读法：第四图把它放在来源、约束或有效量节点；连到计算框的虚线表示条件，不是主重建张量。
- 最终核对：在源码中搜索精确属性名和类名，不搜索单个希腊字母，因为同名字母可能出现在完全不同的命名空间。

### 19.5 `latent alignment gamma_1`

- 身份：训练日志名称。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：training.py::total_loss。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：标量权重说明。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：不是 nn.Parameter。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：标记 latent 对齐损失项，不是网络统一 gamma。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`不写入模型 state_dict`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。
- 变小时：影响取决于它进入的是分母、logits、乘法门还是偏置；不能把不同模型的结论互换。
- 变大时：必须先考虑 sigmoid、tanh、Softplus 或 Lipschitz 上界等约束，再讨论最终效果。
- 为零时：零可能表示关闭修正、均匀条件或普通残差路径，也可能因约束函数而永远取不到。
- 排查方法：先在 `__init__()` 找注册位置，再在 `forward()` 找读取点，最后在 `training.py::total_loss` 找是否进入损失。
- 是否随样本变化：先看身份 `训练日志名称`；动态预测量和运行时张量会随输入变化，直接参数本身不会按样本换一份。
- 是否随阶段变化：若来源中含阶段索引，应分别核对每个实例；共享模块产生不同阶段槽位不等于拥有多份模块参数。
- 原始值与有效值：源码真正使用的约束是 不是 nn.Parameter，所以打印约束前数值不能直接代入最终公式。
- 梯度入口：只有 标记 latent 对齐损失项，不是网络统一 gamma 最终连接到训练损失时，梯度才可能回到产生它的可训练模块。
- 梯度例外：被冻结参数、未被读取的输出通道或只记录到 diagnostics 的张量，可能存在于结构中却没有有效梯度。
- 广播含义：标量或 [B,1,1,1] 扩到空间维只表示同一控制值作用于多个像素，不表示网络预测了独立像素值。
- 物理边界：它不会替代固定 `calibrated_response`，除非当前源码明确把受限响应张量送入物理算子。
- 保存边界：`不写入模型 state_dict` 描述 checkpoint 身份；一次 forward 的临时数值不会因写入日志就成为模型参数。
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

![参数与条件流](../../03_资源/十二模型_逐代码教材深入版_20260805/06_LADE-DUN-Cal-Full_4_参数与条件流.png)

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
