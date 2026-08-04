# LADE-DUN-Cal-Full：逐代码教材版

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

![LADE-DUN-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/06_LADE-DUN-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![LADE-DUN-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/06_LADE-DUN-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `lade_dun.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![LADE-DUN-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/06_LADE-DUN-Cal-Full_3_张量尺寸.png)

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
