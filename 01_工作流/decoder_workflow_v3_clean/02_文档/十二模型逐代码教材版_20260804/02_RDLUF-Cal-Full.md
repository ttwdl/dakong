# RDLUF-Cal-Full：逐代码教材版

[返回公共基础](00_阅读顺序与公共基础.md)

## 1. 这个模型究竟想解决什么

RDLUF 把每个展开阶段拆成两个职责清楚的部分。RDLGD 负责根据测量残差做物理更新，MixS2 U-Net 负责在空间和光谱两个方向整理更新后的立方体。它比基础 DAUHST 更强调跨阶段的多尺度历史，而不是让每一阶段完全忘记前一阶段内部看到了什么。

历史不是只保存最终的 121 波段结果。先验网络会保存编码端和解码端的五个尺度特征，下一阶段在对应尺度通过 StageInteraction 注入。每个阶段仍拥有独立的 RDLGD 和 MixS2 先验参数，所以“使用历史”不等于“九个阶段共享同一个网络”。

当前模型是9 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

如果第一阶段在半分辨率尺度发现一条连续边缘，第二阶段不必仅从 X1 重新推断这条边缘。它还可以直接接收第一阶段该尺度的编码和解码特征，再结合新的测量残差继续修正。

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

论文结构适配。保留 RDLUF 的可学习梯度更新与跨阶段 MixS2 先验；成像算子、响应输入和元数据改为当前固定标定协议。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`rdluf.py`。
- 主类：`rdluf.py::FullRDLUF`。
- 文件内主要类：`HSTFeedForward`, `MixS2SpatialInception`, `MixS2SpectralBranch`, `MixS2Block`, `MixS2StageInteraction`, `MixS2UNetPrior`, `RDLGD`, `FullRDLUF`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `HSTFeedForward` | 是 | `self, feature: Tensor` | `net` |
| `MixS2SpatialInception` | 是 | `self, feature: Tensor` | `branches`, `norm` |
| `MixS2SpectralBranch` | 是 | `self, feature: Tensor, spatial_interaction: Tensor` | `depthwise`, `heads`, `norm`, `output`, `qkv`, `temperature` |
| `MixS2Block` | 是 | `self, feature: Tensor` | `ffn`, `norm_ffn`, `spatial_branch`, `spatial_output`, `spatial_to_spectral`, `spectral_branch`, `spectral_to_spatial` |
| `MixS2StageInteraction` | 是 | `self, feature: Tensor, previous_encoder: Tensor, previous_decoder: Tensor` | `gamma`, `phi`, `previous_decoder`, `previous_encoder` |
| `MixS2UNetPrior` | 是 | `self, cube: Tensor, history: tuple[Tensor, ...] | None=None` | `bottleneck`, `decoder0`, `decoder1`, `down0`, `down1`, `encoder0`, `encoder1`, `fuse0`, `fuse1`, `input`, `interaction0`, `interaction1`, `mixs2_positions`, `output`, `stage_in... |
| `RDLGD` | 是 | `self, measurement: Tensor, cube: Tensor, response: Tensor, metadata: SystemMetadata` | `degradation_residual`, `step_logit` |
| `FullRDLUF` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `data_steps`, `priors`, `stages` |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. physical_initial：得到 X0
4. 阶段 t 独立 RDLGD[t]
5. 测量残差与伴随
6. 独立 MixS2Prior[t]
7. 五尺度历史：送往 t+1
8. Xt / stage_outputs
9. 最终 X_hat

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

## 8. 整体流程图

![RDLUF-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/02_RDLUF-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![RDLUF-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/02_RDLUF-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `rdluf.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![RDLUF-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/02_RDLUF-Cal-Full_3_张量尺寸.png)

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

![RDLUF 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/02_RDLUF-Cal-Full.png)

### 直觉与小例子

RDLUF 在每个阶段先估计“固定响应仍可能剩下一点模型误差”，再做显式梯度更新，最后用 MixS2 U-Net 清理空间和光谱误差。

这里的内部响应只服务当前计算。它不是重新测量芯片，也不能替代标定 release。

### 来源和当前边界

来源是 Dong 等人的 *Residual Degradation Learning Unfolding Framework with Mixing Priors Across Spectral and Spatial for Compressive Spectral Imaging*，CVPR 2023，[CVF 论文页](https://openaccess.thecvf.com/content/CVPR2023/html/Dong_Residual_Degradation_Learning_Unfolding_Framework_With_Mixing_Priors_Across_Spectral_CVPR_2023_paper.html)。当前代码迁移 RDLGD、MixS2 和跨阶段记忆思想，物理算子换成固定 K16 宽带积分。

### 构造函数和共享关系

- 源码：[rdluf.py](../../01_代码/decoder_v3/models/rdluf.py)
- `data_steps`：9 个独立 `RDLGD`。
- `priors`：9 个独立 `MixS2UNetPrior`。
- 每个先验内部有 5 个 MixS2 位置和 5 个跨阶段交互模块。
- 第一阶段没有历史，因此第一阶段 `stage_interactions` 参数被冻结。
- 参数量：16,455,393；状态项：1,656。

### 精确主链

```python
cube = physical_initial(Y, Phi_cal)
history = None
for t in 0..8:
    cube, learned_response = RDLGD[t](Y, cube, Phi_cal)
    cube, history = MixS2UNetPrior[t](cube, history)
    保存 cube
```

RDLGD 先计算

$$
\Delta_t=0.05\tanh\!\left(f_t([Y,\Phi_{\mathrm{cal}}])\right),
$$

$$
\widetilde\Phi_t
=\Pi_{[\Phi_{\min},\Phi_{\max}]}
\left(\Phi_{\mathrm{cal}}+|\Phi_{\mathrm{cal}}|\odot\Delta_t\right).
$$

然后使用 $\widetilde\Phi_t$ 做有界梯度步：

$$
Z_t=X_{t-1}-\eta_tA_{\widetilde\Phi_t}^{\mathsf T}
\left(A_{\widetilde\Phi_t}(X_{t-1})-Y\right).
$$

每个阶段都从固定 $\Phi_{\mathrm{cal}}$ 重新估计 $\widetilde\Phi_t$，不会把上一阶段的响应继续累积。

### MixS2 尺寸和记忆

| 位置 | 128 训练块尺寸 | 历史来源 |
|---|---|---|
| `e0` | `[B,48,128,128]` | 上阶段 `e0` 和 `d0` |
| `e1` | `[B,96,64,64]` | 上阶段 `e1` 和 `d1` |
| bottleneck | `[B,192,32,32]` | 上阶段 bottleneck |
| `d1` | `[B,96,64,64]` | 上阶段 `e1` 和 `d1` |
| `d0` | `[B,48,128,128]` | 上阶段 `e0` 和 `d0` |

MixS2 的空间分支是四路 Inception，光谱分支在通道轴上计算注意力；两者相互调制，再经过 FFN。跨阶段记忆不是第二次曝光，只是上一阶段网络内部特征。

### 旧图勘误

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/02_RDLUF-Cal-Full.png)

旧图顶部弧线容易被读成 Stage 9 回到 Stage 1。当前代码没有这种循环；真实顺序只执行一次 `1→2→…→9`。旧图还没有强调 9 个 `RDLGD` 和 9 个先验各自拥有参数。

### 输出和不能宣称的结论

`diagnostics["last_learned_operator"]` 是最后一个阶段的内部算子。它不能被称为真实标定结果，也不能证明单张测量能够唯一反演芯片响应。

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

当前源码 SHA-256：`791b826de20176c5d1c26562b470fc1ba0779a87249b044095e500e49254f5d5`。
