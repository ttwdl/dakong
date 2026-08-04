# MAUN-Cal-Full：逐代码教材版

[返回公共基础](00_阅读顺序与公共基础.md)

## 1. 这个模型究竟想解决什么

MAUN 在展开重建中加入了类似加速优化的动量。普通阶段只从上一阶段结果出发，MAUN 还观察前后两次结果的差值，再由通道注意力决定哪些变化值得继续沿用。它的目标不是盲目把步子迈大，而是让不同光谱通道拥有不同的动量强度。

每个阶段的 CSFormer 先验使用三种空间尺度，但当前代码三个尺度都保持 40 个通道。变化的是 H、H/2、H/4 的空间分辨率，不是旧图中写出的 40、80、160 通道。跨阶段信息通过上一阶段的中间结果进入注意力模块。

当前模型是19 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

如果连续两个阶段都把某个波段的桌面区域向正确亮度方向修正，动量模块可以保留一部分趋势；如果另一个波段出现来回振荡，通道注意力可以压低它的动量。之后仍要通过 HQS 数据更新检查这一预测是否符合测量。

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

论文结构适配。保留多阶段、FISTA 式动量与 CSFormer 先验；固定芯片响应替代原始相机合同。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`maun.py`。
- 主类：`maun.py::FullMAUN`。
- 文件内主要类：`HSTFeedForward`, `CrossStageWindowAttention`, `CSFormerBlock`, `CSFormerPrior`, `ChannelAttentionMomentum`, `HyPaNet`, `FullMAUN`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `HSTFeedForward` | 是 | `self, feature: Tensor` | `net` |
| `CrossStageWindowAttention` | 是 | `self, feature: Tensor, memory: Tensor` | `current_key_value`, `memory_key_value`, `output`, `query`, `scale`, `value_fusion`, `window_size` |
| `CSFormerBlock` | 是 | `self, feature: Tensor, memory: Tensor | None` | `cross_stage_attention`, `ffn`, `norm_current`, `norm_ffn`, `norm_memory` |
| `CSFormerPrior` | 是 | `self, current: Tensor, cross_phase: Tensor` | `coarse`, `cross_input`, `down_cross0`, `down_cross1`, `down_current0`, `down_current1`, `fine`, `fuse0`, `fuse1`, `input`, `middle`, `output`, `scales`, `up0`, `up1` |
| `ChannelAttentionMomentum` | 是 | `self, difference: Tensor` | `attention`, `refine` |
| `HyPaNet` | 是 | `self, measurement: Tensor, response: Tensor` | `net`, `stages` |
| `FullMAUN` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `csformer`, `hypanet`, `momentum`, `stages` |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. physical_initial：X0
4. HyPaNet：两组输出
5. 仅使用 alpha_t
6. 阶段起点：X 或动量预测
7. HQS 数据更新：Ut
8. 独立 CSFormerPrior[t]
9. Xt
10. 18 个独立动量模块

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

## 8. 整体流程图

![MAUN-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/03_MAUN-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![MAUN-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/03_MAUN-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `maun.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![MAUN-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/03_MAUN-Cal-Full_3_张量尺寸.png)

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

![MAUN 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/03_MAUN-Cal-Full.png)

### 直觉与小例子

MAUN 一方面把上一阶段的 HQS 结果作为跨阶段参考，另一方面用相邻输出的差值形成动量起点，让后续阶段带着“前进趋势”继续更新。

### 来源和当前实现

来源是 Hu 等人的 *MAUN: Memory-Augmented Deep Unfolding Network for Hyperspectral Image Reconstruction*，IEEE/CAA Journal of Automatica Sinica 2024，[DOI](https://doi.org/10.1109/JAS.2024.124362)。当前项目保留 19 阶段、HQS、CSFormer 和通道注意力动量，替换物理算子。

### 构造和参数归属

- 源码：[maun.py](../../01_代码/decoder_v3/models/maun.py)
- 1 个 `HyPaNet`。
- 19 个独立 `CSFormerPrior`。
- 18 个独立 `ChannelAttentionMomentum`，只连接相邻阶段。
- 参数量：11,283,367；状态项：1,368；阶段数：19。

### `forward()` 逐句解释

```python
cube = physical_initial(Y, Phi_cal)
start = previous_output = cross_phase = cube
alphas, unused = HyPaNet(Y, Phi_cal)
for t in 0..18:
    updated = HQS(start, Y, Phi_cal, alpha_t)
    next_cross_phase = updated
    cube = CSFormerPrior[t](updated, cross_phase)
    if t < 18:
        start = cube + Momentum[t](cube - previous_output)
        previous_output = cube
        cross_phase = next_cross_phase
```

当前 MAUN 的一个容易忽略的事实是：`HyPaNet` 仍按 DAUHST 式接口输出两组正参数，但代码写成 `alphas, _ = ...`，第二组没有参与计算。

动量公式是

$$
S_{t+1}=X_t+M_t(X_t-X_{t-1}).
$$

`cross_phase` 保存的是上一阶段 HQS 后的 `updated`，不是上一阶段最终输出，也不是传感器新测量。

### 三尺度的真实尺寸

当前 `CSFormerPrior` 的三个尺度全部保持 40 通道：

| 位置 | 一般尺寸 | 128 训练块 |
|---|---|---|
| fine | `[B,40,H,W]` | `[B,40,128,128]` |
| middle | `[B,40,H/2,W/2]` | `[B,40,64,64]` |
| coarse | `[B,40,H/4,W/4]` | `[B,40,32,32]` |

`CrossStageWindowAttention` 对当前流和记忆流分别生成 key/value，但共用当前流生成的 query。两个注意力结果拼接后用 $1\times1$ 卷积融合。

### 旧图直接错误

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/03_MAUN-Cal-Full.png)

旧图把通道画为 `40→80→160→80→40`，这与当前代码冲突。`down_current0`、`down_current1`、两条 memory downsample、两个 transpose convolution 都保持 40 通道，只改变空间尺寸。旧图也没有说明 HyPaNet 第二组输出在当前 MAUN 中未使用。

### 输出和修改警告

返回 19 个 `stage_outputs`。修改 `BASE_CHANNELS`、阶段数、动量模块数量或 `csformer` 属性名称都会让旧 checkpoint 无法严格加载。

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

当前源码 SHA-256：`f72ecdef7c09e7518eda03931dfd6825b4c3e7bce92a401e18d4f58bffe8d9e0`。
