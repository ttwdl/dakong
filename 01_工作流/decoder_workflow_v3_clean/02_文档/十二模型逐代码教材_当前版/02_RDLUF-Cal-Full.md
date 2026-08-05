> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，模型源码、训练、损失、参数键和 checkpoint 合同没有改变。人工数字只用于理解公式，不是训练后结果。
# RDLUF-Cal-Full：逐代码教材当前版

[返回公共基础](00_阅读顺序与公共基础.md) | [公共损失与指标](00B_损失与评估指标完整讲解.md)

本章稳定源码锚点：`rdluf.py::FullRDLUF.forward`、`rdluf.py::RDLGD.forward`、`protocol.py::bounded_step`。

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

![RDLUF-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材_当前版/02_RDLUF-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![RDLUF-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材_当前版/02_RDLUF-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `rdluf.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![RDLUF-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材_当前版/02_RDLUF-Cal-Full_3_张量尺寸.png)

尺寸图默认 $B$ 保持不变，训练块为 $H=W=128$。如果配置改变 patch size，通道数和模块数量不随之改变，空间尺寸按相同下采样比例变化。

## 11. 数据一致性与模型先验怎样分工

第 $t$ 阶段的 RDLGD 先从固定响应重新估计一个受限的内部响应。令网络输出为 $D_t$：

$$
\delta_t=0.05\tanh(D_t),
$$

$$
\Phi_t^{\mathrm{learned}}
=
\operatorname{project}
\left[
\Phi_{\mathrm{cal}}
+|\Phi_{\mathrm{cal}}|\odot\delta_t
\right].
$$

`step_logit` 先通过 `bounded_step()`，得到满足 Lipschitz 上界的有效步长 $\eta_t$。数据更新为：

$$
U_t
=
X_{t-1}
-\eta_t
A_{\Phi_t^{\mathrm{learned}}}^{\mathsf T}
\left[
A_{\Phi_t^{\mathrm{learned}}}(X_{t-1})-Y
\right].
$$

然后当前阶段独立的 MixS2 U-Net 读取 $U_t$ 和上一阶段五尺度历史：

$$
(X_t,H_t)=\operatorname{MixS2Prior}_t(U_t,H_{t-1}).
$$

每一阶段都从固定 $\Phi_{\mathrm{cal}}$ 重新计算内部响应，不把上一阶段响应继续传给下一阶段。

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

## 17. 阅读本章前先建立参数地图

本模型的执行阶段关系是：9 个阶段；RDLGD 与 MixS2UNetPrior 均逐阶段独立。本章以下内容以 `rdluf.py::FullRDLUF.forward` 为主入口，并与 `protocol.py`、`training.py::total_loss` 交叉核对。先分清输入张量、运行时结果、动态预测量、直接训练参数和固定常数，再读公式。

## 18. 特殊符号与控制量身份证总表

| 名称 | 身份 | 来源 | 形状 | 约束 | 去向 | state_dict / checkpoint |
|---|---|---|---|---|---|---|
| `step_logit` | 直接训练参数 | 每个 RDLGD 初始化为 -2 | 标量 [] | 经 sigmoid 与 0.99*2/L 限制 | 决定梯度数据步，原始 -2 不是最终步长 | `data_steps.t.step_logit` |
| `learned_response` | 运行时张量 | 固定响应乘 1+0.05*tanh(响应残差) | [B,121,H,W] | 相对固定响应约 +/-5%，再投影上下界 | 只在当前阶段测量残差和步长上界中使用 | `不是参数，不单独写入` |
| `temperature` | 直接训练参数 | MixS2SpectralBranch | [heads,1,1] | 无显式正值约束 | 乘注意力 logits；越大通常越尖锐，数学上像逆温度 | `priors.t.{encoder0,encoder1,bottleneck,decoder1,decoder0}.spectral_branch.temperature` |
| `phi / gamma` | 直接训练卷积模块 | MixS2StageInteraction | 深度卷积权重 | 由优化器学习 | 融合上一阶段五尺度历史；不是物理响应或损失权重 | `priors.t.stage_interactions.p.{phi,gamma}.weight` |

## 19. 每个控制量从哪里来、走到哪里

### 19.1 `step_logit`

- 身份：直接训练参数。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：每个 RDLGD 初始化为 -2。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：标量 []。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：经 sigmoid 与 0.99*2/L 限制。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：决定梯度数据步，原始 -2 不是最终步长。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`gradient_steps.t.step_logit`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。

### 19.2 `learned_response`

- 身份：运行时张量。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：固定响应乘 1+0.05*tanh(响应残差)。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：[B,121,H,W]。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：相对固定响应约 +/-5%，再投影上下界。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：只在当前阶段测量残差和步长上界中使用。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`不是参数，不单独写入`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。

### 19.3 `temperature`

- 身份：直接训练参数。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：MixS2SpectralBranch。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：[heads,1,1]。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：无显式正值约束。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：乘注意力 logits；越大通常越尖锐，数学上像逆温度。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`priors.*.*.spectral.temperature`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。

### 19.4 `phi / gamma`

- 身份：直接训练卷积模块。这一步先回答它是不是可以被优化器直接更新的参数。
- 产生位置：MixS2StageInteraction。只有这个位置的代码能够定义它在本模型中的含义。
- 运行形状：深度卷积权重。广播或扩展只改变参与计算的视图，不会凭空增加物理波段。
- 数值约束：由优化器学习。若没有显式约束，文档不会擅自宣称其始终为正或位于 0 到 1。
- 计算去向：融合上一阶段五尺度历史；不是物理响应或损失权重。判断作用必须沿这条真实调用路径，而不是按字母猜测。
- checkpoint 身份：`priors.*.interactions.*`。运行时张量即使不直接保存，产生它的网络权重仍可能属于合同。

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
| 进入 forward() | Y、Phi 的 shape/dtype/device | 先排除输入合同错误 |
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
| total_loss 前 | cube、target 与辅助量 | 明确最终损失读取哪些对象 |
| backward 后 | 对应参数 grad 是否为 None | 区分冻结、未使用与数值为零 |
| 保存 checkpoint 前 | state_dict 键前缀 | 防止无意改变严格加载合同 |
| 推理结束 | 输出 shape 与有限性 | 结构通过不等于效果优秀 |

### 22.2 看到异常时按什么顺序排查

1. shape 错误先查输入合同，不要先调学习率。
2. 输出 NaN 先查约束前后的数值范围。
3. 某参数 grad is None 时先确认它是否被冻结。
4. 再确认对应运行时量是否被 forward() 读取。
5. 再确认该路径是否进入 training.py::total_loss。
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

把 $B=1,H=W=128$ 代入：measurement 是 [1,1,128,128]，响应和重建都是 [1,121,128,128]。若出现一半尺度则是 64x64，四分之一尺度是 32x32，十六分之一尺度是 8x8。第三张图负责列出本模型真实使用的尺度；第四张图只画控制量，不能把标量框误读成空间 feature map。

## 24. 人工数值例子：只理解路径，不代表训练结果

假设某控制量在约束前为 0.5：若它进入 sigmoid，有效值约为 0.622；若进入 tanh，有效值约为 0.462；若作为未约束 bias，则仍为 0.5；若作为 HQS 分母项，还必须与响应法向项相加。相同原始数字经过不同约束会有完全不同作用。

本例由人工指定，没有读取 best.pt，不能用于宣称模型训练后的真实参数分布。

## 25. stage_outputs、diagnostics 与训练损失

所有模型首先使用同一套 `objectives.py::normalized_core_loss` 七项公共损失，完整公式见 [公共损失与指标](00B_损失与评估指标完整讲解.md)。判断某个辅助量是否“真的训练到了”，不能只看它是否被返回；还必须检查 `training.py::total_loss` 是否读取对应键，以及梯度能否沿该路径回到参数。没有被损失读取的诊断量只用于记录；被冻结参数即使出现在 `state_dict` 中也不会被优化器更新。

## 26. 第四张参数与条件流图怎样读

![参数与条件流](../../03_资源/十二模型_逐代码教材_当前版/02_RDLUF-Cal-Full_4_参数与条件流.png)

从左向右依次读：来源、约束、有效量、进入的计算、输出或损失。橙色框是参数或条件，蓝色框是物理计算，紫色框是学习模块，绿色框是重建结果，灰色框说明 checkpoint 身份。虚线表示条件输入，不表示额外的主张量流。

## 27. 四张图与源码怎样互相核对

第一张只看完整样本流，第二张展开区别于其他模型的核心模块，第三张核对尺寸与阶段，第四张核对参数身份。任何图片为了可读性都可能省略普通卷积；一旦图、文字与代码冲突，以 本章列出的源码文件、类与方法 和当前冻结源码为准。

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
