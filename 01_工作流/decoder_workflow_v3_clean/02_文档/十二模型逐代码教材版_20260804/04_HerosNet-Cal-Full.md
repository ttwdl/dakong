# HerosNet-Cal-Full：逐代码教材版

[返回公共基础](00_阅读顺序与公共基础.md)

## 1. 这个模型究竟想解决什么

HerosNet 用八个恢复阶段逐步修正同一个物理初值。每个阶段先由 DGDM 根据当前重建计算更新步长，再让 Recovery Subnet 提取和恢复特征，最后由监督注意力模块同时产生阶段重建与送往下一阶段的特征。

SAM 不是简单的注意力开关。它先从增强后的 32 通道特征产生一个 121 波段残差，加到固定物理初值上得到阶段图像；再由该阶段图像产生门控，调制另一条特征卷积支路，最后还要加回原始特征。这个残差项在旧图中容易被漏掉。

当前模型是8 个展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

可以把八个阶段想成八次复查。每次都以同一张物理底稿 X0 为参照，但阶段特征会继续传递。阶段图像既用于监督，也反过来告诉下一阶段哪些特征位置更值得关注。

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

论文结构适配。保留多阶段恢复、DGDM 和 SAM；物理初始化与测量算子适配为固定 K16 标定响应。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`herosnet.py`。
- 主类：`herosnet.py::FullHerosNet`。
- 文件内主要类：`DGDM`, `HerosResidualBlock`, `HerosEncoding`, `HerosDecoding`, `SupervisedAttentionModule`, `RecoverySubnet`, `FullHerosNet`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `DGDM` | 是 | `self, cube: Tensor, stage: int` | `channel_attention`, `dynamic_scale`, `stages`, `static_step_logits` |
| `HerosResidualBlock` | 是 | `self, feature: Tensor` | `block1`, `block2` |
| `HerosEncoding` | 是 | `self, feature: Tensor` | `bottleneck_residuals`, `levels` |
| `HerosDecoding` | 是 | `self, encoded: list[Tensor]` | `fusions` |
| `SupervisedAttentionModule` | 是 | `self, feature: Tensor, image: Tensor` | `feature`, `gate`, `image` |
| `RecoverySubnet` | 是 | `self, feature: Tensor` | `decoding`, `encoding` |
| `FullHerosNet` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `dgdm`, `feature_input`, `hfim`, `recovery_subnet`, `stages`, `supervised_attention` |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. 共同输入：physical_initial
4. X0：固定残差基线
5. DGDM[t]：生成更新
6. RecoverySubnet[t]
7. SAM[t]：阶段图像 + 特征
8. 特征送往下一阶段
9. 8 个 stage_outputs
10. 最终 X_hat

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

## 8. 整体流程图

![HerosNet-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/04_HerosNet-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![HerosNet-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/04_HerosNet-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `herosnet.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![HerosNet-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/04_HerosNet-Cal-Full_3_张量尺寸.png)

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

![HerosNet 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/04_HerosNet-Cal-Full.png)

### 直觉与小例子

HerosNet 根据当前重建动态决定每个波段的数据步长，再把本阶段特征和以前阶段的 hidden 特征汇总，交给一个 8 阶段共享的恢复网络。

### 来源和适配边界

来源是 Zhang 等人的 *HerosNet: Hyperspectral Explicable Reconstruction and Optimal Sampling Deep Network for Snapshot Compressive Imaging*，CVPR 2022，[CVF 论文页](https://openaccess.thecvf.com/content/CVPR2022/html/Zhang_HerosNet_Hyperspectral_Explicable_Reconstruction_and_Optimal_Sampling_Deep_Network_for_CVPR_2022_paper.html)。原论文还讨论采样设计；当前芯片已经制造和标定，因此当前模型不学习光学 mask。

### 哪些共享，哪些独立

- 源码：[herosnet.py](../../01_代码/decoder_v3/models/herosnet.py)
- `DGDM`：一份模块，内部有 8 个阶段静态参数和当前 cube 的动态通道注意力。
- `feature_input`：8 阶段共享。
- `recovery_subnet`：8 阶段共享。
- `hfim[t]`：每阶段独立；第 1 阶段为 `Identity`。
- `supervised_attention[t]`：8 个独立 SAM。
- 参数量：11,514,477；状态项：232；阶段数：8。

### 精确数据流

```python
cube = physical_initial(Y, Phi_cal)
x0 = cube
hidden_history = []
for t in 0..7:
    step = bounded_step(DGDM(cube,t), Phi_cal, per_pixel=True)
    updated = cube - step * A_T(A(cube)-Y)
    current_feature = feature_input(updated)
    fused = HFIM[t](current_feature 或 历次hidden+current_feature)
    enhanced = shared RecoverySubnet(fused)
    hidden, cube = SAM[t](enhanced, x0)
```

DGDM 输出包含阶段静态项和当前 cube 的 121 通道注意力项。`bounded_step(..., per_pixel=True)` 使用每个像素的局部 Lipschitz 上界：

$$
0<\eta_t<\frac{2}{L(x,y)}.
$$

### Recovery Subnet 和 SAM

Recovery Subnet 的五个编码层宽度为 `32,64,64,128,128`，空间依次为 $H,H/2,H/4,H/8,H/16$。瓶颈有 16 个 `HerosResidualBlock`，每个块含两组双卷积残差。解码器再融合四条同尺度 skip。

SAM 的当前代码是

$$
X_t=X_0+\operatorname{ImageConv}(F_t),
$$

$$
H_t=\operatorname{FeatureConv}(F_t)
\odot\sigma\!\left(\operatorname{GateConv}(X_t)\right)+F_t.
$$

最后一个阶段产生的 hidden 不会再被使用，因此最后一个 SAM 的 `feature` 和 `gate` 分支参数被冻结；`image` 分支仍负责最终重建。

### 旧图直接错误

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/04_HerosNet-Cal-Full.png)

1. 旧图把 `Y → Physical initialization → Phi_cal → X0` 画成串联。正确的是 $Y$ 与 $\Phi_{\mathrm{cal}}$ 同时进入 `physical_initial()`。
2. 旧图把 $X_0$ 接到 `Feature Conv`。代码中 `Feature Conv` 读取增强特征 $F_t$。
3. 旧图的 hidden 公式漏掉 $+F_t$ 残差。
4. `RecoverySubnet` 是共享的，但 8 个 SAM 不是共享模块。

### 输出和训练含义

返回 8 个阶段结果。统一损失会使用中间阶段；`diagnostics` 还明确记录共享恢复网络、16 个瓶颈块和最后未使用 hidden 分支被冻结。结构检查通过不代表 8 阶段已经训练收敛。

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

当前源码 SHA-256：`fb0790b388c598a3f5c04b4e3edf5f4055b02e25b07539e37fa5831f8c6b60f7`。
