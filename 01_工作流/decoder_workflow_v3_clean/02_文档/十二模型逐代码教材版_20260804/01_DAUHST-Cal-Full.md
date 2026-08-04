# DAUHST-Cal-Full：逐代码教材版

[返回公共基础](00_阅读顺序与公共基础.md)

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

## 8. 整体流程图

![DAUHST-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/01_DAUHST-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![DAUHST-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/01_DAUHST-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `dauhst.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![DAUHST-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/01_DAUHST-Cal-Full_3_张量尺寸.png)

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

![DAUHST 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/01_DAUHST-Cal-Full.png)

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

### 旧图勘误

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/01_DAUHST-Cal-Full.png)

旧图主链基本正确，但没有完整画出 `e0`、`e1` 两条拼接跳连，也没有说明补边/裁剪以及各尺度局部头、非局部头的真实数量。因此旧图只能用作概览，不能用它计算中间尺寸。

### 输出、误解和修改边界

`stage_outputs` 有 9 项；`diagnostics` 记录 `native_hqs` 和 HyPaNet 的两类输出。不要把 9 个阶段理解为同一个 HST 重复运行；代码中是 9 套参数。修改阶段数、HST 通道、模块属性名或注意力头分配都会破坏 checkpoint 合同。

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

当前源码 SHA-256：`b3eb050cec96487493b93196b39849b76d971b1581aa97ad54402400c48198eb`。
