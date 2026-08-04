# Pixel-Calibrated-Full：逐代码教材版

[返回公共基础](00_阅读顺序与公共基础.md)

## 1. 这个模型究竟想解决什么

Pixel-Calibrated 使用 U-Net 主干，但固定响应不只是与输入拼接一次。响应经过条件编码器产生九组 FiLM 参数，在编码、瓶颈和解码的不同位置逐像素调制特征。

FiLM 的本质是对每个位置和通道执行缩放与平移，不是九个展开阶段。四组调制位于 encoder 进入前，一组位于 bottleneck down 之后，另外四组位于完整 Up 融合之后。

当前模型是一次前向编码—解码，不使用展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

同一条场景边缘落在芯片两个响应不同的位置时，普通 U-Net 只能从拼接输入自己辨别差异；FiLM 会直接根据该位置的标定响应调整中间特征的增益和偏置。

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

本项目通用条件 U-Net 工程基线，不是已有论文模型名称。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`pixel_calibrated.py`。
- 主类：`pixel_calibrated.py::FullPixelCalibrated`。
- 文件内主要类：`ResidualBottleneck`, `Down`, `Up`, `FullPixelCalibrated`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `ResidualBottleneck` | 是 | `self, x: Tensor` | `body` |
| `Down` | 是 | `self, x: Tensor` | `net` |
| `Up` | 是 | `self, x: Tensor, skip: Tensor` | `fuse`, `project` |
| `FullPixelCalibrated` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `bottleneck`, `bottleneck_down`, `downs`, `encoders`, `film`, `input`, `output`, `response_pyramid`, `ups` |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. physical_initial X0
4. 主干输入：X0 + Phi + Y
5. 响应条件编码器
6. 产生 9 组 gamma/beta
7. 4 个 Encoder FiLM
8. Bottleneck FiLM
9. 4 个 Decoder FiLM
10. 输出 X_hat

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

## 8. 整体流程图

![Pixel-Calibrated-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/10_Pixel-Calibrated-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![Pixel-Calibrated-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/10_Pixel-Calibrated-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `pixel_calibrated.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![Pixel-Calibrated-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/10_Pixel-Calibrated-Full_3_张量尺寸.png)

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

![Pixel-Calibrated 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/10_Pixel-Calibrated-Full.png)

### 直觉与小例子

它是在完整 Residual U-Net 的九个位置加入 FiLM：同一套主干看到芯片不同位置的固定响应时，可以调整中间特征的缩放和偏置。

FiLM 不会修改 $\Phi_{\mathrm{cal}}$。例如某个芯片区域对特定波段响应较弱，响应分支可以让对应尺度的学习特征改变幅度，但用于前向物理的标定矩阵仍是原始固定 release。

### 模型类别和源码阅读顺序

Pixel-Calibrated 是本项目的通用工程基线，不是已有论文模型名。

- 源码：[pixel_calibrated.py](../../01_代码/decoder_v3/models/pixel_calibrated.py)
- 阅读顺序：`FullPixelCalibrated._film` → `Down`/`Up` → `FullPixelCalibrated.forward`。
- 主干与 Residual U-Net 同尺度，但本文件独立定义全部模块，以保持自己的 `state_dict` 名称稳定。
- 参数量：20,848,825；状态项：176；没有展开阶段。

### FiLM 的准确公式

第 $k$ 个 FiLM 先把完整响应双线性缩放到当前特征尺寸，再用 $1\times1$ 卷积产生 scale 和 bias：

$$
(S_k,B_k)=g_k\!\left(
\operatorname{Resize}(\Phi_{\mathrm{cal}})
\right),
$$

$$
\operatorname{FiLM}_k(F)
=F\odot\left(1+\tanh S_k\right)+B_k.
$$

使用 $1+\tanh S_k$ 限制了乘法因子的范围，但 bias 仍可学习。FiLM 是条件调制，不是数据一致性步骤，也不是九个展开阶段。

### 九个准确位置

1. encoder 0 进入残差块前，64 通道、$H$。
2. encoder 1 进入残差块前，128 通道、$H/2$。
3. encoder 2 进入残差块前，256 通道、$H/4$。
4. encoder 3 进入残差块前，512 通道、$H/8$。
5. `bottleneck_down` 后、bottleneck 残差块前，1024 通道、$H/16$。
6. 第一个 `Up` 完成融合后，512 通道、$H/8$。
7. 第二个 `Up` 完成融合后，256 通道、$H/4$。
8. 第三个 `Up` 完成融合后，128 通道、$H/2$。
9. 第四个 `Up` 完成融合后，64 通道、$H$。

注意 encoder 的 FiLM 在 encoder 残差块之前，decoder 的 FiLM 在 `Up` 已完成投影、插值、拼接和融合之后。

### 主链和尺寸

```python
initial = physical_initial(Y, Phi_cal)
x = Conv(concat(initial, Phi_cal, Y))
for 4个encoder:
    x = encoder(FiLM(x, Phi_cal))
    保存skip；前三级之后Down
x = bottleneck(FiLM(bottleneck_down(x), Phi_cal))
for 4个Up:
    x = Up(x, skip)
    x = FiLM(x, Phi_cal)
cube = initial + output(x)
```

一般尺寸和 `128×128` 实例与上一节 Residual U-Net 完全对应：瓶颈明确位于 `[B,1024,H/16,W/16]`，也就是 `[B,1024,8,8]`；解码完整经过 512、256、128、64 四个尺度。

### 输出和旧图直接错误

本模型没有 `stage_outputs`。`diagnostics["film_levels"]` 为 9，只是报告 FiLM 位置数量。训练和推理没有两套不同的主链。

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/10_Pixel-Calibrated-Full.png)

旧图有三类直接错误：

1. $Y$ 与 $\Phi_{\mathrm{cal}}$ 应共同进入 `physical_initial()`，不是串联地产生彼此。
2. 瓶颈是 $H/16\times W/16$，不是 $H/8\times W/8$。
3. 解码器不能省略 256 和 128 通道两个尺度。

此外，图里的九个 FiLM 绝不能解释成九个展开阶段。修改 FiLM 数量、顺序、`response_pyramid` 属性名或通道都会破坏 checkpoint。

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

当前源码 SHA-256：`2d4f91598d979195d5d64c76cd41280b617cbabe436a07cec4dec462bd7728e1`。
