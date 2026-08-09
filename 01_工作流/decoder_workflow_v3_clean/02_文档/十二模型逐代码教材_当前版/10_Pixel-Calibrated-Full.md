> [返回文档总导航](../00_先看这里_文档总导航.md) | [返回主 README](../../README.md)

> 本版只扩展讲解和图片，不改变模型源码、训练、损失和 checkpoint 参数键。人工数字只用于理解公式，不是训练后结果。
# Pixel-Calibrated-Full：逐代码教材当前版

[返回公共基础](../../README.md) | [公共损失与指标](../../README.md)

本章稳定源码锚点：`pixel_calibrated.py::FullPixelCalibrated.forward`、`pixel_calibrated.py::Up.forward`。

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

### 图 1：总流程

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/10_Pixel-Calibrated-Full_1_总流程.png]]

先按图中编号读 `总流程`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 11. 数据一致性与模型先验怎样分工

Pixel-Calibrated 也不是九阶段展开网络。它先计算物理初值并构造 243 通道输入：

$$
X_0=\operatorname{physical\_initial}(Y,\Phi_{\mathrm{cal}}),
$$

$$
F_0=\operatorname{InputConv}([X_0,\Phi_{\mathrm{cal}},Y]).
$$

九个位置分别把响应插值到当前尺度，并由 $1\times1$ 卷积生成 `scale` 和 `bias`：

$$
F'
=
F\odot[1+\tanh(S(\Phi_{\mathrm{cal}}))]
+B(\Phi_{\mathrm{cal}}).
$$

四级编码、瓶颈和四级解码完成后：

$$
\widehat X=X_0+\operatorname{OutputConv}(F_{\mathrm{decoder}}).
$$

九组 FiLM 是九个空间尺度位置的条件调制，不是九个物理数据更新阶段。

## 12. 当前代码关键事实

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

### 输出和当前结构边界

本模型没有 `stage_outputs`。`diagnostics["film_levels"]` 为 9，只是报告 FiLM 位置数量。训练和推理没有两套不同的主链。

1. $Y$ 与 $\Phi_{\mathrm{cal}}$ 应共同进入 `physical_initial()`，不是串联地产生彼此。
2. 瓶颈位于 $H/16\times W/16$。
3. 解码器完整经过 512、256、128、64 通道四个尺度。

九个 FiLM 表示九个特征调制位置，不是九个展开阶段。修改 FiLM 数量、顺序、`response_pyramid` 属性名或通道都会破坏 checkpoint。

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

当前源码 SHA-256：`2d4f91598d979195d5d64c76cd41280b617cbabe436a07cec4dec462bd7728e1`。

> 本章按真实 `forward()` 顺序阅读：先看总流程，再看每个模块的文字、公式、尺寸和紧跟其后的图。公共物理、七项损失、正式指标和排名公式统一写在 [主 README](../../README.md) 中。

## 逐模块讲透

先不要背模块缩写。每张模块卡都沿同一条因果链阅读：**谁创建 -> 输入从哪里来 -> 内部逐步做什么 -> 输出到哪里 -> 梯度怎样返回 -> checkpoint 保存什么**。

### 1. ResponsePyramid：响应条件金字塔

#### 身份与来源

- **它是什么**：响应条件金字塔。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：本项目像素标定条件组件。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：`self.response_pyramid[index]` 共九组输出映射。
- **源码锚点**：`pixel_calibrated.py::FullPixelCalibrated.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：固定Phi_cal按当前特征尺度双线性插值。

1. 把响应插值到当前h,w。
2. 卷积映射到2C通道。
3. 沿通道拆成scale S与bias B。

#### 输出、去向与数值约束

- **输出**：两张 `[B,C,h,w]` 条件图。
- **输出去向**：送入对应FiLM位置。
- **范围与极端值**：只插值条件特征，不修改原始固定响应设置。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失经FiLM回到响应映射卷积。
- **运行时结果和 checkpoint**：保存 `response_pyramid.*`；S/B运行时不保存。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

九组输出不是九个展开阶段。

#### 人工数值例子

当C=64时该位置卷积输出128通道，再均分。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 2：响应金字塔

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/10_Pixel-Calibrated-Full_2_响应金字塔.png]]

先按图中编号读 `响应金字塔`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 2. FiLM：逐像素逐通道特征调制

#### 身份与来源

- **它是什么**：逐像素逐通道特征调制。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：通用Feature-wise Linear Modulation的空间化适配。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：forward在4个encoder前、bottleneck down后、4个decoder融合后调用，共9次。
- **源码锚点**：`pixel_calibrated.py::FullPixelCalibrated.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：特征F、scale S、bias B，形状均 `[B,C,h,w]`。

1. S经过tanh。
2. 形成乘法因子1+tanh(S)。
3. 逐元素乘F。
4. 逐元素加B。

#### 输出、去向与数值约束

- **输出**：`F'=F*(1+tanh(S))+B`。
- **输出去向**：继续对应encoder、bottleneck或decoder。
- **范围与极端值**：乘法因子严格在(0,2)，bias当前无显式范围。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失回到主干和response_pyramid。
- **运行时结果和 checkpoint**：FiLM运算无独立参数，产生S/B的卷积保存。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

FiLM beta通常指bias，与DAUHST beta完全不同。

#### 人工数值例子

F=2、S=0.5、B=0.1时输出约3.024。 **这个例子只用于理解计算，不是训练后模型输出。**

### 图 3：FiLM公式与范围

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/10_Pixel-Calibrated-Full_3_FiLM公式与范围.png]]

先按图中编号读 `FiLM公式与范围`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 图 4：九个准确调制位置

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/10_Pixel-Calibrated-Full_4_九个准确调制位置.png]]

先按图中编号读 `九个准确调制位置`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

### 3. Up：像素标定解码融合

#### 身份与来源

- **它是什么**：像素标定解码融合。这里不用模块名重复解释模块名，而是把它理解成一段有明确输入、内部计算和输出的程序。
- **来源边界**：Residual U-Net Up的条件化版本。
- **为什么需要**：它负责把自己的输入转换成后续公式或模块真正需要的量；没有这一步，当前主链的下一项输入就不存在。
- **创建者与归属**：四个decoder。
- **源码锚点**：`pixel_calibrated.py::Up.forward`。

#### 输入与逐步计算

- **输入从哪里来、形状是什么**：低分辨率特征与skip。

1. project。
2. interpolate。
3. concat skip。
4. fuse。
5. 在融合后执行当前FiLM。

#### 输出、去向与数值约束

- **输出**：条件化decoder特征。
- **输出去向**：进入下一层或输出残差。
- **范围与极端值**：bottleneck位于H/16；九个位置为4+1+4。

#### 梯度、state_dict 与训练路径

- **梯度从哪里回来**：损失经解码与FiLM条件支路返回。
- **运行时结果和 checkpoint**：保存decoder与对应response pyramid参数。
- **训练/推理差异**：路径相同。

#### 初学者最容易误解的地方

旧式H/8瓶颈或漏掉256/128尺度都不符合当前代码。

#### 人工数值例子

128输入瓶颈是8x8。 **这个例子只用于理解计算，不是训练后模型输出。**

## 阶段、尺寸和跨阶段关系

前面的模块已经解释单阶段内部计算；这一节只说明阶段之间如何传递结果，不把阶段循环误画成 U-Net 尺度循环。

### 图 5：H到H十六分之一尺寸

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/10_Pixel-Calibrated-Full_5_H到H十六分之一尺寸.png]]

先按图中编号读 `H到H十六分之一尺寸`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 训练损失如何读取本模型输出

最终重建张量由 `ReconstructionOutput.reconstruction` 交给 `objectives.py::normalized_core_loss`，计算公共七项归一化损失。

`stage_outputs` 与 `diagnostics` 是否增加专用损失，必须以 `training.py::total_loss` 对 `Pixel-Calibrated-Full` 的实际分支为准。
### 图 6：梯度与checkpoint

下面的图紧跟前文的公式和尺寸说明，用来把这一段真实执行路径画成可追踪的节点。先读文字，再按图中编号核对源码。

![[01_工作流/decoder_workflow_v3_clean/03_资源/十二模型_逐代码教材_当前版/10_Pixel-Calibrated-Full_6_梯度与checkpoint.png]]

先按图中编号读 `梯度与checkpoint`，再回到本章对应模块卡和源码锚点逐项核对。技术图中的实线是张量流，虚线是条件，点划线是跨阶段记忆。

## 本章完成后的自检

1. 能否不用模块名本身解释每个模块的职责？
2. 能否说出输入、每个关键中间张量和输出的形状？
3. 能否指出运行时量与 `state_dict` 参数的区别？
4. 能否沿最终损失反向说出梯度路径？
5. 能否指出训练和推理是否存在不同分支？

文档、技术图与代码一致，只能证明当前说明对象明确；不能证明训练已经完成、模型已经收敛或科研结论成立。
