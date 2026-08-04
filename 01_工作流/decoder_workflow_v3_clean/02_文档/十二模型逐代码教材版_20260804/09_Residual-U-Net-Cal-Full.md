# Residual-U-Net-Cal-Full：逐代码教材版

[返回公共基础](00_阅读顺序与公共基础.md)

## 1. 这个模型究竟想解决什么

Residual U-Net 是用于比较的通用工程基线。它把 121 波段物理初值、121 波段固定响应和 1 通道测量拼成 243 通道输入，再用四层编码器、瓶颈和四层解码器预测重建结果。

跳跃连接让解码器在恢复空间尺寸时重新获得编码端的细节。每个 Up 的顺序是先投影低分辨率特征、插值到 skip 尺寸、与 skip 拼接，再用卷积和残差瓶颈融合。它没有展开阶段，也没有显式的数据一致性循环。

当前模型是一次前向编码—解码，不使用展开阶段。网络输入始终是 measurement 和固定标定响应，不能把响应理解为网络自己随机生成的第二张场景图。

## 2. 一个具体例子

如果把编码器看成逐层压缩信息，最深层知道全局结构但容易丢失细边缘。跳跃连接把早期高分辨率边缘直接交给相同尺度的解码器，使网络不用从低分辨率特征凭空恢复全部细节。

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

通用结构工程基线，不对应一个本项目声称完整复现的专属论文模型。

“结构适配”不等于逐行复现原论文官方仓库。相机算子、固定标定输入、输出包装和训练损失都必须以本项目当前代码为准。

## 5. 从哪里开始读源码

- 源文件：`residual_unet.py`。
- 主类：`residual_unet.py::FullResidualUNet`。
- 文件内主要类：`ResidualBottleneck`, `Down`, `Up`, `FullResidualUNet`。
- 先读主类 `__init__()`，确认模块属于哪个属性；再读主类 `forward()`；最后进入被调用的先验、注意力或数据更新模块。

## 6. `__init__()` 实际注册了什么

下表来自当前 Python AST，不是根据图片手工猜测。`self.*` 属性会影响参数归属和 `state_dict` 键名。

| Python 类 | 有 `__init__()` | `forward()` 输入 | `self.*` 主要属性 |
|---|---:|---|---|
| `ResidualBottleneck` | 是 | `self, x: Tensor` | `body` |
| `Down` | 是 | `self, x: Tensor` | `net` |
| `Up` | 是 | `self, x: Tensor, skip: Tensor` | `fuse`, `project` |
| `FullResidualUNet` | 是 | `self, measurement: Tensor, calibrated_response: Tensor, metadata: SystemMetadata` | `bottleneck`, `bottleneck_down`, `downs`, `encoders`, `input`, `output`, `ups` |

同名类并不代表参数共享。是否共享要看主类保存的是一个模块、一个重复调用的引用，还是包含多个独立对象的 `ModuleList`。

## 7. `forward()` 的主流程

下面的编号与第一张整体流程图对应：

1. Y
2. 固定 Phi_cal
3. physical_initial X0
4. 拼接：X0 + Phi + Y = 243 ch
5. 四层 Down
6. Bottleneck
7. 四层 Up + skip
8. 输出卷积：121 ch
9. X_hat

阅读时要持续追踪三个问题：当前变量是测量、响应、重建还是学习特征；它的通道数是多少；它是否会进入最终损失。

## 8. 整体流程图

![Residual-U-Net-Cal-Full 整体流程](../../03_资源/十二模型_逐代码教材版_20260804/09_Residual-U-Net-Cal-Full_1_整体流程.png)

实线是实际张量流，虚线是条件输入，点划线是跨阶段记忆。图中的“固定响应”从始至终指向同一 calibration release。

## 9. 核心模块展开图

![Residual-U-Net-Cal-Full 核心模块](../../03_资源/十二模型_逐代码教材版_20260804/09_Residual-U-Net-Cal-Full_2_核心模块.png)

这一张图只展开该模型最有辨识度的模块。它不会把每一个卷积都画成框，但所有保留的框都能映射到 `residual_unet.py` 中的类、方法或明确张量操作。

## 10. 128×128 张量尺寸与阶段关系

![Residual-U-Net-Cal-Full 张量尺寸](../../03_资源/十二模型_逐代码教材版_20260804/09_Residual-U-Net-Cal-Full_3_张量尺寸.png)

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

![Residual U-Net 当前代码准确图](../../03_资源/十二模型_逐代码审校版_20260804/09_Residual-U-Net-Cal-Full.png)

### 直觉与小例子

这是最容易作为对照理解的纯卷积网络：先得到物理初值，再把初值、固定响应和测量拼在一起，用四级 U-Net 预测修正量。

如果某个像素的物理初值在若干波段偏高，网络可以同时查看周围纹理、完整 121 波段响应和原始单通道测量，然后输出 $\Delta X$；最终不是直接丢弃物理初值，而是 $X_0+\Delta X$。

### 文献边界和源码入口

Residual U-Net 是通用结构或工程基线，不把它归属于某一篇当前 K16 芯片论文，也不宣称逐行复现原始 U-Net。

- 源码：[residual_unet.py](../../01_代码/decoder_v3/models/residual_unet.py)
- 阅读顺序：`ResidualBottleneck` → `Down` → `Up` → `FullResidualUNet.forward`。
- 四个 encoder、瓶颈和四个 `Up` 均为独立参数。
- 参数量：20,130,489；状态项：158；没有展开阶段。

### 输入为什么是 243 通道

$$
[X_0,\Phi_{\mathrm{cal}},Y]
\in\mathbb{R}^{B\times(121+121+1)\times H\times W}.
$$

`input` 卷积把 243 通道变成 64 通道。这里不是把三者串联成“$Y$ 先产生响应”；它们是在 `physical_initial()` 已经得到 $X_0$ 之后沿通道并列拼接。

### 精确执行顺序

```python
initial = physical_initial(Y, Phi_cal)
x = Conv3x3(concat(initial, Phi_cal, Y))  # 243 -> 64
依次执行4个encoder；每个输出保存为skip
前三个encoder之后分别Down到下一尺度
第四个encoder之后执行bottleneck_down，得到1024通道 H/16
执行2个1024通道ResidualBottleneck
依次执行4个Up，并读取反向排列的4个skip
DeltaX = Conv3x3(x)                      # 64 -> 121
cube = initial + DeltaX
```

`Up.forward()` 的准确顺序是：先用 $1\times1$ 卷积投影通道，再双线性插值到 skip 的空间尺寸，再拼接 skip，最后用 $3\times3$ 卷积和两个残差瓶颈融合。

### 尺寸表

| 位置 | 一般尺寸 | 128 块实例 |
|---|---|---|
| 输入融合 | `[B,64,H,W]` | `[B,64,128,128]` |
| encoder 0 | `[B,64,H,W]` | `[B,64,128,128]` |
| encoder 1 | `[B,128,H/2,W/2]` | `[B,128,64,64]` |
| encoder 2 | `[B,256,H/4,W/4]` | `[B,256,32,32]` |
| encoder 3 | `[B,512,H/8,W/8]` | `[B,512,16,16]` |
| bottleneck | `[B,1024,H/16,W/16]` | `[B,1024,8,8]` |
| decoder 0 | `[B,512,H/8,W/8]` | `[B,512,16,16]` |
| decoder 1 | `[B,256,H/4,W/4]` | `[B,256,32,32]` |
| decoder 2 | `[B,128,H/2,W/2]` | `[B,128,64,64]` |
| decoder 3 | `[B,64,H,W]` | `[B,64,128,128]` |

### 输出、训练路径和旧图勘误

返回值只有最终 `cube` 和结构诊断，没有 `stage_outputs`、响应修正、FiLM、图传播或扩散。训练与推理主链一致。

[打开旧冻结图](../../03_资源/十二模型_Full冻结版_20260804/09_Residual-U-Net-Cal-Full.png)

旧图主流程基本正确。需要补全的是 bottleneck 前从 $H/8$ 到 $H/16$ 的第四次下采样，以及四个 `Up` 的真实顺序和通道：$1024\to512\to256\to128\to64$。新图不能被读成转置卷积；当前 `Up` 使用 $1\times1$ 投影加双线性插值。

这是一条重要对照基线，但参数量大不等于效果必然好。修改模块属性名、宽度或层数会破坏 checkpoint。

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

当前源码 SHA-256：`240fb20d5d7dcf58f479ee4a2ac3b22695260ce04a3f3724dbff06286d0cc5eb`。
