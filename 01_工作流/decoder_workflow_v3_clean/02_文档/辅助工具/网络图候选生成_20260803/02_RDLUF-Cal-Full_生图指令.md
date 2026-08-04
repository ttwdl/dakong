# 02 RDLUF-Cal-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

请以 Nature Methods / Nature Communications 方法图标准，严格依据以下完整结构说明绘制 **RDLUF-Cal-Full**。这是一张结构解释图，不是结果图。禁止加入 CASSI 色散结构或任何未指定模块。不需要代码或其他补充材料。

**共同物理接口：**K16 `4x4` 周期、16 个单像素滤片；400-1000 nm、5 nm 间隔、121 波段。输入 `Y [B,1,H,W]`、`Phi_cal [B,121,H,W]`，输出 `X_hat [B,121,H,W]`。物理前向算子是逐像素宽带积分 `A_Phi(X)=sum_lambda Phi_lambda odot X_lambda`，不是色散 CASSI。

**视觉规范：**横向 180 mm x 105 mm，白底扁平矢量，英文标签，无渐变、3D、阴影、发光或装饰图标。蓝色表示标定物理与数据一致性，紫色表示学习先验，青色表示特征，琥珀色表示跨阶段记忆，红色仅用于“有界内部退化残差”。实线张量流、虚线条件/跨阶段记忆流、回环标注 `x9 stages`。所有文字缩印后至少 7 pt。

**Panel a：9 阶段主循环。**依次画 `Y, Phi_cal -> Physical initialization X_0 -> [Stage 1] -> ... -> [Stage 9] -> X_hat`。放大 `Stage t` 为：

1. `RDLGD degradation-aware data step`：拼接 `Y (1 ch)` 与 `Phi_cal (121 ch)` 为 122 通道，预测相对退化残差 `Delta Phi_t`。
2. 明确画约束 `relative_t = 0.05*tanh(.)`，得到内部 `Phi_t = project_bounds(Phi_cal + abs(Phi_cal) odot relative_t)`。标签必须写 `internal learned degradation operator`，不能写 ground-truth response 或 calibrated response correction。
3. 用 `bounded step size` 执行 `A_{Phi_t}` 前向投影、测量残差和 `A_{Phi_t}^T` 伴随回传，得到数据更新立方体 `[B,121,H,W]`。
4. 接 `MixS2 U-Net prior`，输出 121 波段残差并与数据步相加。
5. 第二阶段起接收上一阶段多尺度跨阶段记忆，使用琥珀色虚线箭头；第一阶段注明 `no previous memory`。

**Panel b：MixS2 核心。**画五个 MixS2 位置组成的三尺度 U 形结构，通道路径为 `48 -> 96 -> 192 -> 96 -> 48`。每个 `MixS2 block` 必须显示三部分：`Spatial Inception branches`、`Channel-wise spectral attention`、`inter-block fusion`。再画 `inter-stage interaction` 如何把上一阶段编码/解码特征送入对应尺度。空间分支和光谱分支用不同形状或线型，即使灰度打印也能区分。

在角落给出简洁公式：`r_t = A_{Phi_t}(X_{t-1}) - Y`，`X_t^data = X_{t-1} - eta_t A_{Phi_t}^T(r_t)`，并注明 `eta_t is Lipschitz-bounded`。

**禁止错误：**不得删掉 RDLGD、空间注意力、光谱注意力、块间融合或跨阶段反馈；不得把内部 `Phi_t` 宣称为真实硬件响应；不得把相对变化画成无限制；不得写 4 stages；不得把跨阶段记忆箭头画成额外观测；不得加入性能曲线。

**直接交付最终图：**只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。

**![[Pasted image 20260803184707.png]]**
