# 12 DAUHST-SA-121-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

请仅依据以下完整结构说明绘制顶刊级 **DAUHST-SA-121-Full** 网络结构图，不需要代码。这是一个 9 阶段物理展开网络，每阶段在 HST 后加入显式 `121x121` 物理波长注意力。图的核心是每个注意力行列都保留明确波长身份。

**物理接口：**K16 `4x4` 单像素滤片周期；波长 400-1000 nm、间隔 5 nm，共 121 个波段。输入 `Y [B,1,H,W]` 和 `Phi_cal [B,121,H,W]`；输出 `X_hat [B,121,H,W]`。物理算子是逐像素宽带积分，不是 CASSI 色散。

**视觉规范：**180 mm x 110 mm 横向两面板，纯白底、扁平矢量、英文标签，最小 7 pt。物理/HQS 蓝色，HST 紫色，121 波长注意力使用洋红/橙色，输出绿色。显式注意力矩阵使用色盲安全的浅灰到洋红单调色阶，并保证灰度打印仍可读。不要彩虹色谱、渐变背景、3D、发光或装饰性热图。

**Panel a：完整 9 阶段主干。**

1. `Y, Phi_cal -> Minimum-norm physical initialization X_0`。
2. `HyPaNet` 读取 `concat(Y, mean_lambda(Phi_cal)) [2 ch]`，输出九组正的 `alpha_t, beta_t`。
3. 每个 `Stage t` 严格为 `HQS data update(alpha_t) -> Full three-scale HST(beta_t conditioning) -> Explicit 121-wavelength attention -> X_t`。
4. HST 通道路径完整写 `122 -> 48 -> 96 -> 192 -> 96 -> 48 -> 121`，包含 local-window 与 non-local same-offset attention、FFN、skip 与 residual。
5. 标 `x9 unrolled stages; explicit attention applied after HST in every stage`，输出 `X_hat [B,121,H,W]`。

**Panel b：显式波长注意力放大。**输入 `X_t^HST [B,121,H,W]`。严格画：

1. 三条独立 `3x3 depthwise spectral-band Conv` 产生 `Q, K, V`，均为 `[B,121,H,W]`；depthwise 表示每个波段先独立做局部空间卷积。
2. 展平空间维为 `[B,121,HW]`；Q 与 K 沿 `HW` 维 L2 normalization。
3. 计算 `M = softmax(Q K^T)`, 得到 `[B,121,121]`。画一个矩阵 inset，横纵轴均标 `Wavelength index, 400...1000 nm`；解释 `M_pq` 表示波长 p 对波长 q 的参考权重。
4. `M @ V -> [B,121,HW] -> reshape [B,121,H,W] -> 1x1 output Conv`。
5. 与 `X_t^HST` 残差相加，得到本阶段 `X_t`。

在矩阵边写可编辑公式：`M = softmax(Q K^T) in R^{121 x 121}`，`X_t = X_t^HST + Conv_{1x1}(M V)`。不得加入额外缩放因子，也不得把注意力画成空间 `HW x HW` 矩阵。

**禁止错误：**注意力必须是 `121x121`，不是 `64x64`、`HWxHW` 或 16x16；不得将 121 个波长与 16 个 K16 滤片混为一谈；不得删掉 HyPaNet、HQS、HST 或 9 stages；不得只在最终输出后做一次注意力；不得展示实验指标。

**直接交付最终图：**将所有节点、张量形状、矩阵轴标签和箭头直接画入图中，只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。


![[Pasted image 20260803190414.png]]
