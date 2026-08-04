# 11 DAUHST-SA-Latent-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

请只依据以下完整结构说明绘制 **DAUHST-SA-Latent-Full** 的顶刊级方法图，不需要代码。这是一个 9 阶段物理展开网络，每阶段在 HST 后加入 64 潜特征通道注意力。必须强调 64 个通道是学习到的内部基，没有直接波长身份，不能称为 64 个波长。

**物理接口：**K16 `4x4` 单像素滤片周期；400-1000 nm、5 nm 间隔、121 波段。输入 `Y [B,1,H,W]`、`Phi_cal [B,121,H,W]`，输出 `X_hat [B,121,H,W]`。物理算子为逐像素宽带积分，不是 CASSI 色散。

**视觉规范：**180 mm x 110 mm 横向两面板，白底矢量、英文标签、最小 7 pt。物理/HQS 用蓝色，HST 用紫色，latent attention 用亮橙色边框，输出绿色。无渐变、3D、阴影、发光或装饰图案。

**Panel a：9 阶段 DAUHST 主干。**

1. `Y, Phi_cal -> Minimum-norm physical initialization X_0`。
2. 独立 `HyPaNet` 输入 `concat(Y, mean_lambda(Phi_cal)) [2 ch]`，输出九组正参数 `alpha_t, beta_t`。
3. 中央 `Stage t` 严格按顺序：`HQS data update(alpha_t) -> Full three-scale HST(beta_t conditioning) -> Latent-channel attention adapter -> X_t`。
4. 标注 `x9 unrolled stages; stage-specific HST and adapter parameters`。
5. HST 保持完整：输入 121 波段加 1 通道 `beta_t` 条件，通道路径 `122 -> 48 -> 96 -> 192 -> 96 -> 48 -> 121`，每尺度含 local-window 与 non-local same-offset attention、FFN 和 residual。
6. 第九阶段输出 `X_hat [121,H,W]`。

**Panel b：latent adapter 放大。**输入是“本阶段 HST 输出” `X_t^HST [B,121,H,W]`，空间尺寸始终不变。按顺序画：

1. `1x1 Conv: 121 -> 64 latent channels`。
2. `Latent channel self-attention`：Q/K/V 从 64 通道特征产生，沿 64 个学习通道计算 `64x64` 关系；用无波长刻度的抽象 channel tokens 表示。
3. `Residual Bottleneck x2`，每个含规范化、1x1-3x3-1x1 卷积和残差。
4. `1x1 Conv: 64 -> 121`。
5. 与 `X_t^HST` 残差相加，得到阶段输出 `X_t`。

在 inset 下方用醒目但克制的边界文字：`64 latent channels are learned feature bases; they do not correspond one-to-one to physical wavelengths.`

**禁止错误：**不得把 64 通道标成 64 wavelengths 或 64 nm；不得画显式 121x121 attention；不得删掉 HyPaNet、HQS、HST 或 9 阶段；不得把 adapter 只放在最后一阶段，它在每一阶段 HST 后；不得展示指标。

**直接交付最终图：**将节点、箭头、阶段重复与通道标注直接画入图中，只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。

![[Pasted image 20260803190357.png]]
