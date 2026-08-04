# 10 Pixel-Calibrated-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

请只根据以下完整结构说明绘制顶刊级 **Pixel-Calibrated-Full** 网络结构图，不需要代码。图的核心是完整 Residual U-Net backbone 加逐像素标定响应 FiLM，U-Net 的所有层都保留，并在 9 个位置加入 FiLM 调制。

**物理接口：**K16 `4x4` 单像素滤片周期；400-1000 nm、5 nm 间隔、121 波段。输入 `Y [B,1,H,W]`、`Phi_cal [B,121,H,W]`；物理初值 `X_0 [B,121,H,W]`；输出 `X_hat [B,121,H,W]`。

**视觉规范：**180 mm x 110 mm 横向两面板，白底、扁平矢量、英文标签、最小 7 pt。编码青色、瓶颈紫色、解码绿色、skip 灰色。标定响应和 FiLM 控制线统一用橙色；九个 FiLM 节点用相同小菱形，并编号 F1-F9。实线主张量流，橙色虚线为条件调制。无渐变、3D、阴影、发光。

**Panel a：完整 U-Net 与 9 处 FiLM。**

1. `Y, Phi_cal -> Physical initialization X_0`；拼接 `X_0 121 + Phi_cal 121 + Y 1 = 243 ch`；`3x3 Conv -> 64`。
2. 四层 encoder 通道为 `64, 128, 256, 512`，每层包含两个 Residual Bottlenecks，前三层下采样，四层均保存 skip。
3. `1024 ch` 瓶颈，含两个 Residual Bottlenecks。
4. 四层 decoder 通道依次 `512, 256, 128, 64`，每层上采样并融合对应 skip。
5. 输出 `64 -> 121 residual bands`，最终 `X_hat = X_0 + Delta X`。
6. 在进入四个 encoder residual stacks 之前依次放 FiLM `F1-F4`，通道 `64,128,256,512`。
7. 在 1024 通道 bottleneck 输入处放 `F5`。
8. 在四个 decoder up/fusion 输出后依次放 `F6-F9`，通道 `512,256,128,64`。
9. 从同一个 `Phi_cal` 画橙色条件总线到 F1-F9；在每个尺度先 `bilinear resize Phi_cal to H_i x W_i`，再 `1x1 Conv -> 2C`，切分为 scale `S` 与 bias `B`。

**Panel b：逐像素 FiLM 放大。**输入 feature `F [B,C,H_i,W_i]` 与缩放后的响应 `Phi_i [B,121,H_i,W_i]`。画 `Phi_i -> 1x1 Conv -> [S,B], each [B,C,H_i,W_i]`，然后可编辑公式：
`F' = F odot (1 + tanh(S)) + B`。
强调这是逐像素、逐通道调制，空间尺寸和通道数保持不变。标注 `feature modulation, not response fabrication`。

**Residual Bottleneck 小图：**`GroupNorm -> GELU -> 1x1 -> 3x3 -> GELU -> 1x1 -> residual addition`。不必重复九次细节，只用统一符号和图例。

**禁止错误：**FiLM 必须正好 9 处，顺序通道为 `64/128/256/512/1024/512/256/128/64`；不得删掉任何 U-Net 层；不得把 FiLM 画成修改 `Phi_cal`；不得把九处 FiLM 画成九阶段展开；不得展示性能指标。

**直接交付最终图：**将九处 FiLM 的位置、节点与箭头直接画入图中，只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。

![[Pasted image 20260803190756.png]]
