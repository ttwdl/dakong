# 09 Residual-U-Net-Cal-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

请仅依据以下完整结构说明，绘制 **Residual-U-Net-Cal-Full** 的顶刊级论文网络图，不需要代码。图中应突出完整四级 U-Net、双残差瓶颈、物理初值残差学习，并明确“无注意力、无图网络、无扩散、无 FiLM”。

**物理接口：**K16 `4x4` 周期单像素滤片，400-1000 nm、5 nm 间隔、121 波段。输入 `Y [B,1,H,W]` 和 `Phi_cal [B,121,H,W]`；物理初值 `X_0 [B,121,H,W]`；输出 `X_hat [B,121,H,W]`。

**视觉规范：**180 mm x 100 mm 横向双栏，两面板，纯白底扁平矢量，英文标签，最小 7 pt。蓝色表示物理输入/初值，青色编码器，深紫色瓶颈，绿色解码器，灰色 skip，最终输出深绿。通道数放在模块下方，空间尺度放在模块上方。不要 3D feature-map 堆、渐变、发光、阴影或不必要图标。

**Panel a：完整 U 形数据流。**

1. `Y, Phi_cal -> Minimum-norm physical initialization X_0 [121,H,W]`。
2. 拼接 `X_0 (121 ch) + Phi_cal (121 ch) + Y (1 ch) = 243 ch`。
3. `3x3 input Conv: 243 -> 64`。
4. Encoder level E1：`two Residual Bottlenecks, 64 ch, HxW`，保存 skip；下采样到 128。
5. E2：两个 Residual Bottlenecks，`128 ch, H/2 x W/2`，保存 skip；下采样到 256。
6. E3：两个 Residual Bottlenecks，`256 ch, H/4 x W/4`，保存 skip；下采样到 512。
7. E4：两个 Residual Bottlenecks，`512 ch, H/8 x W/8`，保存 skip；继续下采样到瓶颈。
8. Bottleneck：`1024 ch, H/16 x W/16`，两个 Residual Bottlenecks。
9. 四层 decoder 依次恢复 `512, 256, 128, 64 ch`；每层先上采样并对齐对应 skip 的空间尺寸，再与 skip 拼接、融合。
10. `3x3 output Conv: 64 -> 121 residual bands`，最终 `X_hat = X_0 + Delta X`。

不要在任何中间层加入 attention、FiLM 或响应金字塔。`Phi_cal` 只在输入拼接和物理初值中出现。

**Panel b：Residual Bottleneck 与 Up block。**Residual Bottleneck 画为 `GroupNorm -> GELU -> 1x1 channel reduction -> 3x3 Conv -> GELU -> 1x1 channel restoration -> residual addition`。Up block 画 `upsample to skip size -> concatenate encoder skip -> convolutional fusion`。用简洁 inset，避免把每个卷积核画成大量小方块。

**禁止错误：**不得漏掉第四个 encoder skip、1024 瓶颈或任何 decoder 层；不得画成三层 U-Net；不得加入九阶段循环；不得加入 FiLM；不得展示实验指标。

**直接交付最终图：**将每层通道、空间尺度和箭头直接标在图中，只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。

![[Pasted image 20260803190310.png]]
