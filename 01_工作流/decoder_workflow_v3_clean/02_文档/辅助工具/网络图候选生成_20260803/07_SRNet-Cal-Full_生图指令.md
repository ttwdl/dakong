# 07 SRNet-Cal-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

请仅依据以下完整结构说明，绘制顶刊级 **SRNet-Cal-Full** 网络结构图。不需要代码或附件。这是一种 121 波段 K16 双输入重建网络。

**系统接口：**输入 `Y [B,1,H,W]`、`Phi_cal [B,121,H,W]`；输出 `X_hat [B,121,H,W]`。K16 是 `4x4` 周期、16 个单像素滤片；波长 400-1000 nm、5 nm 间隔、121 波段。网络还计算同尺寸物理初值 `X_0`，最终预测的是加到 `X_0` 上的残差。

**视觉风格：**180 mm x 100 mm 横向两面板，白底简洁矢量，英文标签，最小 7 pt。蓝色为两个输入和物理初值，青色为编码器，紫色为 SAM 光谱注意力，绿色为解码器/输出，灰色为 padding/cropping。禁止渐变、3D、发光、阴影和密集小卷积砖块。

**Panel a：完整双输入 U 形主干。**

1. 左侧分开画 `Measurement Y: 1 ch` 与 `Calibrated response Phi_cal: 121 ch`。
2. 两支分别经 `3x3 embedding -> 32 ch`，拼成 64 通道，再 `3x3 fusion -> 32 ch`。
3. 保存一条 `full-resolution residual feature, 32 ch` 长 skip；主支先用 `4x4 stride-2 conv` 下采样到 `H'/2 x W'/2`。
4. 三层 encoder：`SAM 32, 1 head -> down to 64`；`SAM 64, 2 heads -> down to 128`；`SAM 128, 4 heads -> down to 256`。每个 encoder 输出形成 skip。
5. 瓶颈 `SAM 256, 8 heads`。
6. 三层 decoder：转置卷积依次 `256->128`, `128->64`, `64->32`；每层与对应 encoder skip 拼接、`1x1` 融合，再经过同通道 SAM，heads 依次 4、2、1。
7. 最终转置卷积上采样回全分辨率，与早期 32 通道长 skip 相加；`3x3 Conv -> residual cube [121,H,W]`。
8. 独立物理支路计算 `X_0 = minimum-norm physical initialization`，最终 `X_hat = X_0 + residual cube`。
9. 在外框标明：若 `H,W` 不是 16 的倍数，仅工作副本在右/下反射填充到 `H',W'`，输出再裁回原尺寸；物理初值使用原始未填充输入。

**Panel b：SAM block 放大。**严格画 `per-pixel channel LayerNorm -> 1x1 Q/K/V -> depthwise 3x3 on Q/K/V -> split heads -> channel/spectral attention with learnable temperature -> 1x1 projection -> residual`，随后 `LayerNorm -> two convolutional feed-forward branches -> concatenate -> projection -> residual`。注意力沿通道维建立关系，不要画成全图空间注意力。

**禁止错误：**不得画 9 阶段展开；不得漏掉 initial downsample、三层 decoder attention、final upsample、长 residual feature 或 `X_0` 最终残差融合；不得加入 CASSI 色散；不得展示结果指标。

**直接交付最终图：**将每层尺寸直接标在图中，只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。

![[Pasted image 20260803190154.png]]
