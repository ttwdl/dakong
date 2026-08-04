# 08 SPECAT-Cal-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

请只根据以下完整说明绘制 **SPECAT-Cal-Full** 的顶刊级方法图，不需要代码。必须准确表现“层级空间注意力、光谱注意力、响应 mask 调制、累计状态”和 K16 物理投影。

**物理接口：**K16 `4x4` 周期单像素滤片；400-1000 nm、5 nm 间隔、121 波段。输入 `Y [B,1,H,W]`、`Phi_cal [B,121,H,W]`，先得到 `X_0 [B,121,H,W]`，输出 `X_hat [B,121,H,W]`。响应条件是逐像素标定光谱，不是原始二值 CASSI mask。

**视觉规范：**横向 180 mm x 105 mm，两面板，白底矢量，英文标签，最小 7 pt。图像特征用青色，响应 mask 用橙色，空间注意力用蓝色，光谱注意力用紫色，累计状态用深灰双线，输出用绿色。实线主数据流，虚线条件调制，双线箭头累计状态。无渐变、3D、发光、阴影、装饰纹理。

**Panel a：完整层级 U 形网络。**

1. `Y, Phi_cal -> Minimum-norm physical initialization X_0 [121,H,W]`。
2. 图像支路 `X_0 -> 3x3 Conv -> image feature 64 ch`；平行响应支路 `Phi_cal -> 3x3 Conv -> response mask 64 ch`。
3. 编码端 `Full CAB: 2 consecutive SSM-AB blocks, 64 ch`，两个块之间传递累计空间和累计光谱状态。
4. 图像与 mask 分别下采样为 `128 ch, H/2 x W/2`。
5. 瓶颈 `Full CAB: 1 SSM-AB, 128 ch`。
6. 图像特征上采样为 64 通道，与编码 skip 拼接为 128，再经 `1x1 Conv -> 64`；保留高分辨率 `mask0` 作为 decoder 每个 SSM-AB 的响应条件。
7. 解码端 `Full CAB: 2 consecutive SSM-AB blocks, 64 ch`。
8. `3x3 Conv -> 121-ch residual`，与 `X_0` 相加得到 `X_hat`。
9. 从 `X_hat` 画一条蓝色旁支 `Current K16 forward operator A_Phi -> projected measurement Y_hat [B,1,H,W]`，标 `used only by external physical-consistency loss`，不要把 `Y_hat` 当网络最终输出。

在主网络上方明确写 `CAB configuration: 2-1-2; total SSM-AB blocks: 5`。

**Panel b：SSM-AB 放大。**一个 block 内画三条可区分支路：

1. `Hierarchical spatial attention`：8x8 regular-window attention，再经反射扩边执行 half-window-shifted attention，避免循环 roll 把图像两端连接。
2. `Spectral attention`：feature 产生 Q/K/V，注意力沿通道关系；response mask 经过逐通道 5x5 mask attention，只调制 V，不替代 Q/K。
3. `Response mask spatial modulation`：mask 与逐通道 5x5 变换共同调制空间分支。

画出前一 block 的 `cumulative spatial state` 和 `cumulative spectral state` 分别加到当前输入，当前输出再累加回状态；最终 `feature + cumulative spatial + cumulative spectral -> residual bottleneck`。

**禁止错误：**不得把响应改成二值 mask；不得删除 cumulative state 或物理投影损失旁支；不得把 mask 同时替代 Q/K；不得写 9-stage unfolding；不得把 5 个 SSM-AB 画成串联同分辨率的 5 个黑盒；不得展示性能数字。

**直接交付最终图：**将 panel、节点、箭头和标签直接画入图中，只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。

![[Pasted image 20260803190245.png]]
