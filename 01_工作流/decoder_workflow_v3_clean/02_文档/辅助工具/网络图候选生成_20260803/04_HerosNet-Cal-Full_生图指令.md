# 04 HerosNet-Cal-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

请严格依据以下完整结构说明，为论文绘制 **HerosNet-Cal-Full** 的顶刊级方法结构图。核心信息是：动态数据梯度 DGDM、历史特征融合 HFIM、跨 8 阶段共享的 Recovery Subnet、以及 Supervised Attention Module。不需要代码或其他补充材料。

**系统接口：**固定 K16 `4x4` 周期单像素滤片，121 个波长点（400-1000 nm，5 nm 间隔）。输入 `Y [B,1,H,W]`、`Phi_cal [B,121,H,W]`；输出 `X_hat [B,121,H,W]`。它不学习或改变真实硬件响应，且不是 CASSI 色散系统。

**视觉标准：**横向 180 mm x 105 mm，白底矢量、英文标签、简洁正交布局。蓝色表示物理数据步，紫色表示恢复网络，琥珀色表示跨阶段特征，青色表示当前 feature，绿色表示输出。共享参数的模块用同一紫色边框并标注 `shared weights across 8 stages`。实线张量流、虚线跨阶段记忆流。不得用渐变、立体方块堆叠、发光或装饰图。

**Panel a：8 阶段展开。**从 `Y, Phi_cal -> Physical initialization X_0` 开始，同时保留固定参考 `X_0` 的长旁路。放大 `Stage t`：

1. `DGDM` 从当前 121 波段立方体提取通道注意力并预测 stage-dependent step logit。
2. `Per-pixel Lipschitz bound` 把步长限制到安全范围；用小锁或边界括号表示“bounded”，不要画成任意自由步长。
3. 物理数据更新：`A_Phi(X) -> residual with Y -> A_Phi^T -> updated cube`。
4. `Feature input: 121 -> 32 channels`。
5. 第 0 阶段直接进入恢复；后续阶段由 `HFIM` 拼接当前特征与所有跨阶段隐藏特征，再用 `1x1 Conv -> 32` 融合。
6. `Shared Recovery Subnet` 后接 `Supervised Attention Module (SAM)`；SAM 同时读取固定 `X_0`，输出当前 `X_t [121,H,W]` 和供下一阶段使用的 hidden feature。
7. 标注 `x8 stages`，并在最后阶段注明 hidden branch 不再被消费。

**Panel b：Recovery Subnet 与 SAM 细节。**画 5-level encoder-decoder，通道路径为 `32 -> 64 -> 64 -> 128 -> 128`，瓶颈明确标 `16 residual blocks at 128 ch`，有完整 skip connections，逐级上采样并融合，最终恢复到 `32 ch, H x W`。旁边的小框解释 HFIM：`concat(current feature, H_1,...,H_{t-1}) -> 1x1 fusion -> 32 ch`。再画 `SAM`：`enhanced feature 32 ch -> image Conv 32->121`; 与固定 `X_0` 相加得到 `X_t`; 同时 `feature Conv` 和 `sigmoid(gate Conv(X_t))` 生成下一阶段 hidden feature。不要把跨阶段隐藏特征画成 121 波段重建本身。

可在物理步下写 `X_t^data = X_{t-1} - eta_t A_Phi^T(A_Phi X_{t-1}-Y)`，并注明 `eta_t: dynamic and per-pixel bounded`。

**禁止错误：**不得画可学习光学 mask；不得把 DGDM 说成修改真实响应；不得漏掉 `X_0` 到 SAM 的输入；不得把 Recovery Subnet 画成每阶段独立参数；不得改成 9 stages；不得展示性能数字。

**直接交付最终图：**只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。

![[Pasted image 20260803190100.png]]
