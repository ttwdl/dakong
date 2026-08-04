# 06 LADE-DUN-Cal-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

请作为 Nature Methods / Nature Machine Intelligence 风格的科研插画师，仅依据以下完整信息绘制 **LADE-DUN-Cal-Full**。不需要代码。图必须把“两阶段训练中的潜空间预训练”和“9 阶段物理重建/推理”严格分开，不能把真值支路画成推理输入。

**物理接口：**K16 `4x4` 单像素滤片阵列；400-1000 nm、5 nm 间隔、121 波段。推理输入只有 `Y [B,1,H,W]` 与 `Phi_cal [B,121,H,W]`，输出 `X_hat [B,121,H,W]`。前向算子为逐像素宽带积分，不是 CASSI 色散。

**图形规范：**横向 180 mm x 125 mm，三面板，白底矢量、英文标签、无渐变/3D/发光。蓝色表示物理算子/GCGAP，紫色表示 Trident prior，青色表示潜 token，橙色表示扩散时间，灰色虚线表示仅训练使用的真值支路，绿色表示输出。实线为推理张量流，虚线为 training-only，点划线为跨阶段记忆。最小字号 7 pt。

**Panel a：Phase I, latent pretraining，仅训练。**

1. 输入 `Ground-truth HSI X_gt [121,H,W]` 与 `physical condition cube [121,H,W]`，拼成 242 通道。
2. `Truth encoder`：pixel-unshuffle x4，将通道变为 `242x16`，卷积压到 64 通道，两个 residual bottlenecks，自适应池化为 `4x4`，展平并经 MLP，得到 `clean latent z_0 [B,16,256]`。
3. 条件分支把 121 通道条件立方体经同类 `Condition encoder` 得到 `c [B,16,256]`。
4. 正向扩散随机选择 `t in {0,...,15}`，画公式 `z_t = sqrt(alpha_bar_t) z_0 + sqrt(1-alpha_bar_t) epsilon`。
5. 去噪器输入 `concat(c [256], time [1], z_t [256]) = 513 dimensions`，先经 `Linear 513 -> 256`，再经 5 个 `Linear 256 -> 256` with LeakyReLU，预测噪声 `epsilon_hat`；标注 `16 diffusion steps` 和 `noise-prediction loss`。
6. 真值解码器仅用于潜空间预训练：16 tokens 排成 `4x4`, 256 channels，插值到 `H x W`，经过 `Conv 256 -> 128`、两个 128-channel residual bottlenecks、`Conv 128 -> 121`，恢复 121 波段。

**Panel b：Phase II / inference。**推理时不要出现 `X_gt`。流程为 `Y, Phi_cal -> Physical initialization X_0 -> Condition encoder -> c [16,256] -> 16-step reverse latent diffusion -> z* [16,256]`。潜先验作为一条上方青色支路送到每个 Trident stage；第一阶段五尺度记忆为空，后续阶段接收上一阶段五尺度记忆。下方画 `x9 unrolled reconstruction stages`，每阶段依次为 `GCGAP data update -> Trident U-Net prior with latent tokens and cross-stage memory -> X_t`。

**Panel c：单个重建阶段。**GCGAP 细节：`concat(Y, Phi_cal) [122 ch] -> learned degradation delta [121 ch] -> project to response bounds -> learned internal operator`; 用其投影当前立方体，拼接 `projection-Y`, `projection`, `Y` 为 3 通道并融合；经伴随回传到 121 通道，与当前立方体拼成 242 通道，由 gradient learner 产生数据更新。随后进入五位置 Trident U-Net，通道路径为 `48 -> 96 -> 192 -> 96 -> 48`，每处融合 `spatial branch + spectral branch + latent-prior branch`，并由门控注入上一阶段五尺度记忆。潜 token 三个尺度分别为 `16x256`, `4x256`, `1x256`。

**必须表达的边界：**潜 token 是学习先验，不是额外相机测量；真值只参与 Phase I，不进入测试推理；模型含随机正向扩散、16 步反向扩散和两阶段训练；重建展开为 9 阶段。

**禁止错误：**不得删去 forward diffusion、reverse diffusion 或真值潜编码器；不得把 16 tokens 误画成 16 个滤片；不得把 16 diffusion steps 误画成 16 unfolding stages；不得把真值箭头接入推理输出；不得展示性能数字。

**直接交付最终图：**在图中直接标明 `training-only` 与 `inference`，只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。

![[Pasted image 20260803190123.png]]
