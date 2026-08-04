# 01 DAUHST-Cal-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

你是一名为 Nature Methods / Nature Communications 论文制作深度学习方法图的资深科研插画师。请严格依据以下完整结构说明绘制 **DAUHST-Cal-Full** 网络结构图。结构正确性高于装饰性；必须保留全部 9 个展开阶段。不需要代码或其他补充材料，本提示词已经包含作图所需信息。

**系统与输入必须准确：**系统是 K16 周期滤片阵列，每个 `4x4` 物理单元含 16 个单像素滤片。波长 400-1000 nm、间隔 5 nm，共 121 波段。输入为宽带积分测量 `Y [B,1,H,W]` 和标定响应 `Phi_cal [B,121,H,W]`，输出为 `X_hat [B,121,H,W]`。用一个小型 `4x4` 彩色滤片马赛克图标代表 K16，只作物理条件标识，不画成 CASSI 色散棱镜、狭缝或编码孔径。

**画布与风格：**横向双栏论文图，约 180 mm x 100 mm，白底，扁平矢量风格，清晰正交箭头，无透视、无发光、无渐变背景、无拟物芯片、无装饰性神经元球。英文标签，Arial/Helvetica；最终缩到双栏宽时最小文字仍不低于 7 pt。主色语义固定：物理量/物理算子深蓝 `#2563EB`，重建特征青绿 `#0F766E`，学习先验紫色 `#7C3AED`，超参数条件琥珀 `#D97706`，输出深绿 `#15803D`。实线表示张量流，虚线表示条件控制，回环箭头表示展开阶段重复。

**Panel a：完整 9 阶段展开总览。**从左到右画：

1. 两个输入：`Broadband measurement Y` 与 `Calibrated response Phi_cal`。
2. `Minimum-norm physical initialization`，输出 `X_0 [B,121,H,W]`。
3. 独立上支路 `HyPaNet`：输入 `concat(Y, mean_lambda(Phi_cal)) [B,2,H,W]`，经过轻量卷积/下采样/全局池化，输出两组正参数 `alpha_1...alpha_9` 与 `beta_1...beta_9`。用虚线把 `alpha_t` 接到 HQS，把 `beta_t` 接到 HST conditioning。
4. 中央放大一个 `Stage t`，内部严格依次为 `HQS data update` -> `Three-scale HST prior` -> `X_t`。
5. 在 Stage t 外画清楚 `x9 unrolled stages`，表示九个阶段各自拥有 HST 参数，不要画成权重共享的单模块循环。
6. 末端为 `Reconstructed hyperspectral cube X_hat [B,121,H,W]`，配一个小型光谱立方体和 121 条波长轴示意。

在 HQS 框下写可编辑公式：
`Z_t = X_{t-1} + A_Phi^T(Y - A_Phi X_{t-1}) / (alpha_t + A_Phi A_Phi^T)`。
在图例中写 `A_Phi: calibrated per-pixel broadband forward operator`，不要写 CASSI operator。

**Panel b：单阶段 HST 细节。**画出 `X after HQS [121,H,W]` 与 `beta_t map [1,H,W]` 拼接成 122 通道，经 `3x3 Conv -> 48`；随后为三尺度 U 形 HST：`48 -> 96 -> 192 -> 96 -> 48`，包含两次下采样、瓶颈、两次上采样和同尺度 skip connections。每个尺度只画一个代表性 `Half-Shuffle Transformer block`，并在旁边放局部放大框：`GroupNorm -> local window MSA + non-local same-offset MSA -> residual -> FFN -> residual`。明确局部窗口与跨窗口同位置两类注意力同时存在。HST 最后 `3x3 Conv -> 121`，与阶段输入做 residual addition。

**必须避免：**不得写 4 stages；不得删除 HyPaNet、HQS 分母、非局部注意力支路或任一阶段；不得把 `beta_t` 画成响应修正；不得把九阶段画成九个独立模型；不得展示性能数字、训练损失或虚构的显微器件。

**直接交付最终图：**只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。

![[Pasted image 20260803184325.png]]
