# 03 MAUN-Cal-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

请严格依据以下完整结构说明绘制顶刊级 **MAUN-Cal-Full** 网络结构图。必须表现“物理更新、FISTA 动量、跨阶段记忆”三条不同信息流，不能把它们混成一条线。不需要代码或其他补充材料。

**物理接口：**K16 `4x4` 单像素滤片周期；输入 `Y [B,1,H,W]`、`Phi_cal [B,121,H,W]`，输出 `X_hat [B,121,H,W]`；400-1000 nm、5 nm 间隔、121 波段。算子是逐像素宽带积分，不是 CASSI 色散。

**画面标准：**180 mm x 105 mm 横向双栏，纯白背景、扁平矢量、英文标签。深蓝表示 HQS/物理算子，紫色表示 CSFormer，绿色表示当前重建，琥珀色虚线表示跨阶段 memory，洋红色弧线表示 FISTA momentum。不要渐变、3D、阴影、发光、神经元球或过度图标化。最小字号 7 pt，线宽和箭头统一。

**Panel a：19 阶段总览。**从 `Y, Phi_cal` 到 `Physical initialization X_0`；初始化 `start_1 = previous_output_1 = cross_phase_1 = X_0`。独立 `HyPaNet` 读取测量与响应统计并一次输出 19 个正的 `alpha_t`，用虚线控制每个 HQS。中间画一个展开阶段并标注 `x19 unrolled stages (stage-specific priors)`：

1. 输入动量起点 `start_t`，执行 `HQS data update(alpha_t, Y, Phi_cal)`，得到 `U_t [121,H,W]`。
2. `U_t` 进入 `Three-scale CSFormer prior`，同时读取上一阶段的 `cross-stage memory`。
3. 输出 `X_t [121,H,W]`，并把本阶段 HQS 更新结果 `U_t` 作为下一阶段 `cross_phase` memory；该 memory 在 CSFormer 内部再被编码到三个尺度。
4. 旁路计算 `X_t - X_{t-1}`，经第 `t` 个 `ChannelAttentionMomentum` 模块得到下一阶段起点 `start_{t+1}`；该模块包含卷积细化和通道注意力门控，共有 18 个，仅连接相邻阶段。

在图中写公式 `start_{t+1} = X_t + M_t(X_t - X_{t-1})`，其中 `M_t = ChannelAttentionMomentum_t`；不要画 `beta_t`，因为本网络的 `HyPaNet` 只把 `alpha_t` 用于 HQS 数据步。

**Panel b：CSFormer 放大。**画细/中/粗三尺度，起始 40 通道，包含编码、瓶颈、解码与 skip。每个代表性 CSFormer block 显示 `current Q` 同时读取两组 key/value：当前特征 `K,V` 与上一阶段 memory `K_m,V_m`，两个注意力结果融合后进入前馈/残差。清楚区分空间尺度 memory 和 FISTA 的重建差分，两者不可共用同一箭头。

**禁止错误：**必须是 19 stages，不得省略为 9；不得删除 HyPaNet/HQS、FISTA 或三尺度 memory；不得把 memory 画成第二个传感器输入；不得把 CASSI mask 画入系统；不得展示实验性能或参数越多越好的暗示。

**直接交付最终图：**只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。

![[Pasted image 20260803190029.png]]
