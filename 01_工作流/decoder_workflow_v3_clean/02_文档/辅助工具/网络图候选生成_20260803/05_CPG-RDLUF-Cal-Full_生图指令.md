# 05 CPG-RDLUF-Cal-Full

## 可直接发送的完整指令

立即直接生成最终论文图，不要先分析、提问、返回草图或节点清单。

你是一名顶级期刊科研插画师。请仅依据下面的完整说明绘制 **CPG-RDLUF-Cal-Full** 网络结构图，不需要代码或其他材料。图中必须准确表现 RDLUF backbone、局部相位图和有界响应修正。

**统一物理背景：**系统为 K16 单像素滤片马赛克，每个 `4x4` 物理周期包含 16 个不同滤片节点；400-1000 nm、5 nm 间隔、121 波段。输入为 `Y [B,1,H,W]` 和原始标定响应 `Phi_cal [B,121,H,W]`，另有可选标定不确定度 `u_cal [B,121,H,W]`、滤片索引图和相位原点；输出 `X_hat [B,121,H,W]`。不同 `4x4` 物理块之间不做图消息传播。

**画布与视觉语言：**180 mm x 115 mm 横向双栏，三面板，纯白底、扁平矢量、英文标签，Arial/Helvetica，最小 7 pt。蓝色为物理算子，紫色为 RDLUF/MixS2 backbone，橙色为 `4x4` 图分支，红色只表示受约束响应修正，绿色为重建。实线是张量流，虚线是条件/正则，粗边框表示物理边界。不要 3D、渐变、发光、阴影、装饰性大标题或 CASSI 元件。

**Panel a：完整 9 阶段框架。**从 `Y, Phi_cal -> Minimum-norm physical initialization X_0` 开始，中央画 `Stage t` 并标 `x9 unrolled stages`。每阶段按以下顺序：

1. `Bounded response correction` 每次都从 `Phi_cal` 出发，而不是从前一阶段修正结果累积。
2. `Full RDLGD data step` 使用本阶段受限响应进行前向/伴随物理更新。
3. `MixS2 U-Net prior` 包含空间 Inception、通道光谱注意力和第二阶段起的跨阶段记忆。
4. `Local 4x4 phase graph` 先用 `121 -> 48` convolution encoder 编码 RDLUF reconstruction，再读取 `Phi_cal`，产生 48 通道图特征；随后 `48 -> 121` decoder 产生图残差并加回 RDLUF 输出。
5. 保存 `X_t`、本阶段响应和修正规则项；进入下一阶段。

**Panel b：有界响应修正。**画输入 `concat(Phi_cal, Y) [122,H,W] -> correction network -> tanh(g_t)`；若没有不确定度，画旁路 `u_cal absent -> Phi_t = Phi_cal`。若存在不确定度，严格展示：
`Phi_t = Pi_B[Phi_cal + u_cal odot tanh(g_t)]`，其中 `Pi_B` 投影到物理响应边界 `[0,1]`。用红色窄带范围表示修正只能落在不确定度许可范围内，并标 `bounded estimate, not uniquely recovered true response`。不要写 `learned real response`。

**Panel c：局部相位图放大。**画一个完整 `4x4` K16 单元作为 16 个节点，节点编号与滤片 ID 对齐。每节点同时具有 `scene feature: 48 ch` 和 `calibrated spectrum: 121 values`。按响应光谱余弦相似度选择 `top-4 neighbors`，构造对称归一化邻接；消息传播只发生在同一 `4x4` 块内。随后按滤片 ID 把节点特征放回像素位置，`fold -> [B,48,H,W] -> decoder -> 121-ch graph residual`。用隔离边框画两个相邻物理块，并明确没有跨框连边。

**RDLUF backbone 细节不可丢失：**RDLGD 内部退化项、Lipschitz 有界数据步、五位置 MixS2 通道路径 `48 -> 96 -> 192 -> 96 -> 48`、空间/光谱分支和跨阶段记忆都必须可见，不能把这些模块缩成含义不明的黑盒。

**禁止错误：**不得声称从单次测量唯一恢复真实响应；不得画全图跨块图网络；不得让 `Phi_t` 跨阶段累积漂移；不得把图节点画成 121 个波长节点；图节点是 16 个物理滤片相位；不得展示实验指标。

**直接交付最终图：**只输出一张白底高清科研网络图；文字、公式、节点和箭头必须清晰可读。不要输出分析、草图、清单或任何额外文字。

![[Pasted image 20260803191208.png]]
