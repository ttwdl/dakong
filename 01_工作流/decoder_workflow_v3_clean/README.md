# V3 Clean：固定 512×512 芯片的 121 波段高光谱重建

> **文档很多、不知道先读哪一份时，请先打开 [V3 Clean 文档总导航](02_文档/00_先看这里_文档总导航.md)。** 总导航会按照“运行项目、学习物理、学习模型、核对源码和查询历史”分别告诉你下一步打开什么。日常不需要把 `02_文档` 中的所有 Markdown 依次读完。

这份 README 面向第一次接触项目的人，从“相机拍到什么”一直讲到“怎样训练、验证和整片推理”。12 个模型没有被删掉，也没有压缩成几句简介。第一次系统学习模型时，请先打开 [当前版教材：阅读顺序与公共基础](02_文档/十二模型逐代码教材_当前版/00_阅读顺序与公共基础.md)，再读 [参数与符号总词典](02_文档/十二模型逐代码教材_当前版/00A_参数与符号总词典.md)，最后进入对应模型章节。想弄清损失分母、掩膜和正式排名时，直接打开 [损失与评估指标完整讲解](02_文档/十二模型逐代码教材_当前版/00B_损失与评估指标完整讲解.md)。

旧 Full 冻结版和第一次逐代码审校版继续原样保留，分别作为历史讲解证据和历史勘误证据。图片、文字与实现发生冲突时，以 `01_代码/decoder_v3/models` 当前冻结源码为最终依据。

## 0. 不知道从哪里开始时，只看这里

### 0.1 六个编号是什么意思

你不需要手敲命令。打开相应 Python 文件，在编辑器中点击“运行”即可：

```text
00 修改设置
    ↓
01 检查代码、模型和固定标定
    ↓
02 运行一个模型和一个种子的训练
    ↓
03 评估训练得到的 best.pt

04 使用真实 measurement 做整片推理（可选）
05 汇总 12 模型 × 3 种子（全部完成后才运行）
```

`00`、`01`、`02` 是第一次训练的必经步骤。`03` 在已经得到 `best.pt` 后运行。`04` 和 `05` 是两条不同的后续路线，不需要每次训练都运行。

### 0.2 每个脚本读什么、写什么

| 目标 | 先修改什么 | 运行什么 | 主要输出 |
|---|---|---|---|
| 检查代码 | 一般不用修改 | `01_检查V3Clean.py` | 屏幕上的只读检查结果 |
| 训练模型 | `00_实验设置.py` 中的模型、种子和训练参数 | `02_运行训练.py` | `last.pt`、`best.pt`、日志和 `final_summary.json` |
| 评估模型 | 模型名和 `CHECKPOINT_PATH` | `03_评估Best模型.py` | `05_结果/manual_evaluation` 中的正式指标 |
| 整片重建 | 模型名、`CHECKPOINT_PATH` 和 `MEASUREMENT_PATH` | `04_整片推理.py` | `[121,512,512]` 重建 `.npy` 和推理记录 |
| 汇总比较 | `RESULT_ROOT` | `05_汇总正式结果.py` | `正式结果汇总.json` |

### 0.3 第一次训练一个模型

1. 打开 `00_实验设置.py`，检查数据缓存、固定标定、模型名、种子和输出目录。
2. 运行 `01_检查V3Clean.py`。出现“完整性检查全部通过”后再继续。
3. 运行 `02_运行训练.py`。本地没有 CUDA 时会在写结果前安全停止；正式训练应在 GPU 服务器运行。
4. 训练完成后，把 `CHECKPOINT_PATH` 指向该实验的 `best.pt`。
5. 运行 `03_评估Best模型.py`。

`last.pt` 保存模型、优化器、调度器、epoch 和随机状态，用于断点续训；`best.pt` 是固定验证表现最好的模型，用于评估和真实 measurement 推理。

### 0.4 已经有 best.pt 时

不需要重新训练。只要在 `00_实验设置.py` 中填写正确的模型名和 `CHECKPOINT_PATH`，即可直接运行 `03_评估Best模型.py`；如果还填写了真实 measurement 路径，也可以运行 `04_整片推理.py`。

### 0.5 哪些修改后要重新检查

修改模型、标定 release、patch size、stride、噪声、增强、训练数量或 checkpoint 路径后，都应重新运行 `01_检查V3Clean.py`。只修改训练块大小、采样数量或场景增强，不需要重新生成标定 release。更换芯片或标定内容时，必须先在 `calibration_workflow` 创建新的完整 release，不能只替换一个 NPY 文件。

如果现在只想学习原理，依次阅读第 1、2、3、4、7、8、12 至 18、22 和 23 节。第 24 至 28 节专门讲设置、代码位置和排错。

## 1. 研究任务：从一张图恢复 121 张图

普通灰度相机在每个像素只记录一个数字。高光谱图像在每个像素记录一条光谱曲线，本项目共有 121 个波长点：

$$
400,405,410,\ldots,1000\ \mathrm{nm}.
$$

因此真值高光谱场景可以写成

$$
X\in\mathbb{R}^{121\times H\times W}.
$$

但芯片一次曝光只得到

$$
Y\in\mathbb{R}^{1\times H\times W}.
$$

网络要利用每个像素已经标定的响应

$$
\Phi_{\mathrm{cal}}\in\mathbb{R}^{121\times H\times W}
$$

恢复

$$
\widehat X\in\mathbb{R}^{121\times H\times W}.
$$

这是一个欠定逆问题：一个测量值不能仅靠代数唯一决定 121 个未知数。可行的恢复依赖三类信息：已知成像物理、场景空间结构、真实材料光谱在波长方向上的规律。

## 2. 用三个波段先理解前向成像

假设暂时只有三个波段。某个像素的真实光谱为

$$
X=(0.2,0.5,0.8),
$$

该像素的标定响应为

$$
\Phi=(0.9,0.4,0.1).
$$

忽略统一尺度时，相机测量为

$$
Y=0.9\times0.2+0.4\times0.5+0.1\times0.8=0.46.
$$

相机保存的是 `0.46`，不是三项分别保存。网络知道 `0.46` 和该像素的响应 `(0.9,0.4,0.1)`，再结合大量场景先验估计原来的三个数。本项目只是把三个波段扩展为 121 个波段。

## 3. K16、1px 和 4×4 周期分别是什么

### 3.1 K16

K16 表示一个物理周期内有 16 种滤片响应。它不表示输出只有 16 个波段；输出仍然是 121 波段。

### 3.2 1px

1px 表示每个滤片位置对应一个探测器像素。当前协议不是旧的一个滤片覆盖 $2\times2$ 探测器像元。

### 3.3 4×4 周期

16 个滤片位置排成 $4\times4$：

$$
\text{phase}(i,j)=4(i\bmod4)+(j\bmod4).
$$

这个相位编号描述几何位置。它不代表制造后的真实响应在所有周期中完全相同。

## 4. 固定 512×512 芯片和完整标定矩阵

本实验只有一块固定芯片：

$$
H_{\mathrm{chip}}=W_{\mathrm{chip}}=512.
$$

完整标定响应为

$$
\Phi_{\mathrm{cal}}^{\mathrm{full}}
\in\mathbb{R}^{121\times512\times512}.
$$

标定完成后，训练期间它保持不变：不每轮重生成、不对响应翻转、不做响应强度增强，也不为每个样本制造新芯片。

“固定”指同一份 release 不变，不代表空间上每个位置相同。真实制造中，即使两个像素属于同一个 K16 相位，它们仍可能因厚度误差、材料差异、工艺不均匀、探测器增益和标定噪声而得到略有不同的曲线。网络因此读取完整逐像素响应，而不是只读取 16 条理想模板。

## 5. V3 Clean 与 calibration_workflow 的关系

两个工作流各管一件事：

```text
calibration_workflow
  负责产生和检查固定标定 release
             |
             v  只读加载
decoder_workflow_v3_clean
  负责场景分块、成像模拟、训练、验证和推理
```

当前 release 位于：

```text
G:\dadian\01_工作流\calibration_workflow\03_输出\release_512x512
```

V3 Clean 只读加载它。修改芯片尺寸、响应内容、坏点或标定不确定度时必须创建新 release；只修改训练块大小、步长、每轮样本数或场景增强时不需要重新标定。

## 6. 当前输入、输出和 B 的正确含义

送入网络的 batch 形状为

$$
Y\in\mathbb{R}^{B\times1\times H\times W},
$$

$$
\Phi_{\mathrm{cal}}\in\mathbb{R}^{B\times121\times H\times W},
$$

$$
\widehat X\in\mathbb{R}^{B\times121\times H\times W}.
$$

$B$ 只是 micro-batch 中的样本数量。例如 `micro_batch_size=1` 时 $B=1$。它从来不表示芯片数量或传感器位置数量。磁盘上的固定标定矩阵没有 batch 维，裁剪后由 DataLoader 组合成 batch 才出现 $B$。

默认训练块为 $H=W=128$，因此单样本形状是：

```text
target              [121,128,128]
calibrated_response [121,128,128]
measurement         [1,128,128]
```

## 7. 前向算子 A_Phi

### 7.1 连续形式

真实物理过程可以理解为对波长积分：

$$
Y(i,j)=\int
\Phi(i,j,\lambda)X(i,j,\lambda)\,\mathrm d\lambda+n(i,j).
$$

### 7.2 当前离散形式

121 个波长以 5 nm 间隔采样。当前代码中的离散前向算子为

$$
A_\Phi(X)_{b,1,i,j}
=s\sum_{\lambda=1}^{121}
\Phi_{b,\lambda,i,j}X_{b,\lambda,i,j},
$$

其中

$$
s=\frac{X_{\mathrm{ref}}\Phi_{\mathrm{ref}}\Delta\lambda}{Y_{\mathrm{ref}}}.
$$

当前协议的 $\Delta\lambda=5\ \mathrm{nm}$。尺度统一保存在 `ProtocolConfig` 中，不能只在数据或损失的一边随意乘除。

### 7.3 它与 CASSI 的区别

本系统没有色散方向上的波段移位，也没有编码孔径卷积。每个空间像素只对本像素的 121 波段做加权积分。模型可以借鉴 CASSI 文献中的展开思想，但数据步必须使用这里的 $A_\Phi$。

## 8. 伴随算子 A_Phi^T

前向算子把 121 个数压成一个数；伴随算子把一个测量残差按响应权重送回 121 个波段：

$$
A_\Phi^{\mathsf T}(R)_{b,\lambda,i,j}
=sR_{b,1,i,j}\Phi_{b,\lambda,i,j}.
$$

它不是逆算子。若测量残差为正，响应较大的波段收到更大的修正；响应接近零的波段收到的直接物理信息较少。伴随正确性的基本检查是内积关系：

$$
\langle A_\Phi(X),R\rangle
=
\langle X,A_\Phi^{\mathsf T}(R)\rangle.
$$

## 9. 物理初值、测量残差和数据一致性

### 9.1 最小范数物理初值

当前代码的算子尺度为

$$
s=
\frac{X_{\mathrm{ref}}\Phi_{\mathrm{ref}}\Delta\lambda}
{Y_{\mathrm{ref}}}.
$$

`physical_initial()` 逐像素计算

$$
X_0=
\frac{
Y\odot\Phi_{\mathrm{cal}}
}{
s\max\left(
\sum_{\lambda=1}^{121}\Phi_{\mathrm{cal},\lambda}^{2},
10^{-12}
\right)
}.
$$

代码先对响应平方和执行 `clamp_min(1e-12)`，不是在整个分母末尾普通地加一个 $\varepsilon$。这个下限只用于避免除零，不是可训练参数。$X_0$ 只是满足当前测量的一种低范数分配，不是真值。

### 9.2 测量残差

给定当前估计 $X_t$，重新成像得到 $A_\Phi(X_t)$。它与真实测量的差为

$$
r_t=A_\Phi(X_t)-Y.
$$

### 9.3 数据一致性

最直观的数据更新为

$$
X_{t+1}^{\mathrm{data}}
=X_t-\eta_tA_\Phi^{\mathsf T}(r_t).
$$

学习先验可以修纹理和光谱，但输出仍应重新投影回正确测量附近。这就是“物理数据步 + 学习先验”交替出现的原因。

## 10. 什么是深度展开

传统优化算法会多次执行“按物理公式更新，再施加先验”。深度展开把有限次迭代写成可训练网络阶段：

$$
X_t^{\mathrm{data}}=\mathcal D_t(X_{t-1},Y,\Phi),
$$

$$
X_t=\mathcal P_{\theta_t}(X_t^{\mathrm{data}}).
$$

$\mathcal D_t$ 是物理数据步，$\mathcal P_{\theta_t}$ 是卷积或 Transformer 先验。这样做比完全黑箱网络更容易说明每个阶段为什么存在，但仍不能保证每个内部特征都有直接物理意义。

## 11. 阅读网络前的共同模块

### 11.1 卷积

卷积用局部邻域提取边缘、纹理和空间结构。`1x1` 卷积常用于改变通道数或混合通道，`3x3` 卷积同时看邻近像素。

### 11.2 残差块

残差块学习修正量：

$$
F_{\mathrm{out}}=F_{\mathrm{in}}+R_\theta(F_{\mathrm{in}}).
$$

它让网络保留已有信息，只学习需要补充的部分。

### 11.3 U-Net 与跳跃连接

编码器逐级降低分辨率、扩大观察范围；解码器恢复分辨率；同尺度跳跃连接把高分辨率细节直接送到解码端。

### 11.4 注意力

注意力根据内容计算信息之间的权重。必须看清矩阵轴：有的沿空间窗口，有的沿内部特征通道，只有 DAUHST-SA-121 的额外适配器明确对应 $121\times121$ 波长关系。

### 11.5 FiLM

FiLM 用条件产生缩放和偏置：

$$
F'=F\odot(1+\tanh S)+D.
$$

Pixel-Calibrated 用每个像素的标定响应产生 $S,D$，调制网络特征，不改写标定文件。

### 11.6 Transformer

Transformer 用 query、key、value 建立远距离关系。当前不同模型的注意力对象不同，不能把所有 Transformer 都画成相同模块。

### 11.7 跨阶段记忆

记忆是前一阶段产生的隐藏特征。它帮助后续阶段利用已经提取的信息，但不是额外测量，也不是另一块芯片。

## 12. 一个训练样本怎样产生

每个训练样本独立选择：

- 场景编号 $s$；
- 场景左上角 $(u,v)$；
- 固定芯片响应左上角 $(i,j)$。

场景坐标与芯片坐标独立：

$$
(u,v)\perp(i,j).
$$

完整流程是

$$
X_p=\operatorname{Crop}(X^{(s)},u,v,P),
$$

$$
\widetilde X_p=\operatorname{Augment}_{\mathrm{scene}}(X_p),
$$

$$
\Phi_p=\operatorname{Crop}(\Phi_{\mathrm{cal}}^{\mathrm{full}},i,j,P),
$$

$$
Y_p=A_{\Phi_p}(\widetilde X_p)+\varepsilon_p.
$$

网络输入为 $(Y_p,\Phi_p)$，监督目标为 $\widetilde X_p$。默认 $P=128$。

## 13. 为什么场景坐标和芯片坐标独立

场景图像中的左上角没有物理理由必须落在芯片左上角。若固定一一对应，网络可能学到伪相关，例如某种响应总与天空或某类材料同时出现。

独立组合后，同一场景 patch 可以与许多芯片区域组合，同一芯片区域也会看到许多不同内容。这样训练的是“给定当前测量和当前标定响应怎样恢复场景”，而不是记住位置与物体类别。

## 14. 固定芯片的 128×128 分块采样

完整芯片是 $512\times512$，默认训练块是 $128\times128$，响应候选步长为 64。覆盖候选起点为

$$
0,64,128,192,256,320,384.
$$

因此规则网格共有

$$
7\times7=49
$$

个重叠区域。当前训练采样在覆盖网格和连续随机位置之间混合，既保证全芯片反复被看到，又不会只记住 49 个固定边界。

改变 `patch_size`、`sensor_stride` 或 `patches_per_epoch` 不会改变芯片本身，也不需要重新生成标定 release。

## 15. 物理一致的场景增强

增强只作用于场景。正确顺序是

$$
X_p\longrightarrow\widetilde X_p
\longrightarrow A_{\Phi_p}(\widetilde X_p)
\longrightarrow Y_p.
$$

不能先生成 $Y_p$ 再只翻转 target，也不能把 $\Phi_p$ 与场景一起翻转。那样会破坏测量、响应和真值之间的物理对应。

### 15.1 默认启用

- 水平翻转，概率 0.5。
- 垂直翻转，概率 0.5；若场景有严格上下方向，可关闭。
- 全波段统一强度缩放：

$$
\widetilde X_{p,\lambda}=aX_{p,\lambda},
\qquad a\sim\mathcal U(0.9,1.1).
$$

### 15.2 默认关闭

- 转置：会交换水平和垂直方向。
- 平滑照明曲线扰动：只有具备真实光源依据时再启用。
- 独立逐波段光谱扰动：代码会直接拒绝。

## 16. 为什么禁止独立逐波段扰动

若每个波段独立乘不同随机数，

$$
\widetilde X_\lambda=a_\lambda X_\lambda,
$$

材料的相对光谱形状会被随意改写，可能产生自然界中不存在的吸收峰。第一版正式实验因此禁止逐波段独立倍率、独立噪声、乱序、删波段和随机改变波长间隔。

若以后模拟照明变化，只允许使用正值、平滑、幅度受限且有物理依据的 $g(\lambda)$：

$$
\widetilde X_\lambda=g(\lambda)X_\lambda.
$$

## 17. 测量噪声怎样加入

先计算干净测量：

$$
Y_{\mathrm{clean}}=A_\Phi(\widetilde X).
$$

再加入信号相关的光子噪声和读出噪声：

$$
Y=Y_{\mathrm{clean}}+\varepsilon_{\mathrm{shot}}+\varepsilon_{\mathrm{read}}.
$$

当前协议轮换无噪声、$N_{\mathrm{reference}}=40000$ 和 $10000$ 三种级别，读出噪声默认 5 electrons。光子噪声依据当前 measurement 强度产生，不直接在高光谱真值上随意加噪。

## 18. 十二个最新 Full 模型

| 模型名 | 最核心的区别 |
|---|---|
| `dauhst_cal_full` | 9 阶段 HQS + 三尺度 Half-Shuffle Transformer |
| `rdluf_cal_full` | 9 阶段受限退化学习 + MixS2 + 阶段记忆 |
| `maun_cal_full` | 19 阶段 FISTA 动量 + CSFormer 记忆 |
| `herosnet_cal_full` | 8 阶段动态步长 + 历史融合 + 共享恢复 |
| `cpg_rdluf_cal_full` | RDLUF + 局部 K16 相位图 + 不确定度约束 |
| `lade_dun_cal_full` | 潜扩散先验 + 9 阶段 Trident 展开 |
| `srnet_cal_full` | 双输入多尺度光谱注意力 U-Net |
| `specat_cal_full` | 累计空间、光谱和响应条件注意力 |
| `residual_unet_cal_full` | 无注意力的完整四级纯卷积基线 |
| `pixel_calibrated_full` | Residual U-Net + 九处逐像素 FiLM |
| `dauhst_sa_latent_full` | DAUHST + 每阶段 64 潜通道注意力 |
| `dauhst_sa_121_full` | DAUHST + 每阶段显式 $121\times121$ 波长注意力 |

### 18.1 模型文档版本说明

| 版本 | 用途 | 是否作为当前依据 |
|---|---|---|
| [旧 Full 冻结版](02_文档/十二模型完整讲解_Full冻结版_20260804.md) | 保存 2026-08-04 的初始讲解和旧图 | 否，仅作历史证据 |
| [逐代码审校版](02_文档/十二模型逐代码完整讲解_审校版_20260804.md) | 保存第一次 `forward()` 审校和旧图勘误 | 否，作为历史审校证据 |
| [逐代码教材版](02_文档/十二模型逐代码教材版_20260804/00_阅读顺序与公共基础.md) | 保存第一次拆分成独立章节和三层图的教材 | 否，作为历史教材证据 |
| 2026-08-05 深入版 | 保存建立参数流讲解时的日期版本 | 否，作为历史教材证据 |
| [逐代码教材当前版](02_文档/十二模型逐代码教材_当前版/00_阅读顺序与公共基础.md) | 持续修订的逐参数、逐公式、逐张量讲解和四层图 | 是，当前默认教学入口 |
| `01_代码/decoder_v3/models` 当前冻结源码 | 判断模块、计算顺序和张量关系 | 是，最终技术依据 |

旧图中存在已经确认的错误，不能脱离审校文字单独引用。第一次学习先读教材版，需要追溯第一次勘误时再读审校版；发生冲突时，以当前冻结源码为最终依据。

这次文档和图片升级没有修改模型源码、参数、计算顺序或 checkpoint 合同。完整性检查通过只证明结构和数值接口没有因整理而损坏，不证明模型已经收敛，也不证明任何科研结论成立。

## 19. 统一损失为什么不只用 RMSE

当前方案 B 有七项公共损失。先定义 Charbonnier：

$$
\rho(E)
=
\frac{1}{N}\sum_i\sqrt{E_i^2+10^{-6}}.
$$

每一项先计算原始值，再除以固定 loss bank 的参考值：

$$
\widetilde{\mathcal L}_k
=
\frac{\mathcal L_k^{\mathrm{raw}}}{r_k+10^{-8}}.
$$

参考值不是模型参数，其生成规则为：

$$
r_k
=
\max\left(
Q_{0.50,k},
0.1Q_{0.90,k},
10^{-8}
\right).
$$

因此当前总式是：

$$
\begin{aligned}
\mathcal L_{\mathrm{core}}
={}&0.40\widetilde{\mathcal L}_{\mathrm{amplitude}}
+0.20\widetilde{\mathcal L}_{\mathrm{shape}}
+0.15\widetilde{\mathcal L}_{\mathrm{measurement}}\\
&+0.10\widetilde{\mathcal L}_{\mathrm{spectral\ gradient}}
+0.05\widetilde{\mathcal L}_{\mathrm{spatial\ gradient}}
+0.05\widetilde{\mathcal L}_{\mathrm{dark}}
+0.05\widetilde{\mathcal L}_{\mathrm{phase}}.
\end{aligned}
$$

### 19.1 amplitude

$$
\mathcal L_{\mathrm{amplitude}}^{\mathrm{raw}}
=\rho(\widehat X-X).
$$

它是平滑绝对误差，不是 RMSE。

### 19.2 shape

真值光谱均方根能量不低于 $0.01$ 的像素才进入 shape：

$$
m_{b,h,w}
=
\mathbf 1\left[
\sqrt{\frac{1}{121}\sum_\lambda X_{b,\lambda,h,w}^{2}}
\ge0.01
\right].
$$

$$
\mathcal L_{\mathrm{shape}}^{\mathrm{raw}}
=
\operatorname{mean}_{m=1}
\left[
1-
\frac{\widehat X\cdot X}
{\max(\|\widehat X\|_2\|X\|_2,10^{-8})}
\right].
$$

### 19.3 measurement

把预测重新送入同一固定响应：

$$
\mathcal L_{\mathrm{measurement}}^{\mathrm{raw}}
=\rho\!\left(A_\Phi(\widehat X)-Y\right).
$$

### 19.4 spectral gradient 与 spatial gradient

$$
\mathcal L_{\mathrm{spectral\ gradient}}^{\mathrm{raw}}
=
\rho(\Delta_\lambda\widehat X-\Delta_\lambda X),
$$

$$
\mathcal L_{\mathrm{spatial\ gradient}}^{\mathrm{raw}}
=
\frac{1}{2}
\left[
\rho(\Delta_x\widehat X-\Delta_xX)
+
\rho(\Delta_y\widehat X-\Delta_yX)
\right].
$$

### 19.5 dark

先计算真值像素的光谱均方根能量，并对每个样本单独取第 25 百分位：

$$
e_{b,h,w}
=
\sqrt{
\frac{1}{121}
\sum_{\lambda=1}^{121}
X_{b,\lambda,h,w}^{2}
},
\qquad
\tau_b=Q_{0.25}\left(\{e_{b,h,w}\}_{h,w}\right).
$$

$$
d_{b,h,w}=\mathbf 1[e_{b,h,w}\le\tau_b],
$$

$$
\mathcal L_{\mathrm{dark}}^{\mathrm{raw}}
=
\rho\left((\widehat X-X)\big|_{d=1}\right).
$$

### 19.6 phase

令 $\mu_{b,\lambda,r,c}$ 是误差在 $h\equiv r\pmod4$、$w\equiv c\pmod4$ 位置的空间均值，则：

$$
\mathcal L_{\mathrm{phase}}^{\mathrm{raw}}
=
\operatorname{mean}_{b,\lambda,r,c}
\left|
\mu_{b,\lambda,r,c}
-
\frac{1}{16}\sum_{r,c}\mu_{b,\lambda,r,c}
\right|.
$$

不同波段不会在取绝对值之前互相抵消。

### 19.7 三种模型专用附加损失

HerosNet 读取 Python 下标 5、6，也就是第 6、7 阶段输出：

$$
\mathcal L_{\mathrm{Heros,aux}}
=
0.5\frac{\rho(X_6-X)}{r_{\mathrm{amplitude}}}
+0.5\frac{\rho(X_7-X)}{r_{\mathrm{amplitude}}}.
$$

LADE-DUN 只在 reconstruction 阶段增加 RMS-normalized latent alignment；真值 latent 在进入该式前已经 `detach()`：

$$
\mathcal L_{\mathrm{latent}}
=
\frac{
\rho\left(
\operatorname{RMSNorm}(Z_{\mathrm{pred}})
-
\operatorname{RMSNorm}(Z_{\mathrm{truth}})
\right)
}{r_{\mathrm{latent}}}.
$$

CPG-RDLUF 读取九阶段平均的受限响应修正规则项：

$$
\mathcal L_{\mathrm{CPG}}
=
0.01\mathcal R_{\mathrm{correction}}.
$$

七项损失的张量形状、当前参考值、三个附加项和数值例子见 [损失与评估指标完整讲解](02_文档/十二模型逐代码教材_当前版/00B_损失与评估指标完整讲解.md)。

## 20. 指标和综合排名怎样看

当前正式实现包括：

- RMSE：整体幅值误差，越低越好。
- SAM：有效像素的平均光谱角，单位为度，越低越好。
- dark RMSE：暗区误差。
- highest-error quartile RMSE：最差四分之一像素误差。
- spectral/spatial gradient RMSE：光谱和空间差分误差。
- stabilized MRAE、phase absolute error 和 measurement residual：诊断误差。
- period energy：错误在 K16 周期频率上的绝对能量和比例。

只有 RMSE、SAM、dark RMSE 和 period absolute energy 进入排名。对单个噪声档 $n$，每项先除以同一批案例的物理初值指标：

$$
J_n
=0.50\frac{\overline{\mathrm{RMSE}}_n}{\overline{\mathrm{RMSE}}_{0,n}}
+0.20\frac{\overline{\mathrm{SAM}}_n}{\overline{\mathrm{SAM}}_{0,n}}
+0.15\frac{\overline{\mathrm{RMSE}}_{\mathrm{dark},n}}{\overline{\mathrm{RMSE}}_{\mathrm{dark},0,n}}
+0.15\frac{\overline E_{\mathrm{period},n}}{\overline E_{\mathrm{period},0,n}}.
$$

最终顶层分数不是把三个噪声档混在一起只算一次：

$$
J_{\mathrm{final}}
=
\frac{J_{\mathrm{no\ noise}}+J_{40000}+J_{10000}}{3}.
$$

完整公式、掩膜、单位、JSON 字段和“是否参与排名”见 [损失与评估指标完整讲解](02_文档/十二模型逐代码教材_当前版/00B_损失与评估指标完整讲解.md)。

PSNR 和 SSIM 是常见图像指标：PSNR 依赖明确峰值，SSIM 更偏空间结构。当前 `objectives.py` 没有把它们注册为正式排名指标，因此 README 只解释概念，不伪装成当前已经输出的结果。

## 21. 数据划分与公平实验

数据只按场景划分：

- 训练：162 个场景。
- 验证：20 个场景。
- 测试：20 个场景。

同一块固定芯片响应同时服务训练、验证和测试；不能再按芯片位置划分数据集。验证和测试关闭随机增强，并保存确定的场景位置、芯片位置、噪声级别和种子，使结果可重复。

场景划分的目的，是避免同一场景的不同 patch 同时进入训练和测试。芯片响应不是监督答案，不需要人为切成互斥的 train/validation/test 芯片区域。

## 22. 训练、checkpoint 和独立测试

### 22.1 默认训练量

默认配置为 100 epochs、每个 epoch 2048 个 patch、micro-batch size 1、三个随机种子。它们都是实验参数，不是芯片参数。

### 22.2 checkpoint 验证

训练过程中使用固定 checkpoint bank 选择保存点。固定验证输入用于保证不同 epoch 的比较不被随机位置或随机噪声干扰。

项目中常见的文件用途不同：

- `checkpoint.pt` 是训练存档，包含模型、优化器、学习率调度器、epoch、随机数状态和历史，用于中断后继续训练。
- `best.pt` 是固定验证指标最优时的模型，用于正式评估和真实 measurement 推理。
- LADE-DUN 还有第一阶段潜扩散预训练存档，因为它比其他模型多一段预训练。

小白源码版把“源码追溯哈希”和“恢复合同”分开。旧断点只有登记在 `旧断点兼容清单_20260804.json` 中，并且模型结构、实验设置、物理协议、标定 release 和损失 bank 全部一致时才允许续训；代码不会使用 `strict=False` 跳过错误参数。

### 22.3 正式选择和独立测试

正式选择集与 checkpoint 子集分开；独立测试场景不能参与参数、模型或阈值选择。验证集领先不等于独立测试已经获胜。

### 22.4 检查通过不等于收敛

结构检查只说明模型能前向、反向并符合冻结合同。损失下降、正式验证稳定、多个种子一致和独立测试通过，才是更接近实验结论的证据。

## 23. 从 128×128 训练到 512×512 整片推理

整片测量和响应分别为

$$
Y_{\mathrm{full}}\in\mathbb{R}^{1\times1\times512\times512},
$$

$$
\Phi_{\mathrm{full}}\in\mathbb{R}^{1\times121\times512\times512}.
$$

推理使用 block size 128、stride 64。每个测量块必须与同坐标响应块一起送入模型。重叠区域使用二维 Hann 权重：

$$
\widehat X(i,j,\lambda)=
\frac{\sum_k w_k(i,j)\widehat X_k(i,j,\lambda)}
{\sum_k w_k(i,j)}.
$$

权重和必须在整片范围严格大于零。滑窗函数内部仍保留 batch 维，因此它返回

$$
\widehat X_{\mathrm{full}}
\in\mathbb{R}^{1\times121\times512\times512}.
$$

`04_整片推理.py` 保存 `.npy` 文件前会取出唯一的 batch。最终磁盘文件的形状是

$$
\widehat X_{\mathrm{saved}}
\in\mathbb{R}^{121\times512\times512}.
$$

所以，在 Python 中读取保存结果后看到 `(121, 512, 512)` 是正确的，不是少了一维。

## 24. 00_实验设置.py 每项是什么

现在唯一需要经常修改的是根目录的 `00_实验设置.py`。它是带中文注释的 Python 设置脚本，不再同时维护 JSON 和命令行参数。

| 配置 | 默认值 | 含义 |
|---|---:|---|
| `EPOCHS` | 100 | 正式训练轮数 |
| `PATCH_SIZE` | 128 | 训练场景块和响应块边长 |
| `MICRO_BATCH_SIZE` | 1 | 一次送入 GPU 的样本数，即公式中的 $B$ |
| `PATCHES_PER_EPOCH` | 2048 | 每个 epoch 采样多少个组合 |
| `CHIP_HEIGHT/WIDTH` | 512 | 固定芯片完整尺寸 |
| `SENSOR_STRIDE` | 64 | 规则覆盖候选步长 |
| `CALIBRATION_RELEASE` | 当前 release | 固定标定目录 |
| `AUGMENTATION` | 字典 | 只作用于场景的增强 |
| `NOISE_LEVELS` | `None/40000/10000` | 训练测量噪声级别 |
| `CHECKPOINT_PATH` | `best.pt` 路径 | 评估和推理读取的模型权重 |
| `MEASUREMENT_PATH` | `.npy` 路径 | 真实整片 measurement |
| `INFERENCE_BLOCK_SIZE/STRIDE` | 128/64 | 整片滑窗参数 |

每次训练会把最终有效设置、配置哈希、设置脚本哈希和恢复合同写入结果目录。

## 25. 文件夹和代码从哪里看

```text
decoder_workflow_v3_clean
├─ README.md                         当前完整说明
├─ 00_实验设置.py                    唯一经常修改的参数入口
├─ 01_检查V3Clean.py                 标定、结构和数值等价检查
├─ 02_运行训练.py                    运行选定的一项训练
├─ 03_评估Best模型.py                严格评估 best.pt
├─ 04_整片推理.py                    重建 512x512 measurement
├─ 05_汇总正式结果.py                汇总 formal_main 结果
├─ 01_代码
│  └─ decoder_v3
│     ├─ protocol.py                 前向、伴随、初值和噪声
│     ├─ calibration.py              只读加载固定标定 release
│     ├─ data.py                     场景、响应、batch 和随机状态
│     ├─ experiment.py               设置、冻结资源和 DataLoader
│     ├─ checkpoint.py               严格保存和恢复 checkpoint
│     ├─ objectives.py               七项损失、指标和综合分数
│     ├─ training.py                 TensorBoard、训练循环和正式训练入口
│     ├─ lade_training.py            LADE-DUN 第一阶段预训练
│     ├─ evaluation.py               固定评估、best.pt 和结果汇总
│     ├─ inference.py                整片滑窗和重叠融合
│     └─ models                      12 个小白注释版模型源码
├─ 02_配置
│  ├─ model_reference.json           参数量与状态结构基线
│  ├─ 旧断点兼容清单_20260804.json
│  ├─ 重构前模型数值基线_20260804.json
│  ├─ 模型与讲解冻结清单_小白源码版_20260804.json
│  ├─ 模型与讲解冻结清单_逐代码审校版_20260804.json
│  ├─ 模型与讲解冻结清单_逐代码教材版_20260804.json
│  ├─ 模型与讲解冻结清单_逐代码教材深入版_20260805.json  历史版本证据
│  └─ 活动文档完整性规则.json                 当前教材的语义检查规则，不记录内容哈希
├─ 02_文档
│  ├─ 00_先看这里_文档总导航.md          文档很多时从这里开始
│  ├─ 十二模型逐代码教材_当前版          当前默认教学入口，含 15 份教材
│  ├─ 十二模型逐代码教材深入版_20260805  历史深入版证据，含 14 份教材
│  ├─ 十二模型逐代码教材版_20260804      历史教材证据，含 13 份教材
│  ├─ 十二模型完整讲解_Full冻结版_20260804.md       历史证据，日常不用读
│  ├─ 十二模型逐代码完整讲解_审校版_20260804.md      历史勘误证据，日常不用读
│  └─ 辅助工具                         候选网络图工具，普通用户不用读
└─ 03_资源
   ├─ 十二模型_Full冻结版_20260804       旧图，仅作历史证据
   ├─ 十二模型_逐代码审校版_20260804    第一次审校图，仅作历史审校证据
   ├─ 十二模型_逐代码教材版_20260804    历史 36 张 PNG 和 36 个可编辑 drawio
   ├─ 十二模型_逐代码教材深入版_20260805 历史 48 张 PNG 和 48 个可编辑 drawio
   └─ 十二模型_逐代码教材_当前版         当前 48 张 PNG 和 48 个可编辑 drawio
```

小白阅读内部代码的顺序是：先看 `protocol.py` 理解相机，再看 `data.py` 理解样本，再看 `experiment.py` 理解设置怎样变成 DataLoader，然后看 `objectives.py`、`training.py`、`evaluation.py`，最后进入 `models` 阅读具体网络。只有确实要改变成像物理时，才修改 `protocol.py`。

## 26. 常见手动修改示例

### 26.1 显存不足

优先保持 `MICRO_BATCH_SIZE=1`，再减小 `PATCH_SIZE`。改变 patch 大小不需要重新标定，但某些 U-Net 要求尺寸能被总下采样倍数整除。

### 26.2 想让每轮看到更多组合

增加 `PATCHES_PER_EPOCH`。这会增加每轮时间，但不改变固定芯片或数据集划分。

### 26.3 场景有明确上下方向

把 `AUGMENTATION` 中的 `vertical_flip` 改为 `False`，不要去翻转响应矩阵。

### 26.4 想扩大曝光范围

把统一强度缩放范围从 `[0.9,1.1]` 改为有实验依据的范围，例如 `[0.8,1.2]`。不要改成每波段独立倍率。

### 26.5 换成真实标定

在 `calibration_workflow` 创建新 release，保持文件合同、尺寸、dtype、单位、几何方向和 manifest 哈希完整，再修改 `00_实验设置.py` 中的 `CALIBRATION_RELEASE`。不能只替换 `phi_calibrated.npy` 而保留旧 manifest。

## 27. 可阅读检查脚本怎样看

`01_检查V3Clean.py` 依次检查：

1. 固定 release 的文件、形状、dtype 和哈希。
2. 模型源码、模型文档和图片是否与小白源码版冻结清单一致。
3. 12 个模型的参数量、状态项和状态结构哈希。
4. 使用固定响应块生成真实合同下的 measurement。
5. 12 个模型逐项前向和反向，并与重构前输出、损失和梯度哈希逐项比较。

脚本不会训练 100 轮，不会修改 checkpoint，也不会证明指标优秀。出现失败时，它会打印模型名、文件名、期望值和实际值。

## 28. 常见报错怎样理解

| 报错 | 常见原因 | 先检查什么 |
|---|---|---|
| 找不到标定 release | 路径变了或未生成 | `00_实验设置.py` 与 calibration 文件夹 |
| response 形状错误 | 不是 `[121,512,512]` | release 文件合同 |
| manifest 哈希不匹配 | 单独替换了文件 | 创建新 release，不要伪改 manifest |
| 场景尺寸小于 patch | patch 太大 | `patch_size` 与缓存场景尺寸 |
| 独立光谱扰动被拒绝 | 开启了禁止项 | 保持 `spectral_perturbation=False` |
| 模型源码哈希不同 | 模型文件被改动 | 冻结清单列出的具体文件 |
| 状态结构不同 | 参数名或尺寸发生变化 | 对应模型源码和 checkpoint 兼容性 |
| 输出出现 NaN/Inf | 数值不稳定或输入异常 | release、尺度、损失和模型名 |
| 整片存在未覆盖像素 | block/stride 不合法 | 满足 $0<\mathrm{stride}\leq\mathrm{block}\leq512$ |

## 29. 不能从结构检查直接推出什么

- 不能因为前向和反向通过，就说训练已经收敛。
- 不能因为参数量更大，就说模型更准确。
- 不能因为注意力矩阵可视化，就直接当作材料物理机理。
- 不能因为验证集领先，就宣布独立测试获胜。
- 不能因为 $A_\Phi(\widehat X)$ 接近 $Y$，就证明恢复结果唯一。
- 不能把内部受限响应修正写成重新测得的真实标定。
- 不能把原论文名称等同于当前项目的完整论文复现。

## 30. 当前版本明确不包含什么

- 不在训练期随机生成新芯片。
- 不每个 epoch 改变固定响应。
- 不对响应做翻转、转置或强度增强。
- 不按芯片位置划分 train/validation/test。
- 不使用旧的 V2、Cal-Lite 或四阶段小模型作为当前 Full 结构。
- 不使用 CASSI 色散移位作为当前前向算子。
- 不默认使用逐波段独立光谱扰动。
- 不把结构完整性检查当作科研结果。

## 31. 最后用一条公式记住整个流程

$$
(s,u,v,i,j)\sim\mathcal D,
$$

$$
X_p=\operatorname{Crop}(X^{(s)},u,v,P),
$$

$$
\widetilde X_p=\operatorname{Augment}_{\mathrm{physical}}(X_p),
$$

$$
\Phi_p=\operatorname{Crop}(\Phi_{\mathrm{cal}}^{\mathrm{full}},i,j,P),
$$

$$
Y_p=A_{\Phi_p}(\widetilde X_p)+\varepsilon_p,
$$

$$
\widehat X_p=f_\theta(Y_p,\Phi_p).
$$

改变的是场景内容、场景位置、芯片取块位置和测量噪声；固定不变的是制造并标定好的同一块芯片 release。
