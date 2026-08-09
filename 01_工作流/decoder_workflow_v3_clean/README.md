# V3 Clean：固定 512×512 芯片的 121 波段高光谱重建

> **不知道先读什么时，请打开 [V3 Clean 文档总导航](02_文档/00_先看这里_文档总导航.md)。** 总导航会按照“运行项目、学习物理、理解损失、学习模型和核对源码”告诉你下一步打开什么。

这份 README 面向第一次接触项目的人，从“相机拍到什么”一直讲到“怎样训练、验证和整片推理”。公共物理、参数身份、损失、正式指标和排名都直接写在本页；学习某个模型时，从第 18 节的模型表进入对应教材。

V3 Clean 只维护这一套当前教材和对应的技术图。代码通过项目版本号和实验版本号持续更新；图片、文字与实现发生冲突时，以当前 `01_代码/decoder_v3/models` 为依据。

## 0. 不知道从哪里开始时，只看这里

### 0.1 第一次运行的固定顺序

你不需要手敲命令。打开相应 Python 文件，在编辑器中点击“运行”即可：

```text
00_实验设置.py
→ 01_检查V3Clean.py
→ 02_运行训练.py
→ 03_评估Best模型.py
→ 04_整片推理.py
→ 05_汇总正式结果.py
```

`00`、`01`、`02` 是第一次训练的必经步骤。`03` 在已经得到 `best.pt` 后运行。`04` 和 `05` 是两条不同的后续路线，不需要每次训练都运行。

训练期间想看实时曲线时，运行可选入口 `06_查看TensorBoard.py`。它只读取日志，
不会暂停训练或修改 checkpoint，并会自动打开 `http://127.0.0.1:6006/`。

已经完成的实验结果请查看 [实验 1 完整结果分析](05_结果/0.1.0/exp001/实验结果分析README.md)。
该文档只分析 `exp001` 的 12 个模型、3 个种子和 36 组正式验证结果，并单独说明
下一步的 `exp002/maun_x_full`，不会把未完成的训练过程混入正式结论。实验 1
已经使用原远端 `best.pt` 正式补算 PSNR 和逐波段平均 SSIM。

需要查看实验 1 的 RGB、measurement、光谱曲线、四个代表波段和局部放大对比时，
运行可选入口 `05_结果/0.1.0/exp001/06_生成定性对比图.py`。相关代码和运行记录
都留在 `exp001` 内。它只读取 `exp001` 和旧 V3 正式验证
资源，提交一个短时单 GPU 推理任务，不训练模型，也不读取或修改 `exp002`。

TensorBoard 每 5 个优化器 step 更新训练总损失、七项损失、学习率、裁剪前梯度、
当前轮进度、总进度和预计剩余时间。每轮结束后增加耗时、速度、峰值显存、伪彩
真值、重建图和绝对误差图；第 1 轮先产生一次固定验证指标，之后每 5 轮更新
`J`、RMSE、SAM、暗区 RMSE 和 K16 周期误差。

### 0.2 每一步读什么、写什么

| 步骤 | 读取 | 写入 | CUDA | 最常见错误 |
|---|---|---|---|---|
| `00_实验设置.py` | 用户修改的路径、模型、种子和训练参数 | 不写结果 | 不需要 | 模型名不在 `MODEL_LIBRARY`，或路径写错 |
| `01_检查V3Clean.py` | ICVL 缓存、固定标定、当前模型 | 只在屏幕显示检查结果，不创建正式结果 | 需要；本机会自动切到 RTX 4090 环境 | CUDA PyTorch 不可用，或数据/标定缺失 |
| `02_运行训练.py` | 当前设置、训练集和固定验证集 | `last.pt`、`best.pt`、TensorBoard、`final_summary.json` | 需要 | 显存不足，或已有断点的模型参数形状不兼容 |
| `03_评估Best模型.py` | 三个种子的 `best.pt` 和独立测试集 | `test_summary.json`、`测试结果汇总.json`，包含 PSNR 和逐波段平均 SSIM | 需要 | 训练尚未产生某个种子的 `best.pt` |
| `04_整片推理.py` | 一个 `best.pt`、真实 measurement 和整片标定响应 | `[121,512,512]` 重建 NPY 和推理记录 | 需要 | measurement 路径或尺寸不正确 |
| `05_汇总正式结果.py` | 当前版本下已有的 `final_summary.json` | `正式结果汇总.json` | 不需要 | 当前实验还没有完整训练结果 |

训练 batch 在 `00_实验设置.py` 中直接查看：`MICRO_BATCH_SIZE` 是一次同时送入
GPU 的样本数，`EFFECTIVE_BATCH_SIZE` 是累计多少张样本的梯度后更新一次参数。
例如 `1` 和 `4` 表示四次各送一张，累计后更新；`4` 和 `4` 表示一次送四张并
立即更新。两者的有效 batch 相同，但后者通常更能发挥 GPU 并行能力，也更占显存。

### 0.3 第一次训练一个模型

1. 打开 `00_实验设置.py`，检查数据缓存、固定标定、模型名、三个种子和输出目录。
2. 运行 `01_检查V3Clean.py`。出现“V3 Clean 运行检查全部通过”后再继续。
3. 运行 `02_运行训练.py`。脚本会把三个种子自动分配到可见 GPU；单卡时自动顺序运行。
4. 三个种子全部完成后，运行 `05_汇总正式结果.py` 查看验证集均值和标准差。
5. 确认不再修改模型后，只运行一次 `03_评估Best模型.py`，得到三个种子的测试结果。

`last.pt` 保存模型、优化器、调度器、epoch 和随机状态，用于断点续训；`best.pt` 是固定验证表现最好的模型，用于评估和真实 measurement 推理。

### 0.4 本地与远端入口

本地 RTX 4090 直接运行根目录的编号脚本。`02_运行训练.py` 会在本机只有一张
GPU 时按顺序训练三个种子。

远端 Slurm 提交 `06_远端运行/train_array.sbatch`。它调用
`06_远端运行/remote_train.py`，再根据 `experiment_rows()` 把数组任务映射到
当前 `SELECTED_MODEL` 的三个种子。远端脚本是后续实验矩阵的正式入口，不是历史
备份，也不需要用户修改。

本地和远端最终都调用同一个 `decoder_v3.training.run_training()`，因此训练逻辑、
损失和结果目录完全一致。模型、种子或实验版本只在 `00_实验设置.py` 修改。

`exp003` 是独立的 MAUN-X 单变量消融，不会加入上面的三种子正式矩阵。它固定使用
`seed20260729`，包含：

- `maun_x_no_latent_attention`：只去掉新增潜空间光谱注意力，保留第 15–19 阶段辅助监督；
- `maun_x_no_late_supervision`：保留完整网络，只去掉第 15–19 阶段辅助监督。

远端专用入口为 `06_远端运行/train_ablation_array.sbatch`，它调用
`remote_ablation_train.py`，生成两个各占一张 GPU 的任务。该入口不会修改
`SELECTED_MODEL`、`ALL_SEEDS` 或 `exp002` 的已有 checkpoint。

`exp006` 是与 `exp005` 的5阶段、7阶段论文结构对照一一配对的项目新增候选。
它保持相同阶段数和训练协议，但把跨阶段记忆从上一阶段物理结果改为上一阶段去噪器
的 fine/middle/coarse 三尺度隐藏特征。先阅读
[MAUN-X去噪特征记忆说明](02_文档/01_MAUN-X去噪特征记忆_5阶段与7阶段.md)。
先运行 `07_检查去噪特征记忆模型.py` 检查两个新模型。只有 `exp005` 两个任务都
自然生成 `final_summary.json` 后，才可以运行 `08_运行去噪特征记忆对照.py`；
保护检查未通过时训练脚本不会占用GPU或创建exp006结果。

`exp007` 继续保留 `exp006` 的去噪器三尺度隐藏特征记忆，但完全删除学习型 FISTA
动量。它固定使用
`X_t=HQS(Z_{t-1},Y,Phi,alpha_t)`，让物理模块只负责数据一致性；历史信息只通过
`H_{t-1}` 进入去噪器。先阅读
[无动量5/7阶段说明](02_文档/02_MAUN-X去噪特征记忆无动量_5阶段与7阶段.md)，
再依次运行 `09_检查无动量去噪特征记忆模型.py` 和
`10_运行无动量去噪特征记忆对照.py`。新结果写入独立 `exp007`，不会读取或覆盖
`exp005/exp006` checkpoint。

### 0.5 已经有 best.pt 时

不需要重新训练。如果三个种子的 `best.pt` 都已存在，可以直接运行 `03_评估Best模型.py`。整片推理仍使用 `CHECKPOINT_PATH` 指定的一个种子权重。

### 0.6 哪些修改后要重新检查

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

1px 表示每个滤片位置对应一个探测器像素。当前物理设置不是旧的一个滤片覆盖 $2\times2$ 探测器像元。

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

当前物理设置的 $\Delta\lambda=5\ \mathrm{nm}$。尺度统一保存在 `ImagingConfig` 中，不能只在数据或损失的一边随意乘除。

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

当前物理设置轮换无噪声、$N_{\mathrm{reference}}=40000$ 和 $10000$ 三种级别，读出噪声默认 5 electrons。光子噪声依据当前 measurement 强度产生，不直接在高光谱真值上随意加噪。

## 18. V3 Clean 模型库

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

模型库由上表 12 个基础模型和当前高精度候选 `maun_x_full` 组成，共 13 个。`maun_x_full` 保留19阶段 MAUN 物理主干，将内部通道从40增加到48，在每阶段最低分辨率潜特征上加入零门控注意力，并对最后5个阶段增加辅助监督。当前实验只选择 `maun_x_full`，并不表示训练入口会同时运行整个模型库。

### 18.1 模型学习入口与共同阅读约定

README 负责公共物理、损失、指标和实验设置；每篇模型教材负责当前模型的真实 `__init__()`、`forward()`、模块、阶段、参数和图片。阅读时不需要打开参数词典或损失词典。

共同的五类量必须分开：物理输入（$Y$、$\Phi_{\mathrm{cal}}$）、运行时张量（$X_t$、残差和注意力）、网络动态预测量（例如 HyPaNet 的 $\alpha_t,\beta_t$）、直接训练参数（例如 `step_logit` 和 `temperature`）、固定常数或 buffer（例如波段数和扩散 schedule）。

共同源码阅读地图：`imaging_physics.py::forward_operator`、`imaging_physics.py::adjoint_operator`、`imaging_physics.py::physical_initial`、`imaging_physics.py::hqs_data_update`、`imaging_physics.py::bounded_step`、`training.py::total_loss`、`objectives.py::normalized_core_loss` 和 `evaluation.py::evaluate_bank`。

所有模型的 `forward()` 返回 `ReconstructionOutput`。其中 `cube` 是最终 `[B,121,H,W]` 重建；`stage_outputs` 保存源码明确返回的阶段结果，只有 `training.py::total_loss` 明确读取时才会产生中间监督；`diagnostics` 只保存阶段数、响应身份、注意力形状或其他诊断信息，不会自动成为训练目标。运行时的 `alpha_t`、`beta_t`、attention 矩阵和响应修正图属于张量，不等于 `state_dict` 中的持久参数。

模型教材的图片已经移动到对应模块文字之后；技术图以当前源码为依据，概念图只用于建立直觉。

### 18.2 模块索引
| 模块 | 白话名称 | 所属模型 | 身份判断 | Python 类 | 完整解释 |
|---|---|---|---|---|---|
| `HyPaNet` | 样本自适应超参数预测网络 | DAUHST-Cal-Full | 样本自适应超参数预测网络 | `dauhst.py::HyPaNet` | [01_DAUHST-Cal-Full.md：HyPaNet](02_文档/十二模型逐代码教材_当前版/01_DAUHST-Cal-Full.md) |
| `HQS` | 物理数据一致性更新 | DAUHST-Cal-Full | 物理数据一致性更新 | `imaging_physics.py::hqs_data_update` | [01_DAUHST-Cal-Full.md：HQS](02_文档/十二模型逐代码教材_当前版/01_DAUHST-Cal-Full.md) |
| `HSTPrior` | 三尺度重建先验 | DAUHST-Cal-Full | 三尺度重建先验 | `dauhst.py::HSTPrior` | [01_DAUHST-Cal-Full.md：HSTPrior](02_文档/十二模型逐代码教材_当前版/01_DAUHST-Cal-Full.md) |
| `HalfShuffleTransformerBlock` | 半混洗注意力块 | DAUHST-Cal-Full | 半混洗注意力块 | `dauhst.py::HalfShuffleTransformerBlock` | [01_DAUHST-Cal-Full.md：HalfShuffleTransformerBlock](02_文档/十二模型逐代码教材_当前版/01_DAUHST-Cal-Full.md) |
| `RDLGD` | 响应依赖的数据梯度模块 | RDLUF-Cal-Full | 响应依赖的数据梯度模块 | `rdluf.py::RDLGD` | [02_RDLUF-Cal-Full.md：RDLGD](02_文档/十二模型逐代码教材_当前版/02_RDLUF-Cal-Full.md) |
| `MixS2Block` | 空间与光谱混合块 | RDLUF-Cal-Full | 空间与光谱混合块 | `rdluf.py::MixS2Block` | [02_RDLUF-Cal-Full.md：MixS2Block](02_文档/十二模型逐代码教材_当前版/02_RDLUF-Cal-Full.md) |
| `MixS2StageInteraction` | 五尺度跨阶段交互 | RDLUF-Cal-Full | 五尺度跨阶段交互 | `rdluf.py::MixS2StageInteraction` | [02_RDLUF-Cal-Full.md：MixS2StageInteraction](02_文档/十二模型逐代码教材_当前版/02_RDLUF-Cal-Full.md) |
| `HyPaNet` | 样本自适应超参数预测网络 | MAUN-Cal-Full | 样本自适应超参数预测网络 | `maun.py::HyPaNet` | [03_MAUN-Cal-Full.md：HyPaNet](02_文档/十二模型逐代码教材_当前版/03_MAUN-Cal-Full.md) |
| `ChannelAttentionMomentum` | 学习式阶段动量 | MAUN-Cal-Full | 学习式阶段动量 | `maun.py::ChannelAttentionMomentum` | [03_MAUN-Cal-Full.md：ChannelAttentionMomentum](02_文档/十二模型逐代码教材_当前版/03_MAUN-Cal-Full.md) |
| `CSFormerPrior` | 三尺度跨阶段先验 | MAUN-Cal-Full | 三尺度跨阶段先验 | `maun.py::CSFormerPrior` | [03_MAUN-Cal-Full.md：CSFormerPrior](02_文档/十二模型逐代码教材_当前版/03_MAUN-Cal-Full.md) |
| `DGDM` | 动态梯度下降模块 | HerosNet-Cal-Full | 动态梯度下降模块 | `herosnet.py::DGDM` | [04_HerosNet-Cal-Full.md：DGDM](02_文档/十二模型逐代码教材_当前版/04_HerosNet-Cal-Full.md) |
| `RecoverySubnet` | 共享多尺度恢复子网 | HerosNet-Cal-Full | 共享多尺度恢复子网 | `herosnet.py::RecoverySubnet` | [04_HerosNet-Cal-Full.md：RecoverySubnet](02_文档/十二模型逐代码教材_当前版/04_HerosNet-Cal-Full.md) |
| `SupervisedAttentionModule` | 监督注意力输出模块 | HerosNet-Cal-Full | 监督注意力输出模块 | `herosnet.py::SupervisedAttentionModule` | [04_HerosNet-Cal-Full.md：SupervisedAttentionModule](02_文档/十二模型逐代码教材_当前版/04_HerosNet-Cal-Full.md) |
| `BoundedResponseCorrection` | 不确定度约束的阶段响应修正 | CPG-RDLUF-Cal-Full | 不确定度约束的阶段响应修正 | `cpg_rdluf.py::BoundedResponseCorrection` | [05_CPG-RDLUF-Cal-Full.md：BoundedResponseCorrection](02_文档/十二模型逐代码教材_当前版/05_CPG-RDLUF-Cal-Full.md) |
| `RDLGD` | 阶段内进一步响应估计和数据步 | CPG-RDLUF-Cal-Full | 阶段内进一步响应估计和数据步 | `cpg_rdluf.py::RDLGD` | [05_CPG-RDLUF-Cal-Full.md：RDLGD](02_文档/十二模型逐代码教材_当前版/05_CPG-RDLUF-Cal-Full.md) |
| `MixS2Block` | 空间与光谱混合块 | CPG-RDLUF-Cal-Full | 空间与光谱混合块 | `cpg_rdluf.py::MixS2Block` | [05_CPG-RDLUF-Cal-Full.md：MixS2Block](02_文档/十二模型逐代码教材_当前版/05_CPG-RDLUF-Cal-Full.md) |
| `MixS2StageInteraction` | 五尺度跨阶段交互 | CPG-RDLUF-Cal-Full | 五尺度跨阶段交互 | `cpg_rdluf.py::MixS2StageInteraction` | [05_CPG-RDLUF-Cal-Full.md：MixS2StageInteraction](02_文档/十二模型逐代码教材_当前版/05_CPG-RDLUF-Cal-Full.md) |
| `LocalPhaseGraph` | K16局部相位图 | CPG-RDLUF-Cal-Full | K16局部相位图 | `cpg_rdluf.py::LocalPhaseGraph` | [05_CPG-RDLUF-Cal-Full.md：LocalPhaseGraph](02_文档/十二模型逐代码教材_当前版/05_CPG-RDLUF-Cal-Full.md) |
| `LADETokenEncoder` | 潜变量token编码器 | LADE-DUN-Cal-Full | 潜变量token编码器 | `lade_dun.py::LADETokenEncoder` | [06_LADE-DUN-Cal-Full.md：LADETokenEncoder](02_文档/十二模型逐代码教材_当前版/06_LADE-DUN-Cal-Full.md) |
| `LatentDiffusionPrior` | 潜空间扩散先验 | LADE-DUN-Cal-Full | 潜空间扩散先验 | `lade_dun.py::LatentDiffusionPrior` | [06_LADE-DUN-Cal-Full.md：LatentDiffusionPrior](02_文档/十二模型逐代码教材_当前版/06_LADE-DUN-Cal-Full.md) |
| `LADEGCGAP` | 学习式数据更新器 | LADE-DUN-Cal-Full | 学习式数据更新器 | `lade_dun.py::LADEGCGAP` | [06_LADE-DUN-Cal-Full.md：LADEGCGAP](02_文档/十二模型逐代码教材_当前版/06_LADE-DUN-Cal-Full.md) |
| `TridentUNetPrior` | 五位置三叉先验与门控记忆 | LADE-DUN-Cal-Full | 五位置三叉先验与门控记忆 | `lade_dun.py::TridentUNetPrior` | [06_LADE-DUN-Cal-Full.md：TridentUNetPrior](02_文档/十二模型逐代码教材_当前版/06_LADE-DUN-Cal-Full.md) |
| `双输入编码器` | 测量流与响应流编码 | SRNet-Cal-Full | 测量流与响应流编码 | `srnet.py::FullSRNet` | [07_SRNet-Cal-Full.md：双输入编码器](02_文档/十二模型逐代码教材_当前版/07_SRNet-Cal-Full.md) |
| `SRNetSpectralAttention` | 活动光谱注意力 | SRNet-Cal-Full | 活动光谱注意力 | `srnet.py::SRNetSpectralAttention` | [07_SRNet-Cal-Full.md：SRNetSpectralAttention](02_文档/十二模型逐代码教材_当前版/07_SRNet-Cal-Full.md) |
| `物理残差基线` | 学习残差加物理初值 | SRNet-Cal-Full | 学习残差加物理初值 | `srnet.py::FullSRNet` | [07_SRNet-Cal-Full.md：物理残差基线](02_文档/十二模型逐代码教材_当前版/07_SRNet-Cal-Full.md) |
| `SPECATMaskAttention` | 响应条件mask生成器 | SPECAT-Cal-Full | 响应条件mask生成器 | `specat.py::SPECATMaskAttention` | [08_SPECAT-Cal-Full.md：SPECATMaskAttention](02_文档/十二模型逐代码教材_当前版/08_SPECAT-Cal-Full.md) |
| `WindowSpatialAttention` | 窗口空间注意力 | SPECAT-Cal-Full | 窗口空间注意力 | `specat.py::WindowSpatialAttention` | [08_SPECAT-Cal-Full.md：WindowSpatialAttention](02_文档/十二模型逐代码教材_当前版/08_SPECAT-Cal-Full.md) |
| `SPECATSpectralAttention` | 响应条件光谱注意力 | SPECAT-Cal-Full | 响应条件光谱注意力 | `specat.py::SPECATSpectralAttention` | [08_SPECAT-Cal-Full.md：SPECATSpectralAttention](02_文档/十二模型逐代码教材_当前版/08_SPECAT-Cal-Full.md) |
| `FullCAB` | 块内累计容器 | SPECAT-Cal-Full | 块内累计容器 | `specat.py::FullCAB` | [08_SPECAT-Cal-Full.md：FullCAB](02_文档/十二模型逐代码教材_当前版/08_SPECAT-Cal-Full.md) |
| `243通道输入` | 物理条件拼接入口 | Residual U-Net-Cal-Full | 物理条件拼接入口 | `residual_unet.py::FullResidualUNet` | [09_Residual-U-Net-Cal-Full.md：243通道输入](02_文档/十二模型逐代码教材_当前版/09_Residual-U-Net-Cal-Full.md) |
| `Down` | 下采样编码块 | Residual U-Net-Cal-Full | 下采样编码块 | `residual_unet.py::Down` | [09_Residual-U-Net-Cal-Full.md：Down](02_文档/十二模型逐代码教材_当前版/09_Residual-U-Net-Cal-Full.md) |
| `Up` | 投影插值拼接融合解码块 | Residual U-Net-Cal-Full | 投影插值拼接融合解码块 | `residual_unet.py::Up` | [09_Residual-U-Net-Cal-Full.md：Up](02_文档/十二模型逐代码教材_当前版/09_Residual-U-Net-Cal-Full.md) |
| `ResponsePyramid` | 响应条件金字塔 | Pixel-Calibrated-Full | 响应条件金字塔 | `pixel_calibrated.py::FullPixelCalibrated` | [10_Pixel-Calibrated-Full.md：ResponsePyramid](02_文档/十二模型逐代码教材_当前版/10_Pixel-Calibrated-Full.md) |
| `FiLM` | 逐像素逐通道特征调制 | Pixel-Calibrated-Full | 逐像素逐通道特征调制 | `pixel_calibrated.py::FullPixelCalibrated` | [10_Pixel-Calibrated-Full.md：FiLM](02_文档/十二模型逐代码教材_当前版/10_Pixel-Calibrated-Full.md) |
| `Up` | 像素标定解码融合 | Pixel-Calibrated-Full | 像素标定解码融合 | `pixel_calibrated.py::Up` | [10_Pixel-Calibrated-Full.md：Up](02_文档/十二模型逐代码教材_当前版/10_Pixel-Calibrated-Full.md) |
| `HyPaNet` | 样本自适应超参数预测网络 | DAUHST-SA-Latent-Full | 样本自适应超参数预测网络 | `dauhst_sa_latent.py::HyPaNet` | [11_DAUHST-SA-Latent-Full.md：HyPaNet](02_文档/十二模型逐代码教材_当前版/11_DAUHST-SA-Latent-Full.md) |
| `HSTPrior` | 三尺度重建先验 | DAUHST-SA-Latent-Full | 三尺度重建先验 | `dauhst_sa_latent.py::HSTPrior` | [11_DAUHST-SA-Latent-Full.md：HSTPrior](02_文档/十二模型逐代码教材_当前版/11_DAUHST-SA-Latent-Full.md) |
| `HSTWithAttention` | HST后追加注意力的组合先验 | DAUHST-SA-Latent-Full | HST后追加注意力的组合先验 | `dauhst_sa_latent.py::HSTWithAttention` | [11_DAUHST-SA-Latent-Full.md：HSTWithAttention](02_文档/十二模型逐代码教材_当前版/11_DAUHST-SA-Latent-Full.md) |
| `LatentAttentionPrior` | 64通道潜特征关系注意力 | DAUHST-SA-Latent-Full | 64通道潜特征关系注意力 | `dauhst_sa_latent.py::LatentAttentionPrior` | [11_DAUHST-SA-Latent-Full.md：LatentAttentionPrior](02_文档/十二模型逐代码教材_当前版/11_DAUHST-SA-Latent-Full.md) |
| `HyPaNet` | 样本自适应超参数预测网络 | DAUHST-SA-121-Full | 样本自适应超参数预测网络 | `dauhst_sa_121.py::HyPaNet` | [12_DAUHST-SA-121-Full.md：HyPaNet](02_文档/十二模型逐代码教材_当前版/12_DAUHST-SA-121-Full.md) |
| `HSTPrior` | 三尺度重建先验 | DAUHST-SA-121-Full | 三尺度重建先验 | `dauhst_sa_121.py::HSTPrior` | [12_DAUHST-SA-121-Full.md：HSTPrior](02_文档/十二模型逐代码教材_当前版/12_DAUHST-SA-121-Full.md) |
| `HSTWithAttention` | HST后追加直接波段注意力 | DAUHST-SA-121-Full | HST后追加直接波段注意力 | `dauhst_sa_121.py::HSTWithAttention` | [12_DAUHST-SA-121-Full.md：HSTWithAttention](02_文档/十二模型逐代码教材_当前版/12_DAUHST-SA-121-Full.md) |
| `Direct121AttentionPrior` | 直接121波段关系注意力 | DAUHST-SA-121-Full | 直接121波段关系注意力 | `dauhst_sa_121.py::Direct121AttentionPrior` | [12_DAUHST-SA-121-Full.md：Direct121AttentionPrior](02_文档/十二模型逐代码教材_当前版/12_DAUHST-SA-121-Full.md) |
## 19. 统一损失、正式指标和综合排名

### 19.1 先分清四个输入

训练损失读取四个核心张量：

| Python 名称 | 数学符号 | 形状 | 含义 |
|---|---|---|---|
| `prediction` | $\widehat X$ | `[B,121,H,W]` | 模型预测的高光谱立方体 |
| `target` | $X$ | `[B,121,H,W]` | 监督真值 |
| `measurement` | $Y$ | `[B,1,H,W]` | 芯片得到的单通道测量 |
| `calibrated_response` | $\Phi_{\mathrm{cal}}$ | `[B,121,H,W]` | 固定标定响应 |

$B$ 是 batch size，121 是物理波段数，$H,W$ 是训练块的空间尺寸。损失中的平均操作会同时跨 batch、波段和空间元素，除非公式明确写了掩膜或单独的维度。

### 19.2 Charbonnier 误差是什么

七项损失中有多项调用同一个平滑绝对误差：

$$
\rho(E)
=
\frac{1}{N}
\sum_{i=1}^{N}
\sqrt{E_i^2+\varepsilon_{\rho}^{2}},
\qquad
\varepsilon_{\rho}=10^{-3}.
$$

这里的 $N$ 是传入误差张量的元素个数。它与绝对误差接近，但在零点附近更平滑，因此反向传播不会遇到绝对值在零点不可导的问题。

人工小例子：若某个误差为 $0$，它对 Charbonnier 平均值的贡献不是严格零，而是 $10^{-3}$；若误差为 $0.1$，贡献约为 $0.100005$。这只是解释函数形状，不是训练后的损失值。

源码依据：`objectives.py::charbonnier`。

### 19.3 七项公共核心损失

V3 Clean 模型库中的 12 个基础模型、当前 MAUN-X 候选和两个 MAUN-X 单变量消融首先计算相同的七项公共损失。模型不同不意味着训练评价尺度可以随意不同。

#### 19.3.1 amplitude：总体幅值

$$
\mathcal L_{\mathrm{amplitude}}^{\mathrm{raw}}
=
\rho(\widehat X-X).
$$

它直接比较每个波段和每个像素的预测值。它类似平滑的平均绝对误差，不是 RMSE。RMSE 会平方误差，因此对少数大误差更加敏感。

源码依据：`objectives.py::raw_components`。

#### 19.3.2 shape：有效像素的光谱余弦形状

先计算真值像素的光谱均方根能量：

$$
e_{b,h,w}
=
\sqrt{
\frac{1}{121}
\sum_{\lambda=1}^{121}
X_{b,\lambda,h,w}^{2}
}.
$$

有效光谱像素掩膜为：

$$
m_{b,h,w}
=
\mathbf 1[e_{b,h,w}\ge 0.01].
$$

对每个有效像素计算余弦距离：

$$
d_{b,h,w}^{\mathrm{cos}}
=
1-
\frac{
\sum_{\lambda}
\widehat X_{b,\lambda,h,w}X_{b,\lambda,h,w}
}{
\max\left(
\|\widehat X_{b,:,h,w}\|_2
\|X_{b,:,h,w}\|_2,
10^{-8}
\right)
}.
$$

最后只在 $m=1$ 的像素上取平均：

$$
\mathcal L_{\mathrm{shape}}^{\mathrm{raw}}
=
\operatorname{mean}_{m=1}
d^{\mathrm{cos}}.
$$

过暗像素的向量长度接近零，光谱角会非常不稳定，所以代码依据真值能量屏蔽它们。若一个 batch 中没有任何有效像素，代码返回与计算图连接的零值，不会返回 NaN。

源码依据：`objectives.py::valid_spectral_mask`、`objectives.py::cosine_shape_loss`。

#### 19.3.3 measurement：重新送回同一相机

$$
\mathcal L_{\mathrm{measurement}}^{\mathrm{raw}}
=
\rho\left(
A_{\Phi_{\mathrm{cal}}}(\widehat X)-Y
\right).
$$

这一步把预测立方体通过同一份固定标定响应重新压成单通道 measurement。它比较的是重新成像结果和真实 measurement，不能用“把输出图直接转置”或“换一份随机响应”代替。

源码依据：`objectives.py::raw_components`、`imaging_physics.py::forward_operator`。

#### 19.3.4 spectral gradient：相邻波段差分

定义相邻波段差分：

$$
(\Delta_{\lambda}X)_{\lambda}
=
X_{\lambda+1}-X_{\lambda},
\qquad \lambda=1,\ldots,120.
$$

损失为：

$$
\mathcal L_{\mathrm{spectral\ gradient}}^{\mathrm{raw}}
=
\rho\left(
\Delta_{\lambda}\widehat X-
\Delta_{\lambda}X
\right).
$$

它约束相邻波段变化趋势，而不是直接重复 amplitude。输出差分形状是 `[B,120,H,W]`。

源码依据：`objectives.py::spectral_gradient_loss`。

#### 19.3.5 spatial gradient：水平和垂直差分

定义：

$$
\Delta_xX_{:,:,:,w}=X_{:,:,:,w+1}-X_{:,:,:,w},
$$

$$
\Delta_yX_{:,:,h,:}=X_{:,:,h+1,:}-X_{:,:,h,:}.
$$

代码分别计算两个方向，再等权平均：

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

水平方向张量形状为 `[B,121,H,W-1]`，垂直方向为 `[B,121,H-1,W]`。

源码依据：`objectives.py::spatial_gradient_loss`。

#### 19.3.6 dark：最低能量四分位区域

仍使用真值光谱能量 $e_{b,h,w}$。对每个 batch 样本独立计算空间像素的第 25 百分位：

$$
\tau_b
=
Q_{0.25}\left(
\{e_{b,h,w}\}_{h,w}
\right).
$$

暗区掩膜为：

$$
d_{b,h,w}
=
\mathbf 1[e_{b,h,w}\le \tau_b].
$$

然后把掩膜扩展到 121 个波段：

$$
\mathcal L_{\mathrm{dark}}^{\mathrm{raw}}
=
\rho\left(
(\widehat X-X)\big|_{d=1}
\right).
$$

这里的阈值由 `target` 计算，并在计算分位数前 `detach()`。掩膜不会通过分位数操作反向传播。

源码依据：`objectives.py::dark_region_loss`。

#### 19.3.7 phase：K16 的 $4\times4$ 物理相位误差

先定义逐元素误差：

$$
E=\widehat X-X.
$$

对 $4\times4$ 周期中的每个余数位置分别求空间平均：

$$
\mu_{b,\lambda,r,c}
=
\operatorname{mean}_{
h\equiv r\pmod 4,
w\equiv c\pmod 4
}
E_{b,\lambda,h,w},
$$

其中 $r,c\in\{0,1,2,3\}$，因此一共有 16 个物理相位。

每个波段先计算 16 相位均值的中心：

$$
\bar\mu_{b,\lambda}
=
\frac{1}{16}
\sum_{r=0}^{3}
\sum_{c=0}^{3}
\mu_{b,\lambda,r,c}.
$$

最终损失：

$$
\mathcal L_{\mathrm{phase}}^{\mathrm{raw}}
=
\operatorname{mean}_{b,\lambda,r,c}
\left|
\mu_{b,\lambda,r,c}-\bar\mu_{b,\lambda}
\right|.
$$

代码先逐波段统计，再取绝对值，所以不同波段的正负误差不能在求绝对值之前互相抵消。

源码依据：`objectives.py::per_band_phase_loss`。

### 19.4 损失参考值怎样得到

七项原始损失的天然量级不同。如果直接加权，相同权重不代表相近影响。代码先用固定 loss bank 生成每项参考值。

对第 $k$ 项损失，在固定样本上的中位数和第 90 百分位分别记为 $Q_{0.50,k}$、$Q_{0.90,k}$：

$$
r_k
=
\max\left(
Q_{0.50,k},
0.1Q_{0.90,k},
10^{-8}
\right).
$$

当前 `loss_references.json` 中的值为：

| 项目 | 损失参考值 $r_k$ |
|---|---:|
| amplitude | 0.06064079701900482 |
| shape | 0.08999280631542206 |
| measurement | 0.00374032324180007 |
| spectral gradient | 0.01804599165916443 |
| spatial gradient | 0.0422370508313179 |
| dark | 0.0565611869096756 |
| phase | 0.02631046250462532 |

这些是固定物理数据，不是模型参数，不在模型 `state_dict` 中，也不会被优化器更新。

源码依据：`objectives.py::normalized_core_loss`。数据依据：`02_配置/运行数据/损失参考值.json`。

### 19.5 方案 B 的准确总公式

归一化分项为：

$$
\widetilde{\mathcal L}_k
=
\frac{
\mathcal L_k^{\mathrm{raw}}
}{
r_k+10^{-8}
}.
$$

当前方案 B 为：

$$
\begin{aligned}
\mathcal L_{\mathrm{core}}
={}&
0.40\widetilde{\mathcal L}_{\mathrm{amplitude}}
+0.20\widetilde{\mathcal L}_{\mathrm{shape}}
+0.15\widetilde{\mathcal L}_{\mathrm{measurement}}\\
&+0.10\widetilde{\mathcal L}_{\mathrm{spectral\ gradient}}
+0.05\widetilde{\mathcal L}_{\mathrm{spatial\ gradient}}
+0.05\widetilde{\mathcal L}_{\mathrm{dark}}
+0.05\widetilde{\mathcal L}_{\mathrm{phase}}.
\end{aligned}
$$

源码依据：`objectives.py::normalized_core_loss`。

### 19.6 三种模型专用附加损失

其他九个模型的总损失就是 $\mathcal L_{\mathrm{core}}$。以下三个模型还会增加专用项。

#### 19.6.1 HerosNet 的第 6、7 阶段辅助监督

Python 下标 5、6 对应人类计数的第 6、7 个阶段：

$$
\mathcal L_{\mathrm{Heros,aux}}
=
0.5
\frac{\rho(X_6-X)}{r_{\mathrm{amplitude}}}
+
0.5
\frac{\rho(X_7-X)}{r_{\mathrm{amplitude}}}.
$$

$$
\mathcal L_{\mathrm{Heros,total}}
=
\mathcal L_{\mathrm{core}}
+
\mathcal L_{\mathrm{Heros,aux}}.
$$

源码依据：`training.py::total_loss`。

#### 19.6.2 LADE-DUN reconstruction 阶段的潜空间对齐

对 latent 的 batch 之外所有维度计算 detached RMS：

$$
s(Z)
=
\max\left(
\sqrt{\operatorname{mean}_{d\ne B}Z^2},
10^{-6}
\right),
$$

$$
\operatorname{RMSNorm}(Z)=\frac{Z}{s(Z)}.
$$

真值 latent 路径整体 `detach()`，因此潜空间对齐不会更新 truth encoder：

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

$$
\mathcal L_{\mathrm{LADE,total}}
=
\mathcal L_{\mathrm{core}}
+
\mathcal L_{\mathrm{latent}}.
$$

日志键 `lade_latent_alignment_gamma_1` 中的 `gamma_1` 是命名说明，不是当前模型里另一个统一可训练 $\gamma$。

源码依据：`training.py::_rms_normalize`、`training.py::total_loss`。

#### 19.6.3 CPG-RDLUF 的响应修正规则项

第 $t$ 阶段的 `BoundedResponseCorrection` 先从固定响应和 measurement 预测归一化修正：

$$
C_t
=
\tanh\left(
f_t([\Phi_{\mathrm{cal}},Y])
\right).
$$

令 $U_\Phi$ 为标定不确定度，`project_response()` 表示按固定响应边界投影，则该阶段真正采用的响应是：

$$
\Phi_t^{\mathrm{stage}}
=
\operatorname{project}\left(
\Phi_{\mathrm{cal}}+U_\Phi\odot C_t
\right).
$$

只有 $U_\Phi>0$ 的元素才进入规则项。代码先根据投影后的实际修正反算归一化修正量：

$$
Q_t
=
\frac{
\Phi_t^{\mathrm{stage}}-\Phi_{\mathrm{cal}}
}{U_\Phi+10^{-8}},
$$

$$
v=\mathbf 1[U_\Phi>0],
$$

$$
\mathcal R_t
=
\operatorname{mean}_{v=1}(Q_t^2).
$$

若当前样本没有任何有效不确定度元素，源码返回一个与计算图相连的零值，而不是除以空集合。九个阶段分别从同一固定 $\Phi_{\mathrm{cal}}$ 重新预测修正，不把上一阶段响应当作下一阶段起点。最终诊断字段 `correction_regularizer` 为：

$$
\texttt{correction\_regularizer}
=
\mathcal R_{\mathrm{correction}}
=
\frac{1}{9}\sum_{t=1}^{9}\mathcal R_t.
$$

$$
\mathcal L_{\mathrm{CPG,total}}
=
\mathcal L_{\mathrm{core}}
+0.01\mathcal R_{\mathrm{correction}}.
$$

$\mathcal R_{\mathrm{correction}}$ 不是七项公共损失之一，也不是把固定标定响应直接当作自由参数更新。训练代码读取上述诊断字段，再乘固定系数 $0.01$。

源码依据：`cpg_rdluf.py::BoundedResponseCorrection.forward`、`cpg_rdluf.py::FullCPGRDLUF.forward`、`training.py::total_loss`。

### 19.7 训练损失与评估指标不是一回事

训练损失需要可反向传播，并用于更新参数。评估指标在 `torch.no_grad()` 下计算，用于解释结果和正式排名。RMSE、SAM 等指标不会因为写入 JSON 就自动参与训练。

### 19.8 正式评估指标

#### 19.8.1 RMSE

$$
\mathrm{RMSE}
=
\sqrt{
\operatorname{mean}
(\widehat X-X)^2
}.
$$

越低越好。报告字段：`rmse`。

#### 19.8.2 SAM 和有效像素覆盖率

有效掩膜与 shape loss 相同。每个有效像素的角度为：

$$
\theta_{b,h,w}
=
\arccos\left[
\operatorname{clip}
\left(
\frac{\widehat X\cdot X}
{\max(\|\widehat X\|_2\|X\|_2,10^{-8})},
-1,1
\right)
\right]
\frac{180}{\pi}.
$$

$$
\mathrm{SAM}
=
\operatorname{mean}_{m=1}\theta.
$$

SAM 单位是度，越低越好。覆盖率为：

$$
\mathrm{coverage}
=
\operatorname{mean}(m).
$$

报告字段：`sam`、`sam_coverage`。

#### 19.8.3 dark RMSE

使用真值能量最低四分位掩膜：

$$
\mathrm{RMSE}_{\mathrm{dark}}
=
\sqrt{
\operatorname{mean}_{d=1}
(\widehat X-X)^2
}.
$$

报告字段：`rmse_dark`。它参与正式排名。

#### 19.8.4 highest-error quartile RMSE

先计算每个像素跨波段 RMSE：

$$
p_{b,h,w}
=
\sqrt{
\frac{1}{121}
\sum_{\lambda}
(\widehat X-X)^2
}.
$$

取每个样本第 75 百分位以上的像素，再对这些像素的全部波段计算 RMSE。报告字段：`rmse_highest_error`，只用于诊断，不参与 $J$。

#### 19.8.5 光谱和空间梯度 RMSE

$$
\mathrm{RMSE}_{\Delta\lambda}
=
\sqrt{
\operatorname{mean}
(\Delta_\lambda\widehat X-Delta_\lambda X)^2
},
$$

$$
\mathrm{RMSE}_{\mathrm{spatial}}
=
\sqrt{
\frac{1}{2}
\left[
\operatorname{mean}(\Delta_x\widehat X-\Delta_xX)^2
+
\operatorname{mean}(\Delta_y\widehat X-\Delta_yX)^2
\right]
}.
$$

报告字段：`spectral_gradient_rmse`、`spatial_gradient_rmse`。

#### 19.8.6 stabilized MRAE

$$
\mathrm{MRAE}_{\mathrm{stable}}
=
\operatorname{mean}
\frac{|\widehat X-X|}
{\max(|X|,10^{-3})}.
$$

它只用于诊断，不属于七项训练损失。报告字段：`mrae_stable`。

#### 19.8.7 phase absolute error

它复用第 3.7 节的 `per_band_phase_loss` 公式。报告字段：`phase_abs`。

#### 19.8.8 measurement residual

$$
\mathrm{measurement\ residual}
=
\sqrt{
\operatorname{mean}
\left(
A_{\Phi_{\mathrm{cal}}}(\widehat X)-Y
\right)^2
}.
$$

注意训练时 measurement 项用 Charbonnier，评估报告这里用 RMSE。报告字段：`measurement_residual`。

#### 19.8.9 K16 period absolute energy 和 ratio

对每个波段的误差做正交归一化二维 FFT：

$$
F_{b,\lambda}
=
\operatorname{FFT2}
(\widehat X-X),
$$

$$
P_{b,\lambda}=|F_{b,\lambda}|^2.
$$

令 $\mathcal M_4$ 表示代码中围绕 $4\times4$ 周期频率建立、排除直流项的频率掩膜，则：

$$
E_{\mathrm{period}}^{\mathrm{abs}}
=
\operatorname{mean}_{b,\lambda}
\sum_{(u,v)\in\mathcal M_4}
P_{b,\lambda,u,v},
$$

$$
E_{\mathrm{period}}^{\mathrm{ratio}}
=
\operatorname{mean}_{b,\lambda}
\frac{
\sum_{(u,v)\in\mathcal M_4}P_{b,\lambda,u,v}
}{
\max\left(
\sum_{u,v}P_{b,\lambda,u,v},
10^{-12}
\right)
}.
$$

绝对能量 `period_abs` 参与正式排名；比例 `period_ratio` 只作为诊断字段 `period_ratio_diagnostic`。

源码依据：`objectives.py::_period_mask`、`objectives.py::period_energy`。

### 19.9 哪些指标进入正式排名

只有四项进入 $J$：

| 指标 | 权重 | 物理初值归一化 | 进入 $J$ |
|---|---:|---:|---:|
| RMSE | 0.50 | 是 | 是 |
| SAM | 0.20 | 是 | 是 |
| dark RMSE | 0.15 | 是 | 是 |
| period absolute energy | 0.15 | 是 | 是 |

对一个噪声档 $n$：

$$
J_n
=
0.50
\frac{\overline{\mathrm{RMSE}}_n}
{\max(\overline{\mathrm{RMSE}}_{0,n},10^{-12})}
+0.20
\frac{\overline{\mathrm{SAM}}_n}
{\max(\overline{\mathrm{SAM}}_{0,n},10^{-12})}
+0.15
\frac{\overline{\mathrm{RMSE}}_{\mathrm{dark},n}}
{\max(\overline{\mathrm{RMSE}}_{\mathrm{dark},0,n},10^{-12})}
+0.15
\frac{\overline E_{\mathrm{period},n}^{\mathrm{abs}}}
{\max(\overline E_{\mathrm{period},0,n}^{\mathrm{abs}},10^{-12})}.
$$

下标 0 表示同一批案例的 `physical_initial()` 基线，不是零噪声。

### 19.10 三个噪声档怎样合成最终 J

代码要求三个预注册噪声档都存在：

```text
no_noise
N_ref_40000
N_ref_10000
```

每个噪声档先独立计算 $J_n$，然后等权平均：

$$
J_{\mathrm{final}}
=
\frac{
J_{\mathrm{no\ noise}}
+J_{40000}
+J_{10000}
}{3}.
$$

报告顶层 `J` 是这个等权平均。顶层 `values` 和 `physical_initial_references` 是全部案例的总体均值，因此一般不能只拿顶层四个均值重新计算并期望严格得到顶层 `J`。要核对最终分数，应读取 `per_noise` 中的三个 $J_n$。

源码依据：`evaluation.py::_ranking_payload`、`evaluation.py::evaluate_bank`。

### 19.11 JSON 字段速查表

| JSON 字段 | 公式位置 | 是否参与最终 J |
|---|---|---:|
| `J` | 第 10 节 | 是，最终排名值 |
| `equal_noise_weighting` | 第 10 节 | 是；固定为 true，声明顶层 J 使用三个噪声档等权平均 |
| `per_noise` | 第 9–10 节 | 是；包含三个噪声档各自的 J、values 和基线 |
| `values.rmse` | 第 8.1 节 | 间接 |
| `values.sam` | 第 8.2 节 | 间接 |
| `values.rmse_dark` | 第 8.3 节 | 间接 |
| `values.period_abs` | 第 8.9 节 | 间接 |
| `sam_coverage` | 第 8.2 节 | 否 |
| `period_ratio` | `_single_metrics()` 的案例级字段 | 否；汇总后写成 `period_ratio_diagnostic` |
| `period_ratio_diagnostic` | 第 8.9 节 | 否 |
| `measurement_residual` | 第 8.8 节 | 否 |
| `diagnostics.rmse_highest_error` | 第 8.4 节 | 否 |
| `diagnostics.spectral_gradient_rmse` | 第 8.5 节 | 否 |
| `diagnostics.spatial_gradient_rmse` | 第 8.5 节 | 否 |
| `diagnostics.mrae_stable` | 第 8.6 节 | 否 |
| `diagnostics.phase_abs` | 第 8.7 节 | 否 |
| `per_noise.*.J` | 第 9 节 | 是，先分别计算 |

### 19.12 一个完整的人工例子

假设某噪声档中，模型相对物理初值的四个指标比例分别为：

$$
0.8,\qquad 0.9,\qquad 0.7,\qquad 1.1.
$$

则：

$$
J_n
=
0.50\times0.8
+0.20\times0.9
+0.15\times0.7
+0.15\times1.1
=0.85.
$$

这表示按当前四项权重得到的综合比例为 0.85。它不表示每个指标都改善，因为 period 项的比例是 1.1，反而比物理初值更差。

本例完全由人工指定，不是当前模型训练结果。

### 19.13 最容易误解的地方

1. amplitude loss 不是 RMSE。
2. shape loss 与 SAM 使用相似余弦结构，但一个参与训练，一个只用于评估且输出角度制。
3. measurement 训练损失使用 Charbonnier，measurement residual 指标使用 RMSE。
4. phase loss 在空间相位域统计；period energy 在频域统计，两者不是同一个量。
5. `normalized_*` 是除以损失参考值后的训练分项，不是把张量做 0 到 1 归一化。
6. 辅助量出现在 `diagnostics` 不等于它进入训练损失，必须检查 `training.py::total_loss`。
7. 顶层 `J` 是三个噪声档的等权平均，不是把全部案例混在一起只算一次比值。
8. 指标低于物理初值只是相对该基线改善，不自动证明模型达到科研要求。

### 19.14 源码阅读顺序

建议按下面顺序核对：

```text
objectives.py::charbonnier
    ↓
objectives.py::raw_components
    ↓
objectives.py::normalized_core_loss
    ↓
training.py::total_loss
    ↓
objectives.py::rmse
objectives.py::sam_degrees
objectives.py::quartile_rmse
objectives.py::gradient_rmse
objectives.py::stabilized_mrae
objectives.py::period_energy
objectives.py::ranking_score
    ↓
evaluation.py::_single_metrics
    ↓
evaluation.py::_ranking_payload
    ↓
evaluation.py::evaluate_bank
```

如果本文公式与代码发生冲突，以当前经过检查的源码为最终依据，并立即修订这份活动文档。

## 20. 从损失定义过渡到实验流程

读完公共损失和正式指标后，下一步先看数据如何划分、训练如何保存 checkpoint，再看整片推理和结果汇总。这样可以把“模型输出怎样被评价”和“实验怎样保证公平”分开，不会把训练损失、验证选择和独立测试混成一件事。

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

V3 Clean 使用 `PROJECT_VERSION` 和 `EXPERIMENT_VERSION` 管理实验。断点位于独立的版本目录中；版本变化只给出提示，研究者通过增加实验版本开始新的设置。

### 22.3 正式选择和独立测试

正式选择集与 checkpoint 子集分开；独立测试场景不能参与参数、模型或阈值选择。验证集领先不等于独立测试已经获胜。

### 22.4 检查通过不等于收敛

结构检查只说明模型能前向、反向并完成真实 patch 的损失计算。损失下降、正式验证稳定、多个种子一致和独立测试通过，才是更接近实验结论的证据。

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
| `EPOCHS` | 150 | 正式训练轮数 |
| `PATCH_SIZE` | 128 | 训练场景块和响应块边长 |
| `MICRO_BATCH_SIZE` | 1 | 一次同时送入 GPU 的样本数 |
| `EFFECTIVE_BATCH_SIZE` | 4 | 累计多少张样本的梯度后更新一次参数 |
| `PATCHES_PER_EPOCH` | 2048 | 每个 epoch 采样多少个组合 |
| `CHIP_HEIGHT/WIDTH` | 512 | 固定芯片完整尺寸 |
| `SENSOR_STRIDE` | 64 | 规则覆盖候选步长 |
| `CALIBRATION_RELEASE` | 当前 release | 固定标定目录 |
| `AUGMENTATION` | 字典 | 只作用于场景的增强 |
| `NOISE_LEVELS` | `None/40000/10000` | 训练测量噪声级别 |
| `CHECKPOINT_PATH` | `best.pt` 路径 | 评估和推理读取的模型权重 |
| `MEASUREMENT_PATH` | `.npy` 路径 | 真实整片 measurement |
| `INFERENCE_BLOCK_SIZE/STRIDE` | 128/64 | 整片滑窗参数 |

每次训练会把最终有效设置、项目版本和实验版本写入结果目录。

## 25. 文件夹和代码从哪里看

```text
decoder_workflow_v3_clean
├─ README.md                         当前完整说明
├─ 00_实验设置.py                    唯一经常修改的参数入口
├─ 01_检查V3Clean.py                 CUDA、数据、前向、损失和梯度检查
├─ 02_运行训练.py                    运行选定的一项训练
├─ 03_评估Best模型.py                评估 best.pt
├─ 04_整片推理.py                    重建 512x512 measurement
├─ 05_汇总正式结果.py                汇总当前版本目录结果
├─ 01_代码
│  └─ decoder_v3
│     ├─ imaging_physics.py          前向、伴随、初值和噪声
│     ├─ calibration.py              只读加载固定标定 release
│     ├─ data.py                     场景、响应、batch 和随机状态
│     ├─ experiment.py               设置、运行数据和 DataLoader
│     ├─ checkpoint.py               版本目录下保存和恢复 checkpoint
│     ├─ objectives.py               七项损失、指标和综合分数
│     ├─ training.py                 TensorBoard、训练循环和正式训练入口
│     ├─ lade_training.py            LADE-DUN 第一阶段预训练
│     ├─ evaluation.py               固定评估、best.pt 和结果汇总
│     ├─ inference.py                整片滑窗和重叠融合
│     └─ models                      12 个小白注释版模型源码
├─ 02_配置
│  └─ 运行数据/                      损失参考和固定验证位置
├─ 02_文档
│  ├─ 00_先看这里_文档总导航.md          文档很多时从这里开始
│  └─ 十二模型逐代码教材_当前版          唯一教学入口，含 16 份教材
└─ 03_资源
   └─ 十二模型_逐代码教材_当前版         当前 75 张技术 PNG、75 个 drawio，以及已生成的概念示意 PNG
```

小白阅读内部代码的顺序是：先看 `imaging_physics.py` 理解相机，再看 `data.py` 理解样本，再看 `experiment.py` 理解设置怎样变成 DataLoader，然后看 `objectives.py`、`training.py`、`evaluation.py`，最后进入 `models` 阅读具体网络。只有确实要改变成像物理时，才修改 `imaging_physics.py`。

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

在 `calibration_workflow` 创建新 release，保持文件尺寸、dtype、单位和几何方向一致，再修改 `00_实验设置.py` 中的 `CALIBRATION_RELEASE`。不要只替换 `phi_calibrated.npy` 而忘记同步其它标定文件。

## 27. 可阅读检查脚本怎样看

`01_检查V3Clean.py` 依次检查：

1. 当前 release 的文件、形状和 dtype。
2. ICVL 缓存和运行数据是否可读。
3. 从真实 patch 生成 measurement。
4. 当前选定模型的真实前向、损失、反向和有限梯度。

脚本不会训练 100 轮，不会修改 checkpoint，也不会证明指标优秀。出现失败时，它会打印模型名、文件名、期望值和实际值。

## 28. 常见报错怎样理解

| 报错 | 常见原因 | 先检查什么 |
|---|---|---|
| 找不到标定 release | 路径变了或未生成 | `00_实验设置.py` 与 calibration 文件夹 |
| response 形状错误 | 不是 `[121,512,512]` | release 文件要求 |
| 标定文件不完整 | 只替换了部分文件 | 创建完整的新 release |
| 场景尺寸小于 patch | patch 太大 | `patch_size` 与缓存场景尺寸 |
| 独立光谱扰动被拒绝 | 开启了禁止项 | 保持 `spectral_perturbation=False` |
| 模型源码发生变化 | 当前代码与旧 checkpoint 不同 | 修改实验版本号并使用新结果目录 |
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
