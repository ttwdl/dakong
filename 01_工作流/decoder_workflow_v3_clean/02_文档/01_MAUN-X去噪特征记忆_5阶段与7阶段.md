# MAUN-X 去噪特征记忆：5阶段与7阶段新模型

## 0. 先看结论和运行顺序

本文件记录两个项目新增候选，它们不是原论文已经提出或验证的模型：

- `maun_x_5stage_denoiser_feature_memory`
- `maun_x_7stage_denoiser_feature_memory`

它们分别对应 `exp005` 的5阶段和7阶段论文结构对照。阶段数、48个内部通道、
HQS物理更新、FISTA动量、loss profile B、训练块、种子和150轮训练保持一致；
只把跨阶段记忆从“上一阶段物理更新结果”改成“上一阶段去噪器三尺度隐藏特征”。

运行顺序：

```text
先等待 exp005 的5阶段和7阶段自然完成
    ↓
打开 07_检查去噪特征记忆模型.py 并确认通过
    ↓
打开 08_运行去噪特征记忆对照.py
    ↓
点击运行
    ↓
脚本依次训练 exp006 的5阶段和7阶段模型
```

`08_运行去噪特征记忆对照.py` 会先检查两个 exp005 `final_summary.json`。
只要缺少一个，它就拒绝启动，避免与当前实验争抢 RTX 4090。不要删除这项保护。

## 1. 固定符号

从本实验开始固定使用：

- $Y\in\mathbb{R}^{B\times1\times H\times W}$：相机测量；
- $\Phi_{\mathrm{cal}}\in\mathbb{R}^{B\times121\times H\times W}$：固定标定响应；
- $X_t\in\mathbb{R}^{B\times121\times H\times W}$：第 $t$ 阶段物理更新结果；
- $Z_t\in\mathbb{R}^{B\times121\times H\times W}$：第 $t$ 阶段去噪结果；
- $H_t^s$：第 $t$ 阶段去噪器在尺度 $s$ 上的隐藏特征；
- $B$ 只表示 batch size，不表示 PCA 基或阶段编号。

三个隐藏尺度为：

$$
H_t^{\mathrm{fine}}\in\mathbb{R}^{B\times48\times H\times W},
$$

$$
H_t^{\mathrm{middle}}\in\mathbb{R}^{B\times48\times H/2\times W/2},
$$

$$
H_t^{\mathrm{coarse}}\in\mathbb{R}^{B\times48\times H/4\times W/4}.
$$

## 2. 原 exp005 怎样传递跨阶段信息

原5/7阶段模型在第 $t$ 阶段先得到物理结果：

$$
X_t=\operatorname{HQS}(\bar Z_{t-1},Y,\Phi_{\mathrm{cal}},\alpha_t).
$$

它把上一阶段物理结果 $X_{t-1}$ 重新编码、重新下采样为三个尺度：

$$
P_{t-1\rightarrow t}^s=E_{t,\mathrm{memory}}^s(X_{t-1}),
$$

再计算：

$$
Z_t=D_t(X_t,P_{t-1\rightarrow t}).
$$

因此原模型跨阶段传递的是完整121波段物理结果，而不是上一阶段已经形成的去噪器
内部特征。

## 3. 新 exp006 怎样传递跨阶段信息

新模型仍先计算相同的 $X_t$，但不再重新编码 $X_{t-1}$。上一阶段直接返回：

$$
H_{t-1}=\left\{
H_{t-1}^{\mathrm{fine}},
H_{t-1}^{\mathrm{middle}},
H_{t-1}^{\mathrm{coarse}}
\right\}.
$$

下一阶段做同尺度读取：

$$
H_t^{\mathrm{fine}}\longleftrightarrow H_{t-1}^{\mathrm{fine}},
$$

$$
H_t^{\mathrm{middle}}\longleftrightarrow H_{t-1}^{\mathrm{middle}},
$$

$$
H_t^{\mathrm{coarse}}\longleftrightarrow H_{t-1}^{\mathrm{coarse}}.
$$

当前阶段特征产生 Query，上一阶段同尺度特征经过当前阶段独立的 GroupNorm 和
`memory_key_value` 1x1投影产生 Memory K/V：

$$
Q_t^s=W_{Q,t}^sH_{t,\mathrm{current}}^s,
$$

$$
K_{t-1}^s,V_{t-1}^s
=W_{KV,t}^s\operatorname{Norm}_t^s(H_{t-1}^s).
$$

所以不是把两个阶段的通道直接硬相加。即使不同阶段的隐藏通道语义有偏差，当前
阶段也有独立的归一化和K/V投影负责读取。

最终仍采用物理残差形式：

$$
Z_t=X_t+R_t.
$$

## 4. 第一阶段没有上一阶段隐藏特征怎么办

第一阶段不存在 $H_0$。源码传入 `None`，CSFormerBlock 自动让 memory 等于当前
特征，退化为当前阶段自注意力。第二阶段开始才真正读取上一阶段隐藏特征。

这样不会虚构一个不存在的“第零阶段去噪器”，也不会额外增加初始化网络。

## 5. 新旧模型一一对应关系

| 对照 | exp005论文结构对照 | exp006项目新增候选 | 阶段数 |
|---|---|---|---:|
| 5阶段 | `maun_x_5stage_no_attention_no_late_supervision` | `maun_x_5stage_denoiser_feature_memory` | 5 |
| 7阶段 | `maun_x_7stage_no_attention_no_late_supervision` | `maun_x_7stage_denoiser_feature_memory` | 7 |

共同保持：

- 48个隐藏通道；
- 原生HQS物理更新；
- FISTA通道动量；
- 不使用MAUN-X新增潜空间注意力；
- 不使用后阶段辅助监督；
- seed `20260729`；
- 150轮、每轮2048个patch、micro batch 1、有效batch 4；
- 同一标定release、数据划分、增强、噪声和loss profile B。

结构差异只有记忆路径的设计，但参数量并不相同，因为新模型删除了每阶段用于重新
编码121波段 $X_{t-1}$ 的 `cross_input/down_cross0/down_cross1`。因此它属于
“记忆路径整体替换”，不是严格等参数量的单层消融。

当前构造统计为：

| 阶段数 | exp005参数量 | exp006参数量 | 减少量 |
|---:|---:|---:|---:|
| 5 | 3,372,499 | 2,741,779 | 630,720 |
| 7 | 4,813,463 | 3,930,455 | 883,008 |

参数更少不等于速度必然更快，也不等于精度更高，必须以真实峰值显存、每轮耗时和
最终指标验证。

## 6. 输出目录与checkpoint边界

新结果写入：

```text
05_结果/0.1.0/exp006/
├─ maun_x_5stage_denoiser_feature_memory/seed20260729/
└─ maun_x_7stage_denoiser_feature_memory/seed20260729/
```

原结果仍在：

```text
05_结果/0.1.0/exp005/
```

两个实验模型名、实验版本和checkpoint目录全部独立。不能把 exp005 的 `last.pt`
复制给 exp006，也不能使用 `strict=False` 强行加载，因为两种记忆路径的参数结构
不同。

## 7. 最终必须比较什么

至少报告：

- 综合指标 $J$；
- RMSE；
- SAM；
- 暗区RMSE；
- K16周期误差；
- 峰值显存；
- 每轮耗时和总训练耗时。

程序能够构造、前向和反向，只能证明代码结构完整，不能证明新记忆路径更优。只有
exp005和exp006都自然完成，并在同一固定验证与独立测试协议下比较后，才能形成科研
结论。

## 8. 源码入口

- 新模型：[`maun_x_denoiser_memory.py`](../01_代码/decoder_v3/models/maun_x_denoiser_memory.py)
- 模型工厂：[`factory.py`](../01_代码/decoder_v3/models/factory.py)
- 实验设置：[`00_实验设置.py`](../00_实验设置.py)
- 检查入口：[`07_检查去噪特征记忆模型.py`](../07_检查去噪特征记忆模型.py)
- 训练入口：[`08_运行去噪特征记忆对照.py`](../08_运行去噪特征记忆对照.py)
