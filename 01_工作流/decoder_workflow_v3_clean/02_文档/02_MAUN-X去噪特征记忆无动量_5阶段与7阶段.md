# MAUN-X 去噪特征记忆无动量：5阶段与7阶段

## 0. 这次新增了什么

`exp007` 包含两个项目新增候选：

- `maun_x_5stage_denoiser_feature_memory_no_momentum`
- `maun_x_7stage_denoiser_feature_memory_no_momentum`

它们保留 `exp006` 的上一阶段去噪器三尺度隐藏特征记忆，但完全删除学习型 FISTA
动量模块。它们不是原论文模型，也不能在完成训练和独立测试前写成更优结构。

直接运行顺序：

```text
09_检查无动量去噪特征记忆模型.py
    ↓
等待 exp005 的5阶段和7阶段都自然完成
    ↓
10_运行无动量去噪特征记忆对照.py
```

## 1. 固定符号和一句话直觉

- $X_t\in\mathbb{R}^{B\times121\times H\times W}$：第 $t$ 阶段物理更新结果；
- $Z_t\in\mathbb{R}^{B\times121\times H\times W}$：第 $t$ 阶段去噪结果；
- $H_t^s$：第 $t$ 阶段去噪器在尺度 $s$ 上的隐藏特征；
- $Y\in\mathbb{R}^{B\times1\times H\times W}$：测量；
- $\Phi_{\mathrm{cal}}\in\mathbb{R}^{B\times121\times H\times W}$：固定响应。

一句话理解：物理模块只修正测量误差，历史信息只由去噪器隐藏特征记忆负责。

## 2. 带动量 exp006 的递推

`exp006` 在完成第 $t$ 阶段去噪后，先计算：

$$
\bar Z_t=Z_t+\mathcal M_t(Z_t-Z_{t-1}),
$$

再做下一阶段物理更新：

$$
X_{t+1}
=\operatorname{HQS}(\bar Z_t,Y,\Phi_{\mathrm{cal}},\alpha_{t+1}).
$$

其中 $\mathcal M_t$ 包含卷积和通道注意力，是可学习的历史外推模块。

## 3. 无动量 exp007 的递推

`exp007` 不计算差分、不做阶段外推，直接令：

$$
X_{t+1}
=\operatorname{HQS}(Z_t,Y,\Phi_{\mathrm{cal}},\alpha_{t+1}).
$$

当前阶段去噪器继续读取上一阶段隐藏特征：

$$
Z_{t+1},H_{t+1}
=D_{t+1}(X_{t+1},H_t).
$$

因此完整循环是：

```text
上一阶段去噪结果 Z_t
    ↓ 只进入物理数据一致性
当前物理结果 X_(t+1)
    ↓ Query 来自当前物理特征，Memory K/V 来自 H_t
下一阶段去噪结果 Z_(t+1) 与隐藏特征 H_(t+1)
```

三个记忆尺度保持为：

$$
H_t^{\mathrm{fine}}\in\mathbb{R}^{B\times48\times H\times W},
$$

$$
H_t^{\mathrm{middle}}\in\mathbb{R}^{B\times48\times H/2\times W/2},
$$

$$
H_t^{\mathrm{coarse}}\in\mathbb{R}^{B\times48\times H/4\times W/4}.
$$

## 4. 三组实验分别回答什么问题

| 实验 | 跨阶段记忆 | 学习型动量 | 回答的问题 |
|---|---|---|---|
| `exp005` | 上一阶段物理结果 $X_{t-1}$ | 有 | 原5/7阶段基线表现 |
| `exp006` | 上一阶段去噪隐藏特征 $H_{t-1}$ | 有 | 更换记忆来源后的表现 |
| `exp007` | 上一阶段去噪隐藏特征 $H_{t-1}$ | 无 | 隐藏记忆存在时动量是否仍有价值 |

最关键的动量判断来自：

$$
\operatorname{exp007}-\operatorname{exp006}.
$$

因为这两组的阶段数、记忆来源、物理更新、训练设置和种子相同，主要区别就是是否
注册并使用 `ChannelAttentionMomentum`。

## 5. 一一对应的模型

| 阶段数 | exp006带动量 | exp007无动量 |
|---:|---|---|
| 5 | `maun_x_5stage_denoiser_feature_memory` | `maun_x_5stage_denoiser_feature_memory_no_momentum` |
| 7 | `maun_x_7stage_denoiser_feature_memory` | `maun_x_7stage_denoiser_feature_memory_no_momentum` |

共同训练设置：seed `20260729`、150轮、每轮2048个patch、micro batch 1、有效
batch 4、loss profile B，以及相同数据划分、标定、增强和噪声。

## 6. 参数量与checkpoint边界

| 阶段数 | exp006带动量 | exp007无动量 | 删除参数量 |
|---:|---:|---:|---:|
| 5 | 2,741,779 | 1,657,015 | 1,084,764 |
| 7 | 3,930,455 | 2,303,309 | 1,627,146 |

`exp007` 模型对象中没有 `momentum` 属性，`state_dict` 也没有 `momentum.*` 参数键。
因此不能加载 `exp006` checkpoint 续训，更不能使用 `strict=False` 掩盖结构差异。

结果目录固定为：

```text
05_结果/0.1.0/exp007/
├─ maun_x_5stage_denoiser_feature_memory_no_momentum/seed20260729/
└─ maun_x_7stage_denoiser_feature_memory_no_momentum/seed20260729/
```

## 7. 训练前后必须核对什么

训练前运行 `09_检查无动量去噪特征记忆模型.py`，确认：

- 真实 `[1,1,128,128]` measurement 能输出 `[1,121,128,128]`；
- 阶段输出数量分别为5和7；
- 正式七项损失与全部梯度有限；
- 第二阶段 Memory K/V 梯度非零；
- 模型和checkpoint中都没有 momentum。

训练完成后至少比较 $J$、RMSE、SAM、暗区RMSE、K16周期误差、峰值显存、每轮
耗时和总训练耗时。固定轮数跑完不等于收敛，也不等于新结构更好。

## 8. 源码入口

- [无动量模型源码](../01_代码/decoder_v3/models/maun_x_denoiser_memory_no_momentum.py)
- [带动量模型源码](../01_代码/decoder_v3/models/maun_x_denoiser_memory.py)
- [09_检查入口](../09_检查无动量去噪特征记忆模型.py)
- [10_训练入口](../10_运行无动量去噪特征记忆对照.py)
