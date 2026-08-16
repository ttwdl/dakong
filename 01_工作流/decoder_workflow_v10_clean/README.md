# V10 Clean v2：显式基内与基外残差展开

## 第一次使用，从这里开始

当前目录已经升级为 V10 v2。先依次在编辑器里点击运行 `00`、`02`、`03`、`04`；不要先运行 `05_训练V10.py`。本轮只完成源码和本地验收，正式 200 轮训练没有开始，也没有上传远端。

| 顺序 | 脚本 | 读取 | 写入 | 是否训练 |
|---:|---|---|---|---|
| 0 | `00_实验设置.py` | 当前路径和中央合同 | 只打印设置 | 否 |
| 1 | `01_生成训练集光谱基锚点.py` | 162 个训练场景、冻结标定 | rank-16 锚点和 reference | 否 |
| 2 | `02_验收V10结构与物理合同.py` | 当前源码、锚点、六项 reference | CPU 独立公式与反例报告 | 否 |
| 3 | `03_验收rank16真实数据覆盖.py` | 20 个验证场景 | rank-16 覆盖报告 | 否 |
| 4 | `04_验收真实ICVL_BF16.py` | 真实 ICVL、raw $\Phi$ | RTX 4090 BF16 报告 | 否 |
| 5 | `05_训练V10.py` | 全部正式训练资源 | checkpoint、TensorBoard、验证结果 | **是，当前不要运行** |
| 6–7 | 查看脚本 | 已有结果或 event | 只读展示 | 否 |
| 8 | `08_V10完整白盒审计.py` | 真实 `32×32` crop | 审计和临时梯度时间线 | 否；20 step 权重不保存 |

## 最常见的错误

| 现象 | 原因 | 处理 |
|---|---|---|
| 找不到 `manifest.json` | `ICVL_CACHE` 路径不对 | 打开 `00_实验设置.py` 核对路径 |
| 锚点缺少 reference | 使用了旧锚点 | 运行 `01_生成训练集光谱基锚点.py` |
| checkpoint 合同不匹配 | schema 1–5、旧身份或旧 loss reference | v2 只接受自己的 schema 6 checkpoint |
| BF16 报错没有 CUDA | 当前环境没有 NVIDIA GPU | CPU 检查可运行；BF16 必须使用 CUDA |
| TensorBoard 没有 event | 正式训练尚未开始 | event 只会由训练脚本生成 |
| 输入尺寸报错 | 高或宽不能被 4 整除 | 正式协议固定为 `256×256` |

## 先用一句白话理解

每个阶段先让 HQS 根据真实 measurement 修正“传感器能看见的方向”，再让神经网络做两件不同的事：

1. 在 16 条光谱基里面修正系数；
2. 在 16 条基之外推断细节，但强制这份新增细节不改变 measurement。

完整公式是：

$$
Z_{t-1}\rightarrow\operatorname{HQS}\rightarrow X_t\rightarrow Z_t,
$$

$$
Z_t=X_t+E_t\Delta A_t+\Delta R_{\perp,0,t}.
$$

其中 $E_t\Delta A_t$ 是 16 维基内更新；$\Delta R_{\perp,0,t}$ 是完整 `[B,121,H,W]` 基外更新。它经过解析投影，满足：

$$
E_t^\mathsf T\Delta R_{\perp,0,t}=0,
\qquad
\Phi^\mathsf T\Delta R_{\perp,0,t}=0.
$$

第一条避免与基内分支重复修改同一内容；第二条保证残差分支不篡改测量。基外且测量不可见的内容不能由 $Y$ 唯一确定，它是网络从训练数据学到的受监督先验，不是直接从测量中解出的唯一真值。

## 三条路径的职责

| 路径 | 修什么 | 能否单独保证真值 |
|---|---|---|
| HQS | measurement 可见方向 | 只能保证数据一致性，不能解决 121→1 的欠定性 |
| $E_t\Delta A_t$ | 当前 16 维基内内容 | 依赖训练先验 |
| $\Delta R_{\perp,0,t}$ | 基外、measurement 零空间细节 | 依赖训练先验，测量不能唯一验证 |

$\Phi$ 只参与残差 Attention 的 Q/K 和最后解析投影；Value 只读取残差内容。因此零残差内容时，非零 $\Phi$ 不能凭空生成输出。

## 当前证据

| 状态 | 结论 |
|---|---|
| v1 冻结 | 已完成，位于 `07_历史冻结/v10_response_aligned_adaptive_basis_k16_v1_20260816` |
| CPU 独立公式、反例、五阶段前后向 | 已通过 |
| 双重投影误差 | 基投影最大 `1.38e-6`；measurement 相对误差 `3.54e-8` |
| 真实 ICVL CUDA BF16 `micro=4` | 已通过；RTX 4090 峰值显存 `17.66 GiB` |
| 正式训练 | 未开始 |
| 收敛或优于 LRDUN / v1 | 没有证据，不能声称 |

已接受但没有解决的边界：Stage 1 HQS 修正恒为零，因此 `alpha_1` 无效；Stage 5 神经更新后没有最终 HQS，最终 measurement 只由 loss 软约束。

## 身份与详细文档

当前唯一身份来自 `01_代码/decoder_v10/contracts.py`：

```text
project_version = v10_clean
experiment_version = v10_explicit_measurement_null_residual_k16_v2
model_identity = v10_adaptive_basis_coefficient_and_measurement_null_residual_k16
checkpoint_schema_version = 6
```

完整公式、张量尺寸、投影、六项 loss 和已知问题见 [V10完整运算规则书.md](V10完整运算规则书.md)。历史 v1 文件只作证据，不得用于 v2 续训。
