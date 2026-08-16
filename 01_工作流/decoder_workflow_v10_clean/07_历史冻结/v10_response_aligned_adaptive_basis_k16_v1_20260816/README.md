# V10 Clean：响应对齐的自适应正交光谱基系数展开

## 第一次使用，从这里开始

V10 的输入不是一张 121 波段真值图，而是传感器的单通道 measurement $Y$、完整标定响应 $\Phi_{\mathrm{raw}}$ 和物理 metadata。模型先做物理初值与五次 HQS 数据一致性更新，再用 16 条自适应正交光谱基修正结果。

请在编辑器中依次点击运行这些 Python 文件，不需要手敲命令：

| 顺序 | 点击运行 | 读取 | 写入 | 会不会训练 |
|---|---|---|---|---|
| 0 | `00_实验设置.py` | 中央合同和本地路径 | 只打印设置 | 不会 |
| 1 | `01_生成训练集光谱基锚点.py` | 162 个训练场景、V10 本地标定 | rank-16 锚点、descriptor reference、loss reference | 不会 |
| 2 | `02_验收V10结构与物理合同.py` | 锚点和模型源码 | `04_检查报告/V10结构与物理合同验收.json` | 不会 |
| 3 | `03_验收rank16真实数据覆盖.py` | 20 个验证场景、raw Phi、锚点 | `04_检查报告/V10_rank16真实数据覆盖验收.json` | 不会 |
| 4 | `04_验收真实ICVL_BF16.py` | 真实 ICVL、真实 raw Phi、真实 measurement | `04_检查报告/V10真实ICVL_BF16_micro4验收.json` | 不会 |
| 5 | `05_训练V10.py` | 训练集、标定、锚点、loss reference | checkpoint、TensorBoard、验证结果 | **会正式训练** |
| 6 | `06_查看本地训练.py` | V10 本地结果目录 | 只打印已有结果 | 不会 |
| 7 | `07_查看TensorBoard.py` | 最新 V10 event | 启动本地 TensorBoard 并打印网址 | 不会 |
| 8 | `08_V10完整白盒审计.py` | 当前源码、真实 32×32 ICVL/Phi crop、冻结 loss reference | 白盒审计 JSON、梯度时间线 JSON | 不会正式训练；只做不保存权重的 20-step 诊断 |

当前 1–4 已执行并通过，**第 5 步没有运行**。只有你确认验收结果后，才应点击 `05_训练V10.py`。

## 最常见的错误

| 现象                   | 原因                                    | 处理                               |
| -------------------- | ------------------------------------- | -------------------------------- |
| 找不到 `manifest.json`  | `ICVL_CACHE` 路径错误                     | 打开 `00_实验设置.py` 核对缓存路径           |
| 提示锚点不存在              | 跳过了第 1 步                              | 先运行 `01_生成训练集光谱基锚点.py`           |
| 锚点缺少 reference 字段    | 使用了旧占位锚点                              | 重新运行第 1 步，不能随机回退                 |
| BF16 验收提示没有 CUDA     | 当前环境没有可用 NVIDIA GPU                   | CPU 结构验收仍可运行，BF16 必须换到 CUDA 环境   |
| checkpoint 合同不匹配     | 放入 V6/V7/V9、旧 schema 或不同锚点 checkpoint | V10 只允许读取自己的 schema 5 checkpoint |
| TensorBoard 没有 event | 正式训练尚未启动                              | event 只由第 5 步生成                  |
| 输入尺寸报错               | 高或宽不能被 32 整除                          | 正式协议固定使用 256×256                 |

## 用一句话理解 V10

V10 不让神经网络直接重画 121 个波段，而是：

1. 用 raw Phi 把 measurement 拉回完整 121 波段物理空间；
2. 用 16 条正交光谱基 $E_t$ 描述当前光谱子空间；
3. 把图像投影成 16 张系数图 $A_t$；
4. 把传感器响应投影成同一基坐标下的 $\Psi_t=E_t^\top\Phi$；
5. 在 Fine/Middle/Coarse 三个空间尺度上预测系数更新 $\Delta A_t$；
6. 用

$$
Z_t=X_t+E_t\Delta A_t
$$

把 16 通道更新还原成 121 波段残差。

完整物理关系仍是：

$$
x=Ea+r_\perp,
$$

$$
y=\phi^\top x=\psi^\top a+\phi^\top r_\perp.
$$

因此 V10 没有把完整图像强制截断成 rank-16，也没有用 $\psi^\top a$ 冒充完整 measurement。

## 当前证据

| 状态 | 当前结论 |
|---|---|
| 代码结构完整 | 已完成 |
| CPU FP32 完整前后向 | 已通过 |
| rank-16 真实验证覆盖 | 已通过：median `0.01261`，p95 `0.01741` |
| raw-Phi 低秩 measurement 残差 | 已通过：p95 `0.000701` |
| 真实 ICVL CUDA BF16 micro=4 | 已通过，峰值显存约 `8.62 GB` |
| 正式训练任务结束 | 未开始 |
| 达到收敛门槛 | 未知 |
| 科研结论成立 | 不能声称 |

“程序能运行”不等于“训练结束”；“训练结束”不等于“收敛”；“验证集有结果”也不等于“科研结论成立”。

## 详细文档

- [V10完整运算规则书.md](V10完整运算规则书.md)：唯一维护的主文档。从传感器为什么只有一个 measurement 开始，依次解释所有符号、物理依据、完整模型流程、尺度、loss、白盒问题、修复优先级，以及 V9/LRDUN 差异。

原来的“模型逐层确认”“物理低秩与尺度审计”“V9/LRDUN 差异”和“白盒问题登记表”内容已经合并进主文档。旧文件只为兼容已有链接保留，不再单独维护；若表述冲突，以主文档和当前源码为准。

模型、checkpoint、训练和 TensorBoard 的身份都只从 `01_代码/decoder_v10/contracts.py` 读取：

```text
project_version = v10_clean
experiment_version = v10_response_aligned_adaptive_basis_k16_v1
model_identity = v10_adaptive_orthogonal_basis_coefficient_unfolding_k16
checkpoint_schema_version = 5
```
