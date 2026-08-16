# V9 最新光谱/Phi 最小消融

## 从哪里开始

本目录保存四个互斥消融身份，不重复完整基线。完整 V9 基线是远端 Job `3138323`，原有两个光谱消融是 Job `3138326`；本次只新增并提交空间 Phi 两项。

直接按编号在编辑器中点击运行：

1. `01_验收最小消融.py`：检查结构、共享初始化、前后向与 checkpoint 身份。
2. `05_上传并提交远端.py`：重新做结构验收、打包、上传并只提交新增数组 `2-3%2`。
3. `06_查看远端消融.py`：只读查看队列、日志、Loss、验证指标、速度与 ETA。
4. `07_查看远端TensorBoard.py`：下载三个 run 的事件文件并自动打开浏览器。

`02_验收真实ICVL_BF16.py` 是可选 GPU 诊断。按本次最新要求，本地和 A100 的该预检均不执行，也不作为提交门槛。

## 四个消融身份

| 数组序号 | run | 唯一改动 |
|---:|---|---|
| 0 | `01_no_spectral_phi_qk` | 光谱 Q、Self-K、Memory-K 从 `Linear(32,16)` 改为 `Linear(16,16)`，只复制完整基线权重的图像半边 |
| 1 | `02_no_spectral_branch` | 删除光谱 attention、FFN、Memory 与输出，仅保留空间分支；融合层复制完整基线的空间半边 |
| 2 | `03_no_spatial_phi_qk` | 空间 Fine/Middle/Coarse 的 Q、Self-K、Memory-K 从 `Conv1x1(2C,C)` 改为 `Conv1x1(C,C)`，保留光谱 Phi |
| 3 | `04_no_spatial_and_spectral_phi_qk` | 同时删除空间与光谱 Q/K 中的 Phi；HQS 仍使用原始 Phi |

数组 0 仍计算完整的波长关系：

$$
A=\operatorname{Softmax}\left(\frac{QK^\mathsf T}{\sqrt{16}}\right),
\qquad A\in\mathbb R^{N_w\times121\times121}.
$$

数组 2、3 删除空间 Q/K 中的 $\Phi$ 后，不保留无梯度的条件编码器参数。四项始终保留 HQS 中的原始 $\Phi$；数组 3 仍保留完整光谱分支，只是不再把 $\Phi$ 输入光谱 Q/K。

## 固定训练合同

- 实验版本：`v9_minimum_phi_factorial_slot16_v3_lossc_zerocharb`
- seed：`20260729`
- 五阶段、Loss C、200 epoch
- 每轮 2048 个 `256×256` patch
- BF16，micro/effective batch `4/4`
- warmup 5 epoch，余弦调度，每 5 epoch 固定验证
- 每项只能续接自己目录中的 `last.pt`，禁止跨消融或加载完整基线 checkpoint

## TensorBoard 怎么看

运行 `07_查看远端TensorBoard.py` 后浏览器会自动打开本地地址。页面合并完整基线和四个消融 run。

- `00_full_v9_baseline`：Job `3138323`
- `01_no_spectral_phi_qk`、`02_no_spectral_branch`：Job `3138326`
- `03_no_spatial_phi_qk`、`04_no_spatial_and_spectral_phi_qk`：本次新增数组 `_2`、`_3`

脚本只下载 `events.out.tfevents.*`，不会下载 checkpoint，也不会创建远端任务。

## 最常见错误

- 任务刚提交时没有 TensorBoard：训练尚未写出第一个事件文件，稍后重新运行查看脚本。
- `PENDING`：只是 Slurm 排队，不代表程序失败。
- 身份不匹配：结果目录已有其他模型 checkpoint，程序会主动拒绝，不能手工混用。
- OOM：本次按要求不做 GPU 预检；正式任务若 OOM 会直接失败，不会自动降 batch 或改算法。

结构验收通过、任务开始运行、固定 200 轮完成和科研结论成立是四件不同的事。基线与四项消融都完成 200 轮后，才能基于相同固定验证协议形成单 seed 的最小筛选比较。
