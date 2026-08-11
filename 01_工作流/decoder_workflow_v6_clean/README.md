# Decoder Workflow V6 Clean

## 第一次使用从这里开始

V6 已具备独立的本地训练协议，但默认不会训练、不会上传远端，也不会修改 V5。请在编辑器中按顺序打开并点击“运行”：

1. `00_查看V6改动说明.py`：读取四实验配置，只在屏幕显示模型身份和文档位置。
2. `01_检查四个模型身份.py`：构造四个模型，检查5/7阶段数量、同阶段 Clean/Mixed 初始权重和历史依赖。
3. `02_运行V6完整结构检查.py`：使用本机 GPU 做 $256\times256$ forward，并为5阶段执行一次 backward；不创建优化器。
4. `03_对比V5与V6的FLOPs.py`：只读加载 V5 和 V6，在同一 GPU 上统计参数、FLOPs、显存和速度。
5. `04_生成V6检查报告.py`：汇总前面已经生成的 JSON，并计算源码 SHA-256。
6. `05_本地训练设置.py`：集中选择四个模型之一；micro/effective batch 固定为4。
7. `06_检查真实数据Memory梯度.py`：真实 ICVL、V6 Phi、Loss B、batch=4，只做一次 backward，不更新权重。
8. `07_运行本地训练.py`：只训练05中选定的模型；默认 `START_TRAINING=False`，本轮不会启动。
9. `08_查看TensorBoard.py`：训练产生事件文件后查看本地曲线。
10. `09_检查本地训练协议.py`：只读验收真实数据加载、固定验证、checkpoint 身份保护和 TensorBoard；不创建优化器、不训练。
11. `10_检查或重建V6仿真标定.py`：Git 克隆后若四个大数组缺失，按冻结参数原生重建并核对 SHA-256；已有文件绝不覆盖。

最常见的错误：

- `ModuleNotFoundError: torch`：运行脚本的 Python 环境没有安装 PyTorch；应选择原来能识别 RTX 4090 的环境。
- CUDA 显存不足：先关闭其他占用 GPU 的程序，再重新运行。脚本不会自动改变模型或 batch。
- Git 克隆后提示缺少标定 `.npy`：这些大数组不进入普通 Git，请先按 `requirements.txt` 使用 NumPy 2.2.6，再运行 `10_检查或重建V6仿真标定.py`；该版本约束用于逐字节复现冻结哈希。
- 先运行04但报告不完整：04只汇总已有证据，应先运行01、02和03。
- 将四个实验误认为四种网络：Clean/Mixed 只改变测量噪声，同阶段网络结构和初始权重完全相同。
- 把“检查通过”写成“精度提高”：本轮没有训练，不能产生 PSNR、SSIM 或收敛结论。

## 模型一句话说明

每阶段先执行原生 HQS 物理更新，再由空间和光谱两个分支预测残差：

$$
X_t=\operatorname{HQS}(Z_{t-1},Y,\Phi,\alpha_t),
$$

$$
Z_t=X_t+W_{\mathrm{out}}[R_t^{\mathrm{spa}},R_t^{\mathrm{spe}}].
$$

空间分支采用 $24/48/96$ 三尺度：Fine $4\times4$ Local、Middle 槽位16 Shuffle、Coarse $8\times8$ Local。光谱分支保持121波段和 $256\times256$ 空间分辨率，在每个 $4\times4$ 窗口内使用 rank24 线性 Self/Memory Attention。光谱隐藏状态采用内部残差：当前描述加注意力更新。

详细说明见 [V6轻量化模型完整结构.md](02_文档/V6轻量化模型完整结构.md)。

## 当前完成状态

必须分别判断：

- 工程结构完整；
- 源码编译通过；
- forward通过；
- backward通过；
- FLOPs达到目标；
- 模型训练完成；
- 模型达到收敛；
- 科研结论成立。

前五项不能替代后三项。
