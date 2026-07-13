# 独立 GPU FDTD 工作流

该目录不读取或覆盖 COMSOL、RCWA 结果。正式流程使用 Lumerical FDTD 2025 R2 和 GPU 计算资源。

## 运行顺序

1. `00_FDTD参数.py`：修改当前 code、结构、材料、偏振、波段和网格。
2. `01_FDTD环境与GPU检查.py`：配置 GPU 资源并运行最小求解；GPU 不可用时停止。
3. `02_生成C4v编码库.py`：生成全部 64 个 5x5 C4v code，不建立 64 个模型。
4. `03_建立FDTD模型.py`：为当前或指定 code 建立连续锥台 `.fsp`。
5. `04_FDTD收敛测试.py`：比较 code 50 在 850 nm 的 15/10/7.5 nm 网格。
6. `05_FDTD求解并导出.py`：正式默认一次宽带求解一个code并输出61点；也保留逐波长诊断模式。
7. `06_FDTD评价并选滤光片.py`：读取64份FDTD光谱，以T00为默认响应选择25个滤光片。
8. `07_FDTD初步光谱重构.py`：读取选片结果，运行单点合成光谱的初步重构基线。

`06`和`07`都能在IDE中直接单独运行，常用参数集中写在各脚本顶部。它们只读取
`fdtd_workflow/results`中的FDTD结果，并把输出分别保存到`results/selection`和
`results/reconstruction`，不会读取或覆盖旧RCWA、COMSOL结果。

所有正式脚本都采用“顶部参数区+直接运行”，不需要命令行参数。打开脚本，修改顶部变量，然后在IDE中点击运行即可。

基本顺序：

```powershell
运行 01_FDTD环境与GPU检查.py
运行 02_生成C4v编码库.py
在 03 顶部设置 BUILD_CODE 后运行 03_建立FDTD模型.py
在 05 顶部设置 SOLVE_CODE 后运行 05_FDTD求解并导出.py
```

每个编号脚本都可以直接单独运行。`05`如果发现模型不存在，会直接载入`03`中的建模函数，不会启动命令行子进程。

生成或求解全部64个code：

1. 只建立64个模型：把`03`顶部的`BUILD_ALL_CODES = True`后直接运行。
2. 求解全部64个code：把`05`顶部的`SOLVE_ALL_CODES = True`后直接运行。

只运行`00_FDTD参数.py`中的`FORMAL_CODES`代表码：

1. 在`03`顶部设置`BUILD_FORMAL_CODES = True`，建立这些模型。
2. 在`05`顶部设置`SOLVE_FORMAL_CODES = True`，求解这些code；缺失模型会自动建立。
3. `*_ALL_CODES`和`*_FORMAL_CODES`不能同时设为`True`。

全部code不会并发运行GPU任务。按当前code 50单点约5.5分钟估算，64码完整61点可能需要很多天，建议先运行`04`并只计算代表码。

小范围试算：在`05`顶部填写：

```python
SOLVE_CODE = 50
WAVELENGTH_START_NM = 850.0
WAVELENGTH_STOP_NM = 850.0
WAVELENGTH_STEP_NM = 1.0
```

小范围逐点试算时还要设置`SPECTRUM_MODE = "pointwise"`。正式计算保持
`SPECTRUM_MODE = "broadband"`，三个波长覆盖值必须为`None`。宽带模式按code断点：
一个code成功后生成`code_XXXX_fdtd_broadband.ok`，重启脚本会跳过该code。

## 正式输出

- `structures/`：当前 code 俯视图、连续锥台截面和 64 码总览；
- `models/`：独立 FDTD 模型；
- `manifests/`：模型参数清单；
- `results/`：光谱、逐级次功率、能量图和完成标记；
- `logs/`：GPU 检查、运行资源和收敛报告。

能量余量为 `1-T_total-R_total-A`，要求绝对值小于 0.005。网格收敛比较 `T00/R00/T_total/R_total`，相邻配置最大绝对差要求小于 0.01。

蓝宝石对象从`z=0`延伸到下方PML，PML吸收继续向下传播的波，因此表示半无限蓝宝石基底，不表示一层有限厚度蓝宝石薄膜。`04`中的`pml_expanded`会检查扩大上下均匀介质和PML距离后结果是否稳定。

旧版 `build_model.py`、`run_spectrum.py` 和已有 `.fsp` 仅作为历史诊断文件保留。
