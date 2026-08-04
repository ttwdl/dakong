# 固定 512×512 芯片标定工作流

本文件夹只负责一件事：把一块芯片已经确定的逐像素响应整理成不可原地覆盖、可校验、可追溯的 calibration release。V3 Clean 训练和推理只读加载 release，不在训练过程中重新制造响应。

## 0. 第一次阅读顺序

1. 如果这是刚从 Git 克隆的目录，先按第 0.1 节在本机生成完整 release。
2. 第 1 节理解“标定”是什么。
3. 第 2 至 4 节理解当前模拟 release 为什么不严格周期重复。
4. 第 5、6 节认识六个输出文件和数组形状。
5. 第 8 节了解将来怎样替换真实标定。
6. 打开根目录的 `检查标定Release.py`，从上到下阅读每项只读检查。

### 0.1 从 Git 克隆后第一次使用

Git 仓库保存生成 release 所需的脚本、K16 基础响应、几何合同和历史参考 manifest，但不保存运行时 `03_输出`，也不保存两个约 121 MB 的逐像素数组。这样可以避免超过 GitHub 普通文件限制，也避免克隆后出现只有 manifest、没有响应数组的半成品 release。

第一次使用时：

1. 打开 `标定设置.py`。
2. 把 `NEW_RELEASE_NAME` 改成一个新的目录名，例如 `release_512x512_local`。
3. 打开 `生成模拟标定Release.py`，在编辑器中点击“运行”。
4. 把 `RELEASE_TO_CHECK` 改成刚才的新目录名。
5. 打开 `检查标定Release.py` 并点击“运行”。
6. 检查通过后，把 V3 Clean `00_实验设置.py` 中的 `CALIBRATION_RELEASE` 指向该本地目录。

不要在空目录中手动只放一个 `calibration_manifest.json`。生成脚本会一次性写完五个 payload，最后才写 manifest，并且拒绝覆盖已有目录。

## 1. 标定是什么

对于芯片像素 $(i,j)$，标定要得到它对每个波长的响应：

$$
\Phi_{\mathrm{cal}}(:,i,j)
=
\left[
\Phi(\lambda_1,i,j),\ldots,\Phi(\lambda_{121},i,j)
\right].
$$

完整芯片为 $512\times512$，波长从 400 nm 到 1000 nm、间隔 5 nm，因此

$$
\Phi_{\mathrm{cal}}^{\mathrm{full}}
\in\mathbb{R}^{121\times512\times512}.
$$

标定不是训练数据增强。它是制造和测量后确定的硬件属性。真实实验中应先完成标定，再固定 release，最后训练或推理。

## 2. 为什么标定必须独立于训练

若训练期间每轮随机改变芯片响应，网络面对的就不是同一块实际芯片。当前协议因此要求：

- release 生成后只读；
- 训练、验证、测试和整片推理使用同一份 release；
- 场景可以增强，响应不能增强；
- 修改响应内容必须创建新 release，不能静默覆盖旧文件。

只修改训练块大小、步长、每轮样本数、batch size 或场景增强参数，不会改变芯片，所以不需要重新标定。

## 3. 当前 release 是模拟标定，不是假装实测

当前 `release_512x512` 的 `source` 是 `fixed_simulated_calibration`。它用于在真实标定尚未接入时测试完整工作流。

模拟只执行一次，随机种子和所有参数都写进 manifest。它不是每个 epoch 重新生成，也不能在论文中写成真实制造测量。

理想 K16 模板先给出一个 $4\times4$ 周期内 16 种响应：

$$
\Phi_{\mathrm{nominal}}(:,i,j)
=
\Phi_{k(i,j)},
\qquad
k(i,j)=4(i\bmod4)+(j\bmod4).
$$

随后加入一次性固定的制造差异：

$$
\Phi_{\mathrm{sim}}(:,i,j)
=
\Pi_{[0,1]}\!\left[
\Phi_{\mathrm{nominal}}(:,i,j)
\left(1+g_{\mathrm{phase}}(i,j)
+g_{\mathrm{smooth}}(i,j)
+g_{\mathrm{pixel}}(i,j)
\right)
\right].
$$

$\Pi_{[0,1]}$ 表示把透射率投影到 $[0,1]$。

## 4. 为什么同一相位在不同周期也可以不同

### 4.1 phase gain

同一个 $4\times4$ 周期中的 16 个相位可以有不同整体增益，模拟不同滤片类型的系统差异。

### 4.2 smooth spatial field

整个芯片上有缓慢变化的空间场，模拟厚度、材料、照明或工艺随位置平滑变化。

### 4.3 pixel gain

每个像素还有很小的独立固定差异，模拟局部制造和探测器增益变化。

### 4.4 bad pixels

按固定随机种子选择少量坏点。当前模拟合同把坏点响应和不确定度设为零，并在两个掩膜中明确记录。

因此，K16 描述的是 $4\times4$ 几何相位和名义滤片类别，不代表实际标定响应严格周期复制。训练必须裁剪完整逐像素 $\Phi_{\mathrm{cal}}$，不能只拿 16 条模板代替整片标定。

## 5. release 中的六个文件

```text
03_输出/release_512x512
├─ phi_calibrated.npy
├─ calibration_uncertainty.npy
├─ valid_pixel_mask.npy
├─ bad_pixel_mask.npy
├─ chip_geometry.json
└─ calibration_manifest.json
```

### 5.1 phi_calibrated.npy

```text
shape: [121,512,512]
dtype: float32
unit: transmittance
range: [0,1]
```

这是 V3 Clean 训练和推理真正使用的固定逐像素响应。

### 5.2 calibration_uncertainty.npy

```text
shape: [121,512,512]
dtype: float32
```

它记录每个响应值的不确定度尺度。普通模型只把它作为元数据；需要有界响应修正的模型可在明确合同下使用。它不是第二份响应，也不是训练时重新随机采样响应的标准差指令。

### 5.3 valid_pixel_mask.npy 与 bad_pixel_mask.npy

```text
shape: [512,512]
dtype: bool
```

两者必须严格互补：

$$
M_{\mathrm{valid}}=\neg M_{\mathrm{bad}}.
$$

### 5.4 chip_geometry.json

记录：

- 高度和宽度；
- 原点在左上角；
- 行向下增加；
- 列向右增加；
- K16 周期为 4；
- 相位原点坐标。

空间坐标错误会让同一响应块与错误测量位置配对，因此几何信息与响应值同样重要。

### 5.5 calibration_manifest.json

manifest 记录 release 的来源、随机种子、波长范围、响应单位、生成参数、有效点数量、坏点数量和五个 payload 文件的 SHA-256。

manifest 自身的 SHA-256 就是 V3 Clean 当前使用的 release hash。当前固定 release 的 manifest hash 为：

```text
7f606e2eab98a9ab0881bdf14fbc3448ea1ea010f961eede8d89ca004e97d9e4
```

## 6. 当前坐标和波长合同

波长索引 $l=0,\ldots,120$ 对应

$$
\lambda_l=400+5l\ \mathrm{nm}.
$$

数组索引顺序固定为

$$
[\mathrm{wavelength},\mathrm{row},\mathrm{column}].
$$

空间原点为左上角，向下是行正方向，向右是列正方向。真实标定数据若来自其他坐标约定，必须在生成 release 前转换，不能只在 README 中口头说明。

## 7. 怎样生成新的模拟 release

日常只需要打开两个根目录脚本：

- `标定设置.py`：修改模拟参数、新 release 名称和要检查的 release。
- `生成模拟标定Release.py`：点击编辑器“运行”后执行九步生成流程。

内部核心在 `01_代码/generate_release.py`，不接受命令行参数，也不要求用户直接修改。脚本始终禁止覆盖已经存在的输出目录。

若要做新的模拟实验：

1. 打开 `标定设置.py`，修改 `NEW_RELEASE_NAME` 和有依据的模拟参数。
2. 打开 `生成模拟标定Release.py`，点击运行。
3. 不要删除或覆盖旧 release。
4. 生成后把 `RELEASE_TO_CHECK` 改成新目录名，再运行 `检查标定Release.py`。
5. 检查通过后，修改 V3 Clean `00_实验设置.py` 中的 `CALIBRATION_RELEASE`。

随机种子相同、输入资源相同、配置相同，模拟结果应可复现。若源 K16 响应资源变化，即使随机种子相同，也应视为新 release。

`02_标定输入/参考release_512x512` 只保存当前历史 release 的 manifest 和几何信息，方便核对文件合同与 SHA-256。它不是运行时 release，V3 Clean 不会从该目录加载响应。

## 8. 将来怎样替换真实标定

真实标定不应调用模拟扰动公式。应由真实标定处理程序直接生成以下合同：

1. `phi_calibrated.npy`：真实逐像素 121 波段响应，`float32`。
2. `calibration_uncertainty.npy`：由重复测量、拟合残差或其他明确方法得到的不确定度，`float32`、非负。
3. 两个严格互补的 bool 掩膜。
4. 与真实数据一致的几何坐标文件。
5. manifest 中把 `source` 改成明确的真实标定来源，并记录仪器、日期、处理版本、单位和所有文件 SHA-256。

真实标定必须确认：

- 波长顺序是 400 至 1000 nm，而不是反向；
- 步长确实为 5 nm；
- 响应单位与 V3 `ProtocolConfig` 一致；
- 行列没有转置；
- 图像是否被上下或左右翻转；
- 坏点处理与掩膜一致；
- 响应值是否需要暗电流、曝光时间或参考光谱归一化。

仅把一个新 `phi_calibrated.npy` 放进旧目录并保留旧 manifest 是错误做法，检查脚本会报告哈希不一致。

## 9. V3 Clean 怎样使用 release

V3 Clean 从 `00_实验设置.py` 读取 `CALIBRATION_RELEASE`，通过 `decoder_v3/calibration.py` 以只读内存映射加载数组。训练时：

$$
\Phi_p=
\operatorname{Crop}
\left(\Phi_{\mathrm{cal}}^{\mathrm{full}},i,j,P\right).
$$

场景增强后，用同坐标响应块生成测量：

$$
Y_p=A_{\Phi_p}(\widetilde X_p)+\varepsilon_p.
$$

响应块不会被翻转、转置、强度缩放或逐波段扰动。

## 10. 可阅读检查脚本

根目录的 `检查标定Release.py` 是只读脚本。要换检查对象时只修改 `标定设置.py` 的 `RELEASE_TO_CHECK`，然后点击编辑器的运行按钮。

它检查：

1. 六个文件是否齐全。
2. 四个数组的 shape 和 dtype。
3. 响应、不确定度是否包含 NaN 或 Inf。
4. 响应是否在 manifest 声明范围内。
5. 不确定度是否非负。
6. 有效和坏点掩膜是否严格互补。
7. 坏点响应和不确定度是否按当前合同为零。
8. manifest 中有效点和坏点数量。
9. 几何方向、尺寸、周期和相位原点。
10. 五个 payload 文件及 manifest 自身的 SHA-256。
11. V3 Clean 的 `00_实验设置.py` 是否指向同一 release。

检查通过只说明 release 文件自洽，不证明标定仪器准确、测量不确定度估计正确或重建实验已经有效。

## 11. 常见错误

| 现象 | 原因 | 处理 |
|---|---|---|
| release 已存在，禁止覆盖 | 防止破坏可追溯实验 | 使用新目录名 |
| 响应 shape 不是 `[121,512,512]` | 波长、行列或裁剪错误 | 在生成 release 前转换 |
| dtype 是 float64 | 保存格式不符合合同且占用更多内存 | 明确转换为 float32 |
| mask 不互补 | 坏点定义冲突 | 重新生成两个 mask |
| 哈希不匹配 | 文件被单独修改 | 创建新 release 和新 manifest |
| 同相位像素不完全相同 | 这是逐像素制造差异，不一定是错误 | 查看空间变化是否符合标定事实 |
| V3 指向其他目录 | 配置路径没有同步 | 修改 `00_实验设置.py` 的 `CALIBRATION_RELEASE` 后重新检查 |

## 12. 最后记住

标定 release 是固定硬件事实的数字化版本。模拟时也必须“一次生成、完整记录、固定使用”；接入真实标定后，则以实际逐像素测量替换模拟响应，但保持同样严格的形状、单位、几何和哈希合同。
