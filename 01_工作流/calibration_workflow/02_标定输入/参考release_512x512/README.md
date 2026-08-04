# 参考 release 合同

这里保存当前历史 `release_512x512` 的 manifest 和芯片几何信息，仅用于核对生成参数、文件名、形状和 SHA-256。

本目录没有 `phi_calibrated.npy`、`calibration_uncertainty.npy` 和两个掩膜，因此不是可供 V3 Clean 加载的 calibration release，也不能复制到 `03_输出` 冒充完整 release。

从 Git 克隆后，请修改根目录 `标定设置.py` 的 `NEW_RELEASE_NAME`，再运行 `生成模拟标定Release.py` 生成完整本地 release。
