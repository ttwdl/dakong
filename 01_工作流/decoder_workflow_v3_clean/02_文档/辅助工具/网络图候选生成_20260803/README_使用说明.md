# decoder_workflow_v3_clean 十二模型顶刊网络图生图指令

本目录中的 12 份提示词均以当前 `decoder_workflow_v3_clean` 代码为准，但这里只生成候选图片。当前正式图片已经冻结在 `../../../03_资源/十二模型_Full冻结版_20260804`；新候选图必须重新审校，并放入新的日期版本目录，不能覆盖 20260804 冻结图。旧版 V2、`Cal-Lite`、4 阶段 DAUHST 等标注不得混入当前 Full 模型。

## 最简单的使用方法

1. 找到要画的模型编号。
2. 只复制对应 Markdown 中“可直接发送的完整指令”整段，不需要附带任何 `.py` 文件。
3. 不要让生图模型先分析、提问、返回草图或文字清单；要求它直接生成最终图。
4. 只需要最终一张高清科研网络图，使用生图模型默认高清设置，白底，文字和箭头清晰，适合论文排版。

## 当前十二模型

| 编号 | 当前模型名 | 当前合同 |
|---|---|---|
| 01 | DAUHST-Cal-Full | 9 阶段 HyPaNet + HQS + HST |
| 02 | RDLUF-Cal-Full | 9 阶段 RDLGD + MixS2 + 历史交互 |
| 03 | MAUN-Cal-Full | 19 阶段 HQS + FISTA + CSFormer |
| 04 | HerosNet-Cal-Full | 8 阶段 DGDM + HFIM + Recovery Subnet |
| 05 | CPG-RDLUF-Cal-Full | 9 阶段 RDLUF + 16 节点局部相位图 + 有界响应修正 |
| 06 | LADE-DUN-Cal-Full | 9 阶段 GCGAP/Trident + 16 步潜扩散 |
| 07 | SRNet-Cal-Full | 双输入三层 U 形光谱注意力网络 |
| 08 | SPECAT-Cal-Full | 2-1-2 SSM-AB + 累计空间/光谱/响应注意力 |
| 09 | Residual-U-Net-Cal-Full | 64/128/256/512 编码器 + 1024 瓶颈 |
| 10 | Pixel-Calibrated-Full | 完整 Residual U-Net + 9 处 FiLM |
| 11 | DAUHST-SA-Latent-Full | 9 阶段 DAUHST + 每阶段 64 潜通道注意力 |
| 12 | DAUHST-SA-121-Full | 9 阶段 DAUHST + 每阶段显式 121x121 注意力 |

## 直接打开对应提示词

1. [DAUHST-Cal-Full](01_DAUHST-Cal-Full_生图指令.md)
2. [RDLUF-Cal-Full](02_RDLUF-Cal-Full_生图指令.md)
3. [MAUN-Cal-Full](03_MAUN-Cal-Full_生图指令.md)
4. [HerosNet-Cal-Full](04_HerosNet-Cal-Full_生图指令.md)
5. [CPG-RDLUF-Cal-Full](05_CPG-RDLUF-Cal-Full_生图指令.md)
6. [LADE-DUN-Cal-Full](06_LADE-DUN-Cal-Full_生图指令.md)
7. [SRNet-Cal-Full](07_SRNet-Cal-Full_生图指令.md)
8. [SPECAT-Cal-Full](08_SPECAT-Cal-Full_生图指令.md)
9. [Residual-U-Net-Cal-Full](09_Residual-U-Net-Cal-Full_生图指令.md)
10. [Pixel-Calibrated-Full](10_Pixel-Calibrated-Full_生图指令.md)
11. [DAUHST-SA-Latent-Full](11_DAUHST-SA-Latent-Full_生图指令.md)
12. [DAUHST-SA-121-Full](12_DAUHST-SA-121-Full_生图指令.md)

## 统一科学边界

- 当前物理对象是 K16 `4x4` 周期滤片阵列，每个探测器像素对应一个滤片，不是 CASSI 编码孔径或色散系统。
- 输入为单通道宽带测量 `Y [B,1,H,W]` 和逐像素标定响应 `Phi_cal [B,121,H,W]`；输出为 `X_hat [B,121,H,W]`。
- 波长为 400-1000 nm、步长 5 nm，共 121 个波段。
- 结构图只解释方法，不展示或暗示尚未提供的实验性能。
- CPG-RDLUF、Pixel-Calibrated、DAUHST-SA-Latent 和 DAUHST-SA-121 是项目候选/适配，不能画成已发表的独立官方模型。
- 所有旧图只可作为版式参考，不可作为当前结构事实来源。
