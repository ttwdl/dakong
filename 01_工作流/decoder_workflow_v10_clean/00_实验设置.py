"""V10 设置入口：集中记录可修改参数，不启动训练。"""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parent
CODE = ROOT / "01_代码"
if str(CODE) not in sys.path: sys.path.insert(0, str(CODE))
from decoder_v10.contracts import *
ICVL_CACHE = Path(r"G:\dadian\01_工作流\decoder_workflow\03_运行数据\icvl_121_float32_cache")
CALIBRATION_RELEASE = ROOT / "03_资源" / "标定" / "release_256x256_simulation_v1"
BASIS_PATH = ROOT / "03_资源" / "光谱基" / "rank16_training_subspace.npz"
LOSS_REFERENCE_PATH = ROOT / "03_资源" / "光谱基" / "v10_v2_loss_references.json"
RESULT_ROOT = ROOT / "05_结果" / "local_single"
PATCH_SIZE=256; PATCHES_PER_EPOCH=2048; EPOCHS=200; MICRO_BATCH_SIZE=4; EFFECTIVE_BATCH_SIZE=4
USE_BF16=True; LEARNING_RATE=1e-4; MINIMUM_LEARNING_RATE=1e-6; WEIGHT_DECAY=1e-4; VALIDATION_INTERVAL=5
WARMUP_EPOCHS=5; GRADIENT_CLIP=1.0; CHECKPOINT_INTERVAL=25
def show_settings():
    print(f"{PROJECT_VERSION} / {MODEL_IDENTITY}")
    print(f"ICVL_CACHE={ICVL_CACHE}")
    print(f"BASIS_PATH={BASIS_PATH}")
    print("下一步：运行 01_生成训练集光谱基锚点.py，然后运行 02、03、04 验收。")
if __name__ == "__main__": show_settings()
