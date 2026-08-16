"""从设置中的训练场景生成 rank-16 锚点；不会读取验证/测试场景。"""
from pathlib import Path
import sys, json, numpy as np, torch
ROOT=Path(__file__).resolve().parent; sys.path.insert(0,str(ROOT/'01_代码'))
from decoder_v10.basis_anchor import build_anchor
from decoder_v10.calibration import CalibrationRelease
from decoder_v10.objectives import freeze_loss_references
from decoder_v10.contracts import SPLIT_SEED
import importlib.util
spec=importlib.util.spec_from_file_location('v10settings',ROOT/'00_实验设置.py'); s=importlib.util.module_from_spec(spec); spec.loader.exec_module(s)
def main():
    manifest=s.ICVL_CACHE/'manifest.json'
    if not manifest.is_file(): raise FileNotFoundError(f'找不到 ICVL manifest: {manifest}')
    data=json.loads(manifest.read_text(encoding='utf-8'))
    paths=[s.ICVL_CACHE/item['cache_file'] for _,item in sorted(data['scenes'].items())]
    order=np.random.default_rng(SPLIT_SEED).permutation(len(paths)); train=[paths[i] for i in order[:162]]
    build_anchor(train,s.BASIS_PATH,512)
    with np.load(s.BASIS_PATH, allow_pickle=False) as anchor_data:
        anchor = torch.from_numpy(anchor_data['E_anchor'].astype(np.float32))
    release = CalibrationRelease(s.CALIBRATION_RELEASE)
    freeze_loss_references(train, release, anchor, s.LOSS_REFERENCE_PATH)
    print(f'已生成光谱基锚点: {s.BASIS_PATH}')
    print(f'已生成冻结 loss 参考: {s.LOSS_REFERENCE_PATH}')
if __name__=='__main__': main()
