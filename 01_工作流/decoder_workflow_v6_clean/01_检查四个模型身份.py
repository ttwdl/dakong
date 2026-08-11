"""第1步：检查四实验身份、初始权重、独立阶段和历史依赖。"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import torch


ROOT = Path(__file__).resolve().parent
CODE = ROOT / "01_代码"
sys.path.insert(0, str(CODE))

from decoder_v6.models import EXPERIMENTS, build_v6_model  # noqa: E402


def state_hash(model: torch.nn.Module) -> str:
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode("utf-8"))
        digest.update(value.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest().upper()


def equal_state(first: torch.nn.Module, second: torch.nn.Module) -> bool:
    left, right = first.state_dict(), second.state_dict()
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


def main() -> None:
    models = {name: build_v6_model(name) for name in EXPERIMENTS}
    assert len(models["v6_5stage_clean"].denoisers) == 5
    assert len(models["v6_7stage_clean"].denoisers) == 7
    assert equal_state(models["v6_5stage_clean"], models["v6_5stage_mixed"])
    assert equal_state(models["v6_7stage_clean"], models["v6_7stage_mixed"])
    for model in models.values():
        assert len({id(item) for item in model.denoisers}) == model.stages

    model_source = (CODE / "decoder_v6" / "models" / "calibrated_spatial_spectral_lite.py").read_text(encoding="utf-8")
    common_source = (CODE / "decoder_v6" / "models" / "common_blocks.py").read_text(encoding="utf-8")
    import_lines = "\n".join(
        line for line in (model_source + "\n" + common_source).splitlines()
        if line.lstrip().startswith(("from ", "import "))
    ).lower()
    for forbidden in ("decoder_v5", ".maun ", ".maun_x ", "shuffle_pyramid_no_momentum"):
        assert forbidden not in import_lines, f"发现历史运行时依赖：{forbidden}"

    result = {
        name: {
            "stages": model.stages,
            "noise_identity": model.noise_identity,
            "parameters": sum(parameter.numel() for parameter in model.parameters()),
            "state_sha256": state_hash(model),
        }
        for name, model in models.items()
    }
    report_dir = ROOT / "03_检查报告"
    report_dir.mkdir(parents=True, exist_ok=True)
    (report_dir / "V6四模型身份检查.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print("\n通过：四身份、同阶段同初值、阶段参数独立、无历史模型运行时依赖。")


if __name__ == "__main__":
    main()
