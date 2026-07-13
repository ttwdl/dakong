# -*- coding: utf-8 -*-
"""04：统一验证网格、监视器距离、PML空间和时域停止条件。"""

import csv
from dataclasses import replace
import importlib.util
import json
from pathlib import Path
import sys

from common import FDTDConfig, LOGS_DIR, RESULTS_DIR, ensure_directories, load_lumapi, require_gpu_resource


def load_script(module_name, filename):
    """按文件名载入03和05，正式运行时不依赖命令行。"""
    spec = importlib.util.spec_from_file_location(module_name, Path(__file__).resolve().parent / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


builder = load_script("fdtd_model_builder", "03_建立FDTD模型.py")
solver = load_script("fdtd_single_solver", "05_FDTD求解并导出.py")


# ======================== 直接运行参数区 ========================
CONVERGENCE_CODE = 50
CONVERGENCE_WAVELENGTH_NM = 850.0
# 蓝宝石侧约880 nm存在接近截止的衍射级次，用它专门测试倏逝场距离。
MONITOR_CONVERGENCE_WAVELENGTH_NM = 880.0
MESH_LEVELS_NM = (15.0, 10.0, 7.5)
# True会删除旧收敛CSV并从第一个算例重新开始；正常续跑保持False。
FRESH_CONVERGENCE = False
# ================================================================


RESULT_FIELDS = ["case", "description", "mesh_nm"] + solver.SPECTRUM_FIELDS
DIFFERENCE_METRICS = ("T00", "R00", "T_total", "R_total")


def build_cases(base):
    """每个算例只改变一类设置，避免无法判断误差来源。"""
    large_domain = dict(z_min_nm=-2600.0, z_max_nm=2800.0)
    return [
        ("mesh15", "局部网格15 nm", replace(base, mesh_nm=MESH_LEVELS_NM[0]),
         CONVERGENCE_WAVELENGTH_NM),
        ("mesh10", "正式基准：局部网格10 nm", replace(base, mesh_nm=MESH_LEVELS_NM[1]),
         CONVERGENCE_WAVELENGTH_NM),
        ("mesh7p5", "局部网格7.5 nm", replace(base, mesh_nm=MESH_LEVELS_NM[2]),
         CONVERGENCE_WAVELENGTH_NM),

        # 先只扩大上下均匀区域，监视器仍保持正式位置，用于隔离计算域/PML距离误差。
        ("domain_large", "扩大上下均匀区域，监视器位置不变",
         replace(base, **large_domain), CONVERGENCE_WAVELENGTH_NM),

        # 三个监视器算例使用同一个大计算域，只改变远场监视器位置。
        # 这样可以判断-700 nm是否仍受接近截止的倏逝级次影响。
        ("monitor_near_cutoff", "880 nm大区域，T=-700 nm，R=1300 nm",
         replace(base, **large_domain), MONITOR_CONVERGENCE_WAVELENGTH_NM),
        ("monitor_mid_cutoff", "880 nm大区域，T=-1000 nm，R=1600 nm",
         replace(base, transmission_monitor_z_nm=-1000.0, reflection_monitor_z_nm=1600.0,
                 **large_domain), MONITOR_CONVERGENCE_WAVELENGTH_NM),
        ("monitor_far_cutoff", "880 nm大区域，T=-1300 nm，R=1900 nm",
         replace(base, transmission_monitor_z_nm=-1300.0, reflection_monitor_z_nm=1900.0,
                 **large_domain), MONITOR_CONVERGENCE_WAVELENGTH_NM),

        # PML层数测试保持其他正式参数不变。
        ("pml16", "PML层数从12增加到16", replace(base, pml_layers=16),
         CONVERGENCE_WAVELENGTH_NM),

        # 更长仿真并收紧自动关断，检查默认1e-6是否过早停止。
        ("longer_decay", "5000 fs，自动关断5e-7",
         replace(base, simulation_time_fs=5000.0, auto_shutoff_min=5e-7),
         CONVERGENCE_WAVELENGTH_NM),
    ]


def read_records(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def save_records(path, records):
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=RESULT_FIELDS)
        writer.writeheader()
        writer.writerows(records)


def metric_differences(first, second):
    return {metric: abs(float(second[metric]) - float(first[metric]))
            for metric in DIFFERENCE_METRICS}


def comparison(name, first, second, tolerance):
    differences = metric_differences(first, second)
    return {"comparison": name, **differences,
            "max_difference": max(differences.values()),
            "passed": max(differences.values()) < tolerance}


def run_convergence():
    ensure_directories()
    base = FDTDConfig()
    output = RESULTS_DIR / f"code_{CONVERGENCE_CODE:04d}_configuration_convergence.csv"
    report = LOGS_DIR / f"code_{CONVERGENCE_CODE:04d}_configuration_convergence_report.csv"
    selected = RESULTS_DIR / "selected_fdtd_config.json"
    if FRESH_CONVERGENCE:
        output.unlink(missing_ok=True)
        report.unlink(missing_ok=True)
        selected.unlink(missing_ok=True)

    records = read_records(output)
    completed = {row["case"] for row in records if row.get("status") == "computed"}
    cases = build_cases(base)
    lumapi = load_lumapi()

    for case_name, description, config, wavelength_nm in cases:
        if case_name in completed:
            print(f"跳过已完成算例：{case_name}")
            continue
        print(f"开始收敛算例：{case_name} - {description}", flush=True)
        model = builder.build_model(
            CONVERGENCE_CODE, config, suffix=f"convergence_{case_name}")
        with lumapi.FDTD(hide=True) as fdtd:
            require_gpu_resource(fdtd)
            fdtd.load(str(model.resolve()))
            row, _ = solver.solve_one(
                fdtd, CONVERGENCE_CODE, config, wavelength_nm,
                solver.engine_log_path(model))
        # 若上次同名算例失败，本次结果替换旧行，避免CSV出现重复case。
        records = [old for old in records if old.get("case") != case_name]
        records.append({"case": case_name, "description": description,
                        "mesh_nm": config.mesh_nm, **row})
        save_records(output, records)
        if row["status"] != "computed":
            raise RuntimeError(f"算例{case_name}未通过自身能量或场衰减检查")

    by_case = {row["case"]: row for row in records if row.get("status") == "computed"}
    required = {name for name, _, _, _ in cases}
    missing = sorted(required - set(by_case))
    if missing:
        raise RuntimeError(f"收敛数据不完整，缺少：{missing}")

    tolerance = base.convergence_tolerance
    comparisons = [
        comparison("mesh15->mesh10", by_case["mesh15"], by_case["mesh10"], tolerance),
        comparison("mesh10->mesh7p5", by_case["mesh10"], by_case["mesh7p5"], tolerance),
        comparison("正式区域->扩大区域", by_case["mesh10"], by_case["domain_large"], tolerance),
        comparison("880 nm监视器-700/+1300 -> -1000/+1600",
                   by_case["monitor_near_cutoff"], by_case["monitor_mid_cutoff"], tolerance),
        comparison("880 nm监视器-1000/+1600 -> -1300/+1900",
                   by_case["monitor_mid_cutoff"], by_case["monitor_far_cutoff"], tolerance),
        comparison("PML 12层->16层", by_case["mesh10"], by_case["pml16"], tolerance),
        comparison("默认衰减->更长更严格衰减",
                   by_case["mesh10"], by_case["longer_decay"], tolerance),
    ]
    report_fields = ["comparison", *DIFFERENCE_METRICS, "max_difference", "passed"]
    with open(report, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=report_fields)
        writer.writeheader()
        writer.writerows(comparisons)

    # 10->7.5 nm必须通过。15->10若也通过，则正式选择更省时间的15 nm。
    fine_mesh_ok = comparisons[1]["passed"]
    other_checks_ok = all(item["passed"] for item in comparisons[2:])
    if not fine_mesh_ok or not other_checks_ok:
        selected.unlink(missing_ok=True)
        failed = [item["comparison"] for item in comparisons if not item["passed"]]
        raise RuntimeError(f"以下收敛项目未通过：{failed}")
    selected_mesh = 15.0 if comparisons[0]["passed"] else 10.0
    selected.write_text(json.dumps({
        "status": "CONVERGENCE_PASSED",
        "code": CONVERGENCE_CODE,
        "wavelength_nm": CONVERGENCE_WAVELENGTH_NM,
        "selected_mesh_nm": selected_mesh,
        "transmission_monitor_z_nm": -700.0,
        "reflection_monitor_z_nm": 1300.0,
        "z_min_nm": base.z_min_nm,
        "z_max_nm": base.z_max_nm,
        "pml_layers": base.pml_layers,
        "simulation_time_fs": base.simulation_time_fs,
        "auto_shutoff_min": base.auto_shutoff_min,
        "tolerance": tolerance,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"收敛结果：{output.resolve()}")
    print(f"对比报告：{report.resolve()}")
    print(f"正式配置：{selected.resolve()}")
    return output


if __name__ == "__main__":
    run_convergence()
