# -*- coding: utf-8 -*-
"""05：逐波长GPU求解一个code，导出功率、衍射级次和图形。"""

import csv
import importlib.util
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

from common import (
    FDTDConfig, FORMAL_CODES, LOGS_DIR, NM, RESULTS_DIR, RUN_CODE, ensure_directories,
    load_code_positions_nm, load_lumapi, model_path, nvidia_gpu_info,
    polarization_angle, require_gpu_resource, save_structure_figure,
)

# ======================== 直接运行参数区 ========================
# broadband：正式光谱，一个code只运行一次；pointwise：逐波长诊断模式。
SPECTRUM_MODE = "broadband"
# False：只计算SOLVE_CODE；True：顺序计算0..63全部code。
SOLVE_ALL_CODES = True
# True：只计算00_FDTD参数.py中FORMAL_CODES列出的代表码。
SOLVE_FORMAL_CODES = False
SOLVE_CODE = RUN_CODE
# True会删除当前code的旧CSV并重新计算；正常断点续算必须保持False。
FRESH_START = False
# None表示使用00_FDTD参数.py中的正式700..1000 nm波段。
# 小范围测试可写成850.0、850.0、1.0。
WAVELENGTH_START_NM = None
WAVELENGTH_STOP_NM = None
WAVELENGTH_STEP_NM = None
# ================================================================


SPECTRUM_FIELDS = [
    "code", "polarization", "nominal_wavelength_nm", "actual_wavelength_nm",
    "T00", "R00", "T_total", "R_total", "A", "energy_error",
    "field_decay", "time_convergence_error", "simulation_time_limit_fs",
    "runtime_s", "status",
]
ORDER_FIELDS = ["code", "polarization", "wavelength_nm", "side", "n", "m", "power"]


def scalar(value):
    array = np.asarray(value).squeeze()
    if array.size != 1:
        raise RuntimeError(f"需要标量，实际形状为{array.shape}")
    return float(np.real(array.reshape(-1)[0]))


def read_csv(path):
    if not path.exists():
        return []
    with open(path, newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, fields, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def grating_orders(fdtd, monitor, total_power, code, polarization, wavelength_nm,
                   frequency_index=None):
    """读取一个频率点的全部传播级次；Lumerical频率编号从1开始。"""
    arguments = (monitor,) if frequency_index is None else (monitor, int(frequency_index))
    strength = np.asarray(fdtd.grating(*arguments)).squeeze()
    n_values = np.asarray(fdtd.gratingn(*arguments)).astype(int).squeeze()
    m_values = np.asarray(fdtd.gratingm(*arguments)).astype(int).squeeze()
    return grating_orders_from_arrays(
        strength, n_values, m_values, monitor, total_power, code, polarization, wavelength_nm)


def grating_orders_from_arrays(strength, n_values, m_values, monitor, total_power,
                               code, polarization, wavelength_nm):
    """把已经投影好的单频率数组转换为逐级次CSV行。"""
    strength = np.asarray(strength).squeeze()
    n_values = np.asarray(n_values).astype(int).squeeze()
    m_values = np.asarray(m_values).astype(int).squeeze()
    rows = []
    if strength.ndim == 2 and n_values.ndim == 1 and m_values.ndim == 1:
        if strength.shape == (len(n_values), len(m_values)):
            iterator = ((n_values[i], m_values[j], strength[i, j])
                        for i in range(len(n_values)) for j in range(len(m_values)))
        elif strength.shape == (len(m_values), len(n_values)):
            iterator = ((n_values[j], m_values[i], strength[i, j])
                        for i in range(len(m_values)) for j in range(len(n_values)))
        else:
            raise RuntimeError(f"无法解释{monitor}衍射矩阵{strength.shape}")
    elif strength.size == n_values.size == m_values.size:
        iterator = zip(n_values.reshape(-1), m_values.reshape(-1), strength.reshape(-1))
    else:
        raise RuntimeError(f"无法解释{monitor}衍射数据")
    zero = None
    for n_order, m_order, fraction in iterator:
        power = total_power * float(np.real(fraction))
        if abs(power) < 1e-14:
            continue
        if int(n_order) == 0 and int(m_order) == 0:
            zero = power
        rows.append({"code": code, "polarization": polarization,
                     "wavelength_nm": f"{wavelength_nm:.6f}", "side": monitor,
                     "n": int(n_order), "m": int(m_order), "power": f"{power:.12g}"})
    if zero is None:
        raise RuntimeError(f"{monitor}中没有找到(0,0)级次")
    return zero, rows


def engine_log_path(model):
    model = Path(model)
    return model.with_name(f"{model.stem}_p0.log")


def read_engine_status(log_path):
    if not Path(log_path).exists():
        raise RuntimeError(f"找不到FDTD引擎日志：{log_path}")
    text = Path(log_path).read_text(encoding="utf-8", errors="replace")
    values = re.findall(r"Auto Shutoff:\s*([0-9.eE+-]+)", text)
    if not values:
        raise RuntimeError("引擎日志中没有Auto Shutoff记录")
    if "Detected GPU" not in text:
        raise RuntimeError("引擎日志没有GPU检测记录；禁止接受CPU结果")
    return float(values[-1])


def extract_power_results(fdtd, code, config, wavelength_nm):
    """读取一次已完成仿真的功率，供时间加长前后独立比较。"""
    frequency = scalar(fdtd.getdata("transmission", "f"))
    actual_wavelength = 299792458.0 / frequency / NM
    t_total = abs(scalar(fdtd.transmission("transmission")))
    r_total = abs(scalar(fdtd.transmission("reflection")))
    top_flux = abs(scalar(fdtd.transmission("absorption_top")))
    bottom_flux = abs(scalar(fdtd.transmission("absorption_bottom")))
    absorption = max(0.0, top_flux - bottom_flux)
    t00, t_orders = grating_orders(fdtd, "transmission", t_total, code,
                                    config.polarization, wavelength_nm)
    r00, r_orders = grating_orders(fdtd, "reflection", r_total, code,
                                    config.polarization, wavelength_nm)
    return {
        "actual_wavelength": actual_wavelength,
        "T00": t00, "R00": r00, "T_total": t_total, "R_total": r_total,
        "A": absorption, "energy_error": 1.0 - t_total - r_total - absorption,
        "orders": t_orders + r_orders,
    }


def solve_one(fdtd, code, config, wavelength_nm, log_path,
              initial_simulation_limit_fs=None, previous_power=None):
    # 大部分波长在4000 fs前自动结束。若长波共振仍未衰减，则只对该波长
    # 自动增加时间上限；达到1e-6后仍会提前停止，不会固定跑满12000 fs。
    simulation_limit_fs = (float(initial_simulation_limit_fs)
                           if initial_simulation_limit_fs is not None
                           else config.simulation_time_fs)
    runtime = 0.0
    time_convergence_error = float("nan")
    time_converged = False
    while True:
        fdtd.switchtolayout()
        fdtd.select("FDTD")
        fdtd.set("simulation time", simulation_limit_fs * 1e-15)
        fdtd.set("auto shutoff min", config.auto_shutoff_min)
        fdtd.select("source")
        fdtd.set("polarization angle", polarization_angle(config.polarization))
        fdtd.set("wavelength start", (wavelength_nm - config.source_half_span_nm) * NM)
        fdtd.set("wavelength stop", (wavelength_nm + config.source_half_span_nm) * NM)
        start = time.perf_counter()
        fdtd.run()
        runtime += time.perf_counter() - start
        decay = read_engine_status(log_path)
        power = extract_power_results(fdtd, code, config, wavelength_nm)
        if previous_power is not None:
            time_convergence_error = max(
                abs(power[key] - previous_power[key])
                for key in ("T00", "R00", "T_total", "R_total", "A"))
            time_converged = time_convergence_error < config.convergence_tolerance
        if decay <= 1.05 * config.auto_shutoff_min:
            break
        if time_converged:
            print(f"{wavelength_nm:g} nm关断值仍为{decay:.3g}，但功率加时变化"
                  f"={time_convergence_error:.3g}，接受时间收敛结果", flush=True)
            break
        if simulation_limit_fs >= config.max_simulation_time_fs:
            break
        next_limit = min(2.0 * simulation_limit_fs, config.max_simulation_time_fs)
        print(f"{wavelength_nm:g} nm场衰减={decay:.3g}，"
              f"自动把时间上限增加到{next_limit:g} fs", flush=True)
        previous_power = power
        simulation_limit_fs = next_limit
    energy_ok = abs(power["energy_error"]) < config.energy_tolerance
    decay_ok = decay <= 1.05 * config.auto_shutoff_min
    status = "computed" if energy_ok and (decay_ok or time_converged) else (
        "energy_failed" if not energy_ok else "decay_failed")
    row = {
        "code": code, "polarization": config.polarization,
        "nominal_wavelength_nm": f"{wavelength_nm:.6f}",
        "actual_wavelength_nm": f"{power['actual_wavelength']:.6f}",
        "T00": f"{power['T00']:.12g}", "R00": f"{power['R00']:.12g}",
        "T_total": f"{power['T_total']:.12g}", "R_total": f"{power['R_total']:.12g}",
        "A": f"{power['A']:.12g}", "energy_error": f"{power['energy_error']:.12g}",
        "field_decay": f"{decay:.12g}",
        "time_convergence_error": f"{time_convergence_error:.12g}",
        "simulation_time_limit_fs": f"{simulation_limit_fs:g}",
        "runtime_s": f"{runtime:.3f}", "status": status,
    }
    return row, power["orders"]


def configure_broadband_monitors(fdtd, config):
    """让四个监视器严格按5 nm等波长采样，而不是默认等频率采样。"""
    point_count = len(config.wavelengths_nm())
    for monitor in ("transmission", "reflection", "absorption_top", "absorption_bottom"):
        fdtd.select(monitor)
        fdtd.set("override global monitor settings", 1)
        fdtd.set("use source limits", 0)
        fdtd.set("use wavelength spacing", 1)
        fdtd.set("minimum wavelength", config.wavelength_start_nm * NM)
        fdtd.set("maximum wavelength", config.wavelength_stop_nm * NM)
        fdtd.set("frequency points", point_count)


def extract_broadband_results(fdtd, code, config):
    """把一次宽带仿真拆成61行光谱和每个波长的传播衍射级次。"""
    frequency = np.asarray(fdtd.getdata("transmission", "f")).reshape(-1)
    wavelength = 299792458.0 / frequency / NM
    t_total = np.abs(np.asarray(fdtd.transmission("transmission")).reshape(-1))
    r_total = np.abs(np.asarray(fdtd.transmission("reflection")).reshape(-1))
    top_flux = np.abs(np.asarray(fdtd.transmission("absorption_top")).reshape(-1))
    bottom_flux = np.abs(np.asarray(fdtd.transmission("absorption_bottom")).reshape(-1))
    lengths = {len(frequency), len(t_total), len(r_total), len(top_flux), len(bottom_flux)}
    if lengths != {len(config.wavelengths_nm())}:
        raise RuntimeError(f"宽带监视器点数不一致：{lengths}")

    # 一次向量调用完成全部61点投影。逐频率调用会重复远场计算，慢约十分钟。
    indices = np.arange(1, len(frequency) + 1, dtype=float)
    grating_data = {}
    for monitor in ("transmission", "reflection"):
        grating_data[monitor] = (
            np.asarray(fdtd.grating(monitor, indices)),
            np.asarray(fdtd.gratingn(monitor, indices)).astype(int),
            np.asarray(fdtd.gratingm(monitor, indices)).astype(int),
        )

    rows = []
    order_rows = []
    for index in range(len(frequency)):
        actual_wavelength = float(wavelength[index])
        nominal_wavelength = config.wavelengths_nm()[
            int(np.argmin(np.abs(np.asarray(config.wavelengths_nm()) - actual_wavelength)))]
        absorption = max(0.0, float(top_flux[index] - bottom_flux[index]))
        tg, tn, tm = grating_data["transmission"]
        rg, rn, rm = grating_data["reflection"]
        t00, transmission_orders = grating_orders_from_arrays(
            tg[:, :, index], tn[:, index], tm[:, index], "transmission",
            float(t_total[index]), code, config.polarization, nominal_wavelength)
        r00, reflection_orders = grating_orders_from_arrays(
            rg[:, :, index], rn[:, index], rm[:, index], "reflection",
            float(r_total[index]), code, config.polarization, nominal_wavelength)
        error = 1.0 - float(t_total[index]) - float(r_total[index]) - absorption
        rows.append({
            "code": code, "polarization": config.polarization,
            "nominal_wavelength_nm": f"{nominal_wavelength:.6f}",
            "actual_wavelength_nm": f"{actual_wavelength:.6f}",
            "T00": f"{t00:.12g}", "R00": f"{r00:.12g}",
            "T_total": f"{float(t_total[index]):.12g}",
            "R_total": f"{float(r_total[index]):.12g}",
            "A": f"{absorption:.12g}", "energy_error": f"{error:.12g}",
        })
        order_rows.extend(transmission_orders + reflection_orders)
    rows.sort(key=lambda row: float(row["nominal_wavelength_nm"]))
    order_rows.sort(key=lambda row: (float(row["wavelength_nm"]), row["side"], int(row["n"]), int(row["m"])))
    if len({row["nominal_wavelength_nm"] for row in rows}) != len(rows):
        raise RuntimeError("宽带波长映射出现重复点")
    return rows, order_rows


def broadband_difference(previous_rows, current_rows):
    """比较两次不同时长的完整光谱，返回所有功率量的最大绝对差。"""
    previous = {row["nominal_wavelength_nm"]: row for row in previous_rows}
    current = {row["nominal_wavelength_nm"]: row for row in current_rows}
    if previous.keys() != current.keys():
        return float("inf")
    return max(abs(float(current[wl][key]) - float(previous[wl][key]))
               for wl in current for key in ("T00", "R00", "T_total", "R_total", "A"))


def solve_broadband(code=RUN_CODE, config=FDTDConfig(), input_model=None, fresh=False):
    """一个code只运行一次宽带FDTD；成功后原子式替换正式CSV。"""
    ensure_directories()
    config.validate()
    input_model = Path(input_model) if input_model else model_path(code, config)
    if not input_model.exists():
        raise FileNotFoundError(f"模型不存在：{input_model}")
    marker = RESULTS_DIR / f"code_{code:04d}_fdtd_broadband.ok"
    if marker.exists() and not fresh:
        print(f"code {code}宽带结果已完成，跳过", flush=True)
        return RESULTS_DIR / f"code_{code:04d}_fdtd_spectrum.csv"
    if fresh:
        marker.unlink(missing_ok=True)

    save_structure_figure(code, config, load_code_positions_nm(code, config))
    lumapi = load_lumapi()
    runtime = 0.0
    simulation_limit_fs = config.simulation_time_fs
    previous_rows = None
    time_error = float("nan")
    time_converged = False
    with lumapi.FDTD(hide=True) as fdtd:
        require_gpu_resource(fdtd)
        fdtd.load(str(input_model.resolve()))
        while True:
            fdtd.switchtolayout()
            configure_broadband_monitors(fdtd, config)
            fdtd.select("FDTD")
            fdtd.set("simulation time", simulation_limit_fs * 1e-15)
            fdtd.set("auto shutoff min", config.auto_shutoff_min)
            fdtd.select("source")
            fdtd.set("polarization angle", polarization_angle(config.polarization))
            fdtd.set("wavelength start", config.wavelength_start_nm * NM)
            fdtd.set("wavelength stop", config.wavelength_stop_nm * NM)
            start = time.perf_counter()
            fdtd.run()
            runtime += time.perf_counter() - start
            decay = read_engine_status(engine_log_path(input_model))
            rows, order_rows = extract_broadband_results(fdtd, code, config)
            if previous_rows is not None:
                time_error = broadband_difference(previous_rows, rows)
                time_converged = time_error < config.convergence_tolerance
            if decay <= 1.05 * config.auto_shutoff_min or time_converged:
                break
            if simulation_limit_fs >= config.max_simulation_time_fs:
                break
            previous_rows = rows
            simulation_limit_fs = min(2.0 * simulation_limit_fs, config.max_simulation_time_fs)
            print(f"code {code}宽带场衰减={decay:.3g}，自动增加到"
                  f"{simulation_limit_fs:g} fs验证时间收敛", flush=True)

    decay_ok = decay <= 1.05 * config.auto_shutoff_min or time_converged
    for row in rows:
        row["field_decay"] = f"{decay:.12g}"
        row["time_convergence_error"] = f"{time_error:.12g}"
        row["simulation_time_limit_fs"] = f"{simulation_limit_fs:g}"
        row["runtime_s"] = f"{runtime:.3f}"
        row["status"] = ("computed" if abs(float(row["energy_error"])) < config.energy_tolerance
                         and decay_ok else ("energy_failed" if abs(float(row["energy_error"]))
                         >= config.energy_tolerance else "decay_failed"))
    failed = [row for row in rows if row["status"] != "computed"]
    if failed:
        raise RuntimeError(f"code {code}宽带结果有{len(failed)}个点未通过，旧正式CSV保持不变")

    spectrum_path = RESULTS_DIR / f"code_{code:04d}_fdtd_spectrum.csv"
    orders_path = RESULTS_DIR / f"code_{code:04d}_fdtd_orders.csv"
    write_csv(spectrum_path, SPECTRUM_FIELDS, rows)
    write_csv(orders_path, ORDER_FIELDS, order_rows)
    save_plots(code, spectrum_path)
    (LOGS_DIR / f"code_{code:04d}_gpu_run.json").write_text(json.dumps({
        "mode": "broadband", "gpu": nvidia_gpu_info(), "model": str(input_model.resolve()),
        "wavelength_count": len(rows), "runtime_s": runtime,
        "field_decay": decay, "time_convergence_error": time_error,
        "simulation_time_limit_fs": simulation_limit_fs,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    marker.write_text("GPU FDTD broadband spectrum completed.\n", encoding="ascii")
    print(f"code {code}宽带光谱完成：{spectrum_path.resolve()}", flush=True)
    return spectrum_path


def save_plots(code, spectrum_path):
    import matplotlib.pyplot as plt
    rows = [row for row in read_csv(spectrum_path) if row["status"] in {"computed", "energy_failed"}]
    if not rows:
        return []
    rows.sort(key=lambda row: float(row["nominal_wavelength_nm"]))
    wavelength = np.array([float(row["nominal_wavelength_nm"]) for row in rows])
    values = {key: np.array([float(row[key]) for row in rows])
              for key in ("T00", "R00", "T_total", "R_total", "A", "energy_error")}
    outputs = []
    for filename, keys, ylabel in (
        ("T00_R00", ("T00", "R00"), "Zero-order power"),
        ("total_power", ("T_total", "R_total", "A"), "Normalized power"),
        ("energy_error", ("energy_error",), "Energy error"),
    ):
        fig, ax = plt.subplots(figsize=(7.5, 4.5), constrained_layout=True)
        for key in keys:
            ax.plot(wavelength, values[key], label=key, linewidth=1.5,
                    marker="o", markersize=3.5)
        ax.set(xlabel="Wavelength (nm)", ylabel=ylabel, title=f"FDTD code {code}")
        ax.grid(True, alpha=0.25)
        ax.legend()
        output = RESULTS_DIR / f"code_{code:04d}_{filename}.png"
        fig.savefig(output, dpi=180)
        plt.close(fig)
        outputs.append(output)
    return outputs


def solve_spectrum(code=RUN_CODE, config=FDTDConfig(), input_model=None, wavelengths=None, fresh=False):
    """顺序求解一个code；结果逐波长落盘，中断后可继续。"""
    ensure_directories()
    config.validate()
    input_model = Path(input_model) if input_model else model_path(code, config)
    if not input_model.exists():
        raise FileNotFoundError(f"模型不存在：{input_model}")
    positions = load_code_positions_nm(code, config)
    save_structure_figure(code, config, positions)
    spectrum_path = RESULTS_DIR / f"code_{code:04d}_fdtd_spectrum.csv"
    orders_path = RESULTS_DIR / f"code_{code:04d}_fdtd_orders.csv"
    if fresh:
        spectrum_path.unlink(missing_ok=True)
        orders_path.unlink(missing_ok=True)
        (RESULTS_DIR / f"code_{code:04d}_fdtd_solve.ok").unlink(missing_ok=True)
    rows = read_csv(spectrum_path)
    order_rows = read_csv(orders_path)
    completed = {float(row["nominal_wavelength_nm"]) for row in rows if row["status"] == "computed"}
    wavelengths = list(wavelengths if wavelengths is not None else config.wavelengths_nm())
    lumapi = load_lumapi()
    gpu = nvidia_gpu_info()
    with lumapi.FDTD(hide=True) as fdtd:
        require_gpu_resource(fdtd)
        fdtd.load(str(input_model.resolve()))
        fdtd.switchtolayout()
        fdtd.setglobalmonitor("use source limits", 1)
        fdtd.setglobalmonitor("frequency points", 1)
        for wavelength_nm in wavelengths:
            if float(wavelength_nm) in completed:
                continue
            nominal = f"{float(wavelength_nm):.6f}"
            old_row = next((old for old in rows
                            if old.get("code") == str(code)
                            and old.get("polarization") == config.polarization
                            and old.get("nominal_wavelength_nm") == nominal), None)
            previous_power = None
            initial_limit = None
            if old_row and old_row.get("status") == "decay_failed":
                previous_power = {key: float(old_row[key])
                                  for key in ("T00", "R00", "T_total", "R_total", "A")}
                old_limit = float(old_row.get("simulation_time_limit_fs")
                                  or config.simulation_time_fs)
                initial_limit = min(2.0 * old_limit, config.max_simulation_time_fs)
                print(f"{wavelength_nm:g} nm复用旧{old_limit:g} fs结果，"
                      f"直接从{initial_limit:g} fs续做时间收敛", flush=True)
            row, new_orders = solve_one(fdtd, code, config, float(wavelength_nm),
                                         engine_log_path(input_model), initial_limit,
                                         previous_power)
            # 失败点重算时替换旧行与旧级次，确保断点CSV中每个波长只有一份数据。
            rows = [old for old in rows
                    if not (old.get("code") == str(code)
                            and old.get("polarization") == config.polarization
                            and old.get("nominal_wavelength_nm") == nominal)]
            order_rows = [old for old in order_rows
                          if not (old.get("code") == str(code)
                                  and old.get("polarization") == config.polarization
                                  and old.get("wavelength_nm") == nominal)]
            rows.append(row)
            order_rows.extend(new_orders)
            write_csv(spectrum_path, SPECTRUM_FIELDS, rows)
            write_csv(orders_path, ORDER_FIELDS, order_rows)
            print(f"code={code} wl={wavelength_nm:g} nm T00={row['T00']} status={row['status']}", flush=True)
    save_plots(code, spectrum_path)
    log = LOGS_DIR / f"code_{code:04d}_gpu_run.json"
    log.write_text(json.dumps({"gpu": gpu, "model": str(input_model.resolve()),
                               "wavelength_count": len(wavelengths)}, ensure_ascii=False, indent=2), encoding="utf-8")
    failed = [row for row in rows if row["status"] != "computed"]
    marker = RESULTS_DIR / f"code_{code:04d}_fdtd_solve.ok"
    if failed:
        marker.unlink(missing_ok=True)
        counts = {}
        for failed_row in failed:
            counts[failed_row["status"]] = counts.get(failed_row["status"], 0) + 1
        raise RuntimeError(f"存在未通过能量或时间收敛检查的波长：{counts}")
    marker.write_text("GPU FDTD spectrum completed.\n", encoding="ascii")
    return spectrum_path


def load_builder_module():
    """模型缺失时直接载入03脚本，不通过命令行启动子进程。"""
    path = Path(__file__).resolve().parent / "03_建立FDTD模型.py"
    spec = importlib.util.spec_from_file_location("fdtd_direct_builder", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


if __name__ == "__main__":
    config = FDTDConfig()
    if SPECTRUM_MODE not in {"broadband", "pointwise"}:
        raise ValueError("SPECTRUM_MODE只能是broadband或pointwise")
    wavelengths = None
    if any(value is not None for value in
           (WAVELENGTH_START_NM, WAVELENGTH_STOP_NM, WAVELENGTH_STEP_NM)):
        start = WAVELENGTH_START_NM if WAVELENGTH_START_NM is not None else config.wavelength_start_nm
        stop = WAVELENGTH_STOP_NM if WAVELENGTH_STOP_NM is not None else config.wavelength_stop_nm
        step = WAVELENGTH_STEP_NM if WAVELENGTH_STEP_NM is not None else config.wavelength_step_nm
        wavelengths = np.arange(start, stop + 0.1 * step, step)
    if SOLVE_ALL_CODES and SOLVE_FORMAL_CODES:
        raise ValueError("SOLVE_ALL_CODES和SOLVE_FORMAL_CODES不能同时为True")
    codes = range(64) if SOLVE_ALL_CODES else (FORMAL_CODES if SOLVE_FORMAL_CODES else (SOLVE_CODE,))
    builder = None
    for code in codes:
        expected_model = model_path(code, config)
        if not expected_model.exists():
            print(f"code {code}模型不存在，先自动建立模型", flush=True)
            builder = builder or load_builder_module()
            builder.build_model(code, config)
        print(f"开始求解code {code}/63", flush=True)
        if SPECTRUM_MODE == "broadband":
            if wavelengths is not None:
                raise ValueError("broadband模式直接读取00中的完整波段，顶部波长覆盖必须保持None")
            solve_broadband(code, config, expected_model, fresh=FRESH_START)
        else:
            solve_spectrum(code, config, expected_model, wavelengths, fresh=FRESH_START)
