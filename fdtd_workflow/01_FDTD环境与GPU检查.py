# -*- coding: utf-8 -*-
"""01：检查Lumerical环境，配置GPU资源并运行最小求解。"""

import json
from pathlib import Path
import time

from common import FDTDConfig, LOGS_DIR, NM, TEMP_DIR, ensure_directories, load_lumapi, nvidia_gpu_info


def configure_gpu_resource(fdtd):
    count = int(fdtd.getresource("FDTD"))
    gpu_index = None
    for index in range(1, count + 1):
        device = str(fdtd.getresource("FDTD", index, "device type"))
        if "GPU" in device.upper():
            gpu_index = index
        fdtd.setresource("FDTD", index, "active", 0)
    if gpu_index is None:
        fdtd.addresource("FDTD")
        gpu_index = int(fdtd.getresource("FDTD"))
        fdtd.setresource("FDTD", gpu_index, "name", "Local GPU")
        fdtd.setresource("FDTD", gpu_index, "hostname", "localhost")
        fdtd.setresource("FDTD", gpu_index, "device type", "GPU")
    fdtd.setresource("FDTD", gpu_index, "active", 1)
    if "GPU" not in str(fdtd.getresource("FDTD", gpu_index, "device type")).upper():
        raise RuntimeError("Lumerical拒绝把计算资源设置为GPU")
    return gpu_index


def build_and_run_smoke_test(fdtd):
    fdtd.deleteall()
    fdtd.addfdtd()
    fdtd.set("dimension", "2D")
    fdtd.set("x span", 500 * NM)
    fdtd.set("y span", 500 * NM)
    fdtd.set("simulation time", 100e-15)
    fdtd.set("mesh accuracy", 1)
    fdtd.addplane()
    fdtd.set("injection axis", "y")
    fdtd.set("direction", "Backward")
    fdtd.set("x span", 500 * NM)
    fdtd.set("y", 100 * NM)
    fdtd.set("wavelength start", 845 * NM)
    fdtd.set("wavelength stop", 855 * NM)
    start = time.perf_counter()
    fdtd.run()
    return time.perf_counter() - start


def check_environment():
    ensure_directories()
    config = FDTDConfig()
    gpu = nvidia_gpu_info()
    if config.gpu_name_contains.lower() not in gpu["name"].lower():
        raise RuntimeError(f"GPU不符合参数要求：{gpu['name']}")
    if gpu["memory_mib"] < 10000:
        raise RuntimeError(f"GPU显存不足10 GB：{gpu['memory_mib']} MiB")

    lumapi = load_lumapi()
    with lumapi.FDTD(hide=True) as fdtd:
        fdtd.cd(str(TEMP_DIR.resolve()))
        index = configure_gpu_resource(fdtd)
        elapsed = build_and_run_smoke_test(fdtd)
        resource = {key: str(fdtd.getresource("FDTD", index, key)) for key in
                    ("name", "hostname", "active", "device type", "solver executable")}
    payload = {"status": "GPU_SMOKE_TEST_PASSED", "gpu": gpu,
               "resource_index": index, "resource": resource, "elapsed_s": elapsed}
    output = LOGS_DIR / "gpu_environment_check.json"
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"GPU检查通过：{gpu['name']}，{gpu['memory_mib']} MiB")
    print(f"GPU日志：{output.resolve()}")
    return output


if __name__ == "__main__":
    check_environment()
