# -*- coding: utf-8 -*-
"""Prepare and optionally launch COMSOL/Lumerical validation cases."""

import csv
import json
import os
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

from diagnostics_common import (
    DIAGNOSTICS_ROOT,
    current_material_row,
    load_current_library,
    normal_incidence_tmm_transmission,
    read_json,
    write_json,
    write_rows,
)
from rcwa_common import calculate_t00_for_one_case


ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = DIAGNOSTICS_ROOT / "cross_solver"
DECISION_FILE = DIAGNOSTICS_ROOT / "numerical_decision.json"
RESULT_FIELDS = [
    "solver", "code", "wavelength_nm", "polarization", "amplitude_real",
    "amplitude_imag", "power", "is_zero_order", "status",
]


def find_executable(environment_name, command_names, known_paths=()):
    configured = os.environ.get(environment_name)
    if configured and Path(configured).exists():
        return str(Path(configured))
    for command in command_names:
        found = shutil.which(command)
        if found:
            return found
    for path in known_paths:
        if Path(path).exists():
            return str(Path(path))
    return None


def build_manifest():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    decision = read_json(DECISION_FILE, {})
    order = int(decision.get("production_order", 15))
    grid_n = int(decision.get("production_grid", 240))
    feature_wavelength = float(decision.get("feature_center_nm", 870.0))
    wavelengths = sorted({850.0, feature_wavelength})
    p, phi_data, geometry = load_current_library()[:3]
    cases = []
    for code in [0, 14, 48]:
        count = int(geometry["hole_counts"][code])
        positions = [
            [float(x), float(y)]
            for x, y in np.asarray(geometry["hole_positions_nm"][code])[:count]
        ]
        for wavelength in wavelengths:
            material = current_material_row(wavelength)
            cases.append({
                "code": code,
                "wavelength_nm": wavelength,
                "hole_count": count,
                "hole_positions_nm": positions,
                "si_n": material["si_n"],
                "si_k": material["si_k"],
                "substrate_n": material["substrate_n"],
            })
    manifest = {
        "status": "ASSUMED_MATERIAL_CROSS_SOLVER_VALIDATION",
        "geometry": {
            "material_platform": p.get("MATERIAL_PLATFORM", "UNKNOWN"),
            "silicon_orientation": p.get("SILICON_ORIENTATION", "UNKNOWN"),
            "substrate_material": p.get("SUBSTRATE_MATERIAL", "UNKNOWN"),
            "sapphire_cut": p.get("SAPPHIRE_CUT", "TBD_FROM_SUPPLIER"),
            "period_nm": float(p["derived_params"]()["period_nm"]),
            "film_thickness_nm": float(p["FILM_THICKNESS_NM"]),
            "hole_depth_nm": float(p["HOLE_DEPTH_NM"]),
            "hole_top_diameter_nm": float(p["HOLE_TOP_DIAMETER_NM"]),
            "hole_bottom_diameter_nm": float(p["HOLE_BOTTOM_DIAMETER_NM"]),
            "taper_slice_count": int(p["TAPER_SLICE_COUNT"]),
            "stack": "semi-infinite air / stepped blind-hole silicon / semi-infinite substrate",
            "backside_included": False,
        },
        "rcwa": {"order": order, "geometry_grid": grid_n},
        "cases": cases,
        "acceptance": {
            "bare_film_tmm_absolute_error": 0.005,
            "absolute_T00_solver_difference": 0.02,
            "pair_difference_relative_error": 0.20,
            "pair_difference_absolute_floor": 0.001,
        },
        "output_contract": RESULT_FIELDS,
    }
    write_json(OUT_DIR / "validation_manifest.json", manifest)
    return manifest, geometry


def run_rcwa_reference(manifest, geometry):
    rows = []
    for case in manifest["cases"]:
        code = int(case["code"])
        wavelength = float(case["wavelength_nm"])
        material = current_material_row(wavelength)
        details = calculate_t00_for_one_case(
            code=code,
            wavelength_nm=wavelength,
            material_row=material,
            positions_nm=geometry["hole_positions_nm"][code],
            hole_count=int(geometry["hole_counts"][code]),
            rcwa_order=[manifest["rcwa"]["order"], manifest["rcwa"]["order"]],
            grid_n=manifest["rcwa"]["geometry_grid"],
            return_details=True,
        )
        for polarization, amplitude, power in [
            ("s", details["s_amplitude"], details["T_s"]),
            ("p", details["p_amplitude"], details["T_p"]),
        ]:
            rows.append({
                "solver": "TORCWA", "code": code, "wavelength_nm": wavelength,
                "polarization": polarization, "amplitude_real": amplitude.real,
                "amplitude_imag": amplitude.imag, "power": power,
                "is_zero_order": True, "status": "computed",
            })
        if code == 0:
            amplitude, power = normal_incidence_tmm_transmission(
                wavelength,
                complex(material["si_n"], material["si_k"]),
                manifest["geometry"]["film_thickness_nm"],
                material["substrate_n"],
            )
            for polarization in ["s", "p"]:
                rows.append({
                    "solver": "TMM", "code": code, "wavelength_nm": wavelength,
                    "polarization": polarization, "amplitude_real": amplitude.real,
                    "amplitude_imag": amplitude.imag, "power": power,
                    "is_zero_order": True, "status": "analytic",
                })
    write_rows(OUT_DIR / "rcwa_tmm_reference.csv", RESULT_FIELDS, rows)
    return rows


def lsf_quote(value):
    return str(value).replace("\\", "/").replace('"', '\\"')


def generate_lumerical_script(manifest):
    # Lumerical 2025 R2 safe mode only permits a small set of output
    # extensions.  Write CSV-formatted text in the solver, then promote it to
    # the output contract from Python after a successful run.
    result_file = lsf_quote(OUT_DIR / "lumerical_results.txt")
    lines = [
        "# Auto-generated zero-order validation. Units are meters.",
        f'result_file="{result_file}";',
        'write(result_file,"solver,code,wavelength_nm,polarization,amplitude_real,amplitude_imag,power,is_zero_order,status");',
    ]
    geometry = manifest["geometry"]
    period = geometry["period_nm"] * 1e-9
    film = geometry["film_thickness_nm"] * 1e-9
    depth = geometry["hole_depth_nm"] * 1e-9
    residual = film - depth
    slices = geometry["taper_slice_count"]
    for case in manifest["cases"]:
        for polarization, angle in [("p", 0), ("s", 90)]:
            wavelength = case["wavelength_nm"] * 1e-9
            wavelength_half_span = 2.5e-9
            lines.extend([
                "deleteall;",
                "addfdtd;",
                f'set(\"x span\",{period}); set(\"y span\",{period}); set(\"z min\",{-2e-6}); set(\"z max\",{film + 1.5e-6});',
                'set(\"x min bc\",\"Periodic\"); set(\"x max bc\",\"Periodic\"); set(\"y min bc\",\"Periodic\"); set(\"y max bc\",\"Periodic\");',
                'set(\"z min bc\",\"PML\"); set(\"z max bc\",\"PML\"); set(\"mesh accuracy\",3); set(\"simulation time\",4000e-15);',
                f'addrect; set(\"name\",\"substrate\"); set(\"x span\",{period}); set(\"y span\",{period}); set(\"z min\",{-2e-6}); set(\"z max\",0); set(\"index\",{case["substrate_n"]});',
                f'addrect; set(\"name\",\"silicon\"); set(\"x span\",{period}); set(\"y span\",{period}); set(\"z min\",0); set(\"z max\",{film}); set(\"index\",{case["si_n"]}+1i*{case["si_k"]});',
            ])
            for slice_index in range(slices):
                fraction = (slice_index + 0.5) / slices
                diameter_nm = geometry["hole_top_diameter_nm"] + (geometry["hole_bottom_diameter_nm"] - geometry["hole_top_diameter_nm"]) * fraction
                radius = diameter_nm * 0.5e-9
                z_min = residual + slice_index * depth / slices
                z_max = residual + (slice_index + 1) * depth / slices
                for hole_index, (x_nm, y_nm) in enumerate(case["hole_positions_nm"]):
                    lines.append(
                        f'addcircle; set(\"name\",\"air_{case["code"]}_{slice_index}_{hole_index}\"); '
                        f'set(\"x\",{x_nm * 1e-9}); set(\"y\",{y_nm * 1e-9}); set(\"radius\",{radius}); '
                        f'set(\"z min\",{z_min}); set(\"z max\",{z_max}); set(\"material\",\"<Object defined dielectric>\"); set(\"index\",1); '
                        'set(\"override mesh order from material database\",1); set(\"mesh order\",1);'
                    )
            lines.extend([
                f'addplane; set(\"name\",\"source\"); set(\"injection axis\",\"z\"); set(\"direction\",\"Backward\"); set(\"x span\",{period}); set(\"y span\",{period}); set(\"z\",{film + 0.8e-6});',
                f'set(\"wavelength start\",{wavelength - wavelength_half_span}); set(\"wavelength stop\",{wavelength + wavelength_half_span}); set(\"polarization angle\",{angle});',
                'setglobalmonitor("use source limits",1); setglobalmonitor("frequency points",1);',
                f'addpower; set(\"name\",\"transmission\"); set(\"monitor type\",7); set(\"x span\",{period}); set(\"y span\",{period}); set(\"z\",{-0.8e-6});',
                "run;",
                'Ttotal=abs(transmission("transmission"));',
                'orders=grating("transmission"); n=gratingn("transmission"); m=gratingm("transmission");',
                'zero_index=find((n==0) & (m==0)); T00=Ttotal*orders(zero_index);',
                f'write(result_file,"LUMERICAL,{case["code"]},{case["wavelength_nm"]},{polarization},nan,nan,"+num2str(T00)+",true,computed");',
            ])
    lines.append("exit;")
    filename = OUT_DIR / "lumerical_validation.lsf"
    filename.write_text("\n".join(lines), encoding="utf-8")
    return filename


def promote_lumerical_results(expected_rows):
    raw_file = OUT_DIR / "lumerical_results.txt"
    csv_file = OUT_DIR / "lumerical_results.csv"
    if not raw_file.exists():
        return False, "missing lumerical_results.txt"

    with open(raw_file, "r", newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    if not rows or set(RESULT_FIELDS) - set(rows[0]):
        return False, "invalid Lumerical result header or empty result set"

    if len(rows) != expected_rows:
        return False, f"incomplete Lumerical results ({len(rows)}/{expected_rows})"
    write_rows(csv_file, RESULT_FIELDS, rows)
    return True, f"results_{len(rows)}"


def lumerical_script_error():
    report = OUT_DIR / "lumerical_validation.xml"
    if not report.exists():
        return None
    try:
        root = ET.parse(report).getroot()
    except ET.ParseError as exc:
        return f"invalid XML report: {exc}"
    error = root.find(".//error")
    if error is None:
        return None
    message = error.attrib.get("message", "unknown script error")
    line = error.attrib.get("line")
    return f"line {line}: {message}" if line else message


def generate_comsol_batch_parameters(manifest):
    rows = []
    for case in manifest["cases"]:
        for polarization in ["s", "p"]:
            rows.append({
                "code": case["code"], "wavelength_nm": case["wavelength_nm"],
                "polarization": polarization, "period_nm": manifest["geometry"]["period_nm"],
                "film_thickness_nm": manifest["geometry"]["film_thickness_nm"],
                "hole_depth_nm": manifest["geometry"]["hole_depth_nm"],
                "hole_top_diameter_nm": manifest["geometry"]["hole_top_diameter_nm"],
                "hole_bottom_diameter_nm": manifest["geometry"]["hole_bottom_diameter_nm"],
                "taper_slice_count": manifest["geometry"]["taper_slice_count"],
                "si_n": case["si_n"], "si_k": case["si_k"], "substrate_n": case["substrate_n"],
                "hole_positions_json": json.dumps(case["hole_positions_nm"], separators=(",", ":")),
            })
    fields = list(rows[0])
    write_rows(OUT_DIR / "comsol_batch_parameters.csv", fields, rows)
    return OUT_DIR / "comsol_batch_parameters.csv"


def compare_available_results(reference_rows):
    all_rows = list(reference_rows)
    statuses = {}
    for solver, filename in [
        ("COMSOL", OUT_DIR / "comsol_results.csv"),
        ("LUMERICAL", OUT_DIR / "lumerical_results.csv"),
    ]:
        if filename.exists():
            with open(filename, "r", newline="", encoding="utf-8-sig") as f:
                all_rows.extend(csv.DictReader(f))
            statuses[solver] = "results_loaded"
        else:
            statuses[solver] = "not_run"
    write_rows(OUT_DIR / "combined_results.csv", RESULT_FIELDS, all_rows)

    lookup = {}
    for row in all_rows:
        lookup[(str(row["solver"]).upper(), int(row["code"]), float(row["wavelength_nm"]), row["polarization"])] = float(row["power"])
    checks = []
    for wavelength in sorted({float(row["wavelength_nm"]) for row in reference_rows}):
        for polarization in ["s", "p"]:
            rcwa_bare = lookup.get(("TORCWA", 0, wavelength, polarization))
            tmm = lookup.get(("TMM", 0, wavelength, polarization))
            checks.append({"check": "bare_rcwa_vs_tmm", "solver": "TORCWA", "wavelength_nm": wavelength,
                           "polarization": polarization, "error": abs(rcwa_bare - tmm), "passed": abs(rcwa_bare - tmm) < 0.005})
            for solver in ["COMSOL", "LUMERICAL"]:
                for code in [0, 14, 48]:
                    value = lookup.get((solver, code, wavelength, polarization))
                    reference = lookup.get(("TORCWA", code, wavelength, polarization))
                    if value is not None and reference is not None:
                        error = abs(value - reference)
                        checks.append({"check": f"absolute_T00_code_{code}", "solver": solver,
                                       "wavelength_nm": wavelength, "polarization": polarization,
                                       "error": error, "passed": error < 0.02})
                solver_a = lookup.get((solver, 14, wavelength, polarization))
                solver_b = lookup.get((solver, 48, wavelength, polarization))
                reference_a = lookup.get(("TORCWA", 14, wavelength, polarization))
                reference_b = lookup.get(("TORCWA", 48, wavelength, polarization))
                if None not in [solver_a, solver_b, reference_a, reference_b]:
                    solver_delta = solver_a - solver_b
                    reference_delta = reference_a - reference_b
                    delta_error = abs(solver_delta - reference_delta)
                    tolerance = max(0.2 * abs(reference_delta), 0.001)
                    same_sign = solver_delta == 0 or reference_delta == 0 or np.sign(solver_delta) == np.sign(reference_delta)
                    checks.append({"check": "code_14_48_difference", "solver": solver,
                                   "wavelength_nm": wavelength, "polarization": polarization,
                                   "error": delta_error, "passed": bool(same_sign and delta_error < tolerance)})
    if checks:
        write_rows(OUT_DIR / "validation_checks.csv", list(checks[0]), checks)
    status = {
        "solver_status": statuses,
        "checks": checks,
        "commercial_validation_complete": all(value == "results_loaded" for value in statuses.values()),
        "passed": bool(checks) and all(bool(item["passed"]) for item in checks) and all(value == "results_loaded" for value in statuses.values()),
    }
    write_json(OUT_DIR / "validation_status.json", status)
    return status


def run_validation(launch=True):
    manifest, geometry = build_manifest()
    reference_file = OUT_DIR / "rcwa_tmm_reference.csv"
    expected_cases = {(int(case["code"]), float(case["wavelength_nm"])) for case in manifest["cases"]}
    reference = []
    if reference_file.exists():
        with open(reference_file, "r", newline="", encoding="utf-8-sig") as f:
            candidate_reference = list(csv.DictReader(f))
        actual_cases = {(int(row["code"]), float(row["wavelength_nm"])) for row in candidate_reference if row["solver"] == "TORCWA"}
        if actual_cases == expected_cases:
            reference = candidate_reference
    if not reference:
        reference = run_rcwa_reference(manifest, geometry)
    lsf_file = generate_lumerical_script(manifest)
    generate_comsol_batch_parameters(manifest)
    readme_source = Path(__file__).with_name("README.md")
    if readme_source.exists():
        shutil.copy2(readme_source, OUT_DIR / "README.md")

    launch_status = {}
    if launch:
        lum_exe = find_executable(
            "LUMERICAL_FDTD_EXE",
            ["fdtd-solutions", "fdtd-solutions.exe"],
            [r"C:\Program Files\ANSYS Inc\v252\Lumerical\bin\fdtd-solutions.exe"],
        )
        if lum_exe:
            for stale_result in [
                OUT_DIR / "lumerical_results.txt",
                OUT_DIR / "lumerical_results.csv",
                OUT_DIR / "lumerical_validation.xml",
            ]:
                stale_result.unlink(missing_ok=True)
            timeout_seconds = int(os.environ.get("LUMERICAL_TIMEOUT_SECONDS", "3600"))
            try:
                completed = subprocess.run(
                    [lum_exe, "-nw", "-run", str(lsf_file)],
                    cwd=OUT_DIR,
                    check=False,
                    timeout=timeout_seconds,
                )
                script_error = lumerical_script_error()
                if script_error:
                    launch_status["LUMERICAL"] = f"script_error ({script_error})"
                else:
                    _, detail = promote_lumerical_results(2 * len(manifest["cases"]))
                    launch_status["LUMERICAL"] = f"exit_{completed.returncode}_{detail}"
            except subprocess.TimeoutExpired:
                launch_status["LUMERICAL"] = f"timeout_after_{timeout_seconds}s"
        else:
            launch_status["LUMERICAL"] = "missing LUMERICAL_FDTD_EXE"

        comsol_exe = find_executable(
            "COMSOL_BIN",
            ["comsol", "comsol.exe"],
            [r"D:\Program Files\COMSOL\COMSOL64\Multiphysics\bin\win64\comsol.exe"],
        )
        template = os.environ.get("COMSOL_TEMPLATE_MPH")
        if comsol_exe and template and Path(template).exists():
            completed = subprocess.run([
                comsol_exe, "batch", "-inputfile", template,
                "-outputfile", str(OUT_DIR / "comsol_validation_output.mph"),
                "-paramfile", str(OUT_DIR / "comsol_batch_parameters.csv"),
            ], cwd=OUT_DIR, check=False)
            launch_status["COMSOL"] = f"exit_{completed.returncode}"
        else:
            launch_status["COMSOL"] = "missing COMSOL_BIN or COMSOL_TEMPLATE_MPH"
    else:
        launch_status = {"COMSOL": "prepared_only", "LUMERICAL": "prepared_only"}
    write_json(OUT_DIR / "launch_status.json", launch_status)
    status = compare_available_results(reference)
    status["launch_status"] = launch_status
    write_json(OUT_DIR / "validation_status.json", status)
    print(json.dumps(status, ensure_ascii=False, indent=2))
    return status


if __name__ == "__main__":
    run_validation(launch=True)
