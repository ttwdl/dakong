# -*- coding: utf-8 -*-
"""Run a built FDTD model wavelength-by-wavelength with resumable CSV output."""

import argparse
import csv
from pathlib import Path

import numpy as np

from common import FDTDConfig, RESULTS_DIR, ensure_directories, load_lumapi, model_path, polarization_angle


NM = 1e-9
FIELDS = [
    "code", "polarization", "nominal_wavelength_nm", "actual_wavelength_nm",
    "T_total", "zero_order_fraction", "T00", "status",
]


def scalar(value):
    array = np.asarray(value).squeeze()
    if array.size != 1:
        raise RuntimeError(f"Expected scalar, got shape {array.shape}")
    return float(np.real(array.reshape(-1)[0]))


def zero_order_fraction(grating, n_orders, m_orders):
    """Extract the (n,m)=(0,0) fraction from common Lumerical array layouts."""
    g = np.asarray(grating).squeeze()
    n = np.asarray(n_orders).squeeze()
    m = np.asarray(m_orders).squeeze()

    if g.shape == n.shape == m.shape:
        values = g[(n == 0) & (m == 0)]
        if values.size == 1:
            return float(np.real(values[0]))

    if g.ndim == 2 and n.ndim == 1 and m.ndim == 1:
        ni = np.flatnonzero(n == 0)
        mi = np.flatnonzero(m == 0)
        if ni.size == 1 and mi.size == 1:
            if g.shape == (n.size, m.size):
                return float(np.real(g[ni[0], mi[0]]))
            if g.shape == (m.size, n.size):
                return float(np.real(g[mi[0], ni[0]]))

    if g.size == n.size == m.size:
        values = g.reshape(-1)[(n.reshape(-1) == 0) & (m.reshape(-1) == 0)]
        if values.size == 1:
            return float(np.real(values[0]))

    raise RuntimeError(f"Cannot identify zero grating order: G{g.shape}, n{n.shape}, m{m.shape}")


def load_rows(path):
    if not path.exists():
        return []
    with open(path, "r", newline="", encoding="utf-8-sig") as stream:
        return list(csv.DictReader(stream))


def save_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)


def run_spectrum(code, model, polarizations, wavelengths, output, show=False):
    ensure_directories()
    config = FDTDConfig()
    rows = load_rows(output)
    completed = {
        (row["polarization"], float(row["nominal_wavelength_nm"]))
        for row in rows if row.get("status") == "computed"
    }
    lumapi = load_lumapi()

    with lumapi.FDTD(hide=not show) as fdtd:
        fdtd.load(str(model.resolve()))
        fdtd.setglobalmonitor("use source limits", 1)
        fdtd.setglobalmonitor("frequency points", 1)

        for polarization in polarizations:
            for wavelength_nm in wavelengths:
                key = (polarization, float(wavelength_nm))
                if key in completed:
                    continue
                fdtd.switchtolayout()
                fdtd.select("source")
                fdtd.set("polarization angle", polarization_angle(polarization))
                fdtd.set("wavelength start", (wavelength_nm - config.source_half_span_nm) * NM)
                fdtd.set("wavelength stop", (wavelength_nm + config.source_half_span_nm) * NM)
                try:
                    fdtd.run()
                    frequency = scalar(fdtd.getdata("transmission", "f"))
                    actual_wavelength_nm = 299792458.0 / frequency / NM
                    total = abs(scalar(fdtd.transmission("transmission")))
                    fraction = zero_order_fraction(
                        fdtd.grating("transmission"),
                        fdtd.gratingn("transmission"),
                        fdtd.gratingm("transmission"),
                    )
                    t00 = total * fraction
                    if not (0.0 <= t00 <= 1.05):
                        raise RuntimeError(f"Unphysical T00={t00}")
                except Exception as exc:
                    raise RuntimeError(
                        "FDTD did not produce usable monitor/grating data. Check the FDTD engine license, "
                        "resource configuration, and monitor results."
                    ) from exc

                rows.append({
                    "code": int(code),
                    "polarization": polarization,
                    "nominal_wavelength_nm": f"{wavelength_nm:.6f}",
                    "actual_wavelength_nm": f"{actual_wavelength_nm:.6f}",
                    "T_total": f"{total:.10f}",
                    "zero_order_fraction": f"{fraction:.10f}",
                    "T00": f"{t00:.10f}",
                    "status": "computed",
                })
                save_rows(output, rows)
                print(f"code={code} pol={polarization} wl={wavelength_nm:.1f} nm T00={t00:.6f}", flush=True)

    print(f"Results: {output.resolve()}")


def parse_args():
    parser = argparse.ArgumentParser(description="Run an independent FDTD spectrum with checkpoints")
    parser.add_argument("--code", type=int, default=0)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--polarization", choices=["x", "y", "both"], default="both")
    parser.add_argument("--start-nm", type=float, default=700.0)
    parser.add_argument("--stop-nm", type=float, default=1000.0)
    parser.add_argument("--step-nm", type=float, default=5.0)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--show", action="store_true")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    model = args.model or model_path(args.code, "x")
    if not model.exists():
        raise FileNotFoundError(f"模型不存在，请先运行 build_model.py: {model}")
    polarizations = ["x", "y"] if args.polarization == "both" else [args.polarization]
    wavelengths = np.arange(args.start_nm, args.stop_nm + 0.1 * args.step_nm, args.step_nm)
    output = args.output or RESULTS_DIR / f"code_{args.code:04d}_fdtd.csv"
    run_spectrum(args.code, model, polarizations, wavelengths, output, show=args.show)
