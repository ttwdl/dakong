# RCWA diagnostics

The diagnostic workflow is isolated from the production 5x5 and 7x7 result folders.

```powershell
.\run_rcwa_diagnostics.ps1 -Stage metrics
.\run_rcwa_diagnostics.ps1 -Stage order
.\run_rcwa_diagnostics.ps1 -Stage grid
.\run_rcwa_diagnostics.ps1 -Stage spectral
.\run_rcwa_diagnostics.ps1 -Stage cross-solver
.\run_rcwa_diagnostics.ps1 -Stage geometry
```

Stages are resumable unless `-Fresh` is supplied. Numerical decisions and generated evidence are
written below `results/08_diagnostics`.

## Commercial solvers

Set these environment variables before the cross-solver stage:

```powershell
$env:LUMERICAL_FDTD_EXE = "C:\path\to\fdtd-solutions.exe"
$env:COMSOL_BIN = "C:\path\to\comsol.exe"
$env:COMSOL_TEMPLATE_MPH = "C:\path\to\periodic_zero_order_template.mph"
```

This workstation is also auto-detected at COMSOL 6.4 under `D:\Program Files\COMSOL` and Ansys
Lumerical 2025 R2 under `C:\Program Files\ANSYS Inc\v252`. Environment variables override these
detected paths.

Use `-SkipCommercialRun` to generate the manifest, RCWA/TMM references, Lumerical LSF, and COMSOL
batch table without launching either solver. Missing commercial output is always reported as
incomplete, never as a pass.

## Gates

- The production order and geometry grid are selected from absolute T00 and pair-difference
  convergence, not mean T00 alone.
- The fine spectral scan decides whether the production wavelength step remains 5 nm or changes to
  2 nm.
- SOS geometry screening is blocked until COMSOL and Lumerical both pass. An exploratory run can be
  forced directly with `python 12_SOS几何筛选.py --allow-unvalidated-screen`, and remains labeled as
  provisional isotropic-SOS data.
- A complete 7x7 library is not part of this workflow.
