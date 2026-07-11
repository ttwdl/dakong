# Commercial Solver Validation

This directory keeps the commercial-solver boundary explicit. Missing solver output is never
treated as a pass.

## Lumerical FDTD

Set `LUMERICAL_FDTD_EXE` to `fdtd-solutions.exe`. The generated LSF model uses periodic x/y
boundaries, z PML, the same ten stepped hole layers, and a grating projection at the substrate
monitor. The exported `power` column is the zero diffraction order, not total transmission.

## COMSOL Wave Optics

Set `COMSOL_BIN` and `COMSOL_TEMPLATE_MPH`. The template must implement these named parameters:
`code`, `wavelength_nm`, `polarization`, `period_nm`, `film_thickness_nm`, `hole_depth_nm`,
`hole_top_diameter_nm`, `hole_bottom_diameter_nm`, `taper_slice_count`, `si_n`, `si_k`, and
`substrate_n`. It must use Floquet periodic boundaries, top/bottom periodic ports, and export
`comsol_results.csv` using the output contract in `validation_manifest.json`.

The template is intentionally required because COMSOL boundary/domain selections are stored in
the MPH model and cannot be made portable across versions by guessing generated entity numbers.
Use the generated `comsol_batch_parameters.csv` as the batch parameter source.

## Acceptance

The validation runner first computes TORCWA and analytic TMM references. Commercial validation is
complete only when both `comsol_results.csv` and `lumerical_results.csv` exist. Bare-film TMM error
must be below 0.005, absolute patterned T00 disagreement below 0.02, and the code 14/48 differential
must retain its sign and agree within `max(20%, 0.001)`.
