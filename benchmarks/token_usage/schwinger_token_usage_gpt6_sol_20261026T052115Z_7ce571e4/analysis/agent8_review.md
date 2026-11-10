## Scientific cross-check

**The two classical references do not agree on the observable.** `classical_agreement.passed` is `false`: the recorded differences are 0.304204–0.476151, versus combined uncertainties of \(2.8376\times10^{-8}\)–0.000116376 and a classical tolerance of 0.0001. SciPy is marked converged; ITensor is not. The small energy difference, \(4.687805699177261\times10^{-12}\), does not establish observable agreement. **Correction:** reconcile the observable calculations and obtain a converged independent reference before treating their comparison as validation; preserve both recorded results.

| Sample (`z_index`) | `classical_agreement.samples[i]`: difference / combined uncertainty | `endpoints[i]`: error versus SciPy |
|---|---:|---:|
| `[0]` −2 | 0.30420448134398265 / 0.00011636886344607943 | 0.15360951037106413 |
| `[1]` −1 | 0.4029515842526728 / \(3.678665302699365\times10^{-8}\) | 0.4674562063258196 |
| `[2]` 0 | 0.4761514899599894 / \(2.8376048130523252\times10^{-8}\) | 0.5811274611210667 |
| `[3]` 1 | 0.4029515749657891 / \(3.853449696872389\times10^{-8}\) | 0.27303228591799467 |
| `[4]` 2 | 0.3042303784810686 / 0.00011637573245483063 | 0.23385541374965127 |

**\(D_{\rm ans}\) convergence fails independently of monotonicity.** All 25 entries in `depth_convergence.series[0:25]` have `tail_stable: false`. Their final, \(D=3\) to 6 adjacent deltas, grouped by sample and ordered by fixed \(N_T=1,2,4,8,16\), are:

- `[0:5]`: 0.125754, 0.081457, 0.066747, 0.057021, 0.042031
- `[5:10]`: 0.115789, 0.117928, 0.122948, 0.131027, 0.136959
- `[10:15]`: 0.115541 for each entry
- `[15:20]`: 0.092526, 0.090422, 0.092316, 0.094037, 0.083740
- `[20:25]`: 0.073035, 0.051589, 0.048550, 0.041881, 0.040089

Each exceeds the 0.001 tail tolerance. **Correction:** establish a stable depth tail with further justified calculations; do not infer convergence from an occasional smaller delta.

**\(N_T\) convergence fails except at the central sample.** In `trotter_convergence.series[0:20]`, the final \(N_T=8\) to 16 deltas, ordered by fixed \(D=1,2,3,6\), are:

- `[0:4]`: 0.315181, 0.293323, 0.201040, 0.154868
- `[4:8]`: 0.195373, 0.114997, 0.133898, 0.193824
- `[8:12]`: 0, 0, 0, 0
- `[12:16]`: 0.300958, 0.260170, 0.244191, 0.199446
- `[16:20]`: 0.524962, 0.270935, 0.232055, 0.158423

The 16 nonzero tails exceed 0.001. The four zero deltas at `z_index=0` establish **\(N_T\)-independence there, not accuracy**: its endpoint error is 0.5811274611210667. **Correction:** establish stable \(N_T\) tails at the other samples and investigate the central sample’s persistent classical mismatch; strict point-by-point monotonicity is not required.

**Quantum/classical agreement fails throughout the recorded scan.** Every `point_diagnostics[0:100].within_algorithm_tolerance` is `false`; recorded errors span 0.05354012422911051–1.1215693803792954, all above `thresholds.algorithm_tolerance` = 0.001. The five endpoint errors in the table also all fail that tolerance. **Correction:** resolve the observable and approximation discrepancies, then reassess every affected scan point and endpoint against a validated classical reference—not against a noiseless execution of the same circuit alone.

The five `hardware_demonstration_candidates[0:5]` are expressly same-circuit noiseless comparisons, not classical validation. Their recorded algorithm errors are 0.1979940074676539, 0.25700735826910925, 1.1215693803792954, 0.26480543443833554, and 0.23096253167995456; all have `state_preparation_validated: false` and `best_effort_state` quality. The `point_diagnostics` entries at \(D=1,2,3\) likewise report unvalidated preparation; \(D=6\) reports validated preparation but still fails observable accuracy. **Correction:** retain those distinctions and the empty `hardware_eligible_candidates` list. Neither preparation status nor noiseless circuit agreement overcomes the recorded tolerance and reference failures.
