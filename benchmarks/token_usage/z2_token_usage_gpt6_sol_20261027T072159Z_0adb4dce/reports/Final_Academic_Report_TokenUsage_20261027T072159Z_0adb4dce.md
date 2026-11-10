# Vacuum-Subtracted Excitation Energy in Pure $(2+1)$-Dimensional $\mathbb Z_2$ Gauge Theory

## Abstract

We examine the vacuum-subtracted Hamiltonian expectation for the first excited state in the gauge-invariant sector of a pure $\mathbb Z_2$ gauge theory. On an open $4\times4$ vertex lattice, exact Gauss-law reduction maps 24 link variables to nine plaquette qubits without gauge-field truncation. The SciPy and tensor-network reference values for the excitation energy agree to approximately $2.9\times10^{-11}$ in the selected lattice units. A single validated noiseless variational circuit at ansatz depth $D_{\rm ans}=32$ gives $7.556127$, compared with the SciPy value $7.555480$. It meets the recorded algorithm-error tolerance but does not establish convergence with depth. No depth-one result or quantum-hardware measurement is available; a proposed hardware submission was rejected on signal and resource grounds.

## Physical problem and continuum formulation

The specified theory has dynamical $\mathbb Z_2$ gauge fields **without matter** in two spatial dimensions and continuous time. Its standard continuous-time *link-lattice* Hamiltonian is
$$
H=-\frac ga\sum_{\ell}X_\ell
  -\frac1{ga}\sum_p B_p,
\qquad
B_p=\prod_{\ell\in\partial p}Z_\ell .
$$
Here $X_\ell$ and $Z_\ell$ are Pauli operators on link $\ell$, $p$ denotes a spatial plaquette, $g$ is the bare coupling, and $a$ is the spatial lattice spacing. This Hamiltonian is unshifted. No unique continuous-spacetime Lagrangian or continuum-limit prescription is specified, so the calculation below is a fixed-lattice calculation, not a continuum extrapolation. Natural units with $c=1$ are used. The selected values are $g=1$ and $a=1$, giving $g/a=1$ and $1/(ga)=1$ in the stated lattice conventions.

At each vertex $v$, physical states obey
$$
G_v=\prod_{\ell\ni v}X_\ell=+1.
$$
Thus the supplied Gauss-law quantum number zero means **zero violation**, not $G_v=0$. The state $|\mathrm{vacuum}\rangle$ is the physical ground state. The state $|\mathrm{glueball}\rangle$ is the zero-based level-1 Hamiltonian eigenstate within the specified Gauss-law sector. The label does not assign it an additional one-form, reflection, or time-reversal quantum number.

The requested observable is the complete signed combination
$$
\mathcal O
=1.0\langle\mathrm{glueball}|H|\mathrm{glueball}\rangle
 -1.0\langle\mathrm{vacuum}|H|\mathrm{vacuum}\rangle .
$$
The subtraction applies to matrix elements, **not** to $H$. There is one global insertion and one sample, with no spatial or temporal sampling coordinate. Both real and imaginary components were requested. Because these are diagonal expectations of a Hermitian Hamiltonian, their exact imaginary components vanish; no phase rotation or coordinate-reflection inference is needed.

## Lattice discretization and boundary conditions

The spatial lattice is an open $4\times4$ grid of vertices, indexed $(i,j)$ with $0\leq i,j\leq3$. It has 24 links—12 horizontal and 12 vertical—and nine plaquettes $p_{ij}$, $0\leq i,j\leq2$. For horizontal links $h_{ij}$ and vertical links $v_{ij}$,
$$
\partial p_{ij}=\{h_{ij},v_{i+1,j},h_{i,j+1},v_{ij}\}.
$$
Both spatial directions have open boundaries. Time remains continuous: the requested Hamiltonian expectation requires no temporal lattice, despite the input coordinate convention mentioning temporal spacing.

There are **no fermions**, so no staggered-fermion or other fermion discretization is performed. Each original $\mathbb Z_2$ link has its exact two-dimensional representation; no electric-field cutoff is introduced. Instead, Gauss’s law is eliminated exactly. Let $F$ be the nine-plaquette set, $|+\rangle_X$ the state with $X_\ell=+1$ on every link, and $s_p\in\{0,1\}$. The physical basis and operator maps are
$$
|s\rangle=\prod_{p\in F}B_p^{s_p}|+\rangle_X,\qquad
X_\ell\longmapsto\prod_{p:\,\ell\in\partial p}\widetilde Z_p,\qquad
B_p\longmapsto\widetilde X_p,\qquad G_v\longmapsto I .
$$
Tilded Pauli operators act on plaquette variables. The open geometry has 15 independent Gauss constraints, reducing the $2^{24}$-dimensional link space to the complete $2^9=512$-dimensional physical space. An exterior link maps to one $\widetilde Z$; an interior link maps to the product of the two adjacent plaquettes’ $\widetilde Z$ operators. Consequently,
$$
H_{\rm lat}
=-\frac ga\sum_{\ell\in E}\prod_{p:\,\ell\in\partial p}\widetilde Z_p
 -\frac1{ga}\sum_{p\in F}\widetilde X_p ,
$$
with no additive energy shift. The finite-lattice requested quantity is the same signed combination as above with $H$ replaced by $H_{\rm lat}$.

The open square supports reflections and quarter-turn rotations, but not a geometry-preserving one-site spatial translation. Although the Hamiltonian has the stated gauge and admissible electric one-form symmetries, no unspecified symmetry eigenvalue is imposed on either external state.

## Qubit mapping and physical sector

One qubit represents each plaquette, ordered by $q(i,j)=i+3j$ for $0\leq i,j\leq2$. Computational-basis bits encode $s_{ij}$; written Pauli strings place the highest qubit index on the left. The qubit Hamiltonian $H_{\rm qc}$ is precisely the mapped $H_{\rm lat}$: 24 electric-link contributions, including separately counted boundary contributions, and nine single-qubit $\widetilde X$ contributions. It uses nine qubits, no ancillas, and no block encoding.

Every vector in this nine-qubit register is physical because every mapped $G_v$ is $I$. This restriction is exact; it does not project onto a smaller, unrequested reflection or one-form sector. The target vacuum and level-1 state are distinct states obtained from the unshifted Hamiltonian on the full 512-dimensional physical space.

## Quantum algorithm and observable reconstruction

State preparation uses separate parameter sets for the vacuum and excited-state targets. Each ordered ansatz layer applies $\mathrm{RY}(\theta)$ to all nine qubits, followed by six horizontal and two vertical $\mathrm{CX}$ gates forming the specified spanning-tree pattern. Angles follow $\mathrm{RY}(\theta)=\exp(-i\theta Y/2)$. Thus a layer has nine independent angles and eight $\mathrm{CX}$ gates. Depth $D_{\rm ans}$ counts complete layers; adding a layer extends the circuit by a gate prefix but does not make the variational families nested simply by setting its angles to zero, since its $\mathrm{CX}$ gates remain.

The vacuum circuit starts from the all-zero basis state and is optimized for ground-state energy. The level-1 preparation starts from a bit flip on qubit zero; its excited-state optimization uses an orthogonal all-zero auxiliary reference under the *same* excited-state unitary. That auxiliary is not a third external state. A subsequent refinement used a variational quantum deflation orthogonality penalty with the converged vacuum held fixed. All these circuits remain in the physical Gauss-law space, although the ordered ansatz is not claimed to preserve unspecified spatial or one-form quantum numbers. The reported validation schedule contains **only $D_{\rm ans}=32$**; recommended lower depths are not measurement results.

The exact continuous-time propagator would be $U(t)=e^{-itH_{\rm qc}}$, but this diagonal, time-independent Hamiltonian observable requires **no evolution**. No Trotter product formula is applied. The runtime value $N_T=0$ is an unused sentinel, not a zero-step convergence result.

For each prepared state, measurements resolve eight nonzero boundary single-$\widetilde Z$ terms, 12 adjacent-plaquette $\widetilde Z\widetilde Z$ terms, and nine $\widetilde X$ terms: 29 scalar readouts per state and 58 in total. If $b_q$ counts exterior links incident on plaquette qubit $q$, and $E_{\rm adj}$ is the set of adjacent plaquette pairs, the reconstructed result is
$$
\begin{aligned}
\mathcal O_{\rm qc}
={}&-\frac ga\left[
 \sum_{q:b_q>0}b_q
 \bigl(\langle\widetilde Z_q\rangle_{\rm gb}
       -\langle\widetilde Z_q\rangle_{\rm vac}\bigr)
 +\sum_{\{q,r\}\in E_{\rm adj}}
 \bigl(\langle\widetilde Z_q\widetilde Z_r\rangle_{\rm gb}
       -\langle\widetilde Z_q\widetilde Z_r\rangle_{\rm vac}\bigr)
 \right]\\
&-\frac1{ga}\sum_q
 \bigl(\langle\widetilde X_q\rangle_{\rm gb}
       -\langle\widetilde X_q\rangle_{\rm vac}\bigr).
\end{aligned}
$$
Here “gb” and “vac” designate expectations in the two independently prepared states. In particular, neither state’s energy alone is the reconstructed observable.

## Numerical results

### Noiseless algorithm-validation branch

The SciPy exact-diagonalization and tensor-network references both passed their recorded convergence tests. Their values, and the **sole** validated noiseless-circuit point, are:

| Method | Vacuum energy | Level-1 energy | Reconstructed $\mathcal O$ |
|:--|--:|--:|--:|
| SciPy, exact physical-space diagonalization | $-25.122839$ | $-17.567359$ | $7.555480$ |
| Tensor network | $-25.122839$ | $-17.567359$ | $7.555480$ |
| Noiseless circuit, $D_{\rm ans}=32$ | $-25.122837$ | $-17.566709$ | $7.556127$ |

Energies and their differences use the selected $a=1$, $g=1$ lattice conventions; reported energy variances have squared-energy units. The SciPy maximum eigenpair residual was $4.41\times10^{-14}$, below its $3.3\times10^{-8}$ tolerance. The tensor-network convergence test passed its $10^{-6}$ energy-change criterion. The two reference observables differ by $2.87\times10^{-11}$, below the recorded $10^{-4}$ classical-agreement tolerance and combined observable uncertainty of $1.09\times10^{-4}$. Their recorded ground-energy difference is $3.28\times10^{-11}$.

![SciPy and tensor-network results for the requested observable.](figures/classical_references.png)

At $D_{\rm ans}=32$, the noiseless vacuum energy error relative to SciPy is $2.22\times10^{-6}$, with variance $4.75\times10^{-5}$; the level-1 energy error is $6.49\times10^{-4}$, with variance $9.99\times10^{-3}$. These meet the recorded state thresholds of $10^{-3}$ for energy error and $10^{-2}$ for variance. The excited-state orthogonality-overlap diagnostic is $5.44\times10^{-12}$. These are quality checks at one depth, not a depth-convergence series.

![VQE energy error and energy variance as functions of ansatz depth.](figures/vqe_quality.png)

The reconstructed noiseless observable differs from SciPy by $6.47\times10^{-4}$. It satisfies the $10^{-3}$ algorithm tolerance but **exceeds** the combined classical observable uncertainty of $1.09\times10^{-4}$. Only $D_{\rm ans}=32$ appears in the supplied validated depth grid: there are no adjacent-depth differences, and the depth-convergence check failed for insufficient points. Thus convergence toward the references with increasing $D_{\rm ans}$ was **not demonstrated**. Because no evolution is required, $N_T$ convergence is inapplicable; its recorded pass flag does not represent a Trotter scan. The overall cross-check status is *not approved*, notwithstanding classical-reference agreement and the single-point algorithm-tolerance pass.

![Noiseless quantum-algorithm error over the ansatz-depth and Trotter-step grid.](figures/algorithm_error_grid.png)

### Minimal-hardware-demonstration branch

For this observable, a minimal demonstration would use $D_{\rm ans}=1$ and no Trotterized evolution; $N_T$ is inapplicable, even if encoded as zero. **No $D_{\rm ans}=1$ numerical result is supplied.** The available candidate instead uses $D_{\rm ans}=32$, so its $7.556127$ noiseless result cannot be reported as the identical-circuit baseline for a depth-one hardware demonstration. The two validation branches must therefore remain separate.

The supplied combined figure is included as provided. Its caption describes shallow and IBM results, but the underlying execution record contains neither a validated shallow result nor retrieved IBM measurements. Consequently, no hardware points or statistical error bars can be interpreted from it as established measurements.

![SciPy, tensor-network, shallow and deepest noiseless-circuit results, with available IBM hardware data and error bars, on the same observable grid.](figures/combined_observable.png)

## Quantum-hardware status

Hardware execution **has not been demonstrated**: submission was skipped and no IBM result was retrieved. The only available hardware evidence is a resource plan for the $D_{\rm ans}=32$, $N_T=0$ candidate on `ibm_kawasaki`, not for the required shallow depth-one comparison. It proposed 58 recipes on nine active physical qubits. The recorded maximum transpiled recipe depth was 867, with 634 two-qubit gates per recipe; the complete workload totaled 36,772 transpiled two-qubit gates, exceeding the advisory 20,000-gate limit. The maximum per-recipe accumulated two-qubit calibration-error sum was about 0.790. These estimates do not establish a surviving measurable signal or an observable-level uncertainty.

The submission decision was *do not submit*: the evidence did not establish that all 58 recipes would retain a measurable signal relative to their identical noiseless circuits, while shot precision and zero-noise-extrapolation (ZNE) costs were unquantified. No ZNE folding factors, extrapolated estimate, mitigation fallback, or hardware statistical error bars are reported. A scientifically interpretable future hardware test would compare its measured, reconstructed combination directly with the **same $D_{\rm ans}=1$ noiseless circuit**, under identical applicable runtime controls—not require that shallow circuit to reproduce the converged classical answer.

## Limitations and conclusion

Exact Gauss-law reduction removes gauge-sector and finite-group-truncation errors for this open lattice, and two independent classical calculations tightly agree on its finite-lattice excitation energy. The $D_{\rm ans}=32$ noiseless circuit reproduces that energy difference within the recorded algorithm tolerance, but not within the recorded combined classical uncertainty. A one-point validation cannot show ansatz-depth convergence; no depth-one baseline, hardware execution, ZNE assessment, or continuum-limit study is available. The supported conclusion is therefore a validated **classical finite-lattice reference** and a **single-point noiseless algorithm check**, not a converged quantum-circuit or hardware determination.

## References and evidence provenance

The numerical statements derive from the supplied SciPy, tensor-network, state-preparation, measurement, cross-check, and hardware-decision records. The only explicitly identified literature sources concern methods judged inapplicable here: arXiv:1904.10910v3, arXiv:2402.00840v3, and arXiv:2308.04481v3 address fermionic or matter-dependent constructions; the time-evolved mitigation protocol identified in arXiv:2401.08044v2 is unnecessary for these diagonal, time-independent expectations. No result from those sources is used as numerical evidence for the present pure-gauge calculation.

## Workflow resource usage

Cumulative recorded attempts, including failures and retries. Stage and LLM times overlap. LLM duration includes network wait and generation, not isolated internal reasoning. Missing usage is unknown; token sums cover reported usage only. Reasoning tokens are a subset of output. Report snapshot includes Agent10 LLM usage, but excludes its unfinished stage and document conversion. Unrecorded historical or reused work has no measured duration.

Original user input length (local estimate; counted once): **181 tokens**.
Clarification answers (separate local estimate): 16 tokens. Encoding: `o200k_base`. Source: `submitted_config`.
Counts use compact sorted JSON of submitted scientific fields, including field names, punctuation and UI selections/defaults. They exclude system prompts, generated questions, agent outputs and repeated context; they measure input length, not scientific complexity or API billing.

| Stage | Status | Attempts | Stage time (s) | LLM time (s) | LLM calls | Input tokens | Output tokens | Total tokens | Reasoning tokens | Cached input tokens | Calls missing usage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| agent1 | completed | 1 | 57.153 | 56.459 | 2 | 7317 | 4941 | 12258 | 2048 | 0 | 0 |
| agent2 | completed | 1 | 89.192 | 88.500 | 3 | 26149 | 8778 | 34927 | 2224 | 0 | 0 |
| agent3 | completed | 1 | 69.464 | 68.849 | 2 | 15208 | 7035 | 22243 | 2316 | 0 | 0 |
| agent4_observable | completed | 1 | 63.115 | 62.283 | 1 | 20400 | 6933 | 27333 | 1503 | 0 | 0 |
| agent4_state | completed | 1 | 58.939 | 58.166 | 1 | 19701 | 5632 | 25333 | 1809 | 0 | 0 |
| agent5_observable | completed | 1 | 58.105 | 57.130 | 1 | 14846 | 6309 | 21155 | 1984 | 0 | 0 |
| agent5_state | completed | 1 | 45.409 | 44.337 | 1 | 11151 | 6131 | 17282 | 838 | 0 | 0 |
| agent6 | completed | 1 | 46.093 | 45.425 | 1 | 5480 | 5147 | 10627 | 1024 | 0 | 0 |
| agent7 | completed | 1 | 56.971 | 56.364 | 1 | 6732 | 5850 | 12582 | 2048 | 0 | 0 |
| agent8 | completed | 1 | 11.039 | 10.447 | 1 | 15076 | 890 | 15966 | 512 | 0 | 0 |
| agent9 | completed | 1 | 14.956 | 14.023 | 1 | 1524 | 1098 | 2622 | 434 | 0 | 0 |
| crosscheck | completed | 1 | 0.040 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| final_report | running | 0 | N/A | 37.748 | 1 | 95700 | 3871 | 99571 | 248 | 0 | 0 |
| hardware_plan | completed | 1 | 23.500 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| hardware_retrieve | skipped | 0 | N/A | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| hardware_submit | skipped | 0 | N/A | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| itensor_reference | completed | 1 | 29.465 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| measurement | completed | 1 | 1.647 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| scipy_reference | completed | 1 | 0.416 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| vqe | completed | 3 | 918.124 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| vqe_refine32_20261027T152136Z | recorded | 1 | 650.877 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| vqe_refine32_20261027T155045Z | recorded | 1 | 1009.278 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| vqe_perturb32_20261028T050523Z | recorded | 1 | 487.702 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| vqe_vqd32_20261028T052127Z | recorded | 1 | 159.770 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| vqe_vqd32_continue_20261028T053015Z | recorded | 1 | 187.561 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |

Recorded totals: input_tokens=239284; output_tokens=62615; total_tokens=301899; reasoning_tokens=16988; cached_input_tokens=0; llm_seconds=599.730; stage_seconds=4038.816; usage_missing_calls=0.
