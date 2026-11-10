# A Finite-Chain Quantum-Algorithm Study of a Vacuum-Subtracted Lightlike Bilinear in the $1+1$-Dimensional NJL Model

## Abstract

We study an ordered, lightlike-separated fermion bilinear in a one-flavor, nongauge scalar four-fermion theory. The requested quantity is the hadron diagonal matrix element **minus** the vacuum diagonal matrix element, evaluated at five separations on a five-site open Wilson-fermion chain. Independent SciPy and tensor-network calculations agree within the specified classical tolerance. A noiseless circuit study improves markedly with ansatz depth and Trotter step count, but does not establish convergence across all five separations: the depth test fails away from zero separation, and the Trotter test remains incomplete at the two largest separations. Shallow circuits were assessed as potential hardware demonstrations, but no IBM job was submitted or retrieved. The results therefore validate the agreement of two finite-lattice classical references, while leaving full quantum-algorithm convergence and hardware performance unestablished.

## Physical problem and continuum formulation

The specified theory has one Dirac field $\psi$ in $1+1$ dimensions, with $\bar\psi=\psi^\dagger\gamma^0$, metric $\eta^{\mu\nu}=\operatorname{diag}(1,-1)$, and $\{\gamma^\mu,\gamma^\nu\}=2\eta^{\mu\nu}$. Its action and **unshifted** Hamiltonian are
$$
S=\int d^2x\,\left[\bar\psi(i\gamma^\mu\partial_\mu-m)\psi
+g(\bar\psi\psi)^2\right],
$$
$$
H=\int dx\,\left[
\psi^\dagger(-i\gamma^0\gamma^1\partial_x+m\gamma^0)\psi
-g(\bar\psi\psi)^2\right].
$$
The bare inputs are $m=0.5$ and $g=0.5$ in the supplied natural-unit conventions ($c=1$). There is a global fermion-number $U(1)$ symmetry, but no local gauge symmetry or gauge transporter.

Let $n^\mu=(1,1)$ and $\gamma^-=\gamma^0-\gamma^1$, without factors of $1/\sqrt2$. For the lattice-index coordinate $z$ and spacing $a=1$, define the continuum insertion
$$
O(z)=\bar\psi(za,za)\gamma^-\psi(0,0).
$$
The fields at separated times are Heisenberg fields. Their displayed order is retained; no time ordering is implied. With $|\mathrm{hadron}\rangle$ denoting the zero-based level-1 eigenstate in the charge-zero sector and $|\mathrm{vacuum}\rangle$ the unrestricted ground state, the complete requested linear combination is
$$
F(z)=
1\,\langle\mathrm{hadron}|O(z)|\mathrm{hadron}\rangle
-1\,\langle\mathrm{vacuum}|O(z)|\mathrm{vacuum}\rangle.
$$
Both $\operatorname{Re}F$ and $\operatorname{Im}F$ are requested for $z=-2,-1,0,1,2$. Neither component matrix element alone is $F$. The coincident composite at $z=0$ requires regularization in the continuum; the continuum specification does not select one. Symmetric sample coordinates, without established external-state discrete quantum numbers and the requisite operator relation, supply no license to impose a real/imaginary symmetry or rotate the reported complex values.

## Lattice discretization and boundary conditions

The downstream finite calculation selects centered sites $j=-2,-1,0,1,2$, at $x=ja$, and an **open** spatial boundary: differences use zero fields beyond the retained sites, with no wrap-around hopping. Time remains Hamiltonian real time, sampled at $t=za$. With $\gamma^0=\sigma_1$, $\gamma^1=-i\sigma_2$, and a two-component site operator $c_j=(c_{j,0},c_{j,1})^T$, the selected Wilson parameter is $r=1$. Set
$$
B_j=c_j^\dagger\sigma_1c_j,\qquad
B_j^2=n_{j,0}+n_{j,1}-2n_{j,0}n_{j,1},
\quad n_{j,s}=c_{j,s}^\dagger c_{j,s}.
$$
The finite canonical-anticommutation-relation (CAR) composite $B_j^2$ is evaluated directly, without normal ordering or an interacting-vacuum counterterm. The lattice Hamiltonian is
$$
\begin{aligned}
H_{\rm lat}={}&
\sum_{j=-2}^{2}\left[(m+r/a)B_j-\frac ga B_j^2\right]\\
&+\sum_{j=-2}^{1}\left[
-\frac{i}{2a}\left(c_j^\dagger\sigma_3c_{j+1}
-c_{j+1}^\dagger\sigma_3c_j\right)
-\frac{r}{2a}\left(c_j^\dagger\sigma_1c_{j+1}
+c_{j+1}^\dagger\sigma_1c_j\right)\right].
\end{aligned}
$$
Thus every site, including each endpoint, retains the full onsite $r/a$ Wilson contribution, whereas Wilson hopping occurs only on the four retained links. The Wilson term addresses fermion discretization; it is not a gauge-field term. **There are no gauge links to truncate and no Gauss law to eliminate.** Each fermionic mode instead has its exact binary occupation space.

Since $\gamma^0\gamma^-=\mathbf1-\sigma_3$, the implemented ordered insertion is
$$
O_{\rm lat}(z)=\frac1a c_z^\dagger(za)(\mathbf1-\sigma_3)c_0(0)
=\frac2a e^{iH_{\rm lat}za}c_{z,1}^\dagger
e^{-iH_{\rm lat}za}c_{0,1}.
$$
Its finite-chain target is $F_{\rm lat}(z)=\langle\mathrm{hadron}|O_{\rm lat}(z)|\mathrm{hadron}\rangle-\langle\mathrm{vacuum}|O_{\rm lat}(z)|\mathrm{vacuum}\rangle$. This direct finite-CAR prescription does not resolve the continuum coincident-insertion regularization. The open chain also has neither an exact spatial-shift symmetry nor an exact boost generator.

## Qubit mapping and physical sectors

The ten modes are ordered by $p(j,s)=2(j+2)+s$, with $s=0,1$. Their Jordan–Wigner representation is
$$
c_{j,s}=\left(\prod_{q<p(j,s)}Z_q\right)
\frac{X_{p(j,s)}+iY_{p(j,s)}}2,\qquad
n_{j,s}=\frac{1-Z_{p(j,s)}}2.
$$
Here $X_p,Y_p,Z_p$ are Pauli operators on qubit $p$. For $p<q$, a mapped hopping string places its endpoint Paulis at $p,q$ and $Z$ on every intermediate qubit. The coalesced identity contribution to the mapped, still unshifted Hamiltonian is $-Lg/(2a)$. The exact conserved charge is
$$
Q_{\rm qc}=Q_{\rm lat}
=\sum_{j=-2}^{2}(n_{j,0}+n_{j,1}-1)
=-\frac12\sum_{p=0}^{9}Z_p,
\qquad [H_{\rm qc},Q_{\rm qc}]=0,
$$
where $H_{\rm qc}$ is the Jordan–Wigner image of $H_{\rm lat}$. The full kinematic space has dimension $2^{10}=1024$; the hadron’s charge-zero, five-occupied-mode sector has dimension $\binom{10}{5}=252$. Its level index is selected *within that sector*, not from the unrestricted spectrum. The vacuum is selected by minimizing over all occupation sectors; its charge is not assumed in the state definition, although the tensor-network reference diagnoses charge zero.

For an external state of charge $q$, the rightmost annihilation insertion visits charge $q-1$; Hamiltonian evolution acts in that intermediate sector, and the left creation insertion returns to $q$. Projecting intermediate evolution onto the external charge sector would change the observable.

## Quantum algorithm and reconstruction

State preparation uses a nested, independently parameterized hadron and vacuum ansatz. Both start from products of onsite one-fermion superpositions. An additional central-site $R_Z(\pi)$ makes the requested hadron reference orthogonal to an auxiliary level-0 reference. A common hadron unitary acts on both orthogonal references in a weighted subspace-search VQE; a separate unitary minimizes the vacuum energy. Each appended depth layer preserves its predecessor as an exact circuit prefix. Its onsite equal-angle $XX/YY$ pairs, opposite-signed Jordan–Wigner-correct $XY/YX$ link pairs, onsite $ZZ$ rotations and central $Z$ rotation preserve hadron occupation. Vacuum-only $R_Y$ rotations avoid imposing an unspecified vacuum charge. No parity, charge-conjugation or time-reversal eigenvalue is assigned to either state.

For $z\ne0$, $U(za)=e^{-iH_{\rm qc}za}$ is approximated with $N_T$ signed, second-order symmetric product-formula steps. Each step symmetrically orders onsite factors, even- and odd-link kinetic blocks, and even- and odd-link Wilson blocks; adjacent onsite half-steps are fused. The local interaction phase and parity-dressed number-preserving two-mode hopping blocks are implemented as distinct exact factors within that formula. The stated global product-formula scaling at fixed finite size is $O(|za|^3/N_T^2)$ with a model-dependent constant—not a demonstrated error bound for a plotted point. At $z=0$, evolution is omitted exactly and $N_T$ is inapplicable.

Measurement uses one ancilla in addition to the ten data qubits. Write $M_{p,X}=(\prod_{q<p}Z_q)X_p$ and $M_{p,Y}=(\prod_{q<p}Z_q)Y_p$, with $p_z=2(z+2)+1$ and $p_0=5$. For each external-state label $\ell$ and $A,B\in\{X,Y\}$, a common-evolution interferometric circuit measures the real and imaginary parts of
$$
C_{\ell,AB}=
\langle\ell|U(za)^\dagger M_{p_z,A}U(za)M_{p_0,B}|\ell\rangle.
$$
The imaginary-part circuit applies $S^\dagger$ before final ancilla-Hadamard readout; all 16 recipes read ancilla $Z$. In particular, evolution is common to the branches rather than controlled. The full complex reconstruction, including the endpoint factors and vacuum-subtraction sign, is
$$
F_{\rm circ}(z)=\frac{1}{2a}
\sum_{\ell\in\{\mathrm{hadron},\mathrm{vacuum}\}}s_\ell
\left(C_{\ell,XX}+iC_{\ell,XY}
-iC_{\ell,YX}+C_{\ell,YY}\right),
\quad
s_{\rm hadron}=1,\quad s_{\rm vacuum}=-1.
$$
Real and imaginary recipe expectations are combined accordingly; no extra vacuum counterterm is added.

## Numerical results: two distinct validation branches

All energies and observable values below use $a=1$ and the specified Hamiltonian normalization. The classical, algorithm and scan-tail tolerances are respectively $10^{-4}$, $10^{-3}$ and $10^{-3}$ in the recorded observable comparisons.

### Noiseless algorithm-validation branch

The noiseless scan uses $D_{\rm ans}=1,2,3,6$ and, where time evolution is needed, $N_T=1,2,4,8,16$. VQE state quality improves substantially. At $D_{\rm ans}=1$, the hadron and vacuum energies are $-8.00609$ and $-10.46142$, with errors $0.50010$ and $0.04698$ against their finite-chain targets; their energy variances are $0.75829$ and $0.25782$. Both are designated *best-effort*, not validated preparations. At $D_{\rm ans}=6$, the respective energies are $-8.50587$ and $-10.50840$, with errors $3.16\times10^{-4}$ and $6.78\times10^{-6}$ and variances $1.47\times10^{-3}$ and $4.54\times10^{-5}$. Both pass the supplied state-quality criteria, although their final optimizers reported exhaustion of the iteration budget rather than optimizer success. Passing state-quality criteria does not itself establish convergence of $F_{\rm circ}$.

![VQE energy error and energy variance as functions of ansatz depth.](figures/vqe_quality.png)

SciPy spectral evolution and the ITensor matrix-product-state calculation are separate **classical references** for the same finite open chain and the reconstructed subtraction. Their vacuum energies are $-10.508405668356518$ and $-10.508405668337135$, respectively. The maximum difference between their complex observable samples is $1.28\times10^{-5}$, below $10^{-4}$; their recorded energy difference is $1.94\times10^{-11}$. The tensor-network convergence study used bond dimensions 128 and 256 and found a maximum coarse-to-fine observable change $4.74\times10^{-5}$ against its $2\times10^{-4}$ criterion. The classical cross-check **passes**; this is not a continuum-limit test.

| $z$ | SciPy $\operatorname{Re}F_{\rm lat}$ | SciPy $\operatorname{Im}F_{\rm lat}$ | ITensor $\operatorname{Re}F_{\rm lat}$ | ITensor $\operatorname{Im}F_{\rm lat}$ |
|---:|---:|---:|---:|---:|
| $-2$ | $0.053003$ | $-0.353737$ | $0.053002$ | $-0.353740$ |
| $-1$ | $-0.010086$ | $-0.521787$ | $-0.010092$ | $-0.521795$ |
| $0$ | approximately $0$ | approximately $0$ | approximately $0$ | approximately $0$ |
| $1$ | $-0.010086$ | $0.521787$ | $-0.010094$ | $0.521797$ |
| $2$ | $0.053003$ | $0.353737$ | $0.052998$ | $0.353748$ |

The SciPy component uncertainty estimates span approximately $7.08\times10^{-12}$–$1.50\times10^{-11}$; the ITensor component estimates span approximately $5.78\times10^{-5}$–$1.05\times10^{-4}$. The tabulated pattern is an observed property of these finite-chain results, **not** an imposed continuum or external-state symmetry identity.

![SciPy and tensor-network results for the requested observable.](figures/classical_references.png)

The circuit scan does not pass its aggregate convergence checks. At fixed $N_T$, the $D_{\rm ans}=3\rightarrow6$ tails exceed $10^{-3}$ at every nonzero $z$; only $z=0$ is depth-stable under the recorded rule. At fixed depth, $N_T=8\rightarrow16$ remains above $10^{-3}$ at $z=\pm2$, whereas the $z=-1,0,1$ Trotter series are marked stable. Changes need not be monotone, and no $D_{\rm ans}\rightarrow\infty$ or $N_T\rightarrow\infty$ extrapolation is reported.

At the deepest recorded point, $(D_{\rm ans},N_T)=(6,16)$, the absolute complex differences from SciPy are $0.00184,0.000500,0.0000397,0.00143,0.00194$ in increasing $z$ order. Only the $z=-1$ and $z=0$ endpoints pass the $0.001$ algorithm tolerance; even those differences are not agreement within SciPy’s stated uncertainty. The cross-check status is **not approved**, and it lists no hardware-eligible candidates.

![Noiseless quantum-algorithm error over the ansatz-depth and Trotter-step grid.](figures/algorithm_error_grid.png)

### Minimal-hardware-demonstration branch: noiseless baseline only

A deliberately shallow $(D_{\rm ans},N_T)=(1,1)$ circuit was specified separately at each $z$. Its reconstructed **noiseless** results are, in increasing $z$ order,
$$
-0.08077+0.06720i,\quad
0.02940-0.45300i,\quad
\text{approximately }0,\quad
0.02579+0.40629i,\quad
-0.02009+0.07361i.
$$
The corresponding absolute differences from SciPy are $0.442,0.0793,\text{approximately }0,0.121,0.290$. Four are appreciable algorithmic errors, and the near-zero $z=0$ subtraction does not validate either shallow best-effort state. These values establish the *identical-circuit noiseless baselines* for a possible hardware comparison, not additional converged algorithm results.

The supplied combined visualization is placed here to distinguish those baselines from the classical references and deepest noiseless points. Its generic caption mentions IBM data and error bars; nevertheless, the authoritative execution record contains **no retrieved IBM result**, so no plotted appearance should be interpreted as an established hardware measurement.

![SciPy, tensor-network, shallow and deepest noiseless-circuit results, with available IBM hardware data and error bars, on the same observable grid.](figures/combined_observable.png)

## Quantum-hardware status

Hardware execution **has not been demonstrated**: submission was explicitly skipped and retrieval was not performed. Candidate circuits and backend-calibration/resource estimates are planning evidence only. For example, the planned full observable requires 16 ancilla-readout recipes per sample. On the screened Boston backend, nonzero-separation recipes reach 339–364 ISA two-qubit gates and maximum recipe depths of 516–621. Passing advisory resource gates, with reported calibration errors and available allocation, did not establish that the small or cancelling *reconstructed* signals would survive circuit noise and sampling.

The recorded decision was **do not submit**: no single backend was supported for a meaningful comparison across all five samples, particularly because small or cancelling ideal signals were vulnerable to the reported circuit errors and a per-recipe noise and uncertainty budget was absent. The planning policy’s two-recipe pilot allowance was not shown to represent a complete 16-recipe sample. No hardware statistical error bars, zero-noise-extrapolation (ZNE) scales, mitigation outcome or scale-1 fallback result are available to report. Had a run been made, its scientific comparison would have been solely to the matching $D_{\rm ans}=1,N_T=1$ noiseless circuit—not to SciPy, ITensor, deeper circuits or a continuum limit.

## Limitations and conclusion

This is one finite spacing, $a=1$, one five-site open volume and one direct finite-CAR composite prescription. Spatial/continuum extrapolations and a selected continuum coincident-point regulator are absent. The classical references agree for that prescribed finite problem. The deeper noiseless study demonstrates improved preparation and movement toward those references, but its failed depth tails, incomplete large-separation Trotter tails and three failing deepest-point tolerances prevent a claim of convergence across the observable grid. The shallow branch supplies a reproducible *proposed* hardware baseline only; the decision not to submit prevents any claim about measured device accuracy or ZNE.

## References and evidence provenance

The supplied literature extracts identify arXiv:2606.22602v1 for a **modified** shared-unitary, orthogonal-reference subspace-VQE principle; arXiv:2308.04481v3 for discussion relevant to assessing sparse state-preparation circuits; and arXiv:2506.16829v2 for **modified** ancilla matrix-element measurement and finite product-formula evolution. Their gauge-model operators, sectors or normalizations are not imported into this nongauge calculation. No further bibliographic metadata are supplied. All numerical statements above derive from the supplied continuum, discretization, qubit-mapping, VQE, measurement, SciPy, ITensor, cross-check and hardware-decision records; candidate transpilation estimates are not execution records.

## Workflow resource usage

Cumulative recorded attempts, including failures and retries. Stage and LLM times overlap. LLM duration includes network wait and generation, not isolated internal reasoning. Missing usage is unknown; token sums cover reported usage only. Reasoning tokens are a subset of output. Report snapshot includes Agent10 LLM usage, but excludes its unfinished stage and document conversion. Unrecorded historical or reused work has no measured duration.

| Stage | Status | Attempts | Stage time (s) | LLM time (s) | LLM calls | Input tokens | Output tokens | Total tokens | Reasoning tokens | Cached input tokens | Calls missing usage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| agent1 | completed | 1 | 112.108 | 111.459 | 3 | 13151 | 11007 | 24158 | 6587 | 0 | 0 |
| agent2 | completed | 1 | 111.597 | 110.912 | 3 | 27858 | 11485 | 39343 | 4303 | 0 | 0 |
| agent3 | completed | 1 | 82.186 | 81.578 | 2 | 16099 | 9270 | 25369 | 4024 | 0 | 0 |
| agent4_observable | completed | 1 | 102.163 | 101.617 | 1 | 20592 | 10707 | 31299 | 3209 | 0 | 0 |
| agent4_state | completed | 2 | 170.155 | 168.715 | 2 | 45201 | 18115 | 63316 | 6759 | 0 | 0 |
| agent5_observable | completed | 1 | 199.125 | 198.316 | 3 | 69710 | 31548 | 101258 | 4979 | 0 | 0 |
| agent5_state | completed | 2 | 106.477 | 104.682 | 2 | 26119 | 16725 | 42844 | 1681 | 0 | 0 |
| agent6 | completed | 1 | 50.580 | 49.820 | 1 | 6532 | 5328 | 11860 | 1405 | 0 | 0 |
| agent7 | completed | 1 | 71.720 | 71.260 | 1 | 7784 | 7526 | 15310 | 2418 | 0 | 0 |
| agent8 | completed | 1 | 28.815 | 28.366 | 1 | 38027 | 2934 | 40961 | 1449 | 0 | 0 |
| agent9 | completed | 1 | 26.744 | 26.158 | 1 | 19032 | 2021 | 21053 | 1024 | 0 | 0 |
| crosscheck | completed | 1 | 0.529 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| final_report | running | 0 | N/A | 46.541 | 1 | 288509 | 4864 | 293373 | 332 | 0 | 0 |
| hardware_plan | completed | 1 | 39.307 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| hardware_retrieve | skipped | 0 | N/A | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| hardware_submit | skipped | 0 | N/A | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| itensor_reference | completed | 1 | 132.643 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| measurement | completed | 1 | 63.958 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| scipy_reference | completed | 1 | 0.303 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| vqe | completed | 2 | 1273.369 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |

Recorded totals: input_tokens=578614; output_tokens=131530; total_tokens=710144; reasoning_tokens=38170; cached_input_tokens=0; llm_seconds=1099.423; stage_seconds=2571.779; usage_missing_calls=0.
