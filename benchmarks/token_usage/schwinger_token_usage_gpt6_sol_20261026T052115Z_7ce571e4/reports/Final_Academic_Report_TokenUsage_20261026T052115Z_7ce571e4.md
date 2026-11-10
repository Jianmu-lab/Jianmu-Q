# A Lightlike Transition Matrix Element in a Five-Site Schwinger-Model Lattice

## Abstract

We examine a gauge-connected fermion transition matrix element in the one-flavor massive Schwinger model at bare coupling $g=0.5$, bare mass $m=0.5$, lattice spacing $a=1$, and five spatial sites. An open-chain Wilson-fermion discretization eliminates the electric links exactly through Gauss’s law; a ten-qubit Jordan–Wigner mapping and an ancilla interferometer provide a noiseless circuit calculation. Increasing ansatz depth and Trotter step count does **not** establish convergence of the requested observable. Moreover, the SciPy and tensor-network calculations agree closely on energies but disagree substantially on the matrix element. The proposed shallow hardware demonstration was not submitted because its transpiled circuits were not expected to preserve a scientifically meaningful signal. No hardware measurement or continuum-limit result is established.

## Physical problem and continuum formulation

The target theory is massive quantum electrodynamics in $1+1$ dimensions, with one Dirac fermion and local $U(1)$ gauge symmetry. In natural units with $c=1$, the metric is $\eta_{\mu\nu}=\operatorname{diag}(1,-1)$, and
$$
S=\int d^2x\left[-\frac14F_{\mu\nu}F^{\mu\nu}
+\bar\psi(i\gamma^\mu D_\mu-m)\psi\right],
\qquad
D_\mu=\partial_\mu+igA_\mu,\quad
F_{\mu\nu}=\partial_\mu A_\nu-\partial_\nu A_\mu .
$$
Writing $E=F_{01}$, $\alpha=\gamma^0\gamma^1$, and $\beta=\gamma^0$, the unshifted canonical Hamiltonian is
$$
H=\int dx\left[
\frac12E^2+
\psi^\dagger\{-i\alpha(\partial_x+igA_1)+m\beta\}\psi
-A_0(\partial_xE-g\psi^\dagger\psi)
\right].
$$
No additional interaction or vacuum-energy subtraction is specified. The gamma-matrix convention is $\gamma^0=\sigma_1$ and $\gamma^1=-i\sigma_2$, so $\alpha=\sigma_3$. Light-cone notation has **no** factors of $\sqrt2$: $\gamma^-=\gamma^0-\gamma^1$.

Let $n^\mu=(1,1)$ and let $z$ denote a signed sample index, with physical separation $azn$. The requested, as-written operator and its straight transporter are
$$
O(z)=\bar\psi(azn)\,W(azn,0)\gamma^-\psi(0),\qquad
W(azn,0)=\exp\left[-ig\int_{0}^{azn}A_\mu\,dx^\mu\right].
$$
The line is oriented from $\psi(0)$ to $\bar\psi(azn)$, including when $z<0$. At $z=0$ it is a coincident-point insertion. The complete requested linear combination contains one term, with coefficient $+1$:
$$
\sum_{k=1}^{1}c_k\langle a_k|O(z)|b_k\rangle
=+1\langle\phi|O(z)|\psi\rangle
\equiv {\cal M}(z),
\qquad z\in\{-2,-1,0,1,2\}.
$$
Here $|\phi\rangle$ and $|\psi\rangle$ are respectively the zero-based lowest and first-excited eigenstates in the vector-charge-zero sector. Both $\operatorname{Re}{\cal M}$ and $\operatorname{Im}{\cal M}$ are requested. They are not individual interferometer component measurements. Neither the sign-paired sampling grid nor the stated discrete symmetries supplies the external-state quantum numbers and complete ordered-operator transformation needed to impose a real/imaginary parity relation or rotate the reported phases.

## Lattice discretization and boundary conditions

The spatial lattice is the centered, open chain $x_j=aj$, $j=-2,\ldots,2$; Hamiltonian time remains continuous and is sampled at $t=az$. Thus $L=5$, $La=5$, and the temporal sampling spacing equals the spatial spacing, $a=1$. The two-component **Wilson**, rather than staggered, fermion is $c_j=\sqrt a\,\psi(0,x_j)$. With Wilson coefficient $r=1$, its finite-lattice Hamiltonian is
$$
\begin{split}
H_{\rm lat}={}&
\sum_{j=-2}^{2}c_j^\dagger(m+r/a)\beta c_j\\
&+\sum_{j=-2}^{1}\left[
c_j^\dagger\frac{-i\alpha-r\beta}{2a}c_{j+1}
+\mathrm{h.c.}\right]
+\frac a2\sum_{j=-2}^{1}E_{j+1/2}^{\,2}.
\end{split}
$$
In particular, the onsite Wilson contribution is retained at **both** endpoints and the nearest-neighbor Wilson contribution on every retained link.

Define $q_j=c_j^\dagger c_j-1$ and $Q=\sum_jq_j$. Axial gauge sets the spatial link transporters to the identity. Rather than truncating independent electric-link Hilbert spaces, the construction solves Gauss’s law exactly:
$$
E_{j+1/2}=g\left(\sum_{k=-2}^{j}q_k-\frac Q2\right),\quad
E_{-5/2}=-\frac{gQ}{2},\quad E_{5/2}=\frac{gQ}{2}.
$$
These charge-dependent, symmetric boundary fluxes make
$E_{j+1/2}-E_{j-1/2}-gq_j=0$ at every vertex. There is **no electric-field truncation**. The resulting electric energy is nonlocal in the fermion charges; open boundaries do not preserve spatial translations.

Axial gauge does not remove the unequal-time transporter. The chosen temporal potential obeys
$$
A_{0,j+1}-A_{0,j}=-aE_{j+1/2},\qquad
\sum_{j=-2}^{2}A_{0,j}=0.
$$
It is linearly interpolated between sites, with
$A_0(s,x)=e^{iH_{\rm lat}s}A_0(x)e^{-iH_{\rm lat}s}$. The specified lattice realization of the straight-line operator is
$$
W_z=\exp\left[-ig\int_0^{az}ds\,A_0(s,x=s)\right],
\quad W_0=\mathbf1,\qquad
O_{\rm lat}(z)=a^{-1}c_z^\dagger(az)(\mathbf1-\alpha)W_zc_0(0).
$$
The integral has signed oriented bounds. The displayed exponential is the specified **ordinary exponential of the integral**, not a substituted path-ordered prescription. Since $\mathbf1-\alpha=\operatorname{diag}(0,2)$, only the second spinor component contributes. At $z=0$ the finite-lattice realization uses $W_0=\mathbf1$ and equal-time operators; this specifies the regulator-level coincident insertion without claiming a continuum coincident-point limit.

## Qubit mapping and physical sectors

There are ten fermion modes, ordered by site and then spinor component. For $u=1,2$, mode $n(j,u)=2(j+2)+u-1$ maps to qubit $n$ by
$$
c_n=\left(\prod_{k<n}Z_k\right)\frac{X_n+iY_n}{2},
\qquad
c_n^\dagger=\left(\prod_{k<n}Z_k\right)\frac{X_n-iY_n}{2},
\qquad n_n=\frac{\mathbf1-Z_n}{2}.
$$
The mapped Hamiltonian contains Wilson-fermion hopping strings and electric-energy $ZZ$ terms. The mapped insertion is, with its ordering unchanged,
$$
O_{\rm qc}(z)=\frac2a\,c_{n(z,2)}^\dagger(az)\,W_z\,c_5.
$$

Exact link elimination leaves a $2^{10}=1024$-dimensional fermionic space represented by ten system qubits. The external states occupy the $Q=0$, five-fermion sector of dimension $\binom{10}{5}=252$. Acting first with $c_5$ visits the $Q=-1$, four-fermion sector of dimension $\binom{10}{4}=210$. Its Hamiltonian, reconstructed electric fields, and temporal transporter must remain available: inserting a neutral-sector projector between the fermion operators would change the observable. The mapped Hamiltonian conserves $Q$, and the eliminated Gauss operators vanish identically in both sectors. Axial charge is not imposed as a sector constraint.

## Quantum algorithm

For each state, a shared, number-preserving variational unitary acts on an orthogonal reference state. Each ansatz layer applies paired $RXX(\theta)RYY(\theta)$ gates on successive adjacent modes, followed by $RZZ(\lambda)$ gates across successive site boundaries. These paired rotations and density entanglers preserve $Q=0$. Increasing $D_{\rm ans}$ appends a complete layer with new parameters without changing earlier layers. A weighted two-state variational calculation prepares the distinct charge-zero targets; its investigated depths are $D_{\rm ans}=1,2,3,6$. Energy and energy-variance tests assess preparation separately from observable accuracy.

For nonzero $t=az$, the algorithm approximates $e^{-iH_{\rm lat}t}$ by a symmetric second-order product formula. It separates commuting electric $ZZ$ terms from ordered, exactly paired number-preserving quadratic blocks. The step counts investigated are $N_T=1,2,4,8,16$. Signed midpoint integration and a symmetric product formula approximate the ordinary exponential defining $W_z$; negative $z$ retains the negative integration weights. At $z=0$, evolution and the Wilson factor are omitted, so changing $N_T$ has no effect there.

The transition measurement uses one ancilla in addition to the ten system qubits. Controlled preparation produces
$(|0\rangle|\phi\rangle+|1\rangle|\psi\rangle)/\sqrt2$.
For each choice $b,d\in\{X,Y\}$, a controlled trajectory has branch operator
$$
V_{bd}=U_{\rm approx}(-t)P_{n(z,2)}^b
U_{\rm approx}(t)\,\widetilde W_z\,P_5^d,\qquad
P_n^b=\left(\prod_{k<n}Z_k\right)b_n .
$$
Ancilla readout obtains the real and imaginary parts of
$C_{bd}=\langle\phi|V_{bd}|\psi\rangle$ separately. The **requested matrix element**, rather than any one $C_{bd}$, is reconstructed as
$$
{\cal M}_{\rm circuit}(z)
=\frac{C_{XX}+iC_{XY}-iC_{YX}+C_{YY}}{2a},
$$
or, using the corresponding ancilla expectations,
$$
\begin{split}
\operatorname{Re}{\cal M}_{\rm circuit}
&=\frac{XX_{\rm real}-XY_{\rm imag}+YX_{\rm imag}+YY_{\rm real}}{2a},\\
\operatorname{Im}{\cal M}_{\rm circuit}
&=\frac{XX_{\rm imag}+XY_{\rm real}-YX_{\rm real}+YY_{\rm imag}}{2a}.
\end{split}
$$
The controlled state preparations, endpoint strings, evolution, and Wilson factors all contribute to circuit cost; they are not free black boxes.

## Numerical results

All values below concern the **fixed five-site lattice**, not the continuum theory. Energies use the unshifted Hamiltonian and natural-unit energy convention; the lattice observable carries its stated factor $a^{-1}$. The cross-check uses absolute observable, tail, and classical-agreement tolerances of $0.001$, $0.001$, and $0.0001$, respectively. These checks test different propositions.

### Noiseless algorithm-validation branch

The shallowest variational states, at $D_{\rm ans}=1$, are best-effort states. For $|\phi\rangle$, the energy is $-8.0321$, its absolute error against the sector eigenvalue is $0.1147$, and its energy variance is $0.3633$; for $|\psi\rangle$, the corresponding values are $-5.0499$, $1.5319$, and $0.9782$. At $D_{\rm ans}=6$, the selected energies improve to $-8.146408$ and $-6.578513$, with variances $0.001635$ and $0.005627$. The runtime labels this depth state-preparation validated, although its $|\psi\rangle$ **absolute** energy error, $0.003364$, exceeds the separately recorded $0.001$ energy tolerance. Some selected optimizer runs also ended at their iteration limit. Preparation labels therefore cannot stand in for an observable-convergence test.

![VQE energy error and energy variance as functions of ansatz depth.](figures/vqe_quality.png)

The two classical-reference calculations provide a more serious qualification. SciPy’s exact finite-sector calculation reports charge-zero energies $-8.146728168238681$ and $-6.581876473282012$. The tensor-network calculation reports $-8.146728168233993$ and $-6.581876473282010$: the ground-energy difference is about $4.69\times10^{-12}$. SciPy’s observable calculation is marked converged; the tensor-network observable calculation is **not**, including outer-sample scan changes of about $8.23\times10^{-5}$ against its $2\times10^{-5}$ observable-uncertainty criterion. Their observable disagreement is nevertheless much larger than the reported combined uncertainties and the $0.0001$ classical tolerance.

| $z$ | SciPy ${\cal M}(z)$ | Tensor-network ${\cal M}(z)$ | $|{\cal M}_{\rm SciPy}-{\cal M}_{\rm TN}|$ |
|---:|---:|---:|---:|
| $-2$ | $0.00385+0.19246i$ | $0.18555-0.05151i$ | $0.3042$ |
| $-1$ | $0.17442+0.18604i$ | $0.13691-0.21516i$ | $0.4030$ |
| $0$ | $0.30135+0.00000i$ | $-0.07483-0.29191i$ | $0.4762$ |
| $1$ | $0.17442-0.18604i$ | $-0.22353-0.12277i$ | $0.4030$ |
| $2$ | $0.00385-0.19246i$ | $-0.18745+0.04410i$ | $0.3042$ |

The table reports the reconstructed observable in each method, not its individual measurement components. Across the samples, reported combined classical uncertainties range from about $2.84\times10^{-8}$ to $1.16\times10^{-4}$; energy agreement does not resolve the observable discrepancy. In particular, the different complex central-sample answers must not be repaired by assuming a phase or an even/odd symmetry that has not been established for these ordered transition matrix elements.

![SciPy and tensor-network results for the requested observable.](figures/classical_references.png)

The noiseless circuit scan covers all five signed samples at $D_{\rm ans}=1,2,3,6$ and $N_T=1,2,4,8,16$. **No depth tail** meets the $0.001$ stability tolerance: every recorded $D_{\rm ans}=3$ to $6$ change exceeds it. For $z\ne0$, no final $N_T=8$ to $16$ tail meets that tolerance either. The zero Trotter-step changes at $z=0$ demonstrate only that this equal-time circuit omits evolution, not that it is accurate. Every one of the 100 scanned points misses the $0.001$ algorithm-agreement tolerance against SciPy. At the deepest recorded corner, $D_{\rm ans}=6$, $N_T=16$, the respective errors for $z=-2,-1,0,1,2$ are $0.154$, $0.467$, $0.581$, $0.273$, and $0.234$. These are observed scan endpoints, **not extrapolated converged answers**.

![Noiseless quantum-algorithm error over the ansatz-depth and Trotter-step grid.](figures/algorithm_error_grid.png)

The scientific cross-check accordingly has status **not approved**: independent classical observable agreement, noiseless depth stability, noncentral Trotter stability, and quantum-versus-SciPy accuracy all fail. The scan characterizes failures of the present approximation and reference comparison; it does not validate the finite-lattice matrix element against two mutually consistent classical calculations.

### Minimal-hardware-demonstration branch: identical noiseless controls

The deliberately shallow demonstration point is $D_{\rm ans}=1$, $N_T=1$, regardless of its appreciable algorithmic error. Its identical **noiseless-circuit** reconstructed values, ordered by $z=-2,-1,0,1,2$, are approximately
$$
0.06686+0.00477i,\quad
-0.04840+0.05798i,\quad
-0.61113-0.65215i,\quad
-0.08965-0.16635i,\quad
-0.03214+0.03568i .
$$
Their recorded errors against SciPy are respectively $0.198$, $0.257$, $1.122$, $0.265$, and $0.231$; preparation is unvalidated at this depth. These values specify the *only* appropriate like-for-like ideal targets for a hypothetical run of those same shallow circuits. They are neither hardware measurements nor points in a converged deeper scan.

![SciPy, tensor-network, shallow and deepest noiseless-circuit results, with available IBM hardware data and error bars, on the same observable grid.](figures/combined_observable.png)

The supplied combined figure is retained as provided. Its caption’s reference to “available IBM hardware data and error bars” must **not** be read as evidence of retrieved IBM results in this record: submission was skipped and execution is marked *not retrieved*. The classical curves also disagree, while the shallow and deepest circuit curves represent distinct noiseless runtime controls. No hardware points or statistical hardware error bars can be interpreted from the supplied execution evidence.

## Quantum-hardware status

Hardware execution **has not been demonstrated**. A plan considered complete $D_{\rm ans}=1$, $N_T=1$ observable recipes on IBM backends, but the submission decision was *do not submit*; no IBM job was submitted and no result was retrieved. There are no measured statistical error bars, zero-noise-extrapolation (ZNE) results, or mitigation-status fallback to report. Consequently, even the narrower test of hardware output against an identical noiseless circuit has not occurred; deeper convergence circuits did not run on hardware.

The recorded reason for rejection is that no single backend plausibly preserved a meaningful signal for **every** requested sample. Even the shortest, central-sample transpiled recipes require about $1{,}351$ two-qubit gates each and have substantial accumulated calibration-error indicators; the other samples require roughly $7{,}101$–$7{,}199$ two-qubit gates per worst recipe and have smaller ideal component signals. For example, a planned IBM Boston central-sample deployment reached ISA depth $5{,}245$, above the advisory depth reference of $5{,}000$, and a worst-recipe two-qubit calibration-error sum of about $1.56$, above its advisory reference of $1.0$. These sums are **risk indicators, not measured output fidelities**. The plan does not supply shot allocation or a ZNE amplification budget sufficient to establish a distinguishable reconstructed signal. Hardware availability and transpilation therefore did not justify submission, much less continuum accuracy.

## Limitations and conclusion

This report specifies a gauge-consistent, untruncated-link realization of a particular **finite-lattice** lightlike transition operator and a circuit procedure for reconstructing its full complex matrix element. It does not establish a continuum limit: only $a=1$, $L=5$ was studied, and coincident-point continuum behavior was not assessed. More immediately, the tensor-network observable is not marked converged, the two classical observables disagree far beyond their stated uncertainties, and the noiseless circuit observable has neither stable depth and nonzero-time Trotter tails nor accuracy at the recorded scan endpoints. Resolving the reference implementation or conventions and extending justified convergence tests are prerequisites to a validated finite-lattice answer. No hardware-versus-noiseless validation is available because the scientifically motivated hardware submission was rejected before execution.

## References and evidence provenance

The methodological literature explicitly identified in the supplied evidence is:

- *arXiv:2606.22602v1*, sections on shared multistate variational preparation; used only as a modified organizational precedent, not as this lattice’s reference-state or gate construction.
- *arXiv:2401.08044v2*, section on real-time digital simulations; relevant to product-formula steps and convergence checks, not a source for the transition interferometer used here.
- *arXiv:1810.03421v2*, section on variational Schwinger-model simulation; relevant to structured Gauss-eliminated evolution, without substituting its encoding or measurement circuit.

The numerical statements and four supplied figures derive from the provided continuum and discretization specifications, qubit and algorithm definitions, VQE and noiseless measurement records, SciPy and tensor-network reference records, cross-check, and hardware planning and rejection records. No external numerical result or hardware run is inferred from those sources.

## Workflow resource usage

Cumulative recorded attempts, including failures and retries. Stage and LLM times overlap. LLM duration includes network wait and generation, not isolated internal reasoning. Missing usage is unknown; token sums cover reported usage only. Reasoning tokens are a subset of output. Report snapshot includes Agent10 LLM usage, but excludes its unfinished stage and document conversion. Unrecorded historical or reused work has no measured duration.

Original user input length (local estimate; counted once): **316 tokens**.
Clarification answers (separate local estimate): 0 tokens. Encoding: `o200k_base`. Source: `submitted_config`.
Counts use compact sorted JSON of submitted scientific fields, including field names, punctuation and UI selections/defaults. They exclude system prompts, generated questions, agent outputs and repeated context; they measure input length, not scientific complexity or API billing.

| Stage | Status | Attempts | Stage time (s) | LLM time (s) | LLM calls | Input tokens | Output tokens | Total tokens | Reasoning tokens | Cached input tokens | Calls missing usage |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| agent1 | completed | 1 | 84.926 | 84.160 | 2 | 8786 | 8234 | 17020 | 3906 | 0 | 0 |
| agent2 | completed | 1 | 150.460 | 149.702 | 3 | 30098 | 14862 | 44960 | 6178 | 0 | 0 |
| agent3 | completed | 1 | 109.849 | 109.146 | 2 | 19598 | 12778 | 32376 | 6700 | 0 | 0 |
| agent4_observable | completed | 1 | 97.807 | 96.991 | 1 | 22420 | 9400 | 31820 | 2871 | 0 | 0 |
| agent4_state | completed | 1 | 60.656 | 59.887 | 1 | 21812 | 6611 | 28423 | 2585 | 0 | 0 |
| agent5_observable | completed | 1 | 67.892 | 66.717 | 1 | 15385 | 7840 | 23225 | 1989 | 0 | 0 |
| agent5_state | completed | 1 | 50.965 | 49.892 | 1 | 12989 | 7575 | 20564 | 987 | 0 | 0 |
| agent6 | completed | 1 | 69.557 | 116.085 | 2 | 21658 | 13346 | 35004 | 2369 | 0 | 0 |
| agent7 | completed | 1 | 90.768 | 90.028 | 1 | 9115 | 8627 | 17742 | 2641 | 0 | 0 |
| agent8 | completed | 1 | 28.968 | 28.501 | 1 | 28300 | 2597 | 30897 | 1317 | 0 | 0 |
| agent9 | completed | 1 | 21.996 | 21.348 | 1 | 19703 | 1602 | 21305 | 849 | 0 | 0 |
| crosscheck | completed | 1 | 2.505 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| final_report | running | 0 | N/A | 57.643 | 1 | 195980 | 5123 | 201103 | 297 | 0 | 0 |
| hardware_plan | completed | 1 | 71.590 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| hardware_retrieve | skipped | 0 | N/A | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| hardware_submit | skipped | 0 | N/A | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| itensor_reference | completed | 1 | 4721.564 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| measurement | completed | 1 | 2055.687 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| scipy_reference | completed | 2 | 49.749 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |
| vqe | completed | 1 | 409.464 | 0.000 | 0 | N/A | N/A | N/A | N/A | N/A | 0 |

Recorded totals: input_tokens=405844; output_tokens=98595; total_tokens=504439; reasoning_tokens=32689; cached_input_tokens=0; llm_seconds=930.099; stage_seconds=8144.404; usage_missing_calls=0.
