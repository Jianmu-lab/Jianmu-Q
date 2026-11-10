import json
from collections import defaultdict
from fractions import Fraction
from math import comb, pi

from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp


PARAMETER_CONTRACT = {'constraints': [{'applies_when': 'always',
                  'id': 'immutable_geometry_and_samples',
                  'parameters': ['lattice spacing: a', 'number of lattice site: L'],
                  'reason': 'Preserves the supplied coordinate convention and both bilocal '
                            'endpoints.',
                  'requirement': "Use a=1 and L=5; the Observable Specification's signed "
                                 'z_index endpoints must belong to site indices -2..2, and '
                                 'each sampled time must equal a*z_index.',
                  'severity': 'fatal'},
                 {'applies_when': 'always',
                  'id': 'physical_flux_in_every_visited_sector',
                  'parameters': ['bare coupling: g'],
                  'reason': 'Maintains gauge consistency and reflection symmetry through the '
                            'complete ordered operator.',
                  'requirement': 'At every lattice vertex impose the stated Gauss relation '
                                 'with E_{-5/2}=-g*Q/2 and E_{5/2}=g*Q/2; retain both Q=0 and '
                                 'the insertion-visited Q=-1 sector.',
                  'severity': 'fatal'},
                 {'applies_when': 'always',
                  'id': 'direct_wilson_laplacian',
                  'parameters': ['Wilson coefficient: r', 'lattice spacing: a'],
                  'reason': 'Direct open-boundary Wilson second derivative, without an '
                            'unaccounted summation-by-parts boundary change.',
                  'requirement': 'Keep the onsite r/a term at every site and the -r/(2*a) term '
                                 'on each retained nearest-neighbor link.',
                  'severity': 'fatal'},
                 {'applies_when': 'always',
                  'id': 'straight_line_definition',
                  'parameters': ['lattice spacing: a', 'bare coupling: g'],
                  'reason': 'Axial gauge removes spatial transporters, not the unequal-time '
                            'Wilson line.',
                  'requirement': 'Use the signed straight path x=s, 0<=s<=a*z_index with its '
                                 'reversed oriented integral for negative z_index; retain the '
                                 'temporal transporter and as-written insertion order.',
                  'severity': 'fatal'}],
 'discretizations': [{'parameter_references': ['lattice spacing: a',
                                               'number of lattice site: L'],
                      'scheme': 'centered spatial open chain and continuous Hamiltonian real '
                                'time',
                      'sector': 'spacetime',
                      'settings': {'boundary_electric_fluxes': 'E_{-5/2}=-g*Q/2; E_{5/2}=g*Q/2',
                                   'independent_gauss_constraint_count': 4,
                                   'internal_link_count': 4,
                                   'plaquette_count': 0,
                                   'spatial_boundary_condition': 'open',
                                   'spatial_cell_count': 4,
                                   'spatial_sites': 'j=-2,-1,0,1,2; x_j=a*j; origin j=0',
                                   'temporal_sample_coordinates': 't=a*z_index, with signed '
                                                                  'indices supplied by the '
                                                                  'Observable Specification',
                                   'vertex_count': 5},
                      'truncation': {'reason': '', 'scheme': 'none', 'settings': {}}},
                     {'parameter_references': ['bare mass: m',
                                               'lattice spacing: a',
                                               'Wilson coefficient: r'],
                      'scheme': 'two-component gauge-covariant spatial Wilson second '
                                'derivative',
                      'sector': 'fermion',
                      'settings': {'alpha': 'sigma_3',
                                   'beta': 'sigma_1',
                                   'fermionic_mode_count': 10,
                                   'gamma0': 'sigma_1',
                                   'gamma1': '-i*sigma_2',
                                   'mode_indexing': 'c_{j,alpha}, j=-2..2, alpha=1,2; '
                                                    'c_j=sqrt(a)*psi(0,a*j)',
                                   'nearest_neighbor_wilson_coefficient': '-r/(2*a) on every '
                                                                          'retained internal '
                                                                          'link',
                                   'onsite_wilson_coefficient': 'r/a at every site, including '
                                                                'endpoints'},
                      'truncation': {'reason': '',
                                     'scheme': 'exact fermionic Fock space',
                                     'settings': {'occupation_per_mode': [0, 1]}}},
                     {'parameter_references': ['bare coupling: g', 'lattice spacing: a'],
                      'scheme': 'axial gauge with exact Gauss-law elimination and symmetric '
                                'charge-dependent boundary flux',
                      'sector': 'gauge',
                      'settings': {'charge_density': 'q_j=c_j^dagger*c_j-1',
                                   'effective_degree_count': 10,
                                   'effective_qubit_count': 10,
                                   'geometry_reference': 'spacetime discretization settings',
                                   'internal_electric_field': 'E_{j+1/2}=g*(sum_{k=-2}^{j}q_k-Q/2)',
                                   'kinematic_hilbert_dimension': 1024,
                                   'locality_tradeoff': 'Independent links and their '
                                                        'constraint overhead are removed; '
                                                        'electric energy is a sum of squared '
                                                        'charge-prefix operators.',
                                   'neutral_sector_dimension': 252,
                                   'physical_hilbert_dimension': 1024,
                                   'single_annihilation_intermediate_sector': 'Q=-1; dimension '
                                                                              'binomial(10,4)=210',
                                   'spatial_transporter_after_gauge_fixing': 'identity on each '
                                                                             'internal link',
                                   'temporal_potential': 'A0_{j+1}-A0_j=-a*E_{j+1/2}; '
                                                         'sum_{j=-2}^{2}A0_j=0',
                                   'total_charge': 'Q=sum_{j=-2}^{2}q_j'},
                      'truncation': {'reason': '',
                                     'scheme': 'none',
                                     'settings': {'reason': 'Electric fields are exactly '
                                                            'reconstructed on a finite '
                                                            'fermionic Fock space; no '
                                                            'independent link Hilbert space '
                                                            'remains.'}}}],
 'external_states': {'definitions': {'phi': 'Quantum-number-sector eigenstate; level_index=0; '
                                            'quantum_numbers={"charge": 0}',
                                     'psi': 'Quantum-number-sector eigenstate; level_index=1; '
                                            'quantum_numbers={"charge": 0}'},
                     'equivalent_groups': [],
                     'labels': ['phi', 'psi']},
 'model': {'gauge_structure': 'local U(1)',
           'name': 'Schwinger model',
           'spacetime_dimension': '1+1'},
 'parameters': [{'domain': {'rule': 'positive'},
                 'immutable': True,
                 'name': 'bare coupling: g',
                 'required_for_run': True,
                 'role': 'continuum bare coupling',
                 'selected_value': 0.5,
                 'source_ref': '/user_input/parameters/bare coupling: g',
                 'symbol': 'g',
                 'type': 'real',
                 'unit': 'inverse length'},
                {'domain': {},
                 'immutable': True,
                 'name': 'bare mass: m',
                 'required_for_run': True,
                 'role': 'continuum bare fermion mass',
                 'selected_value': 0.5,
                 'source_ref': '/user_input/parameters/bare mass: m',
                 'symbol': 'm',
                 'type': 'real',
                 'unit': 'inverse length'},
                {'domain': {'rule': 'positive'},
                 'immutable': True,
                 'name': 'lattice spacing: a',
                 'required_for_run': True,
                 'role': 'spatial and sampled-temporal index spacing',
                 'selected_value': 1,
                 'source_ref': '/user_input/parameters/lattice spacing: a',
                 'symbol': 'a',
                 'type': 'real',
                 'unit': 'length'},
                {'domain': {'rule': 'exactly 5 for the selected centered geometry'},
                 'immutable': True,
                 'name': 'number of lattice site: L',
                 'required_for_run': True,
                 'role': 'immutable spatial site count',
                 'selected_value': 5,
                 'source_ref': '/user_input/parameters/number of lattice site: L',
                 'symbol': 'L',
                 'type': 'integer',
                 'unit': None},
                {'domain': {'rule': 'positive'},
                 'name': 'Wilson coefficient: r',
                 'required_for_run': True,
                 'role': 'selected spatial Wilson regulator coefficient',
                 'selected_value': 1,
                 'symbol': 'r',
                 'type': 'real',
                 'unit': None}],
 'schema_version': '1.1',
 'validation_obligations': [{'description': 'The Q=0 physical sector is nonempty and contains '
                                            'distinct zero-based levels 0 and 1; the Q=-1 '
                                            'intermediate sector is nonempty.',
                             'id': 'sector_spectrum',
                             'severity': 'fatal',
                             'stage': 'post_construction'},
                            {'description': "Gauss's law holds at every lattice vertex in "
                                            'every visited charge sector, and [H_lat,Q]=0.',
                             'id': 'gauss_and_charge',
                             'severity': 'fatal',
                             'stage': 'post_construction'},
                            {'description': 'The evolution and temporal Wilson-line operators '
                                            'are defined on both visited charge sectors; no '
                                            'neutral-only projection is inserted between the '
                                            'ordered fermion operators.',
                             'id': 'full_intermediate_evolution',
                             'severity': 'fatal',
                             'stage': 'pre_simulation'}]}

STATE_PREPARATION_CONTRACT = {'adapter_interface': {'builder': 'build_state_preparation',
                       'returns': ['QuantumCircuit', 'ordered_parameters'],
                       'supports_controlled': True,
                       'supports_inverse': True,
                       'unitary': True},
 'ansatz': {'depth_extension_rule': 'Append one complete layer with fresh parameters '
                                    'theta[D,n] for n=0..2*L-2 followed by lambda[D,t] for '
                                    't=0..L-2; leave all earlier gates and parameters '
                                    'unchanged.',
            'depth_symbol': 'D_ans',
            'family_id': 'open_wilson_adjacent_hopping_density_v1',
            'layer_operation_order_rule': 'For each d, execute RXX(n,n+1) immediately followed '
                                          'by RYY(n,n+1) for each n in increasing order. Then '
                                          'execute RZZ(2*t+1,2*t+2) for each t in increasing '
                                          'order. Repeat for increasing d.',
            'layer_operations': [{'angle': 'theta[d,n]',
                                  'controls': [],
                                  'gate': 'RXX',
                                  'index_ranges': {'n': '0..2*L-2; L=5'},
                                  'operation': 'indexed_loop',
                                  'targets': ['n', 'n+1']},
                                 {'angle': 'theta[d,n]',
                                  'controls': [],
                                  'gate': 'RYY',
                                  'index_ranges': {'n': '0..2*L-2; L=5'},
                                  'operation': 'indexed_loop',
                                  'targets': ['n', 'n+1']},
                                 {'angle': 'lambda[d,t]',
                                  'controls': [],
                                  'gate': 'RZZ',
                                  'index_ranges': {'t': '0..L-2; L=5'},
                                  'operation': 'indexed_loop',
                                  'targets': ['2*t+1', '2*t+2']}],
            'nested_by_depth': True,
            'parameter_order_rule': 'For depth d=0..D_ans-1 in increasing order, '
                                    'theta[d,0],...,theta[d,2*L-2], then '
                                    'lambda[d,0],...,lambda[d,L-2]. Both state circuits use '
                                    'the same logical parameters in the same order. '
                                    'RXX(alpha), RYY(alpha), and RZZ(alpha) mean '
                                    'exp(-i*alpha*XX/2), exp(-i*alpha*YY/2), and '
                                    'exp(-i*alpha*ZZ/2), respectively.',
            'physical_sector': {'preserved_exactly': True,
                                'required': True,
                                'rule': 'Both references have occupation sum_n b_n=L=5, hence '
                                        'Q=sum_n b_n-L=0. Each paired adjacent '
                                        'RXX(theta)RYY(theta)=exp[-i*theta*(XX+YY)/2] '
                                        'preserves occupation number; every RZZ preserves it. '
                                        'All mapped local Gauss operators G_t are identically '
                                        'zero after exact elimination. No projection of the '
                                        'separately defined Q=-1 insertion sector is part of '
                                        'state preparation.'},
            'recommended_test_depths': [1, 2, 3],
            'reference_state_rule': 'In Qiskit little-endian qubit order, initialize occupied '
                                    'even-numbered modes 0,2,...,2*L-2 and empty odd-numbered '
                                    'modes. For every site t in increasing order apply '
                                    'RXX(pi/4), RYY(pi/4) on (2*t,2*t+1), followed by Sdg on '
                                    '2*t+1. This is the level-0 reference for phi. The level-1 '
                                    'reference for psi is that same prepared state followed by '
                                    "Z on central site's second component, qubit L=5. These "
                                    'orthogonal references are followed by the same shared '
                                    'ansatz.',
            'reference_states': {'phi': {'basis_state': '0101010101',
                                         'operation_order_rule': 'Execute the three listed '
                                                                 'operations consecutively for '
                                                                 'each t, then increment t; do '
                                                                 'not execute three separate '
                                                                 'site-wide sweeps.',
                                         'operations': [{'angle': 'pi/4',
                                                         'controls': [],
                                                         'gate': 'RXX',
                                                         'index_ranges': {'t': '0..L-1; L=5'},
                                                         'operation': 'indexed_loop',
                                                         'targets': ['2*t', '2*t+1']},
                                                        {'angle': 'pi/4',
                                                         'controls': [],
                                                         'gate': 'RYY',
                                                         'index_ranges': {'t': '0..L-1; L=5'},
                                                         'operation': 'indexed_loop',
                                                         'targets': ['2*t', '2*t+1']},
                                                        {'angle': None,
                                                         'controls': [],
                                                         'gate': 'Sdg',
                                                         'index_ranges': {'t': '0..L-1; L=5'},
                                                         'operation': 'indexed_loop',
                                                         'targets': ['2*t+1']}]},
                                 'psi': {'basis_state': '0101010101',
                                         'operation_order_rule': 'Execute RXX, RYY, Sdg '
                                                                 'consecutively for each t in '
                                                                 'increasing order, then '
                                                                 'execute Z on qubit 5.',
                                         'operations': [{'angle': 'pi/4',
                                                         'controls': [],
                                                         'gate': 'RXX',
                                                         'index_ranges': {'t': '0..L-1; L=5'},
                                                         'operation': 'indexed_loop',
                                                         'targets': ['2*t', '2*t+1']},
                                                        {'angle': 'pi/4',
                                                         'controls': [],
                                                         'gate': 'RYY',
                                                         'index_ranges': {'t': '0..L-1; L=5'},
                                                         'operation': 'indexed_loop',
                                                         'targets': ['2*t', '2*t+1']},
                                                        {'angle': None,
                                                         'controls': [],
                                                         'gate': 'Sdg',
                                                         'index_ranges': {'t': '0..L-1; L=5'},
                                                         'operation': 'indexed_loop',
                                                         'targets': ['2*t+1']},
                                                        {'angle': None,
                                                         'controls': [],
                                                         'gate': 'Z',
                                                         'operation': 'gate',
                                                         'targets': ['5']}]}},
            'symmetry_preservation': [{'conserved_quantity_id': 'vector_charge',
                                       'gate_level_reason': 'The references contain exactly '
                                                            'five occupied modes. On every '
                                                            'adjacent pair '
                                                            '[XX+YY,Z_n+Z_(n+1)]=0; paired '
                                                            'RXX/RYY gates implement its '
                                                            'exponential, and each RZZ '
                                                            'commutes with Q. The complete '
                                                            'ordered layer and every '
                                                            'repetition therefore commute with '
                                                            'Q. Adjacent mixing and density '
                                                            'entanglers permit nontrivial '
                                                            'states within Q=0.',
                                       'preserved_exactly': True,
                                       'state_labels': ['phi', 'psi'],
                                       'strategy': 'exact_circuit',
                                       'target_eigenvalues': {'phi': 0, 'psi': 0}},
                                      {'conserved_quantity_id': 'local_gauge_constraint',
                                       'gate_level_reason': 'Every G_t is the zero operator on '
                                                            'the exact Gauss-law-eliminated '
                                                            'mapping, including the selected '
                                                            'references and every state '
                                                            'produced by a complete layer. No '
                                                            'penalty or gauge-sector projector '
                                                            'is used.',
                                       'preserved_exactly': True,
                                       'state_labels': ['phi', 'psi'],
                                       'strategy': 'exact_circuit',
                                       'target_eigenvalues': {'phi': 0, 'psi': 0}},
                                      {'conserved_quantity_id': 'time_translations',
                                       'gate_level_reason': 'Finite-depth variational states '
                                                            'are not assumed to be exact H_qc '
                                                            'eigenstates.',
                                       'preserved_exactly': False,
                                       'state_labels': ['phi', 'psi'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'phi': 'unspecified',
                                                              'psi': 'unspecified'}},
                                      {'conserved_quantity_id': 'charge_conjugation',
                                       'gate_level_reason': 'Charge zero does not fix C '
                                                            'parity; the ordered layer is not '
                                                            'constrained to commute with C_qc.',
                                       'preserved_exactly': False,
                                       'state_labels': ['phi', 'psi'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'phi': 'unspecified',
                                                              'psi': 'unspecified'}},
                                      {'conserved_quantity_id': 'spatial_reflection',
                                       'gate_level_reason': 'Reflection eigenvalues are '
                                                            'unspecified; independently '
                                                            'parameterized gates in a fixed '
                                                            'order are not asserted to commute '
                                                            'with the fermionic reflection '
                                                            'circuit.',
                                       'preserved_exactly': False,
                                       'state_labels': ['phi', 'psi'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'phi': 'unspecified',
                                                              'psi': 'unspecified'}},
                                      {'conserved_quantity_id': 'time_reversal',
                                       'gate_level_reason': "The target's antiunitary "
                                                            'transformation character is '
                                                            'unspecified and is not imposed.',
                                       'preserved_exactly': False,
                                       'state_labels': ['phi', 'psi'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'phi': 'unspecified',
                                                              'psi': 'unspecified'}},
                                      {'conserved_quantity_id': 'combined_PT',
                                       'gate_level_reason': 'No specified PT eigenvalue or '
                                                            'complete-layer PT commutation is '
                                                            'assumed.',
                                       'preserved_exactly': False,
                                       'state_labels': ['phi', 'psi'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'phi': 'unspecified',
                                                              'psi': 'unspecified'}},
                                      {'conserved_quantity_id': 'combined_CP',
                                       'gate_level_reason': 'No specified CP eigenvalue or '
                                                            'complete-layer CP commutation is '
                                                            'assumed.',
                                       'preserved_exactly': False,
                                       'state_labels': ['phi', 'psi'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'phi': 'unspecified',
                                                              'psi': 'unspecified'}}]},
 'contract_type': 'state_preparation',
 'literature_sources': [{'applicability': 'modified: shared number-preserving '
                                          'multistate-unitary organization only; its periodic '
                                          'momentum-resolved staggered-model references and '
                                          'blocks are not used',
                         'locator': 'Preparation of hadronic state; equations defining '
                                    'U(theta) and the multistate loss',
                         'source_path': 'arXiv-2606.22602v1/GPDs_v2.tex'}],
 'schema_version': '1.1',
 'state_labels': ['phi', 'psi']}


# Agent 3's expanded L=5 terms, grouped by their stated coefficient.
_EXPANDED_L5 = (
    ("IIIIIIIIII",),
    (
        "IIIIIIIIXX", "IIIIIIIIYY", "IIIIIIXXII", "IIIIIIYYII",
        "IIIIXXIIII", "IIIIYYIIII", "IIXXIIIIII", "IIYYIIIIII",
        "XXIIIIIIII", "YYIIIIIIII",
    ),
    (
        "IIIIIIIYZX", "IIIIIIXZYI", "IIIIIYZXII", "IIIIXZYIII",
        "IIIYZXIIII", "IIXZYIIIII", "IYZXIIIIII", "XZYIIIIIII",
    ),
    (
        "IIIIIIIXZY", "IIIIIIYZXI", "IIIIIXZYII", "IIIIYZXIII",
        "IIIXZYIIII", "IIYZXIIIII", "IXZYIIIIII", "YZXIIIIIII",
    ),
    (
        "IIIIIIXZZX", "IIIIIIYZZY", "IIIIIIIXXI", "IIIIIIIYYI",
        "IIIIXZZXII", "IIIIYZZYII", "IIIIIXXIII", "IIIIIYYIII",
        "IIXZZXIIII", "IIYZZYIIII", "IIIXXIIIII", "IIIYYIIIII",
        "XZZXIIIIII", "YZZYIIIIII", "IXXIIIIIII", "IYYIIIIIII",
    ),
    (
        "IIIIIIIIZZ", "IIIIIIZZII", "IIIIZZIIII", "IIZZIIIIII",
        "ZZIIIIIIII",
    ),
    (
        "IIIIIIIZIZ", "IIIIIIZIIZ", "IIIIIIIZZI", "IIIIIIZIZI",
        "IIIIIZIZII", "IIIIZIIZII", "IIIIIZZIII", "IIIIZIZIII",
        "IIIZIZIIII", "IIZIIZIIII", "IIIZZIIIII", "IIZIZIIIII",
        "IZIZIIIIII", "ZIIZIIIIII", "IZZIIIIIII", "ZIZIIIIIII",
    ),
    (
        "IIIZIIIIIZ", "IIZIIIIIIZ", "IIIZIIIIZI", "IIZIIIIIZI",
        "IZIIIIIZII", "ZIIIIIIZII", "IZIIIIZIII", "ZIIIIIZIII",
    ),
    ("IZIIIIIIIZ", "ZIIIIIIIIZ", "IZIIIIIIZI", "ZIIIIIIIZI"),
)


def _scalar(value):
    # In particular, Fraction parses exact rational strings such as "-1/4".
    return Fraction(str(value))


def _pauli(number_of_qubits, factors):
    label = ["I"] * number_of_qubits
    for qubit, letter in factors.items():
        label[number_of_qubits - 1 - qubit] = letter
    return "".join(label)


def _pair(number_of_qubits, p, q, first, last):
    factors = {p: first, q: last}
    factors.update({k: "Z" for k in range(p + 1, q)})
    return _pauli(number_of_qubits, factors)


def _hamiltonian_terms(L, a, g, m, r):
    N = 2 * L
    terms = defaultdict(Fraction)

    def add(label, coefficient):
        terms[label] += coefficient

    add("I" * N, a * g * g * L * (L - 1) / 16)

    onsite = (m + r / a) / 2
    hopping = Fraction(1, 4) / a
    cross = -r / (4 * a)

    for t in range(L):
        p, q = 2 * t, 2 * t + 1
        add(_pair(N, p, q, "X", "X"), onsite)
        add(_pair(N, p, q, "Y", "Y"), onsite)

    for t in range(L - 1):
        for component, sign in ((0, 1), (1, -1)):
            p = 2 * t + component
            q = p + 2
            add(_pair(N, p, q, "X", "Y"), sign * hopping)
            add(_pair(N, p, q, "Y", "X"), -sign * hopping)

        for p, q in ((2 * t, 2 * t + 3), (2 * t + 1, 2 * t + 2)):
            add(_pair(N, p, q, "X", "X"), cross)
            add(_pair(N, p, q, "Y", "Y"), cross)

    for p in range(N):
        for q in range(p + 1, N):
            sign_sum = sum(
                (1 if p // 2 > link else -1)
                * (1 if q // 2 > link else -1)
                for link in range(L - 1)
            )
            add(_pauli(N, {p: "Z", q: "Z"}), a * g * g * sign_sum / 16)

    return {label: coefficient for label, coefficient in terms.items() if coefficient}


def _check_expanded_l5(terms, a, g, m, r):
    coefficients = (
        5 * a * g * g / 4,
        (m + r / a) / 2,
        Fraction(1, 4) / a,
        -Fraction(1, 4) / a,
        -r / (4 * a),
        a * g * g / 4,
        a * g * g / 8,
        -a * g * g / 8,
        -a * g * g / 4,
    )
    expanded = {
        label: coefficient
        for labels, coefficient in zip(_EXPANDED_L5, coefficients)
        for label in labels
        if coefficient
    }
    if terms != expanded:
        raise ValueError("Indexed Hamiltonian rules disagree with Agent 3's L=5 terms")


def configure_runtime(parameter_contract):
    global _L, _N, _HAMILTONIAN

    values = {entry["name"]: entry["selected_value"]
              for entry in parameter_contract["parameters"]}
    a = _scalar(values["lattice spacing: a"])
    g = _scalar(values["bare coupling: g"])
    m = _scalar(values["bare mass: m"])
    r = _scalar(values["Wilson coefficient: r"])
    L = values["number of lattice site: L"]

    if a != 1:
        raise ValueError("The supplied geometry requires lattice spacing a=1")
    if isinstance(L, bool) or not isinstance(L, int) or L < 1 or L % 2 != 1:
        raise ValueError("The indexed mapping requires a positive odd centered L")

    terms = _hamiltonian_terms(L, a, g, m, r)
    if L == 5:
        _check_expanded_l5(terms, a, g, m, r)

    _L, _N = L, 2 * L
    _HAMILTONIAN = SparsePauliOp.from_list(
        [(label, complex(float(coefficient))) for label, coefficient in terms.items()]
    )


def build_hamiltonian():
    return _HAMILTONIAN.copy()


def physical_basis_indices(state_label=None):
    if state_label is not None and state_label not in ("phi", "psi"):
        raise ValueError("Unknown state label")
    # Both requested levels have charge Q=0, i.e. exactly L occupied modes.
    return [index for index in range(1 << _N) if index.bit_count() == _L]


def build_state_preparation(state_label, depth, reference_level=None):
    if state_label not in ("phi", "psi"):
        raise ValueError("Unknown state label")
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError("depth must be a positive integer")

    target_level = 0 if state_label == "phi" else 1
    if reference_level is None:
        level = target_level
    elif (
        isinstance(reference_level, bool)
        or not isinstance(reference_level, int)
        or not 0 <= reference_level <= target_level
    ):
        raise ValueError("reference_level is outside the target's designed levels")
    else:
        level = reference_level

    circuit = QuantumCircuit(_N)
    for t in range(_L):
        circuit.x(2 * t)
    for t in range(_L):
        # Qiskit's RXX and RYY implement exp(-i*angle*XX/2) and
        # exp(-i*angle*YY/2), respectively, on the specified qubits.
        circuit.rxx(pi / 4, 2 * t, 2 * t + 1)
        circuit.ryy(pi / 4, 2 * t, 2 * t + 1)
        circuit.sdg(2 * t + 1)
    if level == 1:
        circuit.z(_L)

    ordered_parameters = []
    for d in range(depth):
        theta = ParameterVector(f"theta_{d}", _N - 1)
        density = ParameterVector(f"lambda_{d}", _L - 1)

        for n in range(_N - 1):
            angle = theta[n]
            ordered_parameters.append(angle)
            circuit.rxx(angle, n, n + 1)
            circuit.ryy(angle, n, n + 1)

        for t in range(_L - 1):
            angle = density[t]
            ordered_parameters.append(angle)
            circuit.rzz(angle, 2 * t + 1, 2 * t + 2)

    circuit.global_phase = 0
    return circuit, ordered_parameters


configure_runtime(PARAMETER_CONTRACT)
