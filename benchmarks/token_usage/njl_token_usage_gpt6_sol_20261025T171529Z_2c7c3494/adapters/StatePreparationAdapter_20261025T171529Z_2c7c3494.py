import json
from fractions import Fraction
from numbers import Integral
from math import pi

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp


PARAMETER_CONTRACT = {'constraints': [{'applies_when': 'always',
                  'id': 'geometry_and_insertions',
                  'parameters': ['number of lattice site: L', 'lattice spacing: a'],
                  'reason': 'All supplied insertions must exist without periodic '
                            'identification or coordinate rescaling.',
                  'requirement': 'Use the specified centered open-chain site indices and '
                                 'require each observable spatial index to belong to those '
                                 'site indices; physical insertion time and position are each '
                                 'z*a.',
                  'severity': 'fatal'},
                 {'applies_when': 'always',
                  'id': 'wilson_open_boundary',
                  'parameters': ['Wilson parameter: r', 'lattice spacing: a'],
                  'reason': 'This is the selected finite open-boundary second-derivative '
                            'operator.',
                  'requirement': 'Retain onsite Wilson coefficient r/a at every site, '
                                 'including endpoints, and Wilson hopping -r/(2*a) only on '
                                 'retained nearest-neighbor links.',
                  'severity': 'fatal'},
                 {'applies_when': 'always',
                  'id': 'charge_sector_path',
                  'parameters': [],
                  'reason': 'The ordered two-insertion observable visits an intermediate '
                            'charge sector.',
                  'requirement': 'Select the zero-based level-1 hadron within Q_lat=0; do not '
                                 'substitute the unrestricted ground state. Define evolution '
                                 'after the annihilation insertion in Q_lat=q-1 for each '
                                 'external state of charge q, without imposing Q_lat=0 on the '
                                 'vacuum.',
                  'severity': 'fatal'},
                 {'applies_when': 'always',
                  'id': 'unshifted_hamiltonian_and_direct_composite',
                  'parameters': ['bare coupling: g', 'bare quark mass: m'],
                  'reason': 'Neither Hamiltonian coefficients nor the observable may depend on '
                            'an unknown interacting-vacuum expectation value.',
                  'requirement': 'Use the direct finite-CAR B_j^2 and the unshifted '
                                 'Hamiltonian; implement vacuum subtraction only between the '
                                 'two external-state matrix elements.',
                  'severity': 'fatal'}],
 'discretizations': [{'parameter_references': ['lattice spacing: a',
                                               'number of lattice site: L'],
                      'scheme': 'centered open spatial chain; continuous exact Hamiltonian '
                                'time',
                      'sector': 'spacetime',
                      'settings': {'coordinate_rule': 'For lattice index z, t=z*a and x=z*a in '
                                                      'units c=1; exact Hamiltonian real-time '
                                                      'evolution is used.',
                                   'independent_gauge_constraint_count': 0,
                                   'nearest_neighbor_link_count': 4,
                                   'nearest_neighbor_link_indices': 'j=-2,-1,0,1 for link '
                                                                    '(j,j+1)',
                                   'plaquette_count': 0,
                                   'site_indices': 'j=-2,-1,0,1,2',
                                   'spatial_boundary_condition': 'open; fields outside the '
                                                                 'retained sites are zero for '
                                                                 'spatial differences',
                                   'spatial_dimension': 1,
                                   'vertex_count': 5},
                      'truncation': {'reason': '', 'scheme': 'none', 'settings': {}}},
                     {'parameter_references': ['bare coupling: g',
                                               'bare quark mass: m',
                                               'lattice spacing: a',
                                               'Wilson parameter: r'],
                      'scheme': 'two-component centered-difference Wilson fermions with direct '
                                'local scalar four-fermion composite and Jordan-Wigner '
                                'encoding',
                      'sector': 'fermion',
                      'settings': {'charge_operator': 'Q_lat=sum_{j=-2}^{2}(n_{j,0}+n_{j,1}-1)',
                                   'fermionic_mode_count': 10,
                                   'gamma_0': 'sigma_1',
                                   'gamma_0_gamma_1': 'sigma_3',
                                   'gamma_0_gamma_minus': 'identity-sigma_3',
                                   'gamma_1': '-i*sigma_2',
                                   'local_composite_prescription': 'B_j^2 evaluated directly '
                                                                   'in the finite CAR algebra; '
                                                                   'no normal ordering or '
                                                                   'interacting-vacuum '
                                                                   'counterterm',
                                   'mode_index': 'p=2*(j+2)+s',
                                   'spinor_component_indices': 's=0,1',
                                   'wilson_boundary_prescription': 'Full onsite r/a at every '
                                                                   'retained site; Wilson '
                                                                   'hopping -r/(2*a) on each '
                                                                   'retained nearest-neighbor '
                                                                   'link.'},
                      'truncation': {'reason': "A fermionic mode's two-dimensional occupation "
                                               'space is exact.',
                                     'scheme': 'none',
                                     'settings': {'local_mode_occupation': [0, 1]}}}],
 'external_states': {'definitions': {'hadron': 'Quantum-number-sector eigenstate; '
                                               'level_index=1; quantum_numbers={"charge": 0}',
                                     'vacuum': 'Ground state / vacuum'},
                     'equivalent_groups': [],
                     'labels': ['hadron', 'vacuum']},
 'model': {'gauge_structure': 'none',
           'name': 'one flavor NJL model in 1+1-dimensional spacetime',
           'spacetime_dimension': '1+1'},
 'parameters': [{'domain': {},
                 'immutable': True,
                 'name': 'bare coupling: g',
                 'required_for_run': True,
                 'role': 'Coefficient of the continuum scalar four-fermion interaction.',
                 'selected_value': 0.5,
                 'source_ref': '/user_input/parameters/bare coupling: g',
                 'symbol': 'g',
                 'type': 'real',
                 'unit': None},
                {'domain': {},
                 'immutable': True,
                 'name': 'bare quark mass: m',
                 'required_for_run': True,
                 'role': 'Continuum bare fermion mass.',
                 'selected_value': 0.5,
                 'source_ref': '/user_input/parameters/bare quark mass: m',
                 'symbol': 'm',
                 'type': 'real',
                 'unit': None},
                {'domain': {'exclusive_minimum': 0},
                 'immutable': True,
                 'name': 'lattice spacing: a',
                 'required_for_run': True,
                 'role': 'Spatial spacing and the scale of insertion-coordinate indices.',
                 'selected_value': 1,
                 'source_ref': '/user_input/parameters/lattice spacing: a',
                 'symbol': 'a',
                 'type': 'real',
                 'unit': None},
                {'domain': {},
                 'immutable': True,
                 'name': 'number of lattice site: L',
                 'required_for_run': True,
                 'role': 'Number of spatial sites.',
                 'selected_value': 5,
                 'source_ref': '/user_input/parameters/number of lattice site: L',
                 'symbol': 'L',
                 'type': 'integer',
                 'unit': None},
                {'domain': {},
                 'name': 'Wilson parameter: r',
                 'required_for_run': True,
                 'role': 'Chosen spatial Wilson second-derivative coefficient.',
                 'selected_value': 1,
                 'symbol': 'r',
                 'type': 'real',
                 'unit': None}],
 'schema_version': '1.1',
 'validation_obligations': [{'description': 'The Q_lat=0 sector is nonempty and contains a '
                                            'zero-based level-1 Hamiltonian eigenstate.',
                             'id': 'hadron_sector_exists',
                             'severity': 'fatal',
                             'stage': 'post_construction'},
                            {'description': 'Each requested state is an eigenstate meeting its '
                                            'stated ground-state or sector-level definition; '
                                            "any degeneracy affecting a named state's identity "
                                            'requires resolution without assigning an '
                                            'unprovided discrete-symmetry eigenvalue.',
                             'id': 'external_state_resolution',
                             'severity': 'fatal',
                             'stage': 'post_construction'},
                            {'description': 'For each external-state charge q, the lattice '
                                            'operators and Hamiltonian are defined on the q-1 '
                                            'sector visited between the ordered insertions, '
                                            'and the second insertion returns to q.',
                             'id': 'insertion_sector_support',
                             'severity': 'fatal',
                             'stage': 'post_construction'},
                            {'description': 'The constructed finite Hamiltonian commutes with '
                                            'Q_lat.',
                             'id': 'finite_charge_conservation',
                             'severity': 'fatal',
                             'stage': 'post_construction'}]}

STATE_PREPARATION_CONTRACT = {'adapter_interface': {'builder': 'build_state_preparation',
                       'returns': ['QuantumCircuit', 'ordered_parameters'],
                       'supports_controlled': True,
                       'supports_inverse': True,
                       'unitary': True},
 'ansatz': {'current_instance_resource_estimate': {'L': 5,
                                                   'counting_rule': 'Count each Pauli rotation '
                                                                    'using endpoint H/S basis '
                                                                    'gates, two CNOTs per '
                                                                    'support edge, and one RZ; '
                                                                    'count X, RY, and RZ as '
                                                                    'one-qubit gates. Counts '
                                                                    'exclude cancellations or '
                                                                    'native RXX/RYY/RZZ '
                                                                    'optimizations.',
                                                   'hadron_generator_instances_per_layer': 18,
                                                   'hadron_independent_parameters_per_layer': 18,
                                                   'hadron_layer_cnot_count_straightforward_pauli_expansion': 94,
                                                   'hadron_layer_one_qubit_gate_count_straightforward_pauli_expansion': 187,
                                                   'hadron_level_1_reference_additional_one_qubit_gates': 1,
                                                   'maximum_control_arity': 1,
                                                   'reference_cnot_count_straightforward_pauli_expansion': 20,
                                                   'reference_one_qubit_gate_count_straightforward_pauli_expansion': 80,
                                                   'vacuum_generator_instances_per_layer': 28,
                                                   'vacuum_independent_parameters_per_layer': 28,
                                                   'vacuum_layer_additional_one_qubit_gates': 10},
            'depth_extension_rule': 'For each state label, preserve all existing gates and '
                                    'logical parameter identities as an exact prefix; append '
                                    'one layer with fresh parameters in the same class and '
                                    'index order. Both hadron references always receive the '
                                    'same appended layer and the same fresh parameter '
                                    'identities.',
            'depth_symbol': 'D_ans',
            'family_id': 'open_wilson_njl_sparse_charge_preserving_hopping_zz_v1',
            'layer_operations': [{'angle': 'eta[d,p]',
                                  'controls': [],
                                  'gate': 'RY',
                                  'index_ranges': {'d': 'current layer index',
                                                   'p': '0,...,2*L-1'},
                                  'operation': 'indexed_loop',
                                  'state_labels': ['vacuum'],
                                  'targets': ['p']},
                                 {'angle': 'theta[d,n] for each rotation; together '
                                           'exp(-i*theta[d,n]*(S_XX+S_YY)/2)',
                                  'controls': [],
                                  'gate': 'PauliRotation(S_XX(2*n,2*n+1),theta[d,n]) followed '
                                          'by PauliRotation(S_YY(2*n,2*n+1),theta[d,n])',
                                  'index_ranges': {'d': 'current layer index',
                                                   'n': '0,...,L-1',
                                                   'ordering': 'For each n apply XX then YY '
                                                               'before advancing n'},
                                  'operation': 'indexed_loop',
                                  'state_labels': ['hadron', 'vacuum'],
                                  'targets': ['2*n', '2*n+1']},
                                 {'angle': 'The two explicitly signed PauliRotation angles '
                                           'stated in gate',
                                  'controls': [],
                                  'gate': 'PauliRotation(S_XY(p,p+2),(1-2*s)*kappa[d,n,s]) '
                                          'followed by '
                                          'PauliRotation(S_YX(p,p+2),-(1-2*s)*kappa[d,n,s])',
                                  'index_ranges': {'d': 'current layer index',
                                                   'n': '0,...,L-2',
                                                   'ordering': 'Increasing n, then increasing '
                                                               's; for each pair apply XY '
                                                               'before YX. The target p+1 '
                                                               'carries the mandatory '
                                                               'intermediate Jordan--Wigner Z, '
                                                               'not an exchange endpoint.',
                                                   's': '0,1 for each n'},
                                  'operation': 'indexed_loop',
                                  'state_labels': ['hadron', 'vacuum'],
                                  'targets': ['p=2*n+s', 'p+1', 'p+2']},
                                 {'angle': 'zeta[d,n]',
                                  'controls': [],
                                  'gate': 'RZZ',
                                  'index_ranges': {'d': 'current layer index',
                                                   'n': '0,...,L-1'},
                                  'operation': 'indexed_loop',
                                  'state_labels': ['hadron', 'vacuum'],
                                  'targets': ['2*n', '2*n+1']}],
            'nested_by_depth': True,
            'non_imposed_symmetries': {'lorentz_boost': 'Continuum-only; no finite-chain '
                                                        'constraint.',
                                       'spatial_translation': 'Broken by the open boundary; no '
                                                              'momentum projection or '
                                                              'translation constraint.'},
            'parameter_order_rule': 'Create separate parameter sets for hadron and vacuum. '
                                    'Within each depth d=0,...,D_ans-1 order vacuum-only '
                                    'eta[d,p] for p=0,...,2*L-1; theta[d,n] for n=0,...,L-1; '
                                    'kappa[d,n,s] for n=0,...,L-2 and s=0,1; zeta[d,n] for '
                                    'n=0,...,L-1. Omit eta for hadron. Gate application uses '
                                    'this same class order. Within a class apply gates in '
                                    'increasing listed indices. All rotations R_P(alpha) mean '
                                    'exp(-i*alpha*P/2), including Qiskit RY, RZ, RXX, and RYY. '
                                    'Hadron level-0 and level-1 circuits use the identical '
                                    'theta, kappa, and zeta objects and values; vacuum '
                                    'parameters are independent.',
            'physical_sector': {'preserved_exactly': True,
                                'required': True,
                                'rule': 'The hadron level-0 and level-1 references both have '
                                        'popcount L, and every hadron-layer generator commutes '
                                        'with Q_qc=N-L; hence both complete ordered circuits '
                                        'remain in Q_qc=0, of dimension binomial(2*L,L). The '
                                        'physical-sector requirement does not assign a charge '
                                        'to the separately prepared unrestricted vacuum. '
                                        'Vacuum RY gates allow access to other popcounts. No '
                                        'gauge or Gauss sector exists.'},
            'primitive_definitions': {'PauliRotation(P,alpha)': 'The exact unitary '
                                                                'exp(-i*alpha*P/2). For each '
                                                                'endpoint X, apply H before '
                                                                'its parity ladder and H '
                                                                'afterward. For each endpoint '
                                                                'Y, apply Sdg then H before '
                                                                'the ladder and H then S '
                                                                'afterward. Intermediate Z '
                                                                'qubits receive no basis '
                                                                'change. On contiguous support '
                                                                'p,...,q apply CNOT(k,k+1) for '
                                                                'k=p,...,q-1, RZ(alpha) on q, '
                                                                'and CNOT(k,k+1) for '
                                                                'k=q-1,...,p. This defines a '
                                                                'finite one- and two-qubit '
                                                                'gate expansion; on ZZ support '
                                                                'use the same ladder without '
                                                                'basis changes. An onsite RXX '
                                                                'or RYY may equivalently use '
                                                                "Qiskit's exact gate of that "
                                                                'name.',
                                      'S_AB(p,q)': 'For p<q, place A on qubit p and B on qubit '
                                                   'q, Z on each qubit strictly between p and '
                                                   "q, and I elsewhere; follow Agent 3's qubit "
                                                   'ordering.',
                                      'exchange_conservation': 'XX+YY and XY-YX, including '
                                                               'their Jordan--Wigner Z '
                                                               'strings, each consist of one '
                                                               'fermion-creation and one '
                                                               'fermion-annihilation '
                                                               'contribution and commute with '
                                                               'total number N=sum_p n_p.'},
            'recommended_test_depths': [1, 2, 3],
            'reference_state_rule': 'Let n=j+(L-1)/2, p=2*n+s, with centered odd open L and '
                                    '2*L qubits; the supplied instance has L=5. Bitstrings '
                                    'list qubits 2*L-1 down to 0. Begin every reference at all '
                                    'zeros. Apply X to odd qubits 2*n+1 for every n, then for '
                                    'each n in increasing order apply RXX(pi/4) and RYY(pi/4) '
                                    'on (2*n,2*n+1), followed by RZ(pi/2) on 2*n. This '
                                    'produces the normalized onsite product '
                                    '(|01>-|10>)/sqrt(2) up to global phase and has popcount '
                                    "L. The hadron's internal level-0 reference is this "
                                    'product; its user-target level-1 reference additionally '
                                    'applies RZ(pi) on even qubit 2*((L-1)/2), producing an '
                                    'orthogonal central-site triplet. Apply the same shared '
                                    'hadron ansatz to both references. The vacuum uses an '
                                    'independently parameterized ansatz and the product '
                                    'reference, without prescribing the vacuum charge.',
            'reference_states': {'hadron': {'auxiliary_references': [{'basis_state': '0000000000',
                                                                      'level_index': 0,
                                                                      'operations_rule': 'Use '
                                                                                         'the '
                                                                                         'first '
                                                                                         'four '
                                                                                         'indexed '
                                                                                         'reference '
                                                                                         'operations '
                                                                                         'above, '
                                                                                         'omitting '
                                                                                         'the '
                                                                                         'final '
                                                                                         'central-site '
                                                                                         'RZ(pi). '
                                                                                         'Apply '
                                                                                         'precisely '
                                                                                         'the '
                                                                                         'same '
                                                                                         'hadron '
                                                                                         'layer, '
                                                                                         'parameter '
                                                                                         'objects, '
                                                                                         'and '
                                                                                         'layer '
                                                                                         'order '
                                                                                         'as '
                                                                                         'for '
                                                                                         'the '
                                                                                         'level-1 '
                                                                                         'reference.',
                                                                      'user_visible_target': False}],
                                            'basis_state': '0000000000',
                                            'basis_state_general_rule': '2*L zero bits, listed '
                                                                        'from qubit 2*L-1 down '
                                                                        'to qubit 0',
                                            'operations': [{'angle': None,
                                                            'controls': [],
                                                            'gate': 'X',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n+1']},
                                                           {'angle': 'pi/4',
                                                            'controls': [],
                                                            'gate': 'RXX',
                                                            'index_ranges': {'n': '0,...,L-1',
                                                                             'ordering': 'For '
                                                                                         'each '
                                                                                         'n, '
                                                                                         'apply '
                                                                                         'this '
                                                                                         'RXX, '
                                                                                         'then '
                                                                                         'the '
                                                                                         'following '
                                                                                         'RYY '
                                                                                         'and '
                                                                                         'RZ '
                                                                                         'before '
                                                                                         'advancing '
                                                                                         'n'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n', '2*n+1']},
                                                           {'angle': 'pi/4',
                                                            'controls': [],
                                                            'gate': 'RYY',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n', '2*n+1']},
                                                           {'angle': 'pi/2',
                                                            'controls': [],
                                                            'gate': 'RZ',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n']},
                                                           {'angle': 'pi',
                                                            'controls': [],
                                                            'gate': 'RZ',
                                                            'index_ranges': {'applies_to': 'hadron '
                                                                                           'user-target '
                                                                                           'level-1 '
                                                                                           'reference '
                                                                                           'only'},
                                                            'operation': 'gate',
                                                            'targets': ['2*((L-1)/2)']}],
                                            'reference_orthogonality_rule': 'Central-site '
                                                                            'singlet and '
                                                                            'triplet are '
                                                                            'orthogonal, and '
                                                                            'all other onsite '
                                                                            'factors coincide.',
                                            'reference_popcount': 'L; 5 in the supplied '
                                                                  'instance',
                                            'target_level_index': 1},
                                 'vacuum': {'basis_state': '0000000000',
                                            'basis_state_general_rule': '2*L zero bits, listed '
                                                                        'from qubit 2*L-1 down '
                                                                        'to qubit 0',
                                            'operations': [{'angle': None,
                                                            'controls': [],
                                                            'gate': 'X',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n+1']},
                                                           {'angle': 'pi/4',
                                                            'controls': [],
                                                            'gate': 'RXX',
                                                            'index_ranges': {'n': '0,...,L-1',
                                                                             'ordering': 'For '
                                                                                         'each '
                                                                                         'n, '
                                                                                         'apply '
                                                                                         'this '
                                                                                         'RXX, '
                                                                                         'then '
                                                                                         'the '
                                                                                         'following '
                                                                                         'RYY '
                                                                                         'and '
                                                                                         'RZ '
                                                                                         'before '
                                                                                         'advancing '
                                                                                         'n'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n', '2*n+1']},
                                                           {'angle': 'pi/4',
                                                            'controls': [],
                                                            'gate': 'RYY',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n', '2*n+1']},
                                                           {'angle': 'pi/2',
                                                            'controls': [],
                                                            'gate': 'RZ',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n']}]}},
            'symmetry_preservation': [{'conserved_quantity_id': 'global_U1',
                                       'gate_level_reason': 'Both orthogonal references have '
                                                            'N=L. Every onsite and '
                                                            'string-correct intersite exchange '
                                                            'commutes with N; onsite ZZ also '
                                                            'commutes with N. Therefore each '
                                                            'complete ordered layer, and its '
                                                            'repetitions, preserve Q_qc=0. The '
                                                            'connected onsite/intersite '
                                                            'hopping graph and ZZ interactions '
                                                            'provide nontrivial reachability '
                                                            'within that sector.',
                                       'preserved_exactly': True,
                                       'state_labels': ['hadron'],
                                       'strategy': 'exact_circuit',
                                       'target_eigenvalues': {'hadron': '0'}},
                                      {'conserved_quantity_id': 'global_U1',
                                       'gate_level_reason': 'An unrestricted ground state '
                                                            'cannot be assigned an unprovided '
                                                            'charge. Independent vacuum RY '
                                                            'gates change occupation, '
                                                            'permitting access to multiple '
                                                            'charge sectors; charge is not a '
                                                            'hard circuit constraint.',
                                       'preserved_exactly': False,
                                       'state_labels': ['vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'time_translation',
                                       'gate_level_reason': 'Neither target has a supplied '
                                                            'energy eigenvalue; variational '
                                                            'layers need not commute with '
                                                            'H_qc.',
                                       'preserved_exactly': False,
                                       'state_labels': ['hadron', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'hadron': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'spatial_reflection_P',
                                       'gate_level_reason': 'No reflection eigenvalue is '
                                                            'supplied, and independently '
                                                            'ordered edge rotations are not '
                                                            'claimed to commute with the '
                                                            'fermionic reflection.',
                                       'preserved_exactly': False,
                                       'state_labels': ['hadron', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'hadron': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'antiunitary_T',
                                       'gate_level_reason': 'No antiunitary target character '
                                                            'is supplied; the parameterized '
                                                            'circuit does not enforce one.',
                                       'preserved_exactly': False,
                                       'state_labels': ['hadron', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'hadron': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'combined_PT',
                                       'gate_level_reason': 'No PT target character is '
                                                            'supplied; no PT-compatible '
                                                            'complete-layer ordering is '
                                                            'imposed.',
                                       'preserved_exactly': False,
                                       'state_labels': ['hadron', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'hadron': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'charge_conjugation_C',
                                       'gate_level_reason': 'Q_qc=0 does not determine '
                                                            'charge-conjugation parity, and '
                                                            'neither target has a supplied C '
                                                            'eigenvalue.',
                                       'preserved_exactly': False,
                                       'state_labels': ['hadron', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'hadron': 'unspecified',
                                                              'vacuum': 'unspecified'}}]},
 'contract_type': 'state_preparation',
 'literature_sources': [{'applicability': 'modified: only the '
                                          'orthogonal-reference/shared-unitary '
                                          'quantum-number-resolving motif applies; periodic '
                                          'momentum sectors, staggered gauge discretization, '
                                          'gauge generators, reference circuits, and '
                                          'Hamiltonian blocks do not apply to the open '
                                          'Wilson--NJL chain',
                         'locator': 'section Preparation of hadronic state; equations defining '
                                    'the orthogonal reference states, U(theta), and the '
                                    'multi-state loss',
                         'source_path': 'arXiv-2606.22602v1/GPDs_v2.tex'}],
 'schema_version': '1.1',
 'state_labels': ['hadron', 'vacuum']}


# Agent 3's L=5 expanded list is used only to check the indexed construction.
_EXPANDED_L5 = (
    ("IIIIIIIIII", "identity"),
    ("IIIIIIIIXX", "onsite"), ("IIIIIIIIYY", "onsite"),
    ("IIIIIIIIZZ", "density"),
    ("IIIIIIXXII", "onsite"), ("IIIIIIYYII", "onsite"),
    ("IIIIIIZZII", "density"),
    ("IIIIXXIIII", "onsite"), ("IIIIYYIIII", "onsite"),
    ("IIIIZZIIII", "density"),
    ("IIXXIIIIII", "onsite"), ("IIYYIIIIII", "onsite"),
    ("IIZZIIIIII", "density"),
    ("XXIIIIIIII", "onsite"), ("YYIIIIIIII", "onsite"),
    ("ZZIIIIIIII", "density"),
    ("IIIIIIIYZX", "kinetic_pos"), ("IIIIIIIXZY", "kinetic_neg"),
    ("IIIIIIYZXI", "kinetic_neg"), ("IIIIIIXZYI", "kinetic_pos"),
    ("IIIIIYZXII", "kinetic_pos"), ("IIIIIXZYII", "kinetic_neg"),
    ("IIIIYZXIII", "kinetic_neg"), ("IIIIXZYIII", "kinetic_pos"),
    ("IIIYZXIIII", "kinetic_pos"), ("IIIXZYIIII", "kinetic_neg"),
    ("IIYZXIIIII", "kinetic_neg"), ("IIXZYIIIII", "kinetic_pos"),
    ("IYZXIIIIII", "kinetic_pos"), ("IXZYIIIIII", "kinetic_neg"),
    ("YZXIIIIIII", "kinetic_neg"), ("XZYIIIIIII", "kinetic_pos"),
    ("IIIIIIXZZX", "wilson"), ("IIIIIIYZZY", "wilson"),
    ("IIIIIIIXXI", "wilson"), ("IIIIIIIYYI", "wilson"),
    ("IIIIXZZXII", "wilson"), ("IIIIYZZYII", "wilson"),
    ("IIIIIXXIII", "wilson"), ("IIIIIYYIII", "wilson"),
    ("IIXZZXIIII", "wilson"), ("IIYZZYIIII", "wilson"),
    ("IIIXXIIIII", "wilson"), ("IIIYYIIIII", "wilson"),
    ("XZZXIIIIII", "wilson"), ("YZZYIIIIII", "wilson"),
    ("IXXIIIIIII", "wilson"), ("IYYIIIIIII", "wilson"),
)

_L = None
_NQ = None
_HAMILTONIAN = None


def _pauli_label(nqubits, p, q, left, right):
    """Agent 3's S_AB(p,q), with Qiskit label position nqubits-1-p."""
    symbols = ["I"] * nqubits
    symbols[nqubits - 1 - p] = left
    symbols[nqubits - 1 - q] = right
    for mode in range(p + 1, q):
        symbols[nqubits - 1 - mode] = "Z"
    return "".join(symbols)


def _adjacent_label(nqubits, p, left, right):
    return _pauli_label(nqubits, p, p + 1, left, right)


def configure_runtime(parameter_contract):
    """Bind numerical inputs and the indexed open-chain Agent 3 Hamiltonian."""
    global _L, _NQ, _HAMILTONIAN

    selected = {
        item["name"]: item["selected_value"]
        for item in parameter_contract["parameters"]
    }
    lattice_size = selected["number of lattice site: L"]
    if (isinstance(lattice_size, bool)
            or not isinstance(lattice_size, Integral)
            or lattice_size < 1 or lattice_size % 2 != 1):
        raise ValueError("The indexed mapping requires an odd L >= 1.")
    L = int(lattice_size)
    nq = 2 * L

    def exact_input(name):
        value = selected[name]
        if isinstance(value, bool):
            raise ValueError(f"{name} must be real.")
        return Fraction(str(value))

    parameters = {
        name: exact_input(name) for name in (
            "bare coupling: g",
            "bare quark mass: m",
            "lattice spacing: a",
            "Wilson parameter: r",
        )
    }
    a = parameters["lattice spacing: a"]
    if a <= 0:
        raise ValueError("Lattice spacing must be positive.")

    # These are the coefficient expressions in Agent 3's indexed terms.
    coefficients = {
        "identity": -L * parameters["bare coupling: g"] / (2 * a),
        "onsite": (
            parameters["bare quark mass: m"]
            + parameters["Wilson parameter: r"] / a
        ) / 2,
        "density": parameters["bare coupling: g"] / (2 * a),
        "kinetic_pos": Fraction("1/4") / a,
        "kinetic_neg": -Fraction("1/4") / a,
        "wilson": -parameters["Wilson parameter: r"] / (4 * a),
    }

    terms = [("I" * nq, "identity")]
    for n in range(L):
        p = 2 * n
        terms.extend((
            (_adjacent_label(nq, p, "X", "X"), "onsite"),
            (_adjacent_label(nq, p, "Y", "Y"), "onsite"),
            (_adjacent_label(nq, p, "Z", "Z"), "density"),
        ))
    for n in range(L - 1):
        for s in (0, 1):
            p = 2 * n + s
            xy = "kinetic_pos" if s == 0 else "kinetic_neg"
            yx = "kinetic_neg" if s == 0 else "kinetic_pos"
            terms.extend((
                (_pauli_label(nq, p, p + 2, "X", "Y"), xy),
                (_pauli_label(nq, p, p + 2, "Y", "X"), yx),
            ))
    for n in range(L - 1):
        for p, q in ((2 * n, 2 * n + 3), (2 * n + 1, 2 * n + 2)):
            terms.extend((
                (_pauli_label(nq, p, q, "X", "X"), "wilson"),
                (_pauli_label(nq, p, q, "Y", "Y"), "wilson"),
            ))

    if L == 5 and tuple(terms) != _EXPANDED_L5:
        raise ValueError("Indexed mapping does not reproduce Agent 3's L=5 list.")

    bound = SparsePauliOp.from_list(
        [(label, float(coefficients[kind])) for label, kind in terms]
    )
    _L, _NQ, _HAMILTONIAN = L, nq, bound


def build_hamiltonian():
    return _HAMILTONIAN.copy()


def physical_basis_indices(state_label=None):
    if state_label not in (None, "hadron", "vacuum"):
        raise ValueError(f"Unknown state label: {state_label!r}")
    if state_label == "hadron":
        return np.fromiter(
            (b for b in range(1 << _NQ) if b.bit_count() == _L),
            dtype=np.int64,
        )
    return np.arange(1 << _NQ, dtype=np.int64)


def _endpoint_basis_before(circuit, qubit, pauli):
    if pauli == "X":
        circuit.h(qubit)
    elif pauli == "Y":
        circuit.sdg(qubit)
        circuit.h(qubit)


def _endpoint_basis_after(circuit, qubit, pauli):
    if pauli == "X":
        circuit.h(qubit)
    elif pauli == "Y":
        circuit.h(qubit)
        circuit.s(qubit)


def _pauli_rotation(circuit, p, q, left, right, angle):
    """Append exp(-i*angle*S_AB(p,q)/2), including every intervening Z."""
    _endpoint_basis_before(circuit, p, left)
    _endpoint_basis_before(circuit, q, right)
    for k in range(p, q):
        circuit.cx(k, k + 1)
    circuit.rz(angle, q)
    for k in range(q - 1, p - 1, -1):
        circuit.cx(k, k + 1)
    _endpoint_basis_after(circuit, p, left)
    _endpoint_basis_after(circuit, q, right)


def build_state_preparation(state_label, depth, reference_level=None):
    if state_label not in ("hadron", "vacuum"):
        raise ValueError(f"Unknown state label: {state_label!r}")
    if isinstance(depth, bool) or not isinstance(depth, Integral) or depth < 1:
        raise ValueError("depth must be a positive integer.")
    depth = int(depth)

    if state_label == "vacuum":
        if reference_level is not None:
            raise ValueError("The unrestricted vacuum has no reference level.")
    else:
        if reference_level is None:
            reference_level = 1
        if (isinstance(reference_level, bool)
                or not isinstance(reference_level, Integral)
                or reference_level not in (0, 1)):
            raise ValueError("Hadron reference_level must be 0 or 1.")

    circuit = QuantumCircuit(_NQ)
    for n in range(_L):
        circuit.x(2 * n + 1)
    for n in range(_L):
        p = 2 * n
        circuit.rxx(pi / 4, p, p + 1)
        circuit.ryy(pi / 4, p, p + 1)
        circuit.rz(pi / 2, p)
    if state_label == "hadron" and reference_level == 1:
        circuit.rz(pi, 2 * ((_L - 1) // 2))

    prefix = state_label
    eta = (
        ParameterVector(f"{prefix}_eta", depth * _NQ)
        if state_label == "vacuum" else None
    )
    theta = ParameterVector(f"{prefix}_theta", depth * _L)
    kappa = ParameterVector(f"{prefix}_kappa", depth * 2 * (_L - 1))
    zeta = ParameterVector(f"{prefix}_zeta", depth * _L)
    ordered_parameters = []

    for d in range(depth):
        if eta is not None:
            for p in range(_NQ):
                angle = eta[d * _NQ + p]
                ordered_parameters.append(angle)
                circuit.ry(angle, p)

        for n in range(_L):
            angle = theta[d * _L + n]
            ordered_parameters.append(angle)
            p = 2 * n
            _pauli_rotation(circuit, p, p + 1, "X", "X", angle)
            _pauli_rotation(circuit, p, p + 1, "Y", "Y", angle)

        for n in range(_L - 1):
            for s in (0, 1):
                angle = kappa[d * 2 * (_L - 1) + 2 * n + s]
                ordered_parameters.append(angle)
                p = 2 * n + s
                signed = (1 - 2 * s) * angle
                _pauli_rotation(circuit, p, p + 2, "X", "Y", signed)
                _pauli_rotation(circuit, p, p + 2, "Y", "X", -signed)

        for n in range(_L):
            angle = zeta[d * _L + n]
            ordered_parameters.append(angle)
            _pauli_rotation(circuit, 2 * n, 2 * n + 1, "Z", "Z", angle)

    circuit.global_phase = 0.0
    return circuit, ordered_parameters


configure_runtime(PARAMETER_CONTRACT)
