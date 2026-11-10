from fractions import Fraction
from math import pi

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
                                                   'baseline_independent_parameters_per_layer': {'hadron': 18,
                                                                                                 'vacuum': 28},
                                                   'counting_rule': 'Expand each Pauli '
                                                                    'rotation with the '
                                                                    'specified endpoint basis '
                                                                    'gates, two CNOTs per '
                                                                    'support edge, and one RZ. '
                                                                    'Count X, RY and RZ as '
                                                                    'one-qubit gates; do not '
                                                                    'assume cancellations or '
                                                                    'native two-qubit Pauli '
                                                                    'rotations.',
                                                   'layer_cnot_count': {'hadron': 94,
                                                                        'vacuum': 94},
                                                   'layer_one_qubit_gate_count': {'hadron': 188,
                                                                                  'vacuum': 198},
                                                   'maximum_control_arity': 1,
                                                   'reference_cnot_count': 20,
                                                   'reference_one_qubit_gate_count': {'hadron_level_0': 80,
                                                                                      'hadron_level_1': 81,
                                                                                      'vacuum': 80},
                                                   'selected_independent_parameters_per_layer': {'hadron': 19,
                                                                                                 'vacuum': 29},
                                                   'selected_primitive_parameterized_rotations_per_layer': {'hadron': 32,
                                                                                                            'vacuum': 42}},
            'depth_extension_rule': 'For each state label append one complete layer after the '
                                    'old final gate, using fresh parameters and the identical '
                                    'indexed gate order. Preserve all old gates and parameter '
                                    'identities as an exact prefix. Append the same new hadron '
                                    'layer with the same new parameter objects to both '
                                    'orthogonal hadron references; vacuum parameters remain '
                                    'independent.',
            'depth_symbol': 'D_ans',
            'family_id': 'open_wilson_njl_sparse_hopping_zz_c_breaking_z_v2',
            'layer_operations': [{'angle': 'eta[d,p]',
                                  'controls': [],
                                  'gate': 'RY',
                                  'index_ranges': {'d': 'current layer index',
                                                   'p': '0,...,2*L-1',
                                                   'state_labels': ['vacuum']},
                                  'operation': 'indexed_loop',
                                  'targets': ['p']},
                                 {'angle': 'theta[d,n] for both rotations',
                                  'controls': [],
                                  'gate': 'PauliRotation(S_XX(2*n,2*n+1),theta[d,n]) followed '
                                          'immediately by '
                                          'PauliRotation(S_YY(2*n,2*n+1),theta[d,n])',
                                  'index_ranges': {'d': 'current layer index',
                                                   'n': '0,...,L-1',
                                                   'ordering': 'increasing n; XX then YY '
                                                               'before next n',
                                                   'state_labels': ['hadron', 'vacuum']},
                                  'operation': 'indexed_loop',
                                  'targets': ['2*n', '2*n+1']},
                                 {'angle': 'XY: (1-2*s)*kappa[d,n,s]; YX: '
                                           '-(1-2*s)*kappa[d,n,s]',
                                  'controls': [],
                                  'gate': 'PauliRotation(S_XY(p,p+2),(1-2*s)*kappa[d,n,s]) '
                                          'followed immediately by '
                                          'PauliRotation(S_YX(p,p+2),-(1-2*s)*kappa[d,n,s])',
                                  'index_ranges': {'d': 'current layer index',
                                                   'n': '0,...,L-2',
                                                   'ordering': 'increasing n, then increasing '
                                                               's; XY then YX before next '
                                                               'pair; p+1 carries the '
                                                               'mandatory Jordan--Wigner Z',
                                                   's': '0,1',
                                                   'state_labels': ['hadron', 'vacuum']},
                                  'operation': 'indexed_loop',
                                  'targets': ['p=2*n+s', 'p+1', 'p+2']},
                                 {'angle': 'zeta[d,n]',
                                  'controls': [],
                                  'gate': 'PauliRotation(Z[2*n]*Z[2*n+1],zeta[d,n])',
                                  'index_ranges': {'d': 'current layer index',
                                                   'n': '0,...,L-1',
                                                   'state_labels': ['hadron', 'vacuum']},
                                  'operation': 'indexed_loop',
                                  'targets': ['2*n', '2*n+1']},
                                 {'angle': 'chi[d]',
                                  'controls': [],
                                  'gate': 'RZ',
                                  'index_ranges': {'d': 'current layer index',
                                                   'ordering': 'last gate of the layer; L-1 is '
                                                               "the central site's even qubit; "
                                                               'chi is independent between '
                                                               'state labels',
                                                   'state_labels': ['hadron', 'vacuum']},
                                  'operation': 'gate',
                                  'targets': ['L-1']}],
            'nested_by_depth': True,
            'non_imposed_symmetries': {'lorentz_boost': 'Continuum-only; no exact finite-chain '
                                                        'boost constraint.',
                                       'spatial_translation': 'Broken by the authoritative '
                                                              'open boundaries; no momentum '
                                                              'projection.'},
            'parameter_order_rule': 'Use separate hadron and vacuum parameter objects. For '
                                    'each depth d=0,...,D_ans-1 in ascending order: vacuum '
                                    'only eta[d,p], p=0,...,2*L-1; theta[d,n], n=0,...,L-1; '
                                    'kappa[d,n,s], n=0,...,L-2 then s=0,1; zeta[d,n], '
                                    'n=0,...,L-1; finally chi[d]. Omit eta for hadron. Gate '
                                    'application follows the same class and index order. Each '
                                    'theta is shared by its immediately consecutive XX and YY '
                                    'rotations; each kappa is shared with the explicitly '
                                    'signed XY and YX rotations. The two hadron references use '
                                    'identical theta, kappa, zeta and chi objects and values. '
                                    'All Qiskit rotation angles alpha mean exp(-i*alpha*P/2), '
                                    'including RY and RZ.',
            'physical_sector': {'preserved_exactly': True,
                                'required': True,
                                'rule': "The hadron's two orthogonal references each have "
                                        'popcount L, hence Q_qc=N-L=0. Complete equal-angle '
                                        'onsite XX/YY pairs and opposite-angle string-correct '
                                        'XY/YX pairs commute with N; onsite ZZ and the central '
                                        'Z commute with N. Thus each complete ordered layer '
                                        'and all its repetitions keep both hadron outputs '
                                        'inside the binomial(2*L,L) sector, dimension 252 at '
                                        'L=5. This does not constrain the independently '
                                        'prepared vacuum: its RY gates permit different '
                                        'popcounts. No gauge/Gauss sector exists. Neither '
                                        'external state is presumed to occupy its own sector '
                                        'during the separate insertion evolution.'},
            'primitive_definitions': {'PauliRotation(P,alpha)': 'Exact exp(-i*alpha*P/2). For '
                                                                'each X endpoint apply H '
                                                                'before the parity ladder and '
                                                                'H after it. For each Y '
                                                                'endpoint apply Sdg then H '
                                                                'before the ladder and H then '
                                                                'S afterward. Intermediate Z '
                                                                'qubits have no basis change. '
                                                                'For contiguous support '
                                                                'p,...,q apply CX(k,k+1) for '
                                                                'k=p,...,q-1; RZ(alpha) on q; '
                                                                'then CX(k,k+1) for '
                                                                'k=q-1,...,p. For onsite ZZ '
                                                                'use the same ladder without '
                                                                'endpoint basis changes. RXX '
                                                                'and RYY on onsite adjacent '
                                                                'pairs may equivalently be '
                                                                'compiled as exact native '
                                                                'Qiskit rotations of those '
                                                                'names.',
                                      'S_AB(p,q)': 'For p<q put A on qubit p, B on qubit q, Z '
                                                   'on every strictly intermediate qubit and '
                                                   'identity elsewhere, exactly as in Agent '
                                                   "3's mapping.",
                                      'pairing_rule': 'The onsite XX and YY rotations must be '
                                                      'consecutive and have identical theta. '
                                                      'On each same-component link XY and YX '
                                                      'must be consecutive with exactly '
                                                      'opposite signed angles as specified. An '
                                                      'individual endpoint Pauli rotation need '
                                                      'not preserve particle number; each '
                                                      'complete commuting pair does.'},
            'recommended_test_depths': [1, 2, 3],
            'reference_state_rule': 'Centered odd open L>=1, modes p=2*n+s with n=0,...,L-1 '
                                    'and s=0,1; bitstrings list qubits 2*L-1 down to 0. At L=5 '
                                    'all references start at 0000000000. For each n in '
                                    'increasing order apply X(2*n+1), RXX(pi/4)(2*n,2*n+1), '
                                    'RYY(pi/4)(2*n,2*n+1), RZ(-pi/2)(2*n). The resulting local '
                                    "state is (|01>-|10>)/sqrt(2), with the ket's entries "
                                    'ordered as the even then odd site qubit, up to global '
                                    'phase. This product is the vacuum reference and the '
                                    'internal hadron level-0 reference. The requested hadron '
                                    'level-1 reference additionally applies RZ(pi) to qubit '
                                    'L-1, the even mode of the central site. It is orthogonal '
                                    'to level 0 and both have popcount L. The same complete '
                                    'hadron unitary follows both references. The vacuum has a '
                                    'separate unitary and no assigned target charge.',
            'reference_states': {'hadron': {'auxiliary_references': [{'basis_state': '0000000000',
                                                                      'level_index': 0,
                                                                      'operations_rule': 'Apply '
                                                                                         'exactly '
                                                                                         'the '
                                                                                         'first '
                                                                                         'four '
                                                                                         'indexed '
                                                                                         'reference '
                                                                                         'operations '
                                                                                         'in '
                                                                                         'their '
                                                                                         'per-site '
                                                                                         'interleaved '
                                                                                         'order; '
                                                                                         'omit '
                                                                                         'the '
                                                                                         'final '
                                                                                         'central '
                                                                                         'RZ(pi). '
                                                                                         'Apply '
                                                                                         'exactly '
                                                                                         'the '
                                                                                         'same '
                                                                                         'complete '
                                                                                         'hadron '
                                                                                         'layer '
                                                                                         'and '
                                                                                         'parameter '
                                                                                         'objects '
                                                                                         'as '
                                                                                         'for '
                                                                                         'level '
                                                                                         '1.',
                                                                      'user_visible_target': False}],
                                            'basis_state': '0000000000',
                                            'basis_state_general_rule': '2*L zeros in '
                                                                        'descending '
                                                                        'qubit-label order; '
                                                                        'centered odd L',
                                            'operations': [{'angle': None,
                                                            'controls': [],
                                                            'gate': 'X',
                                                            'index_ranges': {'n': '0,...,L-1',
                                                                             'ordering': 'For '
                                                                                         'each '
                                                                                         'n '
                                                                                         'perform '
                                                                                         'this '
                                                                                         'X '
                                                                                         'and '
                                                                                         'the '
                                                                                         'next '
                                                                                         'three '
                                                                                         'listed '
                                                                                         'rotations '
                                                                                         'before '
                                                                                         'advancing '
                                                                                         'n'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n+1']},
                                                           {'angle': 'pi/4',
                                                            'controls': [],
                                                            'gate': 'RXX',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n', '2*n+1']},
                                                           {'angle': 'pi/4',
                                                            'controls': [],
                                                            'gate': 'RYY',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n', '2*n+1']},
                                                           {'angle': '-pi/2',
                                                            'controls': [],
                                                            'gate': 'RZ',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n']},
                                                           {'angle': 'pi',
                                                            'controls': [],
                                                            'gate': 'RZ',
                                                            'index_ranges': {'applies_to': 'requested '
                                                                                           'hadron '
                                                                                           'level-1 '
                                                                                           'reference '
                                                                                           'only; '
                                                                                           'L-1 '
                                                                                           'is '
                                                                                           'the '
                                                                                           'central '
                                                                                           "site's "
                                                                                           'even '
                                                                                           'qubit'},
                                                            'operation': 'gate',
                                                            'targets': ['L-1']}],
                                            'reference_popcount': 'L',
                                            'target_level_index': 1},
                                 'vacuum': {'basis_state': '0000000000',
                                            'basis_state_general_rule': '2*L zeros in '
                                                                        'descending '
                                                                        'qubit-label order; '
                                                                        'centered odd L',
                                            'operations': [{'angle': None,
                                                            'controls': [],
                                                            'gate': 'X',
                                                            'index_ranges': {'n': '0,...,L-1',
                                                                             'ordering': 'For '
                                                                                         'each '
                                                                                         'n '
                                                                                         'perform '
                                                                                         'this '
                                                                                         'X '
                                                                                         'and '
                                                                                         'the '
                                                                                         'next '
                                                                                         'three '
                                                                                         'listed '
                                                                                         'rotations '
                                                                                         'before '
                                                                                         'advancing '
                                                                                         'n'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n+1']},
                                                           {'angle': 'pi/4',
                                                            'controls': [],
                                                            'gate': 'RXX',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n', '2*n+1']},
                                                           {'angle': 'pi/4',
                                                            'controls': [],
                                                            'gate': 'RYY',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n', '2*n+1']},
                                                           {'angle': '-pi/2',
                                                            'controls': [],
                                                            'gate': 'RZ',
                                                            'index_ranges': {'n': '0,...,L-1'},
                                                            'operation': 'indexed_loop',
                                                            'targets': ['2*n']}]}},
            'symmetry_preservation': [{'conserved_quantity_id': 'global_U1',
                                       'gate_level_reason': 'Both references have N=L. '
                                                            'Consecutive equal-angle XX/YY '
                                                            'blocks and oppositely signed '
                                                            'string-correct XY/YX blocks are '
                                                            'number-preserving exchange '
                                                            'unitaries, although their '
                                                            'individual Pauli rotations need '
                                                            'not be. ZZ and central Z commute '
                                                            'with N. The connected '
                                                            'onsite/intersite exchange graph, '
                                                            'interacting ZZ, and C-breaking Z '
                                                            'permit nontrivial motion and '
                                                            'mixing within Q_qc=0.',
                                       'preserved_exactly': True,
                                       'state_labels': ['hadron'],
                                       'strategy': 'exact_circuit',
                                       'target_eigenvalues': {'hadron': '0'}},
                                      {'conserved_quantity_id': 'global_U1',
                                       'gate_level_reason': 'No vacuum charge is supplied; its '
                                                            'independent RY gates change '
                                                            'occupation and avoid hard-coding '
                                                            "the reference's charge.",
                                       'preserved_exactly': False,
                                       'state_labels': ['vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'time_translation',
                                       'gate_level_reason': 'The preparation layer is not '
                                                            'required to commute with H_qc; no '
                                                            'target energy eigenvalue is '
                                                            'supplied as a circuit constraint.',
                                       'preserved_exactly': False,
                                       'state_labels': ['hadron', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'hadron': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'spatial_reflection_P',
                                       'gate_level_reason': 'No reflection eigenvalue is '
                                                            'provided; individually indexed '
                                                            'gates and their complete ordering '
                                                            'are not asserted to commute with '
                                                            'fermionic reflection.',
                                       'preserved_exactly': False,
                                       'state_labels': ['hadron', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'hadron': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'antiunitary_T',
                                       'gate_level_reason': 'No antiunitary character is '
                                                            'provided or enforced by the '
                                                            'complete circuit.',
                                       'preserved_exactly': False,
                                       'state_labels': ['hadron', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'hadron': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'combined_PT',
                                       'gate_level_reason': 'No PT character is provided or '
                                                            'enforced by the complete circuit.',
                                       'preserved_exactly': False,
                                       'state_labels': ['hadron', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'hadron': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'charge_conjugation_C',
                                       'gate_level_reason': 'Charge zero does not determine C '
                                                            'parity. The added central RZ does '
                                                            'not commute with C=product_p '
                                                            'Y[p], removing an extra invariant '
                                                            'of the plateaued baseline rather '
                                                            'than assigning either target a C '
                                                            'eigenvalue.',
                                       'preserved_exactly': False,
                                       'state_labels': ['hadron', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'hadron': 'unspecified',
                                                              'vacuum': 'unspecified'}}]},
 'contract_type': 'state_preparation',
 'literature_sources': [{'applicability': 'modified: shared-unitary orthogonal-reference SSVQE '
                                          'principle only; periodic momentum-resolved '
                                          'staggered Schwinger gauge model, sector, '
                                          'Hamiltonian blocks and references cannot be '
                                          'transferred to open Wilson NJL',
                         'locator': 'Preparation of hadronic state; displayed reference-state '
                                    'and U(theta) equations',
                         'source_path': 'arXiv-2606.22602v1/GPDs_v2.tex'},
                        {'applicability': 'modified: evidence for assessing sparse ordered '
                                          'state-preparation circuits only; the extracted '
                                          'Schwinger discussion does not supply the NJL '
                                          'generator pool used here',
                         'locator': 'Optimizing Trotterized Circuits for State Preparation',
                         'source_path': 'arXiv-2308.04481v3/Schwinger-v5.tex'},
                        {'applicability': 'incompatible: staggered Schwinger wavepacket and '
                                          'adiabatic target, rather than open Wilson NJL '
                                          'sector level 1 and unrestricted ground state',
                         'locator': 'Hadron Wavepacket Preparation; initial-wavepacket and '
                                    'adiabatic-state equations',
                         'source_path': 'arXiv-2401.08044v2/main_v6.tex'},
                        {'applicability': 'incompatible: periodic momentum-resolved '
                                          'gauge-string mesons and wavepacket operator, not an '
                                          'open nongauge Wilson-NJL eigenstate circuit',
                         'locator': 'Ansatz for interacting wave-packet creation operator; '
                                    'equations for b_k dagger and the bare-meson operator',
                         'source_path': 'arXiv-2402.00840v3/arxiv_v3_published.tex'},
                        {'applicability': 'incompatible: staggered SU(2) matter, gauge links '
                                          'and Gauss sector absent from this nongauge model; '
                                          'the extract does not establish a transferable '
                                          'Wilson-NJL encoding or gate pool',
                         'locator': 'Results; SU(2) gauge theory and Symmetries and '
                                    'non-Abelian physics',
                         'source_path': 'arXiv-2102.08920v3/main.tex'}],
 'schema_version': '1.1',
 'state_labels': ['hadron', 'vacuum']}


# Coefficient expressions instantiate the indexed Jordan--Wigner mapping.
# Rational multipliers are parsed before conversion to Qiskit coefficients.
_HALF = Fraction("1/2")
_QUARTER = Fraction("1/4")
_MINUS_QUARTER = Fraction("-1/4")
_BOUND_L = None
_BOUND_HAMILTONIAN = None


def _support(nqubits, p, q, left, right):
    chars = ["I"] * nqubits
    chars[p] = left
    chars[q] = right
    for k in range(p + 1, q):
        chars[k] = "Z"
    return "".join(reversed(chars))


def _indexed_terms(L, g, m, a, r):
    nqubits = 2 * L
    terms = [("I" * nqubits, -L * _HALF * g / a)]
    onsite = _HALF * (m + r / a)
    density = _HALF * g / a
    for n in range(L):
        p = 2 * n
        terms.extend((
            (_support(nqubits, p, p + 1, "X", "X"), onsite),
            (_support(nqubits, p, p + 1, "Y", "Y"), onsite),
            (_support(nqubits, p, p + 1, "Z", "Z"), density),
        ))
    for n in range(L - 1):
        for s in (0, 1):
            p = 2 * n + s
            sign = 1 - 2 * s
            terms.extend((
                (_support(nqubits, p, p + 2, "X", "Y"),
                 sign * _QUARTER / a),
                (_support(nqubits, p, p + 2, "Y", "X"),
                 -sign * _QUARTER / a),
            ))
    for n in range(L - 1):
        for p, q in ((2 * n, 2 * n + 3), (2 * n + 1, 2 * n + 2)):
            terms.extend((
                (_support(nqubits, p, q, "X", "X"),
                 _MINUS_QUARTER * r / a),
                (_support(nqubits, p, q, "Y", "Y"),
                 _MINUS_QUARTER * r / a),
            ))
    return terms


_EXPANDED_L5_LABELS = (
    "IIIIIIIIII",
    "IIIIIIIIXX", "IIIIIIIIYY", "IIIIIIIIZZ",
    "IIIIIIXXII", "IIIIIIYYII", "IIIIIIZZII",
    "IIIIXXIIII", "IIIIYYIIII", "IIIIZZIIII",
    "IIXXIIIIII", "IIYYIIIIII", "IIZZIIIIII",
    "XXIIIIIIII", "YYIIIIIIII", "ZZIIIIIIII",
    "IIIIIIIYZX", "IIIIIIIXZY", "IIIIIIYZXI", "IIIIIIXZYI",
    "IIIIIYZXII", "IIIIIXZYII", "IIIIYZXIII", "IIIIXZYIII",
    "IIIYZXIIII", "IIIXZYIIII", "IIYZXIIIII", "IIXZYIIIII",
    "IYZXIIIIII", "IXZYIIIIII", "YZXIIIIIII", "XZYIIIIIII",
    "IIIIIIXZZX", "IIIIIIYZZY", "IIIIIIIXXI", "IIIIIIIYYI",
    "IIIIXZZXII", "IIIIYZZYII", "IIIIIXXIII", "IIIIIYYIII",
    "IIXZZXIIII", "IIYZZYIIII", "IIIXXIIIII", "IIIYYIIIII",
    "XZZXIIIIII", "YZZYIIIIII", "IXXIIIIIII", "IYYIIIIIII",
)


def configure_runtime(parameter_contract):
    global _BOUND_L, _BOUND_HAMILTONIAN

    values = {
        entry["name"]: entry["selected_value"]
        for entry in parameter_contract["parameters"]
    }
    L = values["number of lattice site: L"]
    if isinstance(L, bool) or not isinstance(L, int) or L < 1 or L % 2 != 1:
        raise ValueError("The indexed mapping requires a positive odd L.")
    a = values["lattice spacing: a"]
    if a <= 0:
        raise ValueError("The lattice spacing must be positive.")

    g = values["bare coupling: g"]
    m = values["bare quark mass: m"]
    r = values["Wilson parameter: r"]
    terms = _indexed_terms(L, g, m, a, r)
    if L == 5:
        assert tuple(label for label, _ in terms) == _EXPANDED_L5_LABELS
    _BOUND_HAMILTONIAN = SparsePauliOp.from_list(
        [(label, complex(coefficient)) for label, coefficient in terms]
    )
    _BOUND_L = L


def build_hamiltonian():
    return _BOUND_HAMILTONIAN.copy()


def physical_basis_indices(state_label=None):
    if state_label not in (None, "hadron", "vacuum"):
        raise ValueError(f"Unknown state label: {state_label!r}")
    if state_label == "hadron":
        return [b for b in range(1 << (2 * _BOUND_L))
                if b.bit_count() == _BOUND_L]
    return list(range(1 << (2 * _BOUND_L)))


def _pauli_rotation(circuit, p, q, left, right, angle):
    """Append exp(-i*angle*S_AB(p,q)/2) in the declared time order."""
    for qubit, endpoint in ((p, left), (q, right)):
        if endpoint == "X":
            circuit.h(qubit)
        elif endpoint == "Y":
            circuit.sdg(qubit)
            circuit.h(qubit)

    for k in range(p, q):
        circuit.cx(k, k + 1)
    circuit.rz(angle, q)
    for k in range(q - 1, p - 1, -1):
        circuit.cx(k, k + 1)

    for qubit, endpoint in ((p, left), (q, right)):
        if endpoint == "X":
            circuit.h(qubit)
        elif endpoint == "Y":
            circuit.h(qubit)
            circuit.s(qubit)


def build_state_preparation(state_label, depth, reference_level=None):
    if state_label not in ("hadron", "vacuum"):
        raise ValueError(f"Unknown state label: {state_label!r}")
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 1:
        raise ValueError("depth must be a positive integer")

    if state_label == "vacuum":
        if reference_level is not None:
            raise ValueError("The unrestricted vacuum has no reference levels")
        level = 0
    else:
        level = 1 if reference_level is None else reference_level
        if isinstance(level, bool) or not isinstance(level, int) or level not in (0, 1):
            raise ValueError("Hadron reference_level must be 0 or 1")

    L = _BOUND_L
    circuit = QuantumCircuit(2 * L)
    for n in range(L):
        p = 2 * n
        circuit.x(p + 1)
        _pauli_rotation(circuit, p, p + 1, "X", "X", pi / 4)
        _pauli_rotation(circuit, p, p + 1, "Y", "Y", pi / 4)
        circuit.rz(-pi / 2, p)
    if state_label == "hadron" and level == 1:
        circuit.rz(pi, L - 1)

    eta = (ParameterVector("vacuum_eta", depth * 2 * L)
           if state_label == "vacuum" else None)
    theta = ParameterVector(f"{state_label}_theta", depth * L)
    kappa = ParameterVector(f"{state_label}_kappa", depth * 2 * (L - 1))
    zeta = ParameterVector(f"{state_label}_zeta", depth * L)
    chi = ParameterVector(f"{state_label}_chi", depth)
    ordered_parameters = []

    for d in range(depth):
        if eta is not None:
            for p in range(2 * L):
                angle = eta[d * 2 * L + p]
                ordered_parameters.append(angle)
                circuit.ry(angle, p)

        for n in range(L):
            angle = theta[d * L + n]
            ordered_parameters.append(angle)
            p = 2 * n
            _pauli_rotation(circuit, p, p + 1, "X", "X", angle)
            _pauli_rotation(circuit, p, p + 1, "Y", "Y", angle)

        for n in range(L - 1):
            for s in (0, 1):
                p = 2 * n + s
                angle = kappa[d * 2 * (L - 1) + 2 * n + s]
                ordered_parameters.append(angle)
                sign = 1 - 2 * s
                _pauli_rotation(circuit, p, p + 2, "X", "Y", sign * angle)
                _pauli_rotation(circuit, p, p + 2, "Y", "X", -sign * angle)

        for n in range(L):
            angle = zeta[d * L + n]
            ordered_parameters.append(angle)
            _pauli_rotation(circuit, 2 * n, 2 * n + 1, "Z", "Z", angle)

        angle = chi[d]
        ordered_parameters.append(angle)
        circuit.rz(angle, L - 1)

    circuit.global_phase = 0.0
    return circuit, ordered_parameters


configure_runtime(PARAMETER_CONTRACT)
