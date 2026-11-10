"""Qiskit observable adapter. State preparation is supplied as a black box."""

from numbers import Integral, Real

from qiskit import QuantumCircuit

# The embedded contracts retain the authoritative entries used by this adapter.
# Geometry, couplings, sample grids, and state circuits are read at runtime.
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

OBSERVABLE_SPECIFICATION = {'coordinate_convention': {'mode': 'lattice_indices',
                           'spacing_parameter': 'lattice_spacing_a',
                           'temporal_spacing': 'same_as_spatial',
                           'units': 'natural_units_c_1'},
 'expression': '\\bar{\\psi}(z n) W(z n,0) \\gamma^- \\psi(0), n^mu=(1,1), gamma^- = gamma^0 - '
               'gamma^1',
 'gauge_transporters': [{'from': 'psi_0',
                         'id': 'wilson line',
                         'path': 'straight lattice path',
                         'to': 'bar_psi_zn'}],
 'insertions': [{'id': 'bar_psi_zn',
                 'operator': '\\bar{\\psi}',
                 'position': {'t_index': 'z_index', 'x_index': 'z_index'}},
                {'id': 'psi_0', 'operator': '\\psi', 'position': {'t_index': 0, 'x_index': 0}}],
 'name': 'user_observable',
 'observable_schema_version': '1.0',
 'ordering': 'as_written',
 'requested_components': ['real', 'imag'],
 'sampling': {'maximum_points': 10000,
              'mode': 'cartesian_product',
              'variables': {'z_index': [-2, -1, 0, 1, 2]}}}

OBSERVABLE_CONTRACT = {'adapter_interface': {'builder': 'build_observable_measurements',
                       'builder_signature': 'build_observable_measurements(state_circuits, '
                                            'trotter_steps, sample_values)',
                       'reconstructor': 'reconstruct_observable(expectations_by_exact_recipe_id, '
                                        'sample_values)',
                       'resource_rule': 'Per returned circuit: one ancilla, one controlled '
                                        'U_phi and one controlled U_psi, controlled endpoint '
                                        'strings with baseline 2*L+2 and 2*n_z+2 logical '
                                        'CNOTs, plus controlled local evolution and Wilson '
                                        'factors. Report the two black-box '
                                        'controlled-preparation costs separately as '
                                        'C_ctrl_phi,C_ctrl_psi and their depths as '
                                        'D_ctrl_phi,D_ctrl_psi; they are not assumed free. At '
                                        'L=5, independent-Pauli uncontrolled S2 has 428 CNOTs '
                                        'before repetition fusion and 358*q+66 for q repeated '
                                        'steps; its controlled-Pauli counterpart has baseline '
                                        '588*q+132. Choose lower-cost exact '
                                        'paired-block/parity realizations where proved. With '
                                        'telescoped Wilson frames, controlled evolution-slice '
                                        'count and serial logical depth scale O(N_T^2), plus '
                                        'state-interface depth; without telescoping the '
                                        'independently rebuilt-frame bound is O(N_T^3). '
                                        'Include controlled diagonal rotations and endpoints '
                                        'in final logical estimates; native routing is outside '
                                        'this contract.',
                       'sample_rule': 'One call handles exactly one immutable authoritative '
                                      'z_index assignment and returns all eight '
                                      'circuit_recipe_ids in the listed order; the runtime '
                                      'loops over assignments. Reject missing, extra, '
                                      'noninteger, out-of-geometry or nonrequested indices. '
                                      'Substitute the same z_index into both insertion '
                                      'coordinates, t=a*z_index, signed path x=s and every '
                                      'evolution time.'},
 'contract_type': 'observable_measurement',
 'literature_sources': [{'applicability': 'modified: supports finite real-time circuit steps '
                                          'and convergence checks; does not give the selected '
                                          'transition interferometer',
                         'locator': "Section 'Real-time Simulations using IBM's Digital "
                                    "Quantum Computers', paragraphs describing Trotter steps "
                                    'and forward--backward mitigation circuits',
                         'source_path': 'arXiv-2401.08044v2/main_v6.tex'},
                        {'applicability': 'modified: illustrates structured Gauss-eliminated '
                                          'Pauli evolution; its encoding and measurement '
                                          'circuit are not substituted for the authoritative '
                                          'ones',
                         'locator': "Section 'Variational quantum simulation of the Schwinger "
                                    "model with trapped-ions', Eq. (schwinger_spin) and the "
                                    'immediately following displayed Gauss-law equation',
                         'source_path': 'arXiv-1810.03421v2.tar/Article_VQS_arXiv_v2a.tex'}],
 'measurement': {'ancilla_qubits': 1,
                 'circuit_recipe_ids': ['XX_real',
                                        'XX_imag',
                                        'XY_real',
                                        'XY_imag',
                                        'YX_real',
                                        'YX_imag',
                                        'YY_real',
                                        'YY_imag'],
                 'circuit_recipes': [{'component': 'real',
                                      'operations': [{'operation': 'prepare_branches',
                                                      'reference': 'ancilla H; '
                                                                   'controlled-on-zero U_phi '
                                                                   'and controlled-on-one '
                                                                   'U_psi, producing '
                                                                   '(|0>phi+|1>psi)/sqrt(2)'},
                                                     {'operation': 'compose',
                                                      'reference': 'controlled_trajectory_V '
                                                                   'with b=X,d=X'},
                                                     {'operation': 'ancilla_H_then_Z_estimator',
                                                      'reference': 'readout_pauli=Z_ancilla; '
                                                                   'expectation '
                                                                   'Re<phi|V_XX|psi>'}],
                                      'recipe_id': 'XX_real'},
                                     {'component': 'imag',
                                      'operations': [{'operation': 'prepare_branches',
                                                      'reference': 'ancilla H; '
                                                                   'controlled-on-zero U_phi '
                                                                   'and controlled-on-one '
                                                                   'U_psi'},
                                                     {'operation': 'compose',
                                                      'reference': 'controlled_trajectory_V '
                                                                   'with b=X,d=X'},
                                                     {'operation': 'ancilla_S_dagger_then_H_then_Z_estimator',
                                                      'reference': 'readout_pauli=Z_ancilla; '
                                                                   'expectation '
                                                                   '+Im<phi|V_XX|psi>'}],
                                      'recipe_id': 'XX_imag'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'prepare_branches',
                                                      'reference': 'ancilla H; '
                                                                   'controlled-on-zero U_phi '
                                                                   'and controlled-on-one '
                                                                   'U_psi'},
                                                     {'operation': 'compose',
                                                      'reference': 'controlled_trajectory_V '
                                                                   'with b=X,d=Y'},
                                                     {'operation': 'ancilla_H_then_Z_estimator',
                                                      'reference': 'readout_pauli=Z_ancilla; '
                                                                   'expectation '
                                                                   'Re<phi|V_XY|psi>'}],
                                      'recipe_id': 'XY_real'},
                                     {'component': 'imag',
                                      'operations': [{'operation': 'prepare_branches',
                                                      'reference': 'ancilla H; '
                                                                   'controlled-on-zero U_phi '
                                                                   'and controlled-on-one '
                                                                   'U_psi'},
                                                     {'operation': 'compose',
                                                      'reference': 'controlled_trajectory_V '
                                                                   'with b=X,d=Y'},
                                                     {'operation': 'ancilla_S_dagger_then_H_then_Z_estimator',
                                                      'reference': 'readout_pauli=Z_ancilla; '
                                                                   'expectation '
                                                                   '+Im<phi|V_XY|psi>'}],
                                      'recipe_id': 'XY_imag'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'prepare_branches',
                                                      'reference': 'ancilla H; '
                                                                   'controlled-on-zero U_phi '
                                                                   'and controlled-on-one '
                                                                   'U_psi'},
                                                     {'operation': 'compose',
                                                      'reference': 'controlled_trajectory_V '
                                                                   'with b=Y,d=X'},
                                                     {'operation': 'ancilla_H_then_Z_estimator',
                                                      'reference': 'readout_pauli=Z_ancilla; '
                                                                   'expectation '
                                                                   'Re<phi|V_YX|psi>'}],
                                      'recipe_id': 'YX_real'},
                                     {'component': 'imag',
                                      'operations': [{'operation': 'prepare_branches',
                                                      'reference': 'ancilla H; '
                                                                   'controlled-on-zero U_phi '
                                                                   'and controlled-on-one '
                                                                   'U_psi'},
                                                     {'operation': 'compose',
                                                      'reference': 'controlled_trajectory_V '
                                                                   'with b=Y,d=X'},
                                                     {'operation': 'ancilla_S_dagger_then_H_then_Z_estimator',
                                                      'reference': 'readout_pauli=Z_ancilla; '
                                                                   'expectation '
                                                                   '+Im<phi|V_YX|psi>'}],
                                      'recipe_id': 'YX_imag'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'prepare_branches',
                                                      'reference': 'ancilla H; '
                                                                   'controlled-on-zero U_phi '
                                                                   'and controlled-on-one '
                                                                   'U_psi'},
                                                     {'operation': 'compose',
                                                      'reference': 'controlled_trajectory_V '
                                                                   'with b=Y,d=Y'},
                                                     {'operation': 'ancilla_H_then_Z_estimator',
                                                      'reference': 'readout_pauli=Z_ancilla; '
                                                                   'expectation '
                                                                   'Re<phi|V_YY|psi>'}],
                                      'recipe_id': 'YY_real'},
                                     {'component': 'imag',
                                      'operations': [{'operation': 'prepare_branches',
                                                      'reference': 'ancilla H; '
                                                                   'controlled-on-zero U_phi '
                                                                   'and controlled-on-one '
                                                                   'U_psi'},
                                                     {'operation': 'compose',
                                                      'reference': 'controlled_trajectory_V '
                                                                   'with b=Y,d=Y'},
                                                     {'operation': 'ancilla_S_dagger_then_H_then_Z_estimator',
                                                      'reference': 'readout_pauli=Z_ancilla; '
                                                                   'expectation '
                                                                   '+Im<phi|V_YY|psi>'}],
                                      'recipe_id': 'YY_imag'}],
                 'components': ['real', 'imag'],
                 'protocol_id': 'independent_state_four_jw_trajectory_transition_interferometer'},
 'operator_recipes': [{'id': 'sample_and_index_rules',
                       'operations': [{'angle': None,
                                       'controls': [],
                                       'gate': 'require sample_values has exactly key z_index, '
                                               "an integer within the centered site's indices "
                                               'and within the authoritative requested grid; '
                                               'set t=a*z_index, n_z=2*(z_index+(L-1)/2)+1, '
                                               'n_origin=L; for this run a=1,L=5,z_index in '
                                               '{-2,-1,0,1,2}',
                                       'operation': 'validate_exactly_one_assignment',
                                       'targets': []},
                                      {'angle': None,
                                       'controls': [],
                                       'gate': 'require positive integer N_T whenever any '
                                               'nonzero-time evolution or nonidentity Wilson '
                                               'approximation is executed; at z_index=0 the '
                                               'same builder may retain positive N_T without '
                                               'using evolution',
                                       'operation': 'validate_steps',
                                       'targets': []}]},
                      {'id': 'charge_fields_and_interpolated_A0',
                       'operations': [{'angle': None,
                                       'controls': [],
                                       'gate': 'for n=0..2*L-1 and l=0..L-2 define '
                                               'sign[l,n]=-1 if floor(n/2)<=l, otherwise +1; '
                                               'E_l=(g/4)*sum_n sign[l,n]*Z_n; Q=-sum_n Z_n/2; '
                                               'boundary fields -g*Q/2 and +g*Q/2',
                                       'operation': 'indexed_diagonal_definition',
                                       'targets': ['q[0..2*L-1]']},
                                      {'angle': None,
                                       'controls': [],
                                       'gate': 'for s between 0 and t set y=s/a+(L-1)/2, '
                                               'h=min(L-2,max(0,floor(y))), lambda=y-h; '
                                               'D(s)=A0(x=s)=sum_n d_n(s)*Z_n, '
                                               'd_n(s)=(a*g/4)*sum_{l=0}^{L-2} '
                                               'sign[l,n]*((L-1-l)/L-(1-lambda)*indicator(l<h)-lambda*indicator(l<h+1)); '
                                               's remains on the signed straight path x=s',
                                       'operation': 'indexed_linear_interpolation',
                                       'targets': ['q[0..2*L-1]']}]},
                      {'id': 'jw_endpoint',
                       'operations': [{'angle': None,
                                       'controls': ['ancilla=1'],
                                       'gate': 'P_n^b=(product_{j=0}^{n-1}Z_j)*b_n for b=X or '
                                               'Y; on the ancilla-1 branch implement its '
                                               'controlled Pauli exactly, including the JW '
                                               'parity string; endpoint arguments are '
                                               '(n_origin,d) then (n_z,b)',
                                       'operation': 'indexed_controlled_pauli',
                                       'targets': ['q[0..n]']}]},
                      {'id': 'wilson_ordinary_exponential',
                       'operations': [{'angle': None,
                                       'controls': [],
                                       'gate': 'if z_index=0 set W_tilde=I and skip the '
                                               'remaining operations in this recipe',
                                       'operation': 'identity_if_zero',
                                       'targets': ['q[0..2*L-1]']},
                                      {'angle': None,
                                       'controls': ['ancilla=1'],
                                       'gate': 'N=N_T, delta=t/N, s_k=(k+1/2)*delta for '
                                               'k=0..N-1; define '
                                               'F_k(h)=U_approx(-s_k)*exp(-i*g*h*D(s_k))*U_approx(s_k); '
                                               'matrix products are applied rightmost first',
                                       'operation': 'indexed_midpoint_grid',
                                       'targets': ['q[0..2*L-1]']},
                                      {'angle': 'each Z_n factor has Pauli-exponential angle '
                                                'g*h*d_n(s_k), or RZ angle 2*g*h*d_n(s_k)',
                                       'controls': ['ancilla=1'],
                                       'gate': 'for F_k(h), apply rightmost U_approx(s_k), '
                                               'then commuting controlled '
                                               'exp(-i*g*h*d_n(s_k)*Z_n) for n=0..2*L-1, then '
                                               'U_approx(-s_k), all conditional on ancilla=1; '
                                               'implement U_approx by '
                                               'time_evolution.step_operations and its inverse',
                                       'operation': 'controlled_diagonal_conjugated_factor',
                                       'targets': ['q[0..2*L-1]']},
                                      {'angle': 'delta=t/N_T, retaining its sign',
                                       'controls': ['ancilla=1'],
                                       'gate': 'let '
                                               'G=F_0(delta/2)*...*F_{N-2}(delta/2)*F_{N-1}(delta)*F_{N-2}(delta/2)*...*F_0(delta/2), '
                                               'with G=F_0(delta) if N=1; set W_tilde=G^N; '
                                               'apply each displayed product rightmost first; '
                                               'fuse adjoining identical F_0 half factors into '
                                               'F_0(delta), and telescope adjacent U_approx '
                                               'conjugation frames whenever the same S2 step '
                                               'schedule proves their equality',
                                       'operation': 'symmetric_ordinary_exponential_formula',
                                       'targets': ['q[0..2*L-1]']}]},
                      {'id': 'controlled_trajectory_V',
                       'operations': [{'angle': None,
                                       'controls': ['ancilla=1'],
                                       'gate': "for the recipe's fixed b,d: controlled-on-one "
                                               'P_n_origin^d; controlled-on-one W_tilde; '
                                               'controlled-on-one U_approx(t); '
                                               'controlled-on-one P_n_z^b; controlled-on-one '
                                               'U_approx(-t). Thus the branch operator is '
                                               'U_approx(-t)*P_n_z^b*U_approx(t)*W_tilde*P_n_origin^d. '
                                               'At t=0 omit both evolution factors',
                                       'operation': 'indexed_chronological_composition',
                                       'targets': ['q[0..2*L-1]']}]}],
 'reconstruction': {'output_components': ['real', 'imag'],
                    'rule': 'For each fixed sample_values, let each ID map to its Z_ancilla '
                            'expectation. For b,d in {X,Y}, the branch overlap is '
                            'c_bd=<phi|V_bd|psi>, and XX,XY,YX,YY have complex coefficients '
                            '(1,i,-i,1)/(2*a), respectively. The supplied '
                            'observable.matrix_elements contains the one independent '
                            'coefficient +1 multiplying <phi|O(z)|psi>. Return '
                            'real=(XX_real-XY_imag+YX_imag+YY_real)/(2*a), '
                            'imag=(XX_imag+XY_real-YX_real+YY_imag)/(2*a). Signed midpoint '
                            'weights delta=t/N_T, their half factors and the coupling -g are '
                            'already included in W_tilde; no extra trajectory normalization is '
                            'applied.',
                    'terms': [{'coefficient': 'real:+1/(2*a)', 'recipe_id': 'XX_real'},
                              {'coefficient': 'imag:+1/(2*a)', 'recipe_id': 'XX_imag'},
                              {'coefficient': 'imag:+1/(2*a)', 'recipe_id': 'XY_real'},
                              {'coefficient': 'real:-1/(2*a)', 'recipe_id': 'XY_imag'},
                              {'coefficient': 'imag:-1/(2*a)', 'recipe_id': 'YX_real'},
                              {'coefficient': 'real:+1/(2*a)', 'recipe_id': 'YX_imag'},
                              {'coefficient': 'real:+1/(2*a)', 'recipe_id': 'YY_real'},
                              {'coefficient': 'imag:+1/(2*a)', 'recipe_id': 'YY_imag'}]},
 'schema_version': '1.1',
 'state_labels': ['phi', 'psi'],
 'state_preparation_interface': {'required_operations': ['controlled_on_zero_prepare_phi',
                                                         'controlled_on_one_prepare_psi'],
                                 'treat_as_black_box': True},
 'time_evolution': {'method': 'explicit symmetric second-order product formula for indexed '
                              'commuting ZZ and exactly paired Jordan--Wigner quadratic '
                              'blocks; symmetric second-order formula also approximates the '
                              'ordinary exponential of the signed midpoint Wilson integral',
                    'recommended_test_steps': [1, 2, 4, 8, 16],
                    'required': True,
                    'step_operations': [{'angle': 'for exp(-i*u*D_E), each commuting ZZ '
                                                  'Pauli-exponential angle u*J_pq',
                                         'gate': 'D_E=sum_{p<q} J_pq*Z_p*Z_q, omitting zero '
                                                 'J_pq, where J_pq=(a*g^2/16)*sum_{l=0}^{L-2} '
                                                 'sign[l,p]*sign[l,q]; the Hamiltonian '
                                                 'identity coefficient a*g^2*L*(L-1)/16 '
                                                 'cancels in every conjugation and is not '
                                                 'gated',
                                         'operation': 'define_commuting_electric_group',
                                         'targets': ['q[0..2*L-1]']},
                                        {'angle': 'each paired Pauli exponential uses u times '
                                                  'its displayed coefficient',
                                         'gate': 'in increasing site order include '
                                                 'B_site(t)=(m+r/a)/2*[XX(2t,2t+1)+YY(2t,2t+1)] '
                                                 'for t=0..L-2; for each link t=0..L-2 in '
                                                 'increasing order include '
                                                 'B_1(t)=[XY(2t,2t+2)-YX(2t,2t+2)]/(4*a), '
                                                 'B_2(t)=[-XY(2t+1,2t+3)+YX(2t+1,2t+3)]/(4*a), '
                                                 'B_3(t)=-r*[XX(2t,2t+3)+YY(2t,2t+3)]/(4*a), '
                                                 'B_4(t)=-r*[XX(2t+1,2t+2)+YY(2t+1,2t+2)]/(4*a); '
                                                 'finish with B_site(L-1). XX,YY,XY,YX have '
                                                 'the authoritative intervening JW Z string; '
                                                 'for L=5 this is ordered B_1..B_21',
                                         'operation': 'define_ordered_quadratic_blocks',
                                         'targets': ['indexed endpoint pair and all '
                                                     'intervening JW qubits']},
                                        {'angle': 'exp(-i*u*B_h), without changing its '
                                                  'coefficient or u',
                                         'gate': 'the two strings in each displayed block '
                                                 'commute and jointly generate one '
                                                 'number-preserving two-mode fermionic '
                                                 'rotation; choose an exact parity-supported '
                                                 'Givens or equivalent block only when its '
                                                 'logical two-qubit synthesis costs less than '
                                                 'the two independent Pauli ladders; otherwise '
                                                 'apply both commuting Pauli exponentials. '
                                                 'Reuse proved common parity support. Never '
                                                 'absorb D_E into a Gaussian block',
                                         'operation': 'exact_synthesis_choice_per_quadratic_block',
                                         'targets': ['indexed endpoint pair and shared JW '
                                                     'parity']},
                                        {'angle': 'u=v/N_T for U_approx(v); a Wilson midpoint '
                                                  'frame s_k uses k whole steps with u=t/N_T '
                                                  'and one step of duration t/(2*N_T)',
                                         'gate': 'for duration u: apply, in matrix-product '
                                                 'order, D_E(u/2), '
                                                 'B_1(u/2),...,B_20(u/2),B_21(u),B_20(u/2),...,B_1(u/2),D_E(u/2); '
                                                 'chronological gate application reverses '
                                                 'matrix-product order; when repeating, merge '
                                                 'adjoining D_E half factors into D_E(u)',
                                         'operation': 'one_symmetric_step',
                                         'targets': ['q[0..2*L-1]']},
                                        {'angle': 'the same indexed angles, conditional on '
                                                  'ancilla=1',
                                         'gate': 'when a trajectory controls evolution, '
                                                 'control each commuting ZZ rotation or exact '
                                                 'paired block locally, not an opaque whole '
                                                 'U_approx; the inverse reverses factor order '
                                                 'and angle signs; telescope adjacent '
                                                 'identical frame steps only when '
                                                 'algebraically equal',
                                         'operation': 'controlled_localization',
                                         'targets': ['ancilla',
                                                     'indexed support of each factor']}],
                    'step_symbol': 'N_T',
                    'symmetry_preservation_rule': 'Every finite block conserves Q and '
                                                  'satisfies all exactly eliminated Gauss '
                                                  'relations; apply it on Q=0 and Q=-1 without '
                                                  'an intervening projector. Individual blocks '
                                                  'need not preserve charge conjugation, '
                                                  'reflection, time reversal, PT or CP: test '
                                                  'any finite-step symmetry violation against '
                                                  'increasing N_T. Do not impose broken '
                                                  'translations or axial charge.'}}

# Resolve the existing contract IDs once, rather than inventing another
# contract field or inspecting contract text during circuit construction.
_REQUIRED_OPERATORS = (
    "sample_and_index_rules", "charge_fields_and_interpolated_A0",
    "jw_endpoint", "wilson_ordinary_exponential", "controlled_trajectory_V",
)
_operator_entries = {entry["id"]: entry
                     for entry in OBSERVABLE_CONTRACT["operator_recipes"]}
if set(_operator_entries) != set(_REQUIRED_OPERATORS):
    raise ValueError("Unsupported observable operator recipes")
_recipe_entries = OBSERVABLE_CONTRACT["measurement"]["circuit_recipes"]
RECIPE_IDS = tuple(entry["recipe_id"] for entry in _recipe_entries)
if RECIPE_IDS != (
    "XX_real", "XX_imag", "XY_real", "XY_imag",
    "YX_real", "YX_imag", "YY_real", "YY_imag",
):
    raise ValueError("Unsupported interferometer recipes")
RECIPE_COMPONENTS = tuple(entry["component"] for entry in _recipe_entries)
if RECIPE_COMPONENTS != ("real", "imag") * 4:
    raise ValueError("Unsupported interferometer components")
del _operator_entries, _recipe_entries

_A = _G = _M = _R = None
_L = _NQ = None
_SAMPLES = None


def configure_runtime(parameter_contract, observable_specification):
    """Bind model parameters and the current immutable sampling specification."""
    global _A, _G, _M, _R, _L, _NQ, _SAMPLES

    if parameter_contract["model"] != PARAMETER_CONTRACT["model"]:
        raise ValueError("This adapter implements only the specified Schwinger model")
    states = parameter_contract["external_states"]
    if states["labels"] != ["phi", "psi"] or states["definitions"] != \
            PARAMETER_CONTRACT["external_states"]["definitions"]:
        raise ValueError("State labels and sector levels must be phi=0, psi=1 in Q=0")

    spec = observable_specification
    for key in ("expression", "ordering", "coordinate_convention",
                "insertions", "gauge_transporters", "requested_components"):
        if spec[key] != OBSERVABLE_SPECIFICATION[key]:
            raise ValueError("Unsupported observable form or insertion convention")
    sampling = spec["sampling"]
    if sampling["mode"] != "cartesian_product" or \
            set(sampling["variables"]) != {"z_index"}:
        raise ValueError("Expected exactly the z_index sampling variable")

    parameters = {entry["name"]: entry["selected_value"]
                  for entry in parameter_contract["parameters"]}
    required = {"bare coupling: g", "bare mass: m", "lattice spacing: a",
                "number of lattice site: L", "Wilson coefficient: r"}
    if set(parameters) != required:
        raise ValueError("Missing or unexpected model parameter")
    a, g, m, r, L = (parameters[name] for name in
                     ("lattice spacing: a", "bare coupling: g",
                      "bare mass: m", "Wilson coefficient: r",
                      "number of lattice site: L"))
    if any(isinstance(v, bool) or not isinstance(v, Real)
           for v in (a, g, m, r)):
        raise TypeError("a, g, m and r must be real")
    if a <= 0 or g <= 0 or r <= 0:
        raise ValueError("a, g and r must be positive")
    if isinstance(L, bool) or not isinstance(L, Integral) or L < 3 or L % 2 != 1:
        raise ValueError("L must be an odd centered open site count of at least 3")

    grid = sampling["variables"]["z_index"]
    if (not isinstance(grid, list) or not grid or
            len(grid) > sampling["maximum_points"] or
            any(isinstance(z, bool) or not isinstance(z, Integral)
                for z in grid) or len(set(grid)) != len(grid) or
            any(abs(z) > (L - 1) // 2 for z in grid)):
        raise ValueError("Invalid signed z_index sampling grid")

    _A, _G, _M, _R, _L = float(a), float(g), float(m), float(r), int(L)
    _NQ = 2 * _L
    _SAMPLES = frozenset(int(z) for z in grid)


def _sample(sample_values):
    if not isinstance(sample_values, dict) or set(sample_values) != {"z_index"}:
        raise ValueError("Supply exactly one assignment: {'z_index': integer}")
    z = sample_values["z_index"]
    if isinstance(z, bool) or not isinstance(z, Integral) or z not in _SAMPLES:
        raise ValueError("z_index is not a requested signed lattice index")
    if abs(z) > (_L - 1) // 2:
        raise ValueError("z_index is outside the centered chain")
    return int(z)


def _sign(link, mode):
    return -1 if mode // 2 <= link else 1


def _electric_pairs():
    # Identity energy is omitted only because every controlled trajectory
    # contains evolution together with its inverse; its phases cancel.
    scale = _A * _G * _G / 16.0
    for p in range(_NQ):
        for q in range(p + 1, _NQ):
            coefficient = scale * sum(
                _sign(link, p) * _sign(link, q)
                for link in range(_L - 1)
            )
            if coefficient:
                yield p, q, coefficient


def _quadratic_blocks():
    """Ordered B_site and B_1,...,B_4 from the declared S2 formula.

    A block is two *commuting* Pauli strings; applying their exact rotations
    is therefore an exact implementation of that block, not another Trotter
    approximation. Strings are represented by (endpoint, endpoint, axes,
    coefficient), with intervening Jordan--Wigner Z support.
    """
    onsite = (_M + _R / _A) / 2.0
    for site in range(_L):
        p = 2 * site
        yield ((p, p + 1, "XX", onsite),
               (p, p + 1, "YY", onsite))
        if site == _L - 1:
            break
        yield ((p, p + 2, "XY", 1.0 / (4.0 * _A)),
               (p, p + 2, "YX", -1.0 / (4.0 * _A)))
        yield ((p + 1, p + 3, "XY", -1.0 / (4.0 * _A)),
               (p + 1, p + 3, "YX", 1.0 / (4.0 * _A)))
        yield ((p, p + 3, "XX", -_R / (4.0 * _A)),
               (p, p + 3, "YY", -_R / (4.0 * _A)))
        yield ((p + 1, p + 2, "XX", -_R / (4.0 * _A)),
               (p + 1, p + 2, "YY", -_R / (4.0 * _A)))


def _controlled_string_rotation(qc, anc, support, angle):
    """Controlled exp(-i*angle*P), using ordinary QPY-serializable gates."""
    if not angle:
        return
    support = tuple(sorted(support))
    for mode, axis in support:
        if axis == "X":
            qc.h(mode)
        elif axis == "Y":
            qc.sdg(mode)
            qc.h(mode)
        elif axis != "Z":
            raise ValueError("Unsupported Pauli axis")
    target = support[-1][0]
    for mode, _ in support[:-1]:
        qc.cx(mode, target)
    qc.crz(2.0 * angle, anc, target)
    for mode, _ in reversed(support[:-1]):
        qc.cx(mode, target)
    for mode, axis in reversed(support):
        if axis == "X":
            qc.h(mode)
        elif axis == "Y":
            qc.h(mode)
            qc.s(mode)


def _controlled_block(qc, anc, block, duration):
    for p, q, axes, coefficient in block:
        support = [(p, axes[0]), (q, axes[1])]
        support.extend((mode, "Z") for mode in range(p + 1, q))
        _controlled_string_rotation(qc, anc, support, duration * coefficient)


def _controlled_electric(qc, anc, duration, pairs):
    for p, q, coefficient in pairs:
        _controlled_string_rotation(
            qc, anc, ((p, "Z"), (q, "Z")), duration * coefficient
        )


def _controlled_s2_step(qc, anc, duration, pairs, blocks):
    _controlled_electric(qc, anc, duration / 2.0, pairs)
    for block in blocks[:-1]:
        _controlled_block(qc, anc, block, duration / 2.0)
    _controlled_block(qc, anc, blocks[-1], duration)
    for block in reversed(blocks[:-1]):
        _controlled_block(qc, anc, block, duration / 2.0)
    _controlled_electric(qc, anc, duration / 2.0, pairs)


def _controlled_frame_change(qc, anc, half_step_difference, delta,
                             pairs, blocks):
    """Difference of Wilson midpoint frames, in half-step units.

    Midpoints use the same S2(delta) schedule. Adjacent exact inverse S2
    circuits cancel, so an integer step difference needs only that many S2
    steps; an odd half-step difference occurs at the two outside frames.
    """
    if half_step_difference == 0:
        return
    direction = 1 if half_step_difference > 0 else -1
    whole, half = divmod(abs(half_step_difference), 2)
    for _ in range(whole):
        _controlled_s2_step(qc, anc, direction * delta, pairs, blocks)
    if half:
        _controlled_s2_step(qc, anc, direction * delta / 2.0,
                            pairs, blocks)


def _diagonal_coefficients(s):
    y = s / _A + (_L - 1) / 2.0
    h = min(_L - 2, max(0, int(y // 1)))
    lam = y - h
    return tuple(
        (_A * _G / 4.0) * sum(
            _sign(link, mode) * (
                (_L - 1 - link) / _L
                - (1.0 - lam) * (link < h)
                - lam * (link < h + 1)
            )
            for link in range(_L - 1)
        )
        for mode in range(_NQ)
    )


def _controlled_wilson(qc, anc, t, steps, pairs, blocks):
    if t == 0:
        return
    delta = t / steps
    # G's matrix-product index sequence is palindromic, so it is also its
    # chronological index sequence. Concatenated F_0 half factors are fused.
    if steps == 1:
        factors = [(0, delta)]
    else:
        one_g = (
            [(k, delta / 2.0) for k in range(steps - 1)]
            + [(steps - 1, delta)]
            + [(k, delta / 2.0) for k in range(steps - 2, -1, -1)]
        )
        factors = []
        for _ in range(steps):
            for k, weight in one_g:
                if factors and factors[-1][0] == k:
                    factors[-1] = (k, factors[-1][1] + weight)
                else:
                    factors.append((k, weight))

    frame = 0
    for k, weight in factors:
        target_frame = 2 * k + 1
        _controlled_frame_change(qc, anc, target_frame - frame, delta,
                                 pairs, blocks)
        frame = target_frame
        coefficients = _diagonal_coefficients((k + 0.5) * delta)
        for mode, d_n in enumerate(coefficients):
            angle = _G * weight * d_n
            if angle:
                qc.crz(2.0 * angle, anc, mode)
    _controlled_frame_change(qc, anc, -frame, delta, pairs, blocks)


def _controlled_endpoint(qc, anc, mode, axis):
    for prefix_mode in range(mode):
        qc.cz(anc, prefix_mode)
    if axis == "X":
        qc.cx(anc, mode)
    elif axis == "Y":
        qc.cy(anc, mode)
    else:
        raise ValueError("Endpoint axis must be X or Y")


def _controlled_state(qc, anc, source, control_on_zero):
    try:
        gate = source.to_gate().control(1)
    except Exception as exc:
        raise ValueError(
            "The supplied parameter-bound state circuit cannot be controlled "
            "as a QPY-serializable gate"
        ) from exc
    if control_on_zero:
        qc.x(anc)
    qc.append(gate, [anc, *range(_NQ)])
    if control_on_zero:
        qc.x(anc)


def build_observable_measurements(state_circuits, trotter_steps, sample_values):
    z = _sample(sample_values)
    if (isinstance(trotter_steps, bool) or
            not isinstance(trotter_steps, Integral) or trotter_steps < 1):
        raise ValueError("trotter_steps must be a positive integer")
    if not isinstance(state_circuits, dict) or set(state_circuits) != {"phi", "psi"}:
        raise ValueError("Supply exactly the phi and psi state circuits")
    for label in ("phi", "psi"):
        source = state_circuits[label]
        if (not isinstance(source, QuantumCircuit) or
                source.num_qubits != _NQ or source.num_clbits != 0 or
                source.parameters):
            raise ValueError(
                f"{label} must be a parameter-bound, {_NQ}-qubit "
                "QuantumCircuit without classical bits"
            )

    t = _A * z
    origin = _L
    endpoint = 2 * (z + (_L - 1) // 2) + 1
    anc = _NQ
    pairs = tuple(_electric_pairs())
    blocks = tuple(_quadratic_blocks())
    output = []

    for recipe_id, component in zip(RECIPE_IDS, RECIPE_COMPONENTS):
        b, d = recipe_id[:2]
        qc = QuantumCircuit(_NQ + 1, name=recipe_id)
        qc.h(anc)
        _controlled_state(qc, anc, state_circuits["phi"], True)
        _controlled_state(qc, anc, state_circuits["psi"], False)

        _controlled_endpoint(qc, anc, origin, d)
        _controlled_wilson(qc, anc, t, int(trotter_steps), pairs, blocks)
        if t:
            for _ in range(int(trotter_steps)):
                _controlled_s2_step(
                    qc, anc, t / trotter_steps, pairs, blocks
                )
        _controlled_endpoint(qc, anc, endpoint, b)
        if t:
            for _ in range(int(trotter_steps)):
                _controlled_s2_step(
                    qc, anc, -t / trotter_steps, pairs, blocks
                )

        if component == "imag":
            qc.sdg(anc)  # Sdg then H gives +Im for the specified branches.
        qc.h(anc)
        output.append({
            "recipe_id": recipe_id,
            "component": component,
            "circuit": qc,
            "readout_pauli": "Z" + "I" * _NQ,
        })
    return output


def reconstruct_observable(expectations, sample_values):
    _sample(sample_values)
    if not isinstance(expectations, dict) or set(expectations) != set(RECIPE_IDS):
        raise ValueError("Expected exactly the eight interferometer recipe IDs")
    values = {}
    for recipe_id in RECIPE_IDS:
        value = expectations[recipe_id]
        if isinstance(value, bool) or not isinstance(value, Real):
            raise TypeError(f"{recipe_id} expectation must be a real number")
        values[recipe_id] = float(value)
    weight = 1.0 / (2.0 * _A)
    real = weight * (
        values["XX_real"] - values["XY_imag"]
        + values["YX_imag"] + values["YY_real"]
    )
    imag = weight * (
        values["XX_imag"] + values["XY_real"]
        - values["YX_real"] + values["YY_imag"]
    )
    return complex(real, imag)


configure_runtime(PARAMETER_CONTRACT, OBSERVABLE_SPECIFICATION)
