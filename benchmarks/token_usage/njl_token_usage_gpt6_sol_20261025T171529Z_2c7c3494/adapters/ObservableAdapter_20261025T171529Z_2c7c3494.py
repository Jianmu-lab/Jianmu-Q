import math
from numbers import Integral, Real

from qiskit import QuantumCircuit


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


OBSERVABLE_SPECIFICATION = {'coordinate_convention': {'mode': 'lattice_indices',
                           'spacing_parameter': 'lattice_spacing_a',
                           'temporal_spacing': 'same_as_spatial',
                           'units': 'natural_units_c_1'},
 'expression': '\\bar{\\psi}(z n) \\gamma^- \\psi(0), n^mu=(1,1), gamma^- = gamma^0 - gamma^1',
 'insertions': [{'id': 'bar_psi_zn',
                 'operator': '\\bar{\\psi}',
                 'position': {'t_index': 'z_index', 'x_index': 'z_index'}},
                {'id': 'psi_0', 'operator': '\\psi', 'position': {'t_index': 0, 'x_index': 0}}],
 'matrix_elements': [{'bra': 'hadron',
                      'coefficient': 1.0,
                      'id': 'hadron_term',
                      'ket': 'hadron'},
                     {'bra': 'vacuum',
                      'coefficient': -1.0,
                      'id': 'vacuum_subtraction',
                      'ket': 'vacuum'}],
 'name': 'user_observable',
 'observable_schema_version': '1.0',
 'ordering': 'as_written',
 'requested_components': ['real', 'imag'],
 'sampling': {'maximum_points': 10000,
              'mode': 'cartesian_product',
              'variables': {'z_index': [-2, -1, 0, 1, 2]}}}


# Expand the declared circuit recipes in their specified order.
def _measurement_recipes():
    recipes = []
    for label in ("hadron", "vacuum"):
        for ab in ("XX", "XY", "YX", "YY"):
            for component in ("real", "imag"):
                recipe_id = f"{label}_{ab}_{component}"
                recipes.append({
                    "recipe_id": recipe_id,
                    "component": component,
                    "operations": [{
                        "operation": "compose",
                        "reference": "same_state_trajectory",
                        "bindings": {
                            "A": ab[0], "B": ab[1],
                            "component": component, "label": label,
                        },
                    }],
                    "readout_pauli": "Z[anc] tensor I[data]",
                })
    return recipes


def _op(operation, gate, angle=None, controls=(), targets=()):
    return {
        "operation": operation, "gate": gate, "angle": angle,
        "controls": list(controls), "targets": list(targets),
    }


_RECON_SIGNS = {
    "XX_real": (1, 0), "XX_imag": (0, 1),
    "XY_real": (0, 1), "XY_imag": (-1, 0),
    "YX_real": (0, -1), "YX_imag": (1, 0),
    "YY_real": (1, 0), "YY_imag": (0, 1),
}


def _reconstruction_terms():
    """Construct each authoritative reconstruction term exactly once."""
    terms = []
    for label in ("hadron", "vacuum"):
        factor = 1 if label == "hadron" else -1
        for ab in ("XX", "XY", "YX", "YY"):
            for component in ("real", "imag"):
                sr, si = _RECON_SIGNS[f"{ab}_{component}"]
                sr *= factor
                si *= factor
                terms.append({
                    "recipe_id": f"{label}_{ab}_{component}",
                    "coefficient": {
                        "real": (
                            "0" if not sr else
                            "1/(2*a)" if sr > 0 else "-1/(2*a)"
                        ),
                        "imag": (
                            "0" if not si else
                            "1/(2*a)" if si > 0 else "-1/(2*a)"
                        ),
                    },
                })
    return terms


OBSERVABLE_CONTRACT = {'adapter_interface': {'assignment_rule': 'One immutable sample_values mapping with exactly '
                                          'z_index; validate using assignment_and_indices. The '
                                          'runtime, not this builder, iterates assignments. If '
                                          'z_index!=0 require positive integer '
                                          'trotter_steps=N_T; if z_index=0 omit evolution and '
                                          'do not use trotter_steps.',
                       'builder': 'build_observable_measurements',
                       'builder_signature': 'build_observable_measurements(state_circuits, '
                                            'trotter_steps, sample_values)',
                       'reconstructor': 'reconstruct_observable',
                       'return_rule': 'Return exactly the sixteen measurement.circuit_recipes '
                                      'in measurement.circuit_recipe_ids order, each with its '
                                      'declared ancilla-Z readout_pauli. '
                                      'reconstruct_observable consumes an expectation mapping '
                                      'keyed by exactly those sixteen IDs and the same '
                                      'sample_values.'},
 'contract_type': 'observable_measurement',
 'literature_sources': [{'applicability': 'modified: motivates ancilla matrix-element '
                                          'measurement and finite second-order evolution; its '
                                          'gauge transporter, mapped operator, and ODR '
                                          'normalization are not used',
                         'locator': 'Quantum Computations, paragraphs (1) and (3), and '
                                    'equation (OO2)',
                         'source_path': 'arXiv-2506.16829v2/QCPDF.tex'}],
 'measurement': {'ancilla_qubits': 1,
                 'branch_overlap': 'c_(label,A,B)=<U_label 0|U(z_index*a)^dagger M_(p_z,A) '
                                   'U(z_index*a) M_(p_0,B)|U_label 0>; real readout is Re(c), '
                                   'S-dagger then H readout is +Im(c)',
                 'circuit_recipe_ids': ['hadron_XX_real',
                                        'hadron_XX_imag',
                                        'hadron_XY_real',
                                        'hadron_XY_imag',
                                        'hadron_YX_real',
                                        'hadron_YX_imag',
                                        'hadron_YY_real',
                                        'hadron_YY_imag',
                                        'vacuum_XX_real',
                                        'vacuum_XX_imag',
                                        'vacuum_XY_real',
                                        'vacuum_XY_imag',
                                        'vacuum_YX_real',
                                        'vacuum_YX_imag',
                                        'vacuum_YY_real',
                                        'vacuum_YY_imag'],
                 'circuit_recipes': [{'component': 'real',
                                      'operations': [{'bindings': {'A': 'X',
                                                                   'B': 'X',
                                                                   'component': 'real',
                                                                   'label': 'hadron'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'hadron_XX_real'},
                                     {'component': 'imag',
                                      'operations': [{'bindings': {'A': 'X',
                                                                   'B': 'X',
                                                                   'component': 'imag',
                                                                   'label': 'hadron'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'hadron_XX_imag'},
                                     {'component': 'real',
                                      'operations': [{'bindings': {'A': 'X',
                                                                   'B': 'Y',
                                                                   'component': 'real',
                                                                   'label': 'hadron'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'hadron_XY_real'},
                                     {'component': 'imag',
                                      'operations': [{'bindings': {'A': 'X',
                                                                   'B': 'Y',
                                                                   'component': 'imag',
                                                                   'label': 'hadron'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'hadron_XY_imag'},
                                     {'component': 'real',
                                      'operations': [{'bindings': {'A': 'Y',
                                                                   'B': 'X',
                                                                   'component': 'real',
                                                                   'label': 'hadron'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'hadron_YX_real'},
                                     {'component': 'imag',
                                      'operations': [{'bindings': {'A': 'Y',
                                                                   'B': 'X',
                                                                   'component': 'imag',
                                                                   'label': 'hadron'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'hadron_YX_imag'},
                                     {'component': 'real',
                                      'operations': [{'bindings': {'A': 'Y',
                                                                   'B': 'Y',
                                                                   'component': 'real',
                                                                   'label': 'hadron'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'hadron_YY_real'},
                                     {'component': 'imag',
                                      'operations': [{'bindings': {'A': 'Y',
                                                                   'B': 'Y',
                                                                   'component': 'imag',
                                                                   'label': 'hadron'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'hadron_YY_imag'},
                                     {'component': 'real',
                                      'operations': [{'bindings': {'A': 'X',
                                                                   'B': 'X',
                                                                   'component': 'real',
                                                                   'label': 'vacuum'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'vacuum_XX_real'},
                                     {'component': 'imag',
                                      'operations': [{'bindings': {'A': 'X',
                                                                   'B': 'X',
                                                                   'component': 'imag',
                                                                   'label': 'vacuum'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'vacuum_XX_imag'},
                                     {'component': 'real',
                                      'operations': [{'bindings': {'A': 'X',
                                                                   'B': 'Y',
                                                                   'component': 'real',
                                                                   'label': 'vacuum'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'vacuum_XY_real'},
                                     {'component': 'imag',
                                      'operations': [{'bindings': {'A': 'X',
                                                                   'B': 'Y',
                                                                   'component': 'imag',
                                                                   'label': 'vacuum'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'vacuum_XY_imag'},
                                     {'component': 'real',
                                      'operations': [{'bindings': {'A': 'Y',
                                                                   'B': 'X',
                                                                   'component': 'real',
                                                                   'label': 'vacuum'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'vacuum_YX_real'},
                                     {'component': 'imag',
                                      'operations': [{'bindings': {'A': 'Y',
                                                                   'B': 'X',
                                                                   'component': 'imag',
                                                                   'label': 'vacuum'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'vacuum_YX_imag'},
                                     {'component': 'real',
                                      'operations': [{'bindings': {'A': 'Y',
                                                                   'B': 'Y',
                                                                   'component': 'real',
                                                                   'label': 'vacuum'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'vacuum_YY_real'},
                                     {'component': 'imag',
                                      'operations': [{'bindings': {'A': 'Y',
                                                                   'B': 'Y',
                                                                   'component': 'imag',
                                                                   'label': 'vacuum'},
                                                      'operation': 'compose',
                                                      'reference': 'same_state_trajectory'}],
                                      'readout_pauli': 'Z[anc] tensor I[data]',
                                      'recipe_id': 'vacuum_YY_imag'}],
                 'components': ['real', 'imag'],
                 'per_recipe_resources': {'ancillas': '1',
                                          'depth_scaling': 'D_prep(label)+O(L)+O(N_T) for '
                                                           'parallel disjoint-link layers',
                                          'endpoint_control_two_qubit_gates': 'p_z+L+2',
                                          'evolution_two_qubit_upper_count': '0 if z_index=0; '
                                                                             'otherwise '
                                                                             '4*L*(N_T+1)+16*(L-1)*N_T+8*(2*n_0+n_1)*N_T, '
                                                                             'n_e=# {k in '
                                                                             '0,...,L-2 : k '
                                                                             'mod 2=e}',
                                          'state_preparation': 'one U_label; include its '
                                                               'supplied two-qubit count '
                                                               'C_prep(label) and depth '
                                                               'D_prep(label)',
                                          'total_logical_two_qubit_upper_count': 'C_prep(label)+p_z+L+2+C_evolution'},
                 'protocol_id': 'njl_ordered_lightlike_same_state_majorana_common_evolution',
                 'readout_pauli_rule': 'Z on anc and I on every data qubit; with qubit-label '
                                       'strings ordered from 2*L down to 0, this is Z followed '
                                       'by 2*L copies of I when anc has logical index 2*L'},
 'operator_recipes': [{'id': 'assignment_and_indices',
                       'operations': [{'angle': None,
                                       'controls': [],
                                       'gate': 'require sample_values has exactly the key '
                                               'z_index; z_index is an integer in '
                                               '[-(L-1)/2,(L-1)/2]; L is odd and positive; a>0',
                                       'operation': 'validate_single_assignment',
                                       'targets': []},
                                      {'angle': None,
                                       'controls': [],
                                       'gate': 'p_z=2*(z_index+(L-1)/2)+1; p_0=L; link '
                                               'k=j+(L-1)/2 for j=-(L-1)/2,...,(L-3)/2; '
                                               't=z_index*a',
                                       'operation': 'define_indices',
                                       'targets': []}]},
                      {'id': 'controlled_M_u_A',
                       'operations': [{'angle': None,
                                       'controls': ['anc'],
                                       'gate': 'controlled-Z[q]',
                                       'operation': 'for q=0,...,u-1 in increasing order',
                                       'targets': ['q']},
                                      {'angle': None,
                                       'controls': ['anc'],
                                       'gate': 'controlled-A[u], A is the bound value X or Y',
                                       'operation': 'apply',
                                       'targets': ['u']}]},
                      {'id': 'onsite_O',
                       'operations': [{'angle': 'tau*(m+r/a)',
                                       'controls': [],
                                       'gate': 'exp(-i*tau*(m+r/a)*G_R(p,p+1)); '
                                               'G_R(p,q)=(S_XX(p,q)+S_YY(p,q))/2',
                                       'operation': 'for j=-(L-1)/2,...,(L-1)/2, independently '
                                                    'on disjoint sites; p=2*(j+(L-1)/2)',
                                       'targets': ['p', 'p+1']},
                                      {'angle': 'tau*g/(2*a)',
                                       'controls': [],
                                       'gate': 'exp(-i*tau*g*Z[p]*Z[p+1]/(2*a))',
                                       'operation': 'for the same j; commutes with the '
                                                    'preceding on-site factor',
                                       'targets': ['p', 'p+1']}]},
                      {'id': 'kinetic_K_e',
                       'operations': [{'angle': 'tau*(1-2*s)/(2*a)',
                                       'controls': [],
                                       'gate': 'exp(-i*tau*(1-2*s)*G_I(p,q)/(2*a)); '
                                               'G_I(p,q)=(S_XY(p,q)-S_YX(p,q))/2',
                                       'operation': 'for k=0,...,L-2 with k mod 2=e, '
                                                    'j=k-(L-1)/2; for s=0,1; p=2*k+s; q=p+2; '
                                                    'disjoint fermionic pairs within this '
                                                    'layer',
                                       'targets': ['p',
                                                   'q',
                                                   'all Jordan-Wigner parity qubits strictly '
                                                   'between p and q']}]},
                      {'id': 'wilson_W_e',
                       'operations': [{'angle': '-tau*r/(2*a)',
                                       'controls': [],
                                       'gate': 'exp(+i*tau*r*G_R(p,p+3)/(2*a))',
                                       'operation': 'for k=0,...,L-2 with k mod 2=e; p=2*k; '
                                                    'disjoint fermionic pairs within this '
                                                    'layer',
                                       'targets': ['p',
                                                   'p+3',
                                                   'all Jordan-Wigner parity qubits strictly '
                                                   'between p and p+3']},
                                      {'angle': '-tau*r/(2*a)',
                                       'controls': [],
                                       'gate': 'exp(+i*tau*r*G_R(p+1,p+2)/(2*a))',
                                       'operation': 'for the same k and p; commutes with the '
                                                    'preceding disjoint-pair factor',
                                       'targets': ['p+1', 'p+2']}]},
                      {'id': 'common_evolution',
                       'operations': [{'angle': None,
                                       'controls': [],
                                       'gate': 'identity: omit all evolution operations',
                                       'operation': 'if z_index=0',
                                       'targets': []},
                                      {'angle': 'z_index*a/N_T',
                                       'controls': [],
                                       'gate': 'execute time_evolution.step_operations with '
                                               'positive integer N_T=trotter_steps and signed '
                                               'tau=z_index*a/N_T; no controlled evolution',
                                       'operation': 'if z_index!=0',
                                       'targets': ['all 2*L data qubits']}]},
                      {'id': 'same_state_trajectory',
                       'operations': [{'angle': None,
                                       'controls': [],
                                       'gate': 'prepare_label: apply the bound U_label once to '
                                               '|0^(2L)>; initialize anc in |0> and apply '
                                               'H[anc]',
                                       'operation': 'compose',
                                       'targets': ['all 2*L data qubits', 'anc']},
                                      {'angle': None,
                                       'controls': ['anc'],
                                       'gate': 'controlled endpoint B=M_(p_0,B)',
                                       'operation': 'compose controlled_M_u_A with u=p_0 and '
                                                    'A=bound B',
                                       'targets': ['0,...,p_0']},
                                      {'angle': 'z_index*a/N_T if z_index!=0; otherwise null',
                                       'controls': [],
                                       'gate': 'common_evolution',
                                       'operation': 'compose',
                                       'targets': ['all 2*L data qubits']},
                                      {'angle': None,
                                       'controls': ['anc'],
                                       'gate': 'controlled endpoint A=M_(p_z,A)',
                                       'operation': 'compose controlled_M_u_A with u=p_z and '
                                                    'A=bound A',
                                       'targets': ['0,...,p_z']},
                                      {'angle': None,
                                       'controls': [],
                                       'gate': 'S-dagger or identity',
                                       'operation': 'if bound component=imag apply '
                                                    'S-dagger[anc]; if real do nothing',
                                       'targets': ['anc']},
                                      {'angle': None,
                                       'controls': [],
                                       'gate': 'H[anc]; Estimator readout is Z[anc] with '
                                               'identity on every data qubit',
                                       'operation': 'apply',
                                       'targets': ['anc']}]}],
 'reconstruction': {'output_components': ['real', 'imag'],
                    'rule': 'For every ID read its Estimator expectation v_ID. For each output '
                            "component sum that component's coefficient below times v_ID. This "
                            'is '
                            'D=(2/a)*[<hadron|c_z^dagger(t)c_0|hadron>-<vacuum|c_z^dagger(t)c_0|vacuum>]; '
                            'endpoint factors 1/2 each are included in the listed 1/(2*a) '
                            'weights. Do not add a separate identity-phase or vacuum '
                            'counterterm.',
                    'terms': [{'coefficient': {'imag': '0', 'real': '1/(2*a)'},
                               'recipe_id': 'hadron_XX_real'},
                              {'coefficient': {'imag': '1/(2*a)', 'real': '0'},
                               'recipe_id': 'hadron_XX_imag'},
                              {'coefficient': {'imag': '1/(2*a)', 'real': '0'},
                               'recipe_id': 'hadron_XY_real'},
                              {'coefficient': {'imag': '0', 'real': '-1/(2*a)'},
                               'recipe_id': 'hadron_XY_imag'},
                              {'coefficient': {'imag': '-1/(2*a)', 'real': '0'},
                               'recipe_id': 'hadron_YX_real'},
                              {'coefficient': {'imag': '0', 'real': '1/(2*a)'},
                               'recipe_id': 'hadron_YX_imag'},
                              {'coefficient': {'imag': '0', 'real': '1/(2*a)'},
                               'recipe_id': 'hadron_YY_real'},
                              {'coefficient': {'imag': '1/(2*a)', 'real': '0'},
                               'recipe_id': 'hadron_YY_imag'},
                              {'coefficient': {'imag': '0', 'real': '-1/(2*a)'},
                               'recipe_id': 'vacuum_XX_real'},
                              {'coefficient': {'imag': '-1/(2*a)', 'real': '0'},
                               'recipe_id': 'vacuum_XX_imag'},
                              {'coefficient': {'imag': '-1/(2*a)', 'real': '0'},
                               'recipe_id': 'vacuum_XY_real'},
                              {'coefficient': {'imag': '0', 'real': '1/(2*a)'},
                               'recipe_id': 'vacuum_XY_imag'},
                              {'coefficient': {'imag': '1/(2*a)', 'real': '0'},
                               'recipe_id': 'vacuum_YX_real'},
                              {'coefficient': {'imag': '0', 'real': '-1/(2*a)'},
                               'recipe_id': 'vacuum_YX_imag'},
                              {'coefficient': {'imag': '0', 'real': '-1/(2*a)'},
                               'recipe_id': 'vacuum_YY_real'},
                              {'coefficient': {'imag': '-1/(2*a)', 'real': '0'},
                               'recipe_id': 'vacuum_YY_imag'}]},
 'schema_version': '1.1',
 'state_labels': ['hadron', 'vacuum'],
 'state_preparation_interface': {'declaration': 'For each label independently, U_label|0^(2L)> '
                                                'is the resolved named eigenstate. No inverse, '
                                                'controlled, or multiplexed U_label is used.',
                                 'required_operations': ['prepare_hadron', 'prepare_vacuum'],
                                 'treat_as_black_box': True},
 'time_evolution': {'accuracy_comparison': 'The selected symmetric formula has global '
                                           'O(|z_index*a|^3/N_T^2) product-formula error at '
                                           'fixed finite system, with a model-dependent '
                                           'commutator constant. A fourth-order composition '
                                           'can improve asymptotic order but requires '
                                           'additional signed second-order substeps; compare '
                                           'noiseless error versus total logical two-qubit '
                                           'gates at equal target accuracy rather than '
                                           'assuming a winner.',
                    'logical_two_qubit_comparison': {'independent_pauli_ladders_same_fused_schedule': '6*L*(N_T+1)+32*(L-1)*N_T+16*(2*n_0+n_1)*N_T',
                                                     'structured': '4*L*(N_T+1)+16*(L-1)*N_T+8*(2*n_0+n_1)*N_T',
                                                     'supplied_L_5': 'structured 132*N_T+20; '
                                                                     'independent-Pauli '
                                                                     '254*N_T+30; exclude '
                                                                     'preparation and endpoint '
                                                                     'controls'},
                    'method': 'second-order symmetric product formula of exact commuting '
                              'onsite factors and parity-dressed number-preserving quadratic '
                              'two-mode blocks; z_index=0 is an exact identity special case',
                    'primitive_rule': 'S_AB(p,q) has A at p, B at q, Z strictly between, I '
                                      'elsewhere. A G_R or G_I exponential is a two-mode '
                                      'number-preserving hopping block dressed by that exact '
                                      'shared Jordan-Wigner parity; compute the parity once, '
                                      'apply the exact two-mode block, and uncompute. The '
                                      'onsite ZZ factor is an exact commuting two-qubit phase. '
                                      'No interacting ZZ factor is labeled Gaussian.',
                    'recommended_test_steps': [1, 2, 4, 8, 16],
                    'required': True,
                    'step_operations': [{'angle': 'z_index*a/N_T',
                                         'gate': 'classical scalar definition',
                                         'operation': 'set signed tau=z_index*a/N_T; if '
                                                      'z_index=0 skip all following operations',
                                         'targets': []},
                                        {'angle': 'tau/2',
                                         'gate': 'onsite_O',
                                         'operation': 'compose onsite_O(tau/2) once',
                                         'targets': ['all retained sites']},
                                        {'angle': 'tau/2',
                                         'gate': 'kinetic_K_e',
                                         'operation': 'repeat k=0,...,N_T-1 in increasing '
                                                      'order: compose kinetic_K_e(tau/2) with '
                                                      'e=0',
                                         'targets': ['even-indexed retained links']},
                                        {'angle': 'tau/2',
                                         'gate': 'kinetic_K_e',
                                         'operation': 'within each repetition compose '
                                                      'kinetic_K_e(tau/2) with e=1',
                                         'targets': ['odd-indexed retained links']},
                                        {'angle': 'tau/2',
                                         'gate': 'wilson_W_e',
                                         'operation': 'within each repetition compose '
                                                      'wilson_W_e(tau/2) with e=0',
                                         'targets': ['even-indexed retained links']},
                                        {'angle': 'tau',
                                         'gate': 'wilson_W_e',
                                         'operation': 'within each repetition compose '
                                                      'wilson_W_e(tau) with e=1; this is the '
                                                      'fused symmetric midpoint',
                                         'targets': ['odd-indexed retained links']},
                                        {'angle': 'tau/2',
                                         'gate': 'wilson_W_e',
                                         'operation': 'within each repetition compose '
                                                      'wilson_W_e(tau/2) with e=0',
                                         'targets': ['even-indexed retained links']},
                                        {'angle': 'tau/2',
                                         'gate': 'kinetic_K_e',
                                         'operation': 'within each repetition compose '
                                                      'kinetic_K_e(tau/2) with e=1',
                                         'targets': ['odd-indexed retained links']},
                                        {'angle': 'tau/2',
                                         'gate': 'kinetic_K_e',
                                         'operation': 'within each repetition compose '
                                                      'kinetic_K_e(tau/2) with e=0',
                                         'targets': ['even-indexed retained links']},
                                        {'angle': 'tau',
                                         'gate': 'onsite_O',
                                         'operation': 'within each repetition, only if '
                                                      'k<N_T-1, compose onsite_O(tau); this is '
                                                      'the explicitly fused inter-step '
                                                      'boundary',
                                         'targets': ['all retained sites']},
                                        {'angle': 'tau/2',
                                         'gate': 'onsite_O',
                                         'operation': 'after the repetitions compose '
                                                      'onsite_O(tau/2) once',
                                         'targets': ['all retained sites']}],
                    'step_symbol': 'N_T',
                    'symmetry_preservation_rule': 'Each declared block commutes with Q_qc and '
                                                  'preserves every occupied-number sector at '
                                                  'every positive N_T; do not restrict '
                                                  'Majorana intermediate branches to the '
                                                  'external sector. Charge conjugation C is '
                                                  'preserved blockwise. Link-parity layer '
                                                  'ordering need not preserve P at finite N_T; '
                                                  'compare P-conjugated finite-step results '
                                                  'and require convergence to the exact '
                                                  'P-symmetric evolution. Antiunitary T, exact '
                                                  'PT, and external-state discrete eigenvalues '
                                                  'provide no assumed correlator identity. Do '
                                                  'not impose spatial translation or Lorentz '
                                                  'boost.',
                    'target': 'U(t)=exp(-i*t*H_qc), t=z_index*a, including the coalesced '
                              'identity -L*g/(2*a); its common scalar phase cancels in the '
                              'selected branch overlap'}}


# Resolve the contract's reusable definitions and executable recipes once.
_OPERATOR_DEFINITIONS = {
    entry["id"]: entry["operations"]
    for entry in OBSERVABLE_CONTRACT["operator_recipes"]
}
_REQUIRED_OPERATORS = {
    "assignment_and_indices", "controlled_M_u_A", "onsite_O",
    "kinetic_K_e", "wilson_W_e", "common_evolution",
    "same_state_trajectory",
}
if set(_OPERATOR_DEFINITIONS) != _REQUIRED_OPERATORS:
    raise ValueError("Unsupported observable operator definitions")

_RECIPE_IDS = tuple(
    OBSERVABLE_CONTRACT["measurement"]["circuit_recipe_ids"]
)
_RECIPES_BY_ID = {
    entry["recipe_id"]: entry
    for entry in OBSERVABLE_CONTRACT["measurement"]["circuit_recipes"]
}
if (len(_RECIPE_IDS) != 16 or len(set(_RECIPE_IDS)) != 16
        or set(_RECIPE_IDS) != set(_RECIPES_BY_ID)):
    raise ValueError("Unsupported measurement circuit recipes")

_RECIPES = []
for _id in _RECIPE_IDS:
    _entry = _RECIPES_BY_ID[_id]
    _operation = _entry["operations"]
    if (len(_operation) != 1
            or _operation[0]["reference"] != "same_state_trajectory"
            or _entry["readout_pauli"] != "Z[anc] tensor I[data]"):
        raise ValueError("Unsupported trajectory or readout")
    _bindings = _operation[0]["bindings"]
    if (_bindings["component"] != _entry["component"]
            or _bindings["A"] not in ("X", "Y")
            or _bindings["B"] not in ("X", "Y")):
        raise ValueError("Unsupported Majorana trajectory")
    _RECIPES.append((
        _id, _entry["component"], _bindings["label"],
        _bindings["A"], _bindings["B"],
    ))
_RECIPES = tuple(_RECIPES)


def _coefficient_sign(text):
    return {"0": 0, "1/(2*a)": 1, "-1/(2*a)": -1}[text]


_RECONSTRUCTION = tuple(
    (
        term["recipe_id"],
        _coefficient_sign(term["coefficient"]["real"]),
        _coefficient_sign(term["coefficient"]["imag"]),
    )
    for term in OBSERVABLE_CONTRACT["reconstruction"]["terms"]
)
if tuple(row[0] for row in _RECONSTRUCTION) != _RECIPE_IDS:
    raise ValueError("Unsupported reconstruction terms")

_STEP_OPERATIONS = OBSERVABLE_CONTRACT["time_evolution"]["step_operations"]
_EVO_STAGES = tuple(
    (stage["gate"], stage["angle"])
    for stage in _STEP_OPERATIONS[2:9]
)
if _EVO_STAGES != (
    ("kinetic_K_e", "tau/2"), ("kinetic_K_e", "tau/2"),
    ("wilson_W_e", "tau/2"), ("wilson_W_e", "tau"),
    ("wilson_W_e", "tau/2"), ("kinetic_K_e", "tau/2"),
    ("kinetic_K_e", "tau/2"),
):
    raise ValueError("Unsupported evolution product formula")


def configure_runtime(parameter_contract, observable_specification):
    """Bind runtime couplings and geometry; supplied preparation remains opaque."""
    global L, A, G, M, R, N_DATA, HALF, ONSITE_HOPPING
    global ONSITE_ZZ, KINETIC_HOPPING, WILSON_HOPPING

    if parameter_contract["model"] != PARAMETER_CONTRACT["model"]:
        raise ValueError("Unsupported model")
    if (parameter_contract["external_states"]["labels"]
            != ["hadron", "vacuum"]
            or parameter_contract["external_states"]["definitions"]
            != PARAMETER_CONTRACT["external_states"]["definitions"]):
        raise ValueError("Unsupported external-state definitions")

    values = {
        item["name"]: item["selected_value"]
        for item in parameter_contract["parameters"]
    }
    if set(values) != {
        "bare coupling: g", "bare quark mass: m",
        "lattice spacing: a", "number of lattice site: L",
        "Wilson parameter: r",
    }:
        raise ValueError("Unsupported parameter set")
    length = values["number of lattice site: L"]
    if (isinstance(length, bool) or not isinstance(length, Integral)
            or length < 1 or length % 2 != 1):
        raise ValueError("L must be a positive odd integer")
    numbers = (
        values["lattice spacing: a"], values["bare coupling: g"],
        values["bare quark mass: m"], values["Wilson parameter: r"],
    )
    if any(
        isinstance(x, bool) or not isinstance(x, Real)
        or not math.isfinite(x) for x in numbers
    ):
        raise ValueError("Couplings and spacing must be finite real numbers")
    a, g, m, r = map(float, numbers)
    if a <= 0:
        raise ValueError("Lattice spacing must be positive")

    spec = observable_specification
    if (spec["expression"] != OBSERVABLE_SPECIFICATION["expression"]
            or spec["ordering"] != "as_written"
            or spec["coordinate_convention"]
            != OBSERVABLE_SPECIFICATION["coordinate_convention"]
            or spec["insertions"] != OBSERVABLE_SPECIFICATION["insertions"]
            or spec["matrix_elements"]
            != OBSERVABLE_SPECIFICATION["matrix_elements"]
            or spec["requested_components"] != ["real", "imag"]):
        raise ValueError("Unsupported observable form")
    sampling = spec["sampling"]
    if (sampling["mode"] != "cartesian_product"
            or set(sampling["variables"]) != {"z_index"}):
        raise ValueError("Unsupported sampling variables")
    grid = sampling["variables"]["z_index"]
    radius = (length - 1) // 2
    if (not isinstance(grid, list) or not grid
            or any(
                isinstance(z, bool) or not isinstance(z, Integral)
                or not -radius <= z <= radius for z in grid
            )):
        raise ValueError("Sampling index outside centered open chain")

    L, A, G, M, R = int(length), a, g, m, r
    N_DATA, HALF = 2 * L, radius
    # The coalesced Hamiltonian identity -L*g/(2*a) contributes the same
    # scalar phase to both branches and cancels in their overlap.
    ONSITE_HOPPING = (M + R / A) / 2
    ONSITE_ZZ = G / (2 * A)
    KINETIC_HOPPING = 1 / (4 * A)
    WILSON_HOPPING = -R / (4 * A)


def _indices(sample_values):
    if not isinstance(sample_values, dict) or set(sample_values) != {"z_index"}:
        raise ValueError("Expected exactly one z_index assignment")
    z = sample_values["z_index"]
    if isinstance(z, bool) or not isinstance(z, Integral) or not -HALF <= z <= HALF:
        raise ValueError("z_index is not a retained site")
    return int(z), 2 * (int(z) + HALF) + 1, L


def _controlled_majorana(qc, anc, mode, axis):
    for qubit in range(mode):
        qc.cz(anc, qubit)
    if axis == "X":
        qc.cx(anc, mode)
    elif axis == "Y":
        qc.cy(anc, mode)
    else:
        raise ValueError("Unsupported Majorana axis")


def _hopping(qc, p, q, angle, imaginary=False):
    """Exact parity-dressed two-mode XX+YY or XY-YX hopping block."""
    for between in range(p + 1, q):
        qc.cz(between, p)
    if imaginary:
        # Rz(-pi/2) (XX+YY) Rz(pi/2) on p gives XY-YX.
        qc.rz(math.pi / 2, p)

    # rxx(theta/2) ryy(theta/2) implements
    # exp[-i*theta*(XX+YY)/4], the intended XX+YY hopping block.
    # XX and YY commute, so this replacement is exact.
    qc.rxx(angle / 2, p, q)
    qc.ryy(angle / 2, p, q)

    if imaginary:
        qc.rz(-math.pi / 2, p)
    for between in range(q - 1, p, -1):
        qc.cz(between, p)


def _onsite(qc, duration):
    for site in range(L):
        p = 2 * site
        _hopping(qc, p, p + 1, 4 * duration * ONSITE_HOPPING)
        qc.rzz(2 * duration * ONSITE_ZZ, p, p + 1)


def _kinetic(qc, duration, parity):
    for k in range(parity, L - 1, 2):
        for s in (0, 1):
            p = 2 * k + s
            _hopping(
                qc, p, p + 2,
                4 * duration * (1 - 2 * s) * KINETIC_HOPPING,
                imaginary=True,
            )


def _wilson(qc, duration, parity):
    for k in range(parity, L - 1, 2):
        p = 2 * k
        for left, right in ((p, p + 3), (p + 1, p + 2)):
            _hopping(
                qc, left, right,
                4 * duration * WILSON_HOPPING,
            )


def _evolution(qc, z, steps):
    if z == 0:
        return
    tau = z * A / steps
    _onsite(qc, tau / 2)
    for iteration in range(steps):
        for position, (block, angle) in enumerate(_EVO_STAGES):
            duration = tau if angle == "tau" else tau / 2
            parity = (0, 1, 0, 1, 0, 1, 0)[position]
            if block == "kinetic_K_e":
                _kinetic(qc, duration, parity)
            else:
                _wilson(qc, duration, parity)
        if iteration < steps - 1:
            _onsite(qc, tau)
    _onsite(qc, tau / 2)


def build_observable_measurements(state_circuits, trotter_steps, sample_values):
    z, p_z, p_0 = _indices(sample_values)
    if (z != 0 and
            (isinstance(trotter_steps, bool)
             or not isinstance(trotter_steps, Integral)
             or trotter_steps <= 0)):
        raise ValueError("Nonzero z_index requires positive integer trotter_steps")
    if not isinstance(state_circuits, dict) or set(state_circuits) != {
        "hadron", "vacuum"
    }:
        raise ValueError("Supply both named state-preparation circuits")
    for label in ("hadron", "vacuum"):
        preparation = state_circuits[label]
        if not isinstance(preparation, QuantumCircuit):
            raise TypeError(f"{label} preparation must be a QuantumCircuit")
        if (preparation.num_qubits != N_DATA or preparation.num_clbits != 0
                or preparation.parameters):
            raise ValueError(f"{label} preparation has incompatible registers or parameters")
        if any(
            instruction.operation.name in {
                "measure", "reset", "initialize"
            }
            for instruction in preparation.data
        ):
            raise ValueError("State preparation must be unitary")

    recipes = []
    anc = N_DATA
    readout = "Z" + "I" * N_DATA
    for recipe_id, component, label, axis_a, axis_b in _RECIPES:
        circuit = QuantumCircuit(N_DATA + 1)
        circuit.compose(
            state_circuits[label],
            qubits=range(N_DATA),
            inplace=True,
        )
        circuit.h(anc)
        _controlled_majorana(circuit, anc, p_0, axis_b)
        _evolution(circuit, z, trotter_steps)
        _controlled_majorana(circuit, anc, p_z, axis_a)
        if component == "imag":
            circuit.sdg(anc)
        circuit.h(anc)
        recipes.append({
            "recipe_id": recipe_id,
            "component": component,
            "circuit": circuit,
            "readout_pauli": readout,
        })
    return recipes


def reconstruct_observable(expectations, sample_values):
    _indices(sample_values)
    if not isinstance(expectations, dict) or set(expectations) != set(_RECIPE_IDS):
        raise ValueError("Expected one expectation for each of the sixteen recipes")
    result = 0j
    for recipe_id, real_sign, imag_sign in _RECONSTRUCTION:
        value = expectations[recipe_id]
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not math.isfinite(value)):
            raise ValueError(f"Invalid real expectation for {recipe_id}")
        result += complex(real_sign, imag_sign) * float(value) / (2 * A)
    return result


configure_runtime(PARAMETER_CONTRACT, OBSERVABLE_SPECIFICATION)
