"""Direct Pauli-expectation adapter for the open pure-Z2 plaquette model."""

import math
from numbers import Real

from qiskit import QuantumCircuit


# Immutable input and the executable portions of the supplied JSON contracts.
# The 4-by-4 measurement entries are expanded below without changing their
# recipe IDs, order, references, or Pauli readouts.
PARAMETER_CONTRACT = {'constraints': [{'applies_when': 'always',
                  'id': 'preserve_coefficients',
                  'parameters': ['bare coupling: g', 'lattice spacing: a'],
                  'reason': 'Authoritative Hamiltonian normalization; vacuum subtraction '
                            'applies only to the requested matrix-element combination.',
                  'requirement': 'Construct the unshifted Hamiltonian with electric '
                                 'coefficient -g/a and plaquette coefficient -1/(g*a); at '
                                 'selected values both are -1.',
                  'severity': 'fatal'},
                 {'applies_when': 'always',
                  'id': 'preserve_geometry',
                  'parameters': [],
                  'reason': 'Retains the supplied spatial shape and makes the exact physical '
                            'reduction applicable.',
                  'requirement': 'Use exactly the open spatial geometry and indexed link and '
                                 'plaquette sets in the spacetime discretization settings.',
                  'severity': 'fatal'},
                 {'applies_when': 'always',
                  'id': 'physical_state_sectors',
                  'parameters': [],
                  'reason': 'Preserves the specified external states and Gauss-law quantum '
                            'number.',
                  'requirement': 'Both named states belong to G_v=+1 at every lattice vertex. '
                                 'The glueball has zero-based level_index=1 within that '
                                 'sector; the vacuum is the physical ground state. Keep their '
                                 'identities independent.',
                  'severity': 'fatal'}],
 'discretizations': [{'parameter_references': ['bare coupling: g', 'lattice spacing: a'],
                      'scheme': 'continuous time, open square spatial lattice',
                      'sector': 'spacetime',
                      'settings': {'coordinate_convention': 'lattice indices times a in '
                                                            'natural units c=1; no time '
                                                            'discretization',
                                   'horizontal_links': 'h_(i,j): 0<=i<=2, 0<=j<=3',
                                   'independent_gauss_constraint_count': 15,
                                   'link_count': 24,
                                   'plaquette_count': 9,
                                   'plaquettes': 'p_(i,j): 0<=i,j<=2',
                                   'shape_vertices': [4, 4],
                                   'spatial_boundary_condition': 'open in both directions',
                                   'vertex_count': 16,
                                   'vertex_indices': '0<=i,j<=3',
                                   'vertical_links': 'v_(i,j): 0<=i<=3, 0<=j<=2'},
                      'truncation': {'reason': '', 'scheme': 'none', 'settings': {}}},
                     {'parameter_references': ['bare coupling: g', 'lattice spacing: a'],
                      'scheme': 'exact Gauss-law reduction to open-boundary Z2 plaquette '
                                'variables',
                      'sector': 'gauge',
                      'settings': {'effective_qubit_count': 9,
                                   'electric_link_map': 'X_l=product_(p: l in boundary(p)) '
                                                        'Ztilde_p',
                                   'gauss_map': 'G_v=I on the complete reduced physical space',
                                   'geometry_reference': 'spacetime discretization settings',
                                   'independent_constraints_reference': 'spacetime.independent_gauss_constraint_count',
                                   'locality_trade_off': 'No physical-sector enforcement is '
                                                         'needed after exact reduction; each '
                                                         'electric term has support at most '
                                                         'two plaquette qubits, and each '
                                                         'magnetic term has support one.',
                                   'original_kinematic_dimension': 16777216,
                                   'original_link_dimension': 2,
                                   'physical_basis': '|s>=(product_p B_p^s_p)|+>_X for every '
                                                     'binary plaquette assignment s',
                                   'physical_dimension': 512,
                                   'plaquette_map': 'B_p=Xtilde_p'},
                      'truncation': {'reason': '',
                                     'scheme': 'none',
                                     'settings': {'elimination': 'exact',
                                                  'gauge_link_cutoff': 'none; Z2 links have '
                                                                       'exact dimension '
                                                                       'two'}}}],
 'external_states': {'definitions': {'glueball': 'Quantum-number-sector eigenstate; '
                                                 'level_index=1; quantum_numbers={"Gauss\'s '
                                                 'law": 0}',
                                     'vacuum': 'Ground state / vacuum'},
                     'equivalent_groups': [],
                     'labels': ['glueball', 'vacuum']},
 'model': {'gauge_structure': 'local Z2',
           'name': 'pure Z2 link-gauge theory',
           'spacetime_dimension': '2+1, continuous time'},
 'parameters': [{'domain': {'condition': 'g>0'},
                 'immutable': True,
                 'name': 'bare coupling: g',
                 'required_for_run': True,
                 'role': 'Sets the electric coefficient -g/a and magnetic coefficient -1/(ga).',
                 'selected_value': 1,
                 'source_ref': '/user_input/parameters/bare coupling: g',
                 'symbol': 'g',
                 'type': 'real',
                 'unit': 'dimensionless'},
                {'domain': {'condition': 'a>0'},
                 'immutable': True,
                 'name': 'lattice spacing: a',
                 'required_for_run': True,
                 'role': 'Spatial spacing and coefficient normalization.',
                 'selected_value': 1,
                 'source_ref': '/user_input/parameters/lattice spacing: a',
                 'symbol': 'a',
                 'type': 'real',
                 'unit': 'spatial lattice unit'},
                {'domain': {'source': 'immutable RunSpec value'},
                 'immutable': True,
                 'name': 'spatial_lattice_shape',
                 'required_for_run': True,
                 'role': 'Immutable user input; downstream stages must reference this path.',
                 'selected_value': [4, 4],
                 'source_ref': '/user_input/parameters/spatial_lattice_shape',
                 'symbol': 'spatial_lattice_shape',
                 'type': 'list',
                 'unit': None}],
 'schema_version': '1.1',
 'validation_obligations': [{'description': 'The reduced space is nonempty and represents '
                                            'precisely states satisfying G_v=+1 at every '
                                            'lattice vertex.',
                             'id': 'nonempty_physical_sector',
                             'severity': 'fatal',
                             'stage': 'post_construction'},
                            {'description': 'The physical-sector ground state and zero-based '
                                            'level-1 eigenstate exist and are assigned '
                                            'respectively to vacuum and glueball, without '
                                            'imposing unspecified symmetry eigenvalues.',
                             'id': 'state_levels',
                             'severity': 'fatal',
                             'stage': 'post_construction'},
                            {'description': 'The constructed operators implement the stated '
                                            'X_l and B_p maps, preserve the physical sector, '
                                            'and contain no state-dependent Hamiltonian '
                                            'coefficients.',
                             'id': 'exact_operator_maps',
                             'severity': 'fatal',
                             'stage': 'post_construction'}]}

OBSERVABLE_SPECIFICATION = {'coordinate_convention': {'mode': 'lattice_indices',
                           'spacing_parameter': 'lattice_spacing_a',
                           'temporal_spacing': 'same_as_spatial',
                           'units': 'natural_units_c_1'},
 'expression': 'Hamiltonian',
 'insertions': [{'id': 'Hamiltonian', 'operator': 'H', 'position': 'global'}],
 'matrix_elements': [{'bra': 'glueball',
                      'coefficient': 1.0,
                      'id': 'hadron_term',
                      'ket': 'glueball'},
                     {'bra': 'vacuum',
                      'coefficient': -1.0,
                      'id': 'vacuum_subtraction',
                      'ket': 'vacuum'}],
 'name': 'user_observable',
 'observable_schema_version': '1.0',
 'ordering': 'as_written',
 'requested_components': ['real', 'imag'],
 'sampling': {'mode': 'explicit_points', 'points': [{'sample_id': 'default', 'values': {}}]}}

_INSTANCE_SINGLES = (0, 1, 2, 3, 5, 6, 7, 8)
_INSTANCE_VERTICAL_PAIRS = (
    (0, 3), (1, 4), (2, 5), (3, 6), (4, 7), (5, 8)
)
_INSTANCE_HORIZONTAL_PAIRS = (
    (0, 1), (1, 2), (3, 4), (4, 5), (6, 7), (7, 8)
)


def _pauli(n, letter, qubits):
    chars = ["I"] * n
    for q in qubits:
        chars[n - 1 - q] = letter
    return "".join(chars)


def _instance_entries():
    entries = []
    for prefix, reference in (
        ("gb", "prepare_glueball"),
        ("vac", "prepare_vacuum"),
    ):
        for q in _INSTANCE_SINGLES:
            entries.append({
                "recipe_id": f"{prefix}_z{q}",
                "component": "real",
                "operations": [{"operation": "compose", "reference": reference}],
                "readout_pauli": _pauli(9, "Z", (q,)),
            })
        for q, r in _INSTANCE_VERTICAL_PAIRS + _INSTANCE_HORIZONTAL_PAIRS:
            entries.append({
                "recipe_id": f"{prefix}_e{q}{r}",
                "component": "real",
                "operations": [{"operation": "compose", "reference": reference}],
                "readout_pauli": _pauli(9, "Z", (q, r)),
            })
        for q in range(9):
            entries.append({
                "recipe_id": f"{prefix}_x{q}",
                "component": "real",
                "operations": [{"operation": "compose", "reference": reference}],
                "readout_pauli": _pauli(9, "X", (q,)),
            })
    return entries


OBSERVABLE_CONTRACT = {'adapter_interface': {'builder': 'build_observable_measurements',
                       'builder_arguments': ['state_circuits',
                                             'trotter_steps',
                                             'sample_values'],
                       'current_instance_resources': '29 scalar recipes per state, 58 total; 8 '
                                                     'boundary-single, 12 adjacent-pair, and 9 '
                                                     'X readouts per state',
                       'generation_rule': 'For each valid runtime open rectangular geometry, '
                                          'enumerate nonzero boundary-single terms, horizontal '
                                          'adjacent pairs, vertical adjacent pairs, and all X '
                                          'terms, first for glueball and then for vacuum. Emit '
                                          'exactly one stable ID and one unrotated preparation '
                                          'circuit with its Pauli readout per scalar term, in '
                                          'the same list order. The explicit 58 recipes above '
                                          'are the authoritative 4-by-4 instance.',
                       'per_recipe_resources': 'n=(N_x-1)(N_y-1) logical qubits; zero '
                                               'ancillas; state-label-dependent preparation '
                                               'cost C_U_label and depth D_U_label; zero '
                                               'additional logical two-qubit gates or '
                                               'evolution gates',
                       'reconstructor': 'reconstruct_observable',
                       'reconstructor_inputs': ['mapping from the exact returned '
                                                'circuit_recipe_ids to scalar expectations',
                                                'sample_values']},
 'contract_type': 'observable_measurement',
 'literature_sources': [{'applicability': 'incompatible: its time-evolved mitigation protocol '
                                          'is unnecessary for these diagonal, time-independent '
                                          'Pauli expectations',
                         'locator': 'Section "Real-time Simulations using IBM\'s Digital '
                                    'Quantum Computers", displayed equation eta_O = 1 - '
                                    '<O>_meas/<O>_pred',
                         'source_path': 'arXiv-2401.08044v2/main_v6.tex'}],
 'measurement': {'ancilla_qubits': 0,
                 'circuit_recipe_ids': ['gb_z0',
                                        'gb_z1',
                                        'gb_z2',
                                        'gb_z3',
                                        'gb_z5',
                                        'gb_z6',
                                        'gb_z7',
                                        'gb_z8',
                                        'gb_e03',
                                        'gb_e14',
                                        'gb_e25',
                                        'gb_e36',
                                        'gb_e47',
                                        'gb_e58',
                                        'gb_e01',
                                        'gb_e12',
                                        'gb_e34',
                                        'gb_e45',
                                        'gb_e67',
                                        'gb_e78',
                                        'gb_x0',
                                        'gb_x1',
                                        'gb_x2',
                                        'gb_x3',
                                        'gb_x4',
                                        'gb_x5',
                                        'gb_x6',
                                        'gb_x7',
                                        'gb_x8',
                                        'vac_z0',
                                        'vac_z1',
                                        'vac_z2',
                                        'vac_z3',
                                        'vac_z5',
                                        'vac_z6',
                                        'vac_z7',
                                        'vac_z8',
                                        'vac_e03',
                                        'vac_e14',
                                        'vac_e25',
                                        'vac_e36',
                                        'vac_e47',
                                        'vac_e58',
                                        'vac_e01',
                                        'vac_e12',
                                        'vac_e34',
                                        'vac_e45',
                                        'vac_e67',
                                        'vac_e78',
                                        'vac_x0',
                                        'vac_x1',
                                        'vac_x2',
                                        'vac_x3',
                                        'vac_x4',
                                        'vac_x5',
                                        'vac_x6',
                                        'vac_x7',
                                        'vac_x8'],
                 'circuit_recipes': [{'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIIIIIZ',
                                      'recipe_id': 'gb_z0'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIIIIZI',
                                      'recipe_id': 'gb_z1'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIIIZII',
                                      'recipe_id': 'gb_z2'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIIZIII',
                                      'recipe_id': 'gb_z3'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIZIIIII',
                                      'recipe_id': 'gb_z5'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIZIIIIII',
                                      'recipe_id': 'gb_z6'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IZIIIIIII',
                                      'recipe_id': 'gb_z7'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'ZIIIIIIII',
                                      'recipe_id': 'gb_z8'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIIZIIZ',
                                      'recipe_id': 'gb_e03'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIZIIZI',
                                      'recipe_id': 'gb_e14'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIZIIZII',
                                      'recipe_id': 'gb_e25'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIZIIZIII',
                                      'recipe_id': 'gb_e36'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IZIIZIIII',
                                      'recipe_id': 'gb_e47'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'ZIIZIIIII',
                                      'recipe_id': 'gb_e58'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIIIIZZ',
                                      'recipe_id': 'gb_e01'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIIIZZI',
                                      'recipe_id': 'gb_e12'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIZZIII',
                                      'recipe_id': 'gb_e34'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIZZIIII',
                                      'recipe_id': 'gb_e45'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IZZIIIIII',
                                      'recipe_id': 'gb_e67'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'ZZIIIIIII',
                                      'recipe_id': 'gb_e78'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIIIIIX',
                                      'recipe_id': 'gb_x0'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIIIIXI',
                                      'recipe_id': 'gb_x1'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIIIXII',
                                      'recipe_id': 'gb_x2'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIIXIII',
                                      'recipe_id': 'gb_x3'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIIXIIII',
                                      'recipe_id': 'gb_x4'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIIXIIIII',
                                      'recipe_id': 'gb_x5'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IIXIIIIII',
                                      'recipe_id': 'gb_x6'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'IXIIIIIII',
                                      'recipe_id': 'gb_x7'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_glueball'}],
                                      'readout_pauli': 'XIIIIIIII',
                                      'recipe_id': 'gb_x8'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIIIIIZ',
                                      'recipe_id': 'vac_z0'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIIIIZI',
                                      'recipe_id': 'vac_z1'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIIIZII',
                                      'recipe_id': 'vac_z2'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIIZIII',
                                      'recipe_id': 'vac_z3'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIZIIIII',
                                      'recipe_id': 'vac_z5'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIZIIIIII',
                                      'recipe_id': 'vac_z6'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IZIIIIIII',
                                      'recipe_id': 'vac_z7'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'ZIIIIIIII',
                                      'recipe_id': 'vac_z8'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIIZIIZ',
                                      'recipe_id': 'vac_e03'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIZIIZI',
                                      'recipe_id': 'vac_e14'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIZIIZII',
                                      'recipe_id': 'vac_e25'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIZIIZIII',
                                      'recipe_id': 'vac_e36'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IZIIZIIII',
                                      'recipe_id': 'vac_e47'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'ZIIZIIIII',
                                      'recipe_id': 'vac_e58'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIIIIZZ',
                                      'recipe_id': 'vac_e01'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIIIZZI',
                                      'recipe_id': 'vac_e12'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIZZIII',
                                      'recipe_id': 'vac_e34'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIZZIIII',
                                      'recipe_id': 'vac_e45'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IZZIIIIII',
                                      'recipe_id': 'vac_e67'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'ZZIIIIIII',
                                      'recipe_id': 'vac_e78'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIIIIIX',
                                      'recipe_id': 'vac_x0'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIIIIXI',
                                      'recipe_id': 'vac_x1'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIIIXII',
                                      'recipe_id': 'vac_x2'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIIXIII',
                                      'recipe_id': 'vac_x3'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIIXIIII',
                                      'recipe_id': 'vac_x4'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIIXIIIII',
                                      'recipe_id': 'vac_x5'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IIXIIIIII',
                                      'recipe_id': 'vac_x6'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'IXIIIIIII',
                                      'recipe_id': 'vac_x7'},
                                     {'component': 'real',
                                      'operations': [{'operation': 'compose',
                                                      'reference': 'prepare_vacuum'}],
                                      'readout_pauli': 'XIIIIIIII',
                                      'recipe_id': 'vac_x8'}],
                 'components': ['real', 'imag'],
                 'protocol_id': 'open_z2_direct_diagonal_hamiltonian_paulis_v1'},
 'operator_recipes': [{'id': 'prepare_glueball',
                       'operations': [{'angle': None,
                                       'controls': [],
                                       'gate': 'U_glueball',
                                       'operation': 'apply_supplied_state_interface',
                                       'targets': ['q=0,...,(N_x-1)(N_y-1)-1']}]},
                      {'id': 'prepare_vacuum',
                       'operations': [{'angle': None,
                                       'controls': [],
                                       'gate': 'U_vacuum',
                                       'operation': 'apply_supplied_state_interface',
                                       'targets': ['q=0,...,(N_x-1)(N_y-1)-1']}]},
                      {'id': 'indexed_readout_generation',
                       'operations': [{'angle': None,
                                       'controls': [],
                                       'gate': 'Estimator readout Z_q for each q with b_q>0; '
                                               'b_q is the number of exterior links incident '
                                               'to plaquette q',
                                       'operation': 'indexed_loop',
                                       'targets': ['q(i,j)=i+(N_x-1)j, 0<=i<N_x-1, 0<=j<N_y-1, '
                                                   'b_q>0']},
                                      {'angle': None,
                                       'controls': [],
                                       'gate': 'Estimator readout Z_q Z_r once per interior '
                                               'link shared by adjacent plaquettes q,r',
                                       'operation': 'indexed_loop',
                                       'targets': ['unordered adjacent plaquette pairs {q,r} '
                                                   'in the open (N_x-1)-by-(N_y-1) grid']},
                                      {'angle': None,
                                       'controls': [],
                                       'gate': 'Estimator readout X_q',
                                       'operation': 'indexed_loop',
                                       'targets': ['q=0,...,(N_x-1)(N_y-1)-1']}]}],
 'reconstruction': {'output_components': ['real', 'imag'],
                    'rule': 'For each ID let v[ID] be its Estimator expectation of '
                            'readout_pauli. Return real = sum over the indexed terms below, '
                            'and imag = 0 exactly because both requested matrix elements are '
                            'diagonal expectations of Hermitian H_qc. Generate the same '
                            'indexed ID families and Pauli labels for any valid open '
                            'rectangular N_x,N_y>=2, rather than restricting execution to the '
                            'enumerated 4-by-4 instance. sample_values must equal the '
                            'authoritative empty assignment {}; reject missing, extra, or '
                            'nonempty assignments. g>0, a>0, N_x,N_y and the two state '
                            'interfaces are separate runtime inputs, not sampling variables.',
                    'terms': [{'coefficient': '-(g/a)*b_q',
                               'current_instance_b_q': [2, 1, 2, 1, 1, 2, 1, 2],
                               'current_instance_ids': ['gb_z0',
                                                        'gb_z1',
                                                        'gb_z2',
                                                        'gb_z3',
                                                        'gb_z5',
                                                        'gb_z6',
                                                        'gb_z7',
                                                        'gb_z8'],
                               'recipe_id': 'gb_z{q}, q in {p:b_p>0}'},
                              {'coefficient': '+(g/a)*b_q',
                               'current_instance_b_q': [2, 1, 2, 1, 1, 2, 1, 2],
                               'current_instance_ids': ['vac_z0',
                                                        'vac_z1',
                                                        'vac_z2',
                                                        'vac_z3',
                                                        'vac_z5',
                                                        'vac_z6',
                                                        'vac_z7',
                                                        'vac_z8'],
                               'recipe_id': 'vac_z{q}, q in {p:b_p>0}'},
                              {'coefficient': '-g/a',
                               'current_instance_ids': ['gb_e03',
                                                        'gb_e14',
                                                        'gb_e25',
                                                        'gb_e36',
                                                        'gb_e47',
                                                        'gb_e58',
                                                        'gb_e01',
                                                        'gb_e12',
                                                        'gb_e34',
                                                        'gb_e45',
                                                        'gb_e67',
                                                        'gb_e78'],
                               'recipe_id': 'gb_e{q}{r}, {q,r} in E_adj with q<r'},
                              {'coefficient': '+g/a',
                               'current_instance_ids': ['vac_e03',
                                                        'vac_e14',
                                                        'vac_e25',
                                                        'vac_e36',
                                                        'vac_e47',
                                                        'vac_e58',
                                                        'vac_e01',
                                                        'vac_e12',
                                                        'vac_e34',
                                                        'vac_e45',
                                                        'vac_e67',
                                                        'vac_e78'],
                               'recipe_id': 'vac_e{q}{r}, {q,r} in E_adj with q<r'},
                              {'coefficient': '-1/(g*a)',
                               'current_instance_ids': ['gb_x0',
                                                        'gb_x1',
                                                        'gb_x2',
                                                        'gb_x3',
                                                        'gb_x4',
                                                        'gb_x5',
                                                        'gb_x6',
                                                        'gb_x7',
                                                        'gb_x8'],
                               'recipe_id': 'gb_x{q}, 0<=q<(N_x-1)(N_y-1)'},
                              {'coefficient': '+1/(g*a)',
                               'current_instance_ids': ['vac_x0',
                                                        'vac_x1',
                                                        'vac_x2',
                                                        'vac_x3',
                                                        'vac_x4',
                                                        'vac_x5',
                                                        'vac_x6',
                                                        'vac_x7',
                                                        'vac_x8'],
                               'recipe_id': 'vac_x{q}, 0<=q<(N_x-1)(N_y-1)'}]},
 'schema_version': '1.1',
 'state_labels': ['glueball', 'vacuum'],
 'state_preparation_interface': {'required_operations': ['prepare_glueball', 'prepare_vacuum'],
                                 'treat_as_black_box': True},
 'time_evolution': {'method': 'none: the requested observable is a time-independent diagonal '
                              'Hamiltonian expectation',
                    'recommended_test_steps': [],
                    'required': False,
                    'step_operations': [],
                    'step_symbol': 'N_T unused; accept runtime sentinel trotter_steps=0 and do '
                                   'not use it in recipes',
                    'symmetry_preservation_rule': 'No evolution occurs. Both state interfaces '
                                                  'inhabit the exactly reduced G_v=+1 physical '
                                                  'space; no additional symmetry eigenvalues '
                                                  'are imposed.'}}

# Resolve the displayed reusable definitions and executable instance recipes
# once. Runtime functions use the ordinary constants produced here.
_REFERENCES = {
    entry["id"]: entry for entry in OBSERVABLE_CONTRACT["operator_recipes"]
}
_INSTANCE_RECIPES = {
    entry["recipe_id"]: entry
    for entry in OBSERVABLE_CONTRACT["measurement"]["circuit_recipes"]
}
_INSTANCE_IDS = tuple(
    OBSERVABLE_CONTRACT["measurement"]["circuit_recipe_ids"]
)
if (
    len(_INSTANCE_IDS) != 58
    or len(_INSTANCE_RECIPES) != 58
    or set(_INSTANCE_IDS) != set(_INSTANCE_RECIPES)
):
    raise ValueError("The indexed measurement entries are incomplete")
for _label, _reference, _gate in (
    ("glueball", "prepare_glueball", "U_glueball"),
    ("vacuum", "prepare_vacuum", "U_vacuum"),
):
    _operations = _REFERENCES[_reference]["operations"]
    if (
        len(_operations) != 1
        or _operations[0]["operation"] != "apply_supplied_state_interface"
        or _operations[0]["gate"] != _gate
    ):
        raise ValueError(f"Unsupported state interface: {_label}")
for _entry in _INSTANCE_RECIPES.values():
    _reference = _entry["operations"][0]["reference"]
    if _reference not in ("prepare_glueball", "prepare_vacuum"):
        raise ValueError("Unsupported measurement reference")

_STATE_REFERENCES = (
    ("glueball", "gb", "prepare_glueball"),
    ("vacuum", "vac", "prepare_vacuum"),
)
_SUPPORTED_SAMPLE = {}
_NQUBITS = None
_TERMS = ()
_G = None
_A = None


def _indexed_terms(nx, ny):
    """Return (ID, Pauli, exterior multiplicity, kind, state) in protocol order."""
    width, height = nx - 1, ny - 1
    n = width * height
    terms = []
    for state, prefix, _reference in _STATE_REFERENCES:
        for j in range(height):
            for i in range(width):
                q = i + width * j
                b = (
                    (i == 0) + (i == width - 1)
                    + (j == 0) + (j == height - 1)
                )
                if b:
                    terms.append(
                        (f"{prefix}_z{q}", _pauli(n, "Z", (q,)),
                         b, "electric", state)
                    )
        for j in range(height - 1):
            for i in range(width):
                q = i + width * j
                r = q + width
                terms.append(
                    (f"{prefix}_e{q}{r}", _pauli(n, "Z", (q, r)),
                     1, "electric", state)
                )
        for j in range(height):
            for i in range(width - 1):
                q = i + width * j
                r = q + 1
                terms.append(
                    (f"{prefix}_e{q}{r}", _pauli(n, "Z", (q, r)),
                     1, "electric", state)
                )
        for q in range(n):
            terms.append(
                (f"{prefix}_x{q}", _pauli(n, "X", (q,)),
                 1, "plaquette", state)
            )
    ids = [term[0] for term in terms]
    if len(ids) != len(set(ids)):
        raise ValueError("Indexed geometry produces ambiguous recipe IDs")
    return tuple(terms)


_INSTANCE_TERMS = _indexed_terms(4, 4)
if tuple(term[0] for term in _INSTANCE_TERMS) != _INSTANCE_IDS:
    raise ValueError("Indexed order differs from the authoritative 4-by-4 order")
if any(
    _INSTANCE_RECIPES[term[0]]["readout_pauli"] != term[1]
    for term in _INSTANCE_TERMS
):
    raise ValueError("Indexed Pauli labels differ from the authoritative recipes")


def configure_runtime(parameter_contract, observable_specification):
    """Bind positive g, positive a, and any valid open rectangular geometry."""
    global _G, _A, _NQUBITS, _TERMS

    if not isinstance(parameter_contract, dict):
        raise ValueError("parameter_contract must be a dictionary")
    if parameter_contract.get("model") != PARAMETER_CONTRACT["model"]:
        raise ValueError("Wrong gauge model")
    if parameter_contract.get("external_states", {}).get("labels") != [
        "glueball", "vacuum"
    ]:
        raise ValueError("Wrong external-state labels")
    if (
        parameter_contract["external_states"].get("definitions")
        != PARAMETER_CONTRACT["external_states"]["definitions"]
    ):
        raise ValueError("Wrong vacuum or glueball state definitions")
    discretizations = parameter_contract.get("discretizations")
    if not isinstance(discretizations, list) or len(discretizations) != 2:
        raise ValueError("Expected the open-lattice and exact-reduction settings")
    if (
        discretizations[0].get("scheme")
        != "continuous time, open square spatial lattice"
        or discretizations[0].get("settings", {}).get(
            "spatial_boundary_condition"
        ) != "open in both directions"
        or discretizations[1].get("scheme")
        != "exact Gauss-law reduction to open-boundary Z2 plaquette variables"
    ):
        raise ValueError("Unsupported geometry or gauge reduction")
    if observable_specification != OBSERVABLE_SPECIFICATION:
        raise ValueError("Unsupported observable or sampling specification")

    parameters = parameter_contract.get("parameters")
    if not isinstance(parameters, list) or len(parameters) != 3:
        raise ValueError("Expected precisely g, a, and spatial_lattice_shape")
    by_name = {}
    for entry in parameters:
        if not isinstance(entry, dict) or entry.get("name") in by_name:
            raise ValueError("Invalid or duplicated parameter")
        by_name[entry["name"]] = entry
    if set(by_name) != {
        "bare coupling: g", "lattice spacing: a", "spatial_lattice_shape"
    }:
        raise ValueError("Unsupported parameter names")
    for name, condition in (
        ("bare coupling: g", "g>0"),
        ("lattice spacing: a", "a>0"),
    ):
        if by_name[name].get("domain", {}).get("condition") != condition:
            raise ValueError(f"Unsupported domain for {name}")
    g = by_name["bare coupling: g"].get("selected_value")
    a = by_name["lattice spacing: a"].get("selected_value")
    for name, value in (("g", g), ("a", a)):
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
            or value <= 0
        ):
            raise ValueError(f"{name} must be positive and finite")

    shape = by_name["spatial_lattice_shape"].get("selected_value")
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 2
        or any(isinstance(x, bool) or not isinstance(x, int) or x < 2
               for x in shape)
    ):
        raise ValueError("Spatial shape must contain two vertex counts >= 2")
    nx, ny = shape
    terms = _indexed_terms(nx, ny)
    _G, _A = float(g), float(a)
    _NQUBITS = (nx - 1) * (ny - 1)
    _TERMS = terms


def _check_sample(sample_values):
    if not isinstance(sample_values, dict) or sample_values != _SUPPORTED_SAMPLE:
        raise ValueError("The sole supported sample_values assignment is {}")


def build_observable_measurements(
    state_circuits, trotter_steps, sample_values
):
    _check_sample(sample_values)
    if (
        isinstance(trotter_steps, bool)
        or not isinstance(trotter_steps, int)
        or trotter_steps < 0
    ):
        raise ValueError("trotter_steps must be a nonnegative integer")
    if not isinstance(state_circuits, dict) or set(state_circuits) != {
        "glueball", "vacuum"
    }:
        raise ValueError("Supply both distinct named state circuits")

    for label in ("glueball", "vacuum"):
        circuit = state_circuits[label]
        if not isinstance(circuit, QuantumCircuit):
            raise TypeError(f"{label} preparation must be a QuantumCircuit")
        if circuit.num_qubits != _NQUBITS or circuit.num_clbits != 0:
            raise ValueError(f"{label} preparation has incompatible registers")
        if circuit.parameters:
            raise ValueError(f"{label} preparation must be parameter-bound")
        if any(
            instruction.operation.name in ("measure", "reset", "initialize")
            for instruction in circuit.data
        ):
            raise ValueError(f"{label} preparation must be unitary")

    return [
        {
            "recipe_id": recipe_id,
            "component": "real",
            "circuit": state_circuits[state].copy(),
            "readout_pauli": pauli,
        }
        for recipe_id, pauli, _multiplicity, _kind, state in _TERMS
    ]


def reconstruct_observable(expectations, sample_values):
    _check_sample(sample_values)
    required = {term[0] for term in _TERMS}
    if not isinstance(expectations, dict) or set(expectations) != required:
        raise ValueError("Expectations must have exactly the returned recipe IDs")

    electric = _G / _A
    plaquette = 1.0 / (_G * _A)
    total = 0.0
    for recipe_id, _pauli_label, multiplicity, kind, state in _TERMS:
        value = expectations[recipe_id]
        if (
            isinstance(value, bool)
            or not isinstance(value, Real)
            or not math.isfinite(value)
        ):
            raise ValueError(f"{recipe_id} must have a finite real expectation")
        coefficient = electric if kind == "electric" else plaquette
        sign = -1.0 if state == "glueball" else 1.0
        total += sign * coefficient * multiplicity * value
    return complex(total, 0.0)


configure_runtime(PARAMETER_CONTRACT, OBSERVABLE_SPECIFICATION)
