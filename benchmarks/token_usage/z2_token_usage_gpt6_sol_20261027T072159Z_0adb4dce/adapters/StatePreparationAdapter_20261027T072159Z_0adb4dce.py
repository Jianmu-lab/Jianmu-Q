import json
from numbers import Integral

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import ParameterVector
from qiskit.quantum_info import SparsePauliOp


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

STATE_PREPARATION_CONTRACT = {'adapter_interface': {'builder': 'build_state_preparation',
                       'returns': ['QuantumCircuit', 'ordered_parameters'],
                       'supports_controlled': True,
                       'supports_inverse': True,
                       'unitary': True},
 'ansatz': {'current_instance_resource_counts_per_independent_unitary_layer': {'CX': 8,
                                                                               'RY': 9,
                                                                               'glueball_reference_count_using_shared_parameters': 2,
                                                                               'independent_parameters': 9,
                                                                               'maximum_control_arity': 1,
                                                                               'vacuum_reference_count_using_independent_parameters': 1},
            'depth_extension_rule': 'Append one entire ordered layer after the existing '
                                    'layers, with new independent parameters. The shorter '
                                    'circuit is an exact gate prefix, but setting the appended '
                                    'RY angles to zero does not remove its fixed CNOTs.',
            'depth_symbol': 'D_ans',
            'family_id': 'proposed_open_z2_plaquette_real_ry_cnot_spanning_tree',
            'layer_operations': [{'angle': 'theta_label[d,q], where label is glueball or '
                                           'vacuum; Qiskit RY(theta)=exp(-i theta Y/2)',
                                  'controls': [],
                                  'gate': 'RY',
                                  'index_ranges': {'order': 'first within layer d; increasing '
                                                            'q',
                                                   'q': '0 <= q < (N_x-1)(N_y-1)'},
                                  'operation': 'indexed_loop',
                                  'targets': ['q']},
                                 {'angle': None,
                                  'controls': ['q(i,j)'],
                                  'gate': 'CX',
                                  'index_ranges': {'i': '0 <= i < N_x-2',
                                                   'j': '0 <= j < N_y-1',
                                                   'order': 'second within layer d; j '
                                                            'outermost increasing, i innermost '
                                                            'increasing'},
                                  'operation': 'indexed_loop',
                                  'targets': ['q(i+1,j)']},
                                 {'angle': None,
                                  'controls': ['q(c,j)'],
                                  'gate': 'CX',
                                  'index_ranges': {'c': 'floor((N_x-2)/2)',
                                                   'j': '0 <= j < N_y-2',
                                                   'order': 'third within layer d; increasing '
                                                            'j'},
                                  'operation': 'indexed_loop',
                                  'targets': ['q(c,j+1)']}],
            'nested_by_depth': True,
            'parameter_order_rule': 'Maintain independent arrays theta_glueball[d,q] and '
                                    'theta_vacuum[d,q], with d=0,...,D_ans-1 outermost and '
                                    'q=0,...,(N_x-1)(N_y-1)-1 innermost. Both glueball SSVQE '
                                    'references use exactly the same theta_glueball array, '
                                    'gate order, and unitary. The vacuum uses only '
                                    "theta_vacuum. RY(theta)=exp(-i theta Y/2) in Qiskit's "
                                    'angle convention.',
            'physical_sector': {'preserved_exactly': True,
                                'required': True,
                                'rule': 'The exact reduced plaquette register is the complete '
                                        '2^n-dimensional G_v=+1 physical space, with every '
                                        'mapped vertex generator G_v=I. Every stated reference '
                                        'and every ordered gate layer therefore commutes with '
                                        'every G_v and remains physical for all parameter '
                                        'values.'},
            'recommended_test_depths': [1, 2, 3, 4],
            'reference_state_rule': 'Qubit q(i,j)=i+(N_x-1)j stores plaquette p_(i,j). '
                                    'Basis-state strings here list bits in increasing q order, '
                                    'unlike highest-index-left Pauli labels. The independently '
                                    'optimized vacuum starts at all zeros. The glueball '
                                    'level-1 reference starts at X on q(0,0) applied to all '
                                    'zeros; its internal SSVQE level-0 auxiliary starts at all '
                                    'zeros. These references are orthogonal, each is followed '
                                    'by the same glueball unitary, and the auxiliary is not an '
                                    'additional external state. For the authoritative '
                                    'N_x=N_y=4 instance, there are nine qubits.',
            'reference_states': {'glueball': {'basis_state': '100000000 in increasing q order, '
                                                             'equivalently X on q(0,0) applied '
                                                             'to 000000000',
                                              'internal_ssvqe_auxiliary_references': [{'basis_state': '000000000 '
                                                                                                      'in '
                                                                                                      'increasing '
                                                                                                      'q '
                                                                                                      'order',
                                                                                       'level_index': 0,
                                                                                       'operations': [],
                                                                                       'shared_layer_parameter_array': 'theta_glueball'}],
                                              'level_index': 1,
                                              'operations': [{'angle': None,
                                                              'controls': [],
                                                              'gate': 'X',
                                                              'operation': 'gate',
                                                              'targets': ['q(0,0)=0']}],
                                              'shared_layer_parameter_array': 'theta_glueball'},
                                 'vacuum': {'basis_state': '000000000 in increasing q order',
                                            'operations': [],
                                            'shared_layer_parameter_array': 'theta_vacuum'}},
            'symmetry_preservation': [{'conserved_quantity_id': 'local_gauge_invariance',
                                       'gate_level_reason': 'For every mapped vertex G_v=I on '
                                                            'all plaquette qubits, so every '
                                                            'reference and each gate of the '
                                                            'complete ordered layer commutes '
                                                            'with G_v. The entire '
                                                            '512-dimensional current-instance '
                                                            'sector remains accessible in '
                                                            'principle; Gauss preservation '
                                                            'removes no plaquette-bit '
                                                            'configurations.',
                                       'preserved_exactly': True,
                                       'state_labels': ['glueball', 'vacuum'],
                                       'strategy': 'exact_circuit',
                                       'target_eigenvalues': {'glueball': '+1 at every vertex',
                                                              'vacuum': '+1 at every vertex'}},
                                      {'conserved_quantity_id': 'electric_Z2_one_form',
                                       'gate_level_reason': 'No nontrivial one-form eigenvalue '
                                                            'is requested; RY rotations need '
                                                            'not commute with a nonidentity Z '
                                                            'string. Identity-valued '
                                                            'contractible curves impose no '
                                                            'additional circuit constraint.',
                                       'preserved_exactly': False,
                                       'state_labels': ['glueball', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'glueball': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'continuous_time_translations',
                                       'gate_level_reason': 'This is the Hamiltonian-generated '
                                                            'continuous-time family, not '
                                                            'spatial translation; trial states '
                                                            'at finite parameters are not '
                                                            'asserted to be Hamiltonian '
                                                            'eigenstates.',
                                       'preserved_exactly': False,
                                       'state_labels': ['glueball', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'glueball': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'time_reversal',
                                       'gate_level_reason': 'RY and CX are real and give real '
                                                            'amplitudes from the stated '
                                                            'references, but no antiunitary '
                                                            'target eigenvalue is imposed as a '
                                                            'requested sector constraint.',
                                       'preserved_exactly': False,
                                       'state_labels': ['glueball', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'glueball': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'spatial_reflection',
                                       'gate_level_reason': 'The chosen ordered spanning-tree '
                                                            'layer is not asserted to commute '
                                                            'with square reflections, and no '
                                                            'reflection eigenvalue is '
                                                            'specified.',
                                       'preserved_exactly': False,
                                       'state_labels': ['glueball', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'glueball': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'combined_PT',
                                       'gate_level_reason': 'Real gates alone do not make the '
                                                            'nonsymmetric ordered tree commute '
                                                            'with the reflection permutation; '
                                                            'no combined-PT eigenvalue is '
                                                            'specified.',
                                       'preserved_exactly': False,
                                       'state_labels': ['glueball', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'glueball': 'unspecified',
                                                              'vacuum': 'unspecified'}},
                                      {'conserved_quantity_id': 'quarter_turn_rotations',
                                       'gate_level_reason': 'The ordered tree does not '
                                                            'generally commute with '
                                                            'quarter-turn permutations, and no '
                                                            'rotation eigenvalue is requested.',
                                       'preserved_exactly': False,
                                       'state_labels': ['glueball', 'vacuum'],
                                       'strategy': 'diagnostic_only',
                                       'target_eigenvalues': {'glueball': 'unspecified',
                                                              'vacuum': 'unspecified'}}]},
 'contract_type': 'state_preparation',
 'literature_sources': [{'applicability': 'incompatible: fermionic particle and spin occupancy '
                                          'restrictions are not symmetries of the pure Z2 '
                                          'plaquette-bit Hamiltonian',
                         'locator': 'Spin Symmetries subsection, A-gate construction',
                         'source_path': 'arXiv-1904.10910v3.tar/main2.tex'},
                        {'applicability': 'incompatible: periodic-momentum, gauge-dressed '
                                          'fermion-antifermion ansatz requires matter and '
                                          'periodic boundaries',
                         'locator': 'Ansatz for interacting wave-packet creation operator, '
                                    'Eqs. (ansatz1) and (B-def)',
                         'source_path': 'arXiv-2402.00840v3/arxiv_v3_published.tex'},
                        {'applicability': 'incompatible as a direct pool: fermionic '
                                          'Schwinger-chain operators and discretization do not '
                                          'specify generators for the exact two-dimensional '
                                          'pure-Z2 plaquette mapping',
                         'locator': 'Optimizing Trotterized Circuits for State Preparation, '
                                    'discussion of SC-ADAPT operator implementations',
                         'source_path': 'arXiv-2308.04481v3/Schwinger-v5.tex'}],
 'schema_version': '1.1',
 'state_labels': ['glueball', 'vacuum']}


# Agent 3's expanded 4-by-4 instance is a construction check, not the
# Hamiltonian generator. Its order retains separate terms from distinct links.
_CURRENT_INSTANCE_LABELS = (
    "IIIIIIIIZ", "IIIIIIIZI", "IIIIIIZII",
    "IIIIIZIIZ", "IIIIZIIZI", "IIIZIIZII",
    "IIZIIZIII", "IZIIZIIII", "ZIIZIIIII",
    "IIZIIIIII", "IZIIIIIII", "ZIIIIIIII",
    "IIIIIIIIZ", "IIIIIIIZZ", "IIIIIIZZI",
    "IIIIIIZII", "IIIIIZIII", "IIIIZZIII",
    "IIIZZIIII", "IIIZIIIII", "IIZIIIIII",
    "IZZIIIIII", "ZZIIIIIII", "ZIIIIIIII",
    "IIIIIIIIX", "IIIIIIIXI", "IIIIIIXII",
    "IIIIIXIII", "IIIIXIIII", "IIIXIIIII",
    "IIXIIIIII", "IXIIIIIII", "XIIIIIIII",
)

_NX = None
_NY = None
_NQ = None
_HAMILTONIAN_TERMS = None


def configure_runtime(parameter_contract):
    """Bind the indexed open-boundary construction to current run parameters."""
    global _NX, _NY, _NQ, _HAMILTONIAN_TERMS

    values = {
        entry["name"]: entry["selected_value"]
        for entry in parameter_contract["parameters"]
    }
    g = float(values["bare coupling: g"])
    a = float(values["lattice spacing: a"])
    shape = values["spatial_lattice_shape"]
    if (
        not isinstance(shape, (list, tuple))
        or len(shape) != 2
        or any(isinstance(v, (bool, np.bool_)) or not isinstance(v, Integral)
               for v in shape)
    ):
        raise ValueError("spatial_lattice_shape must contain two integer vertex counts")
    nx, ny = map(int, shape)
    if nx < 2 or ny < 2:
        raise ValueError("The indexed open-plaquette mapping requires N_x,N_y >= 2")
    if not np.isfinite(g) or not np.isfinite(a) or g <= 0 or a <= 0:
        raise ValueError("The selected g and a must be finite and positive")

    nq = (nx - 1) * (ny - 1)

    def q(i, j):
        return i + (nx - 1) * j

    def label(pauli, support):
        chars = ["I"] * nq
        for index in support:
            chars[nq - 1 - index] = pauli
        return "".join(chars)

    # Evaluate Agent 3's two parameter-dependent coefficients at this binding.
    electric_coefficient = -g / a
    plaquette_coefficient = -1 / (g * a)
    terms = []

    # h_(i,j), with j outermost and i innermost.
    for j in range(ny):
        for i in range(nx - 1):
            support = []
            if j < ny - 1:
                support.append(q(i, j))
            if j > 0:
                support.append(q(i, j - 1))
            terms.append((label("Z", support), electric_coefficient))

    # v_(i,j), with j outermost and i innermost.
    for j in range(ny - 1):
        for i in range(nx):
            support = []
            if i < nx - 1:
                support.append(q(i, j))
            if i > 0:
                support.append(q(i - 1, j))
            terms.append((label("Z", support), electric_coefficient))

    # p_(i,j), with j outermost and i innermost.
    for j in range(ny - 1):
        for i in range(nx - 1):
            terms.append((label("X", (q(i, j),)), plaquette_coefficient))

    if (nx, ny) == (4, 4):
        if tuple(pauli for pauli, _ in terms) != _CURRENT_INSTANCE_LABELS:
            raise ValueError("Indexed construction disagrees with Agent 3's expanded terms")

    _NX, _NY, _NQ = nx, ny, nq
    _HAMILTONIAN_TERMS = tuple(terms)


def build_hamiltonian():
    return SparsePauliOp.from_list(_HAMILTONIAN_TERMS)


def physical_basis_indices(state_label=None):
    if state_label is not None and state_label not in ("glueball", "vacuum"):
        raise ValueError("Unknown external state label")
    # Every computational-basis vector is in every mapped G_v=+1 sector.
    return np.arange(1 << _NQ, dtype=np.int64)


def build_state_preparation(state_label, depth, reference_level=None):
    if state_label not in ("glueball", "vacuum"):
        raise ValueError("Unknown external state label")
    if isinstance(depth, (bool, np.bool_)) or not isinstance(depth, Integral) or depth < 1:
        raise ValueError("depth must be a positive integer")

    if state_label == "vacuum":
        if reference_level is not None:
            raise ValueError("The unrestricted vacuum has no reference_level")
        level = 0
    else:
        if reference_level is None:
            level = 1
        elif (
            isinstance(reference_level, (bool, np.bool_))
            or not isinstance(reference_level, Integral)
            or reference_level not in (0, 1)
        ):
            raise ValueError("glueball reference_level must be 0 or 1")
        else:
            level = int(reference_level)

    depth = int(depth)
    circuit = QuantumCircuit(_NQ)
    if state_label == "glueball" and level == 1:
        circuit.x(0)

    # Flatten theta_label[d,q] in the specified d-outermost, q-innermost order.
    ordered_parameters = ParameterVector(f"theta_{state_label}", depth * _NQ)
    c = (_NX - 2) // 2
    for d in range(depth):
        for q in range(_NQ):
            circuit.ry(ordered_parameters[d * _NQ + q], q)
        for j in range(_NY - 1):
            for i in range(_NX - 2):
                circuit.cx(i + (_NX - 1) * j, i + 1 + (_NX - 1) * j)
        for j in range(_NY - 2):
            circuit.cx(c + (_NX - 1) * j, c + (_NX - 1) * (j + 1))

    return circuit, list(ordered_parameters)


configure_runtime(PARAMETER_CONTRACT)
