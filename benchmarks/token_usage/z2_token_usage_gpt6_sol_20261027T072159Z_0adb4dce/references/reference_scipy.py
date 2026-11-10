#!/usr/bin/env python3
"""Independent SciPy reference for the open-boundary pure Z2 gauge theory.

The exact Gauss-law reduction uses one binary variable per plaquette. The
supported exact-diagonalization domain is at most 12 plaquette qubits.
"""

import argparse
import json
import math
import os
import re
import tempfile

import numpy as np
from scipy import linalg
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import eigsh


METHOD = "scipy_exact"
MAX_PLAQUETTES = 12
RESIDUAL_REL_TOL = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_json(path):
    with open(path, "r", encoding="utf-8") as stream:
        value = json.load(stream)
    require(isinstance(value, dict), f"{path}: expected a JSON object")
    return value


def finite_positive(value, name):
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value)
        and value > 0,
        f"{name} must be a finite positive number",
    )
    return float(value)


def parameter_values(contract):
    require(
        contract.get("model", {}).get("gauge_structure") == "local Z2"
        and contract.get("model", {}).get("name") == "pure Z2 link-gauge theory",
        "Unsupported model",
    )
    parameters = contract.get("parameters")
    require(isinstance(parameters, list), "Missing parameter list")
    by_name = {}
    for entry in parameters:
        require(isinstance(entry, dict) and isinstance(entry.get("name"), str),
                "Invalid parameter entry")
        require(entry["name"] not in by_name, "Duplicate parameter")
        by_name[entry["name"]] = entry["selected_value"]

    g = finite_positive(by_name.get("bare coupling: g"), "bare coupling: g")
    a = finite_positive(by_name.get("lattice spacing: a"), "lattice spacing: a")
    shape = by_name.get("spatial_lattice_shape")
    require(
        isinstance(shape, list)
        and len(shape) == 2
        and all(type(x) is int and x >= 2 for x in shape)
        and shape[0] == shape[1],
        "Only open square spatial_lattice_shape=[L,L], L>=2, is supported",
    )
    side = shape[0]

    discretizations = contract.get("discretizations")
    require(isinstance(discretizations, list), "Missing discretizations")
    spacetime = next(
        (d for d in discretizations
         if d.get("sector") == "spacetime"), None
    )
    gauge = next(
        (d for d in discretizations if d.get("sector") == "gauge"), None
    )
    require(spacetime is not None and gauge is not None,
            "Expected spacetime and exact gauge-reduction discretizations")
    require(
        spacetime.get("scheme") == "continuous time, open square spatial lattice"
        and gauge.get("scheme")
        == "exact Gauss-law reduction to open-boundary Z2 plaquette variables",
        "Unsupported discretization or gauge treatment",
    )
    settings = spacetime.get("settings", {})
    require(
        settings.get("spatial_boundary_condition") == "open in both directions",
        "Only open spatial boundaries are supported",
    )
    require(
        gauge.get("truncation", {}).get("scheme") == "none"
        and spacetime.get("truncation", {}).get("scheme") == "none",
        "A truncated theory is unsupported",
    )
    # Geometry settings may be generated for a different L. When present,
    # they must describe the current selected shape, not stale geometry.
    expected = {
        "shape_vertices": [side, side],
        "vertex_count": side * side,
        "link_count": 2 * side * (side - 1),
        "plaquette_count": (side - 1) ** 2,
        "independent_gauss_constraint_count": side * side - 1,
    }
    for key, correct in expected.items():
        if key in settings:
            require(settings[key] == correct,
                    f"spacetime.settings.{key} contradicts selected shape")
    gauge_settings = gauge.get("settings", {})
    for key, correct in {
        "effective_qubit_count": (side - 1) ** 2,
        "physical_dimension": 2 ** ((side - 1) ** 2),
    }.items():
        if key in gauge_settings:
            require(gauge_settings[key] == correct,
                    f"gauge.settings.{key} contradicts selected shape")
    return g, a, side


def physical_geometry(side):
    """Return link-to-plaquette incidence for the exact reduced basis."""
    plaquettes = [(i, j) for j in range(side - 1)
                  for i in range(side - 1)]
    index = {point: k for k, point in enumerate(plaquettes)}
    links = (
        [("h", i, j) for j in range(side) for i in range(side - 1)]
        + [("v", i, j) for j in range(side - 1) for i in range(side)]
    )
    boundaries = {}
    for (i, j), k in index.items():
        for link in (
            ("h", i, j), ("v", i + 1, j),
            ("h", i, j + 1), ("v", i, j)
        ):
            boundaries.setdefault(link, []).append(k)

    require(set(boundaries) == set(links), "Incomplete open-link incidence")
    masks = []
    for link in links:
        attached = boundaries[link]
        require(len(attached) in (1, 2), "Invalid plaquette-link incidence")
        masks.append(sum(1 << p for p in attached))

    # Every reduced basis vector has G_v=+1: each plaquette boundary
    # intersects the links incident on any vertex an even number of times.
    for i in range(side):
        for j in range(side):
            incident = [
                link for link in links
                if ((link[0] == "h" and
                     ((link[1], link[2]) == (i, j)
                      or (link[1] + 1, link[2]) == (i, j)))
                    or (link[0] == "v" and
                        ((link[1], link[2]) == (i, j)
                         or (link[1], link[2] + 1) == (i, j))))
            ]
            parity_mask = 0
            for link in incident:
                parity_mask ^= masks[links.index(link)]
            require(parity_mask == 0, "Gauss law fails in reduced basis")

    # Distinct plaquette boundaries must be linearly independent over F2.
    pivots = {}
    for p in range(len(plaquettes)):
        vector = sum(
            1 << k for k, mask in enumerate(masks) if (mask >> p) & 1
        )
        while vector:
            pivot = vector.bit_length() - 1
            if pivot not in pivots:
                pivots[pivot] = vector
                break
            vector ^= pivots[pivot]
        require(vector != 0, "Physical plaquette basis is not independent")
    require(len(pivots) == len(plaquettes),
            "Physical sector is empty or incomplete")
    return masks, len(plaquettes)


def construct_hamiltonian(g, a, masks, plaquette_count):
    """Unshifted H=-(g/a) sum_l Z_A(l) -(1/(ga)) sum_p X_p."""
    dimension = 1 << plaquette_count
    require(dimension > 0, "Empty physical Hilbert space")
    electric = -g / a
    magnetic = -1.0 / (g * a)
    require(math.isfinite(electric) and math.isfinite(magnetic),
            "Nonfinite Hamiltonian coefficient")

    diagonal = np.empty(dimension, dtype=np.float64)
    for s in range(dimension):
        diagonal[s] = electric * sum(
            1 - 2 * ((s & mask).bit_count() & 1) for mask in masks
        )

    columns = np.tile(np.arange(dimension, dtype=np.int64),
                      plaquette_count)
    rows = np.concatenate([
        np.arange(dimension, dtype=np.int64) ^ (1 << p)
        for p in range(plaquette_count)
    ])
    off_diagonal = coo_matrix(
        (np.full(len(rows), magnetic), (rows, columns)),
        shape=(dimension, dimension),
    ).tocsr()
    hamiltonian = (
        diags(diagonal, format="csr") + off_diagonal
    ).tocsr()
    require(
        hamiltonian.shape == (dimension, dimension)
        and np.all(np.isfinite(hamiltonian.data))
        and (hamiltonian - hamiltonian.T).nnz == 0,
        "Hamiltonian does not preserve a finite Hermitian physical space",
    )
    return hamiltonian


def target_levels(contract):
    external = contract.get("external_states", {})
    definitions = external.get("definitions")
    labels = external.get("labels")
    require(isinstance(definitions, dict) and isinstance(labels, list)
            and labels and len(set(labels)) == len(labels),
            "Invalid external-state definitions or labels")
    require(not external.get("equivalent_groups"),
            "Equivalent-state groups are unsupported for these independent states")

    levels = {}
    for label in labels:
        require(label in definitions, f"Missing definition for {label}")
        definition = definitions[label]
        if isinstance(definition, str):
            if definition == "Ground state / vacuum":
                level = 0
            else:
                match = re.fullmatch(
                    r"Quantum-number-sector eigenstate;\s*"
                    r"level_index=(\d+);\s*quantum_numbers="
                    r'\{"Gauss\'s law":\s*0\}',
                    definition,
                )
                require(match is not None,
                        f"Unsupported state definition for {label}")
                level = int(match.group(1))
        else:
            raise ValueError(f"Unsupported state definition for {label}")
        levels[label] = level

    require(
        "vacuum" in levels and levels["vacuum"] == 0
        and "glueball" in levels and levels["glueball"] == 1,
        "Expected independent physical vacuum and level-index-1 glueball",
    )
    require(set(levels) == {"vacuum", "glueball"},
            "Unsupported additional external state")
    return levels


def diagonalize(h, highest_level):
    dimension = h.shape[0]
    require(highest_level < dimension, "Requested state level does not exist")
    if dimension <= 5:
        eigenvalues, eigenvectors = linalg.eigh(h.toarray())
    else:
        count = min(dimension - 1, max(4, highest_level + 2))
        eigenvalues, eigenvectors = eigsh(
            h, k=count, which="SA", tol=2e-13,
            maxiter=max(10000, 30 * dimension),
        )
        order = np.argsort(eigenvalues)
        eigenvalues, eigenvectors = eigenvalues[order], eigenvectors[:, order]
    require(np.all(np.isfinite(eigenvalues))
            and np.all(np.isfinite(eigenvectors)),
            "Eigensolver produced nonfinite results")

    # A deterministic sign convention makes independent state vectors
    # reproducible where their eigenspaces are nondegenerate.
    for k in range(eigenvectors.shape[1]):
        vector = eigenvectors[:, k]
        if vector[np.argmax(np.abs(vector))] < 0:
            eigenvectors[:, k] *= -1
    return eigenvectors


def validate_observable(spec, levels):
    require(spec.get("expression") == "Hamiltonian",
            "Only the Hamiltonian observable is supported")
    insertions = spec.get("insertions")
    require(
        isinstance(insertions, list) and len(insertions) == 1
        and insertions[0].get("operator") == "H"
        and insertions[0].get("position") == "global",
        "Expected one global Hamiltonian insertion",
    )
    components = spec.get("requested_components")
    require(isinstance(components, list)
            and components
            and set(components) <= {"real", "imag"},
            "Unsupported observable component")
    require(spec.get("ordering") == "as_written",
            "Unsupported observable ordering")

    terms = spec.get("matrix_elements")
    if terms is None:
        require(
            isinstance(spec.get("phi"), str)
            and isinstance(spec.get("psi"), str),
            "Legacy matrix element requires phi and psi state labels",
        )
        terms = [{"bra": spec["phi"], "ket": spec["psi"],
                  "coefficient": 1.0}]
    require(isinstance(terms, list) and terms,
            "Expected a nonempty matrix-element list")

    validated = []
    for term in terms:
        require(isinstance(term, dict), "Invalid matrix-element term")
        bra, ket = term.get("bra"), term.get("ket")
        require(bra in levels and ket in levels,
                "Matrix element names an undefined physical state")
        coefficient = term.get("coefficient", 1.0)
        require(
            isinstance(coefficient, (int, float))
            and not isinstance(coefficient, bool)
            and math.isfinite(coefficient),
            "Matrix-element coefficient must be finite and real",
        )
        validated.append((bra, ket, float(coefficient)))

    sampling = spec.get("sampling", {})
    require(sampling.get("mode") == "explicit_points",
            "Only explicit sampling points are supported")
    points = sampling.get("points")
    require(isinstance(points, list) and points,
            "Expected nonempty sampling points")
    seen = set()
    for point in points:
        require(isinstance(point, dict)
                and isinstance(point.get("sample_id"), str)
                and point["sample_id"] not in seen
                and isinstance(point.get("values"), dict),
                "Invalid or duplicate sampling point")
        seen.add(point["sample_id"])
    return validated, points


def finite_float(value, description):
    result = float(value)
    require(math.isfinite(result), f"Nonfinite {description}")
    return result


def calculate(contract, spec):
    g, a, side = parameter_values(contract)
    levels = target_levels(contract)
    terms, points = validate_observable(spec, levels)
    masks, plaquette_count = physical_geometry(side)
    require(
        plaquette_count <= MAX_PLAQUETTES,
        f"Exact diagonalization supports at most {MAX_PLAQUETTES} "
        "plaquette qubits",
    )
    h = construct_hamiltonian(g, a, masks, plaquette_count)
    vectors = diagonalize(h, max(levels.values()))
    norm_bound = len(masks) * abs(g / a) + plaquette_count / (g * a)
    require(math.isfinite(norm_bound), "Nonfinite Hamiltonian norm bound")

    state_results = {}
    state_vectors = {}
    residuals = {}
    for label, level in levels.items():
        vector = vectors[:, level]
        hv = h @ vector
        energy = finite_float(np.vdot(vector, hv).real, label + " energy")
        residual = hv - energy * vector
        residual_norm = finite_float(np.linalg.norm(residual),
                                     label + " residual")
        variance = finite_float(residual_norm ** 2,
                                label + " energy variance")
        require(variance >= 0, "Negative energy variance")
        state_vectors[label] = vector
        state_results[label] = {
            "energy": energy, "energy_variance": variance
        }
        residuals[label] = residual_norm

    maximum_residual = max(residuals.values())
    scale = max(1.0, norm_bound)
    passed = maximum_residual <= RESIDUAL_REL_TOL * scale
    require(passed, "Eigensolver residual exceeds convergence tolerance")

    observable = 0j
    uncertainty = 0.0
    epsilon = np.finfo(np.float64).eps
    for bra, ket, coefficient in terms:
        vector_bra = state_vectors[bra]
        vector_ket = state_vectors[ket]
        element = np.vdot(vector_bra, h @ vector_ket)
        observable += coefficient * element
        uncertainty += abs(coefficient) * (
            residuals[bra] + residuals[ket] + 32 * epsilon * scale
        )

    real = finite_float(observable.real, "observable real part")
    imag = finite_float(observable.imag, "observable imaginary part")
    uncertainty = finite_float(uncertainty, "roundoff uncertainty")
    require(uncertainty >= 0, "Negative uncertainty")

    return {
        "reference_schema_version": "1.0",
        "method": METHOD,
        "ground_state_energy": state_results["vacuum"]["energy"],
        "energy_variance": state_results["vacuum"]["energy_variance"],
        "state_results": state_results,
        "observable_samples": [
            {
                "sample_id": point["sample_id"],
                "sample_values": point["values"],
                "observable_real": real,
                "observable_imag": imag,
                "uncertainty_real": uncertainty,
                "uncertainty_imag": uncertainty,
            }
            for point in points
        ],
        "convergence": {
            "passed": passed,
            "details": {
                "physical_dimension": h.shape[0],
                "plaquette_count": plaquette_count,
                "maximum_eigenpair_residual": maximum_residual,
                "residual_tolerance": RESIDUAL_REL_TOL * scale,
                "uncertainties_are_numerical_only": True,
            },
        },
    }


def atomic_write(path, result):
    destination = os.path.abspath(path)
    directory = os.path.dirname(destination)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory,
            prefix=".scipy_exact_", suffix=".json", delete=False
        ) as stream:
            temporary = stream.name
            json.dump(result, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, destination)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parameter-contract", required=True)
    parser.add_argument("--observable-spec", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = calculate(
        load_json(args.parameter_contract),
        load_json(args.observable_spec),
    )
    atomic_write(args.output, result)


if __name__ == "__main__":
    main()
