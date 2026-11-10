#!/usr/bin/env python3
"""Independent exact SciPy reference for the axial-gauge Wilson Schwinger chain.

Supported domain: an odd, centered open chain with 1 <= L <= 5. The upper
limit bounds dense exact diagonalization; no approximation or alternative
method is substituted above it. Fermionic occupations and Gauss-law
elimination are exact. The Q=0 and Q=-1 sectors are both retained.
"""

import argparse
import itertools
import json
import math
import os
import tempfile

import numpy as np
from scipy import linalg, sparse


METHOD = "scipy_exact"
MAX_SITES = 5
TOL = 2e-9

BETA = np.array([[0, 1], [1, 0]], dtype=complex)
ALPHA = np.diag([1, -1]).astype(complex)
GAMMA1 = np.array([[0, -1], [1, 0]], dtype=complex)  # -i sigma_2
PROJECTOR = BETA @ (BETA - GAMMA1)                  # beta gamma^-


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with open(path, "r", encoding="utf-8") as stream:
        return json.load(stream)


def finite_real(value, description):
    require(
        isinstance(value, (int, float)) and not isinstance(value, bool)
        and math.isfinite(value),
        f"{description} must be a finite real number",
    )
    return float(value)


def parameters(contract):
    require(contract.get("model", {}).get("name") == "Schwinger model",
            "Unsupported model")
    require(contract.get("model", {}).get("gauge_structure") == "local U(1)",
            "Unsupported gauge structure")
    entries = {p.get("name"): p for p in contract.get("parameters", [])}
    names = {
        "g": "bare coupling: g",
        "m": "bare mass: m",
        "a": "lattice spacing: a",
        "L": "number of lattice site: L",
        "r": "Wilson coefficient: r",
    }
    result = {}
    for symbol, name in names.items():
        require(name in entries, f"Missing parameter {name}")
        result[symbol] = finite_real(entries[name].get("selected_value"), name)
    require(result["g"] > 0 and result["a"] > 0 and result["r"] > 0,
            "g, a, and r must be positive")
    raw_L = result["L"]
    require(raw_L.is_integer(), "L must be an integer")
    result["L"] = int(raw_L)
    require(1 <= result["L"] <= MAX_SITES and result["L"] % 2 == 1,
            f"This centered-chain exact implementation supports odd L "
            f"between 1 and {MAX_SITES}")
    return result


def state_definitions(contract):
    external = contract.get("external_states", {})
    definitions = external.get("definitions", {})
    labels = external.get("labels", [])
    require(isinstance(labels, list) and labels and len(set(labels)) == len(labels),
            "External-state labels must be a nonempty distinct list")
    require(set(labels) == set(definitions), "State labels and definitions differ")
    result = {}
    for label in labels:
        definition = definitions[label]
        if isinstance(definition, dict):
            level = definition.get("level_index")
            numbers = definition.get("quantum_numbers")
        elif isinstance(definition, str):
            import re
            match = re.search(r"level_index\s*=\s*(\d+)", definition)
            level = int(match.group(1)) if match else None
            match = re.search(r"""["']?charge["']?\s*:\s*(-?\d+)""", definition)
            numbers = {"charge": int(match.group(1))} if match else None
        else:
            raise ValueError(f"Unsupported state definition for {label}")
        require(isinstance(level, int) and not isinstance(level, bool)
                and level >= 0, f"Invalid level_index for {label}")
        require(numbers == {"charge": 0},
                f"Unsupported external-state quantum numbers for {label}")
        result[label] = level
    return result


def samples_from_spec(spec, radius):
    sampling = spec.get("sampling", {})
    explicit = sampling.get("assignments", sampling.get("samples"))
    if explicit is not None:
        require(isinstance(explicit, list), "Sampling assignments must be a list")
        samples = []
        for entry in explicit:
            require(isinstance(entry, dict), "Invalid sampling assignment")
            values = entry.get("values", entry.get("sample_values"))
            samples.append((entry.get("sample_id"), values))
    else:
        require(sampling.get("mode") == "cartesian_product",
                "Unsupported sampling mode")
        variables = sampling.get("variables")
        require(isinstance(variables, dict) and list(variables) == ["z_index"],
                "This operator requires a z_index sampling variable")
        grid = variables["z_index"]
        require(isinstance(grid, list), "z_index grid must be a list")
        samples = [
            (f"sample_{index:04d}", {"z_index": z})
            for index, z in enumerate(grid)
        ]
    maximum = sampling.get("maximum_points", 10000)
    require(isinstance(maximum, int) and len(samples) <= maximum,
            "Sampling exceeds maximum_points")
    ids = []
    for sample_id, values in samples:
        require(isinstance(sample_id, str) and sample_id,
                "Each sample needs a nonempty sample_id")
        require(isinstance(values, dict) and set(values) == {"z_index"},
                "Each sample must assign only z_index")
        z = values["z_index"]
        require(isinstance(z, int) and not isinstance(z, bool)
                and -radius <= z <= radius,
                "z_index must be an integer site index on the centered chain")
        ids.append(sample_id)
    require(len(ids) == len(set(ids)), "Duplicate sample IDs")
    return samples


def coefficient(value):
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        answer = complex(finite_real(value, "matrix-element coefficient"))
    elif isinstance(value, str):
        try:
            answer = complex(value.replace(" ", "").replace("i", "j"))
        except ValueError as exc:
            raise ValueError("Invalid matrix-element coefficient") from exc
    elif isinstance(value, dict) and set(value) == {"real", "imag"}:
        answer = complex(
            finite_real(value["real"], "coefficient real part"),
            finite_real(value["imag"], "coefficient imaginary part"),
        )
    else:
        raise ValueError("Unsupported matrix-element coefficient")
    require(np.isfinite(answer.real) and np.isfinite(answer.imag),
            "Nonfinite matrix-element coefficient")
    return answer


def observable_terms(spec, states):
    source = spec.get("observable", spec)
    require(isinstance(source, dict), "Invalid observable")
    raw = source.get("matrix_elements")
    if raw is None:
        require("phi" in states and "psi" in states,
                "Legacy observable requires phi and psi states")
        return [("phi", "psi", 1.0 + 0j)]
    require(isinstance(raw, list) and raw, "matrix_elements must be nonempty")
    terms = []
    for term in raw:
        require(isinstance(term, dict), "Invalid matrix-element term")
        bra = term.get("bra", term.get("bra_state"))
        ket = term.get("ket", term.get("ket_state"))
        require(bra in states and ket in states,
                "Matrix element references an unknown external state")
        terms.append((bra, ket, coefficient(term.get("coefficient", 1))))
    return terms


def validate_observable(spec):
    convention = spec.get("coordinate_convention", {})
    require(convention.get("mode") == "lattice_indices"
            and convention.get("temporal_spacing") == "same_as_spatial",
            "Unsupported coordinate convention")
    require(spec.get("ordering") == "as_written", "Unsupported operator ordering")
    expression = spec.get("expression", "")
    require(isinstance(expression, str)
            and r"\bar{\psi}" in expression
            and r"\gamma^-" in expression
            and "W(" in expression,
            "Unsupported observable/operator form")
    insertions = {item.get("id"): item for item in spec.get("insertions", [])
                  if isinstance(item, dict)}
    require(set(insertions) == {"bar_psi_zn", "psi_0"},
            "Unsupported operator insertions")
    require(insertions["bar_psi_zn"].get("position")
            == {"t_index": "z_index", "x_index": "z_index"}
            and insertions["psi_0"].get("position")
            == {"t_index": 0, "x_index": 0},
            "Unsupported insertion coordinates")
    transporters = spec.get("gauge_transporters", [])
    require(len(transporters) == 1
            and transporters[0].get("from") == "psi_0"
            and transporters[0].get("to") == "bar_psi_zn"
            and transporters[0].get("path") == "straight lattice path",
            "Unsupported gauge transporter")
    requested = spec.get("requested_components")
    require(isinstance(requested, list)
            and set(requested) == {"real", "imag"},
            "Unsupported requested components")
    require(np.allclose(PROJECTOR, np.eye(2) - ALPHA, atol=1e-14),
            "Inconsistent gamma-minus convention")


def basis_of_number(nmodes, number):
    states = list(
        sum(1 << mode for mode in occupied)
        for occupied in itertools.combinations(range(nmodes), number)
    )
    return states, {bits: index for index, bits in enumerate(states)}


def fermion_sign(bits, mode):
    return -1 if (bits & ((1 << mode) - 1)).bit_count() % 2 else 1


def annihilation(target_index, source_states, mode):
    rows, cols, data = [], [], []
    mask = 1 << mode
    for col, bits in enumerate(source_states):
        if bits & mask:
            rows.append(target_index[bits ^ mask])
            cols.append(col)
            data.append(fermion_sign(bits, mode))
    return sparse.csr_matrix(
        (data, (rows, cols)),
        shape=(len(target_index), len(source_states)),
        dtype=complex,
    )


def one_body_matrix(L, m, a, r):
    h = np.zeros((2 * L, 2 * L), dtype=complex)
    onsite = (m + r / a) * BETA
    forward = (-1j * ALPHA - r * BETA) / (2 * a)
    for site in range(L):
        sl = slice(2 * site, 2 * site + 2)
        h[sl, sl] += onsite
        if site + 1 < L:
            next_sl = slice(2 * (site + 1), 2 * (site + 1) + 2)
            h[sl, next_sl] += forward
            h[next_sl, sl] += forward.conj().T
    require(np.max(np.abs(h - h.conj().T)) < 1e-13,
            "One-body Hamiltonian is not Hermitian")
    return h


def diagonal_fields(states, L, g, a):
    energies = np.empty(len(states), dtype=float)
    potentials = np.empty((L, len(states)), dtype=float)
    for column, bits in enumerate(states):
        numbers = [
            ((bits >> (2 * site)) & 1) + ((bits >> (2 * site + 1)) & 1)
            for site in range(L)
        ]
        charges = np.asarray(numbers, dtype=float) - 1
        total = float(sum(charges))
        flux = np.empty(L + 1)
        flux[0] = -g * total / 2
        prefix = 0.0
        for site, q in enumerate(charges):
            prefix += q
            flux[site + 1] = g * (prefix - total / 2)
            require(abs(flux[site + 1] - flux[site] - g * q) < 1e-12,
                    "Gauss-law violation")
        require(abs(flux[-1] - g * total / 2) < 1e-12,
                "Incorrect right boundary flux")
        energies[column] = a * np.dot(flux[1:-1], flux[1:-1]) / 2
        potential = np.zeros(L)
        for site in range(L - 1):
            potential[site + 1] = potential[site] - a * flux[site + 1]
        potentials[:, column] = potential - potential.mean()
    return energies, potentials


def sector_hamiltonian(states, index, L, h, g, a):
    electric, potentials = diagonal_fields(states, L, g, a)
    rows = list(range(len(states)))
    cols = rows.copy()
    data = [complex(e) for e in electric]
    nonzero = np.argwhere(np.abs(h) > 1e-15)
    for col, bits in enumerate(states):
        for creator, destroyed in nonzero:
            creator = int(creator)
            destroyed = int(destroyed)
            if not (bits & (1 << destroyed)):
                continue
            sign = fermion_sign(bits, destroyed)
            intermediate = bits ^ (1 << destroyed)
            if intermediate & (1 << creator):
                continue
            sign *= fermion_sign(intermediate, creator)
            result = intermediate | (1 << creator)
            require(result in index, "Hamiltonian leaks out of charge sector")
            rows.append(index[result])
            cols.append(col)
            data.append(h[creator, destroyed] * sign)
    H = sparse.coo_matrix(
        (data, (rows, cols)),
        shape=(len(states), len(states)),
        dtype=complex,
    ).tocsr()
    require(sparse.linalg.norm(H - H.getH()) < TOL,
            "Sector Hamiltonian is not Hermitian")
    return H, potentials


def fix_eigenvector_phases(vectors):
    vectors = vectors.copy()
    for column in range(vectors.shape[1]):
        pivot = vectors[np.argmax(np.abs(vectors[:, column])), column]
        vectors[:, column] *= np.conj(pivot) / abs(pivot)
    return vectors


def phi1(u):
    """Integral from 0 to 1 of exp(u*v) dv, for complex arrays.

    scipy.special.exprel does not support complex inputs in all SciPy builds.
    Use the same analytic function with a series near zero to avoid division
    and cancellation there.
    """
    u = np.asarray(u, dtype=complex)
    answer = np.empty_like(u)
    small = np.abs(u) < 0.2
    if np.any(small):
        v = u[small]
        total = np.zeros_like(v)
        term = np.ones_like(v)
        for n in range(30):
            total += term / (n + 1)
            term *= v / (n + 1)
        answer[small] = total
    if np.any(~small):
        v = u[~small]
        answer[~small] = np.expm1(v) / v
    return answer


def phi2(u):
    """Integral from 0 to 1 of v*exp(u*v) dv, for complex arrays."""
    u = np.asarray(u, dtype=complex)
    answer = np.empty_like(u)
    small = np.abs(u) < 0.2
    if np.any(small):
        v = u[small]
        total = np.zeros_like(v)
        term = np.ones_like(v)
        for n in range(30):
            total += term / (n + 2)
            term *= v / (n + 1)
        answer[small] = total
    if np.any(~small):
        v = u[~small]
        answer[~small] = (np.exp(v) - phi1(v)) / v
    return answer


def integrated_temporal_potential(z, a, potentials, eigenvalues, eigenvectors):
    """Analytically integrate the signed, piecewise-linear Heisenberg A0(s,s).

    The returned matrix is in the Q=-1 energy eigenbasis. Each interpolation
    segment integrates both its constant and linear parts exactly.
    """
    dimension = len(eigenvalues)
    result = np.zeros((dimension, dimension), dtype=complex)
    if z == 0:
        return result
    L = potentials.shape[0]
    radius = L // 2
    delta = eigenvalues[:, None] - eigenvalues[None, :]
    direction = 1 if z > 0 else -1
    for offset in range(abs(z)):
        first = direction * offset
        second = direction * (offset + 1)
        low_site, high_site = sorted((first, second))
        low = low_site * a
        length = (high_site - low_site) * a
        left = eigenvectors.conj().T @ (
            potentials[low_site + radius, :, None] * eigenvectors
        )
        right = eigenvectors.conj().T @ (
            potentials[high_site + radius, :, None] * eigenvectors
        )
        u = 1j * delta * length
        result += direction * np.exp(1j * delta * low) * length * (
            left * phi1(u) + (right - left) * phi2(u)
        )
    require(np.linalg.norm(result - result.conj().T) < TOL,
            "Integrated temporal potential is not Hermitian")
    return (result + result.conj().T) / 2


def atomic_json(path, payload):
    directory = os.path.abspath(os.path.dirname(path) or ".")
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory,
            prefix=".scipy_exact_", suffix=".json", delete=False,
        ) as stream:
            temporary = stream.name
            json.dump(payload, stream, allow_nan=False, separators=(",", ":"))
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if temporary is not None and os.path.exists(temporary):
            os.unlink(temporary)


def run(contract, spec):
    p = parameters(contract)
    validate_observable(spec)
    levels = state_definitions(contract)
    terms = observable_terms(spec, levels)
    L, a, g = p["L"], p["a"], p["g"]
    sampling = samples_from_spec(spec, L // 2)

    neutral, neutral_index = basis_of_number(2 * L, L)
    charged, charged_index = basis_of_number(2 * L, L - 1)
    require(neutral and charged, "A required physical charge sector is empty")
    h = one_body_matrix(L, p["m"], a, p["r"])
    H0, _ = sector_hamiltonian(neutral, neutral_index, L, h, g, a)
    Hm, potentials = sector_hamiltonian(
        charged, charged_index, L, h, g, a
    )

    e0, v0 = linalg.eigh(H0.toarray(), check_finite=True)
    em, vm = linalg.eigh(Hm.toarray(), check_finite=True)
    v0 = fix_eigenvector_phases(v0)
    vm = fix_eigenvector_phases(vm)

    for label, level in levels.items():
        require(level < len(e0), f"State {label} level_index is out of range")
        left_gap = abs(e0[level] - e0[level - 1]) if level else float("inf")
        right_gap = (
            abs(e0[level + 1] - e0[level])
            if level + 1 < len(e0) else float("inf")
        )
        require(min(left_gap, right_gap) > 1e-9,
                f"State {label} is degenerate: its vector is not uniquely defined")

    state_results = {}
    residuals = []
    for label, level in levels.items():
        vector = v0[:, level]
        energy = float(np.real(np.vdot(vector, H0 @ vector)))
        residual = H0 @ vector - energy * vector
        variance = max(0.0, float(np.real(np.vdot(residual, residual))))
        residuals.append(float(np.linalg.norm(residual)))
        state_results[label] = {
            "energy": energy,
            "energy_variance": variance,
        }

    # Annihilation reaches Q=-1; its adjoint returns from Q=-1 to Q=0.
    annihilators = {
        (site, spin): annihilation(
            charged_index, neutral, 2 * site + spin
        )
        for site in range(L) for spin in range(2)
    }
    radius = L // 2
    results = []
    max_integral_defect = 0.0
    max_wilson_defect = 0.0
    for sample_id, values in sampling:
        z = values["z_index"]
        t = a * z
        integrated = integrated_temporal_potential(
            z, a, potentials, em, vm
        )
        max_integral_defect = max(
            max_integral_defect,
            float(np.linalg.norm(integrated - integrated.conj().T)),
        )
        if z == 0:
            wilson_energy_basis = np.eye(len(em), dtype=complex)
        else:
            line_eigenvalues, line_eigenvectors = linalg.eigh(integrated)
            wilson_energy_basis = (
                line_eigenvectors
                @ np.diag(np.exp(-1j * g * line_eigenvalues))
                @ line_eigenvectors.conj().T
            )
        max_wilson_defect = max(
            max_wilson_defect,
            float(np.linalg.norm(
                wilson_energy_basis.conj().T @ wilson_energy_basis
                - np.eye(len(em))
            )),
        )

        combined = 0j
        for bra, ket, weight in terms:
            ket_vector = v0[:, levels[ket]]
            bra_vector = v0[:, levels[bra]]
            element = 0j
            for spin_out in range(2):
                for spin_in in range(2):
                    spin_weight = PROJECTOR[spin_out, spin_in]
                    if abs(spin_weight) < 1e-14:
                        continue
                    intermediate = annihilators[(radius, spin_in)] @ ket_vector
                    energy_amplitudes = vm.conj().T @ intermediate
                    energy_amplitudes = wilson_energy_basis @ energy_amplitudes
                    energy_amplitudes *= np.exp(-1j * em * t)
                    evolved = vm @ energy_amplitudes
                    returned = (
                        annihilators[(z + radius, spin_out)].getH()
                        @ evolved
                    )
                    element += (
                        spin_weight
                        * np.exp(1j * e0[levels[bra]] * t)
                        * np.vdot(bra_vector, returned)
                    )
            combined += weight * element / a

        require(np.isfinite(combined.real) and np.isfinite(combined.imag),
                "Nonfinite observable")
        roundoff = float(
            5e-11 * max(1.0, abs(combined))
            + 10 * max(residuals, default=0.0)
        )
        results.append({
            "sample_id": sample_id,
            "sample_values": values.copy(),
            "observable_real": float(combined.real),
            "observable_imag": float(combined.imag),
            "uncertainty_real": roundoff,
            "uncertainty_imag": roundoff,
        })

    max_residual = max(residuals, default=0.0)
    passed = (
        max_residual < TOL
        and max_integral_defect < TOL
        and max_wilson_defect < TOL
    )
    require("phi" in state_results, "Ground state label phi is required")
    return {
        "reference_schema_version": "1.0",
        "method": METHOD,
        "ground_state_energy": state_results["phi"]["energy"],
        "energy_variance": state_results["phi"]["energy_variance"],
        "state_results": state_results,
        "observable_samples": results,
        "convergence": {
            "passed": passed,
            "details": {
                "neutral_sector_dimension": len(neutral),
                "charged_intermediate_sector_dimension": len(charged),
                "maximum_state_residual": max_residual,
                "maximum_integrated_potential_hermiticity_defect":
                    max_integral_defect,
                "maximum_temporal_wilson_unitarity_defect":
                    max_wilson_defect,
                "temporal_line_integration":
                    "analytic signed piecewise-linear spectral integration",
                "lightcone_gamma_minus": "gamma^0 - gamma^1",
                "lightcone_normalization": 1.0,
            },
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--parameter-contract", required=True)
    parser.add_argument("--observable-spec", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run(
        read_json(args.parameter_contract),
        read_json(args.observable_spec),
    )
    atomic_json(args.output, result)


if __name__ == "__main__":
    main()
