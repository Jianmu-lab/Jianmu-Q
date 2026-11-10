#!/usr/bin/env python3
"""Independent SciPy exact reference for the open-chain two-component NJL model.

Supported numerical domain: odd L from 1 through 5. Odd L keeps an integer
site at the origin and a reflection-symmetric centered open chain. The upper
limit bounds the dense exact diagonalizations used within charge sectors.
"""

import argparse
import itertools
import json
import math
import os
import re
import tempfile

import numpy as np
from scipy import linalg
from scipy import sparse


MAX_L = 5
TOL = 1e-9


def require(condition, message):
    if not condition:
        raise ValueError(message)


def finite_real(value, name):
    require(
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(value),
        f"{name} must be a finite real number",
    )
    return float(value)


def load_json(path):
    with open(path, "r", encoding="utf-8") as handle:
        result = json.load(handle)
    require(isinstance(result, dict), f"{path}: expected a JSON object")
    return result


def parameter_values(contract):
    model = contract.get("model", {})
    require(
        model.get("name") == "one flavor NJL model in 1+1-dimensional spacetime"
        and model.get("gauge_structure") == "none",
        "Unsupported model or gauge structure",
    )
    entries = contract.get("parameters")
    require(isinstance(entries, list), "Missing parameter list")
    by_name = {}
    for entry in entries:
        name = entry.get("name")
        require(name not in by_name, f"Duplicate parameter: {name}")
        by_name[name] = entry.get("selected_value")

    g = finite_real(by_name.get("bare coupling: g"), "g")
    m = finite_real(by_name.get("bare quark mass: m"), "m")
    a = finite_real(by_name.get("lattice spacing: a"), "a")
    r = finite_real(by_name.get("Wilson parameter: r"), "r")
    L = by_name.get("number of lattice site: L")
    require(a > 0, "Lattice spacing must be positive")
    require(
        isinstance(L, int) and not isinstance(L, bool)
        and 1 <= L <= MAX_L and L % 2 == 1,
        f"Supported centered-chain domain is odd integer 1 <= L <= {MAX_L}",
    )
    return g, m, a, r, L


def validate_states(contract):
    states = contract.get("external_states", {})
    definitions = states.get("definitions", {})
    labels = states.get("labels")
    require(isinstance(labels, list) and len(labels) == len(set(labels)),
            "Invalid external-state labels")
    require(set(labels) == {"hadron", "vacuum"},
            "Unsupported external-state definitions")
    require(not states.get("equivalent_groups"),
            "Equivalent-state groups are unsupported for these distinct states")
    hadron = definitions.get("hadron")
    vacuum = definitions.get("vacuum")
    require(
        isinstance(hadron, str)
        and re.search(r"level_index\s*=\s*1\b", hadron)
        and re.search(r"""["']charge["']\s*:\s*0\b""", hadron)
        and isinstance(vacuum, str)
        and vacuum.strip() == "Ground state / vacuum",
        "Expected a zero-based level-1 Q=0 hadron and unrestricted ground-state vacuum",
    )
    return labels


def sampling_assignments(spec, sites):
    sampling = spec.get("sampling", {})
    require(sampling.get("mode") == "cartesian_product",
            "Only Cartesian-product sampling is supported")
    variables = sampling.get("variables")
    require(isinstance(variables, dict) and list(variables) == ["z_index"],
            "This observable requires a z_index sampling variable")
    grid = variables["z_index"]
    require(isinstance(grid, list), "z_index grid must be a list")
    limit = sampling.get("maximum_points", 10000)
    require(isinstance(limit, int) and not isinstance(limit, bool) and limit >= 0,
            "Invalid maximum_points")
    require(len(grid) <= limit, "Sampling exceeds maximum_points")
    assignments = []
    for (z,) in itertools.product(grid):
        require(isinstance(z, int) and not isinstance(z, bool) and z in sites,
                f"Observable insertion z_index={z!r} is outside the open chain")
        assignments.append({"z_index": z})
    return assignments


def validate_observable(spec):
    require(spec.get("name") == "user_observable", "Unsupported observable")
    expression = spec.get("expression")
    require(
        expression == r"\bar{\psi}(z n) \gamma^- \psi(0), n^mu=(1,1), gamma^- = gamma^0 - gamma^1",
        "Unsupported operator or gamma-minus convention",
    )
    require(spec.get("ordering") == "as_written", "Unsupported operator ordering")
    require(spec.get("requested_components") == ["real", "imag"],
            "Expected independently requested real and imaginary components")
    insertions = spec.get("insertions")
    require(
        isinstance(insertions, list)
        and len(insertions) == 2
        and insertions[0].get("id") == "bar_psi_zn"
        and insertions[0].get("operator") == r"\bar{\psi}"
        and insertions[0].get("position") == {
            "t_index": "z_index", "x_index": "z_index"
        }
        and insertions[1].get("id") == "psi_0"
        and insertions[1].get("operator") == r"\psi"
        and insertions[1].get("position") == {"t_index": 0, "x_index": 0},
        "Unsupported insertion positions or order",
    )
    terms = spec.get("matrix_elements")
    require(isinstance(terms, list) and terms,
            "Explicit matrix_elements are required for this observable")
    checked = []
    for term in terms:
        bra, ket = term.get("bra"), term.get("ket")
        require(bra in ("hadron", "vacuum") and ket in ("hadron", "vacuum"),
                "Unknown matrix-element state")
        coefficient = finite_real(term.get("coefficient"), "matrix-element coefficient")
        checked.append((bra, ket, coefficient))
    return checked


def sector_bases(L):
    modes = 2 * L
    return {
        particles: [
            bits for bits in range(1 << modes)
            if bits.bit_count() == particles
        ]
        for particles in range(modes + 1)
    }


def annihilation(bits, mode):
    if not (bits & (1 << mode)):
        return None
    sign = -1 if ((bits & ((1 << mode) - 1)).bit_count() % 2) else 1
    return bits ^ (1 << mode), sign


def creation(bits, mode):
    if bits & (1 << mode):
        return None
    sign = -1 if ((bits & ((1 << mode) - 1)).bit_count() % 2) else 1
    return bits | (1 << mode), sign


def build_hamiltonian(basis, sites, m, g, a, r):
    """Construct H directly from c†c hops and the finite-CAR B_j squared."""
    L = len(sites)
    index = {bits: col for col, bits in enumerate(basis)}
    rows, cols, data = [], [], []

    def add_hop(p, q, coefficient):
        for col, bits in enumerate(basis):
            removed = annihilation(bits, q)
            if removed is None:
                continue
            middle, sign1 = removed
            inserted = creation(middle, p)
            if inserted is None:
                continue
            target, sign2 = inserted
            row = index.get(target)
            require(row is not None, "Hamiltonian does not preserve charge")
            rows.append(row)
            cols.append(col)
            data.append(coefficient * sign1 * sign2)

    diagonal = np.zeros(len(basis), dtype=np.complex128)
    for site_number in range(L):
        p0, p1 = 2 * site_number, 2 * site_number + 1
        for col, bits in enumerate(basis):
            n0 = (bits >> p0) & 1
            n1 = (bits >> p1) & 1
            diagonal[col] -= (g / a) * (n0 + n1 - 2 * n0 * n1)
        add_hop(p0, p1, m + r / a)
        add_hop(p1, p0, m + r / a)

    for site_number in range(L - 1):
        for spin in (0, 1):
            left = 2 * site_number + spin
            right = 2 * (site_number + 1) + spin
            kinetic = -1j * (1 if spin == 0 else -1) / (2 * a)
            add_hop(left, right, kinetic)
            add_hop(right, left, kinetic.conjugate())

            crossed_right = 2 * (site_number + 1) + (1 - spin)
            add_hop(left, crossed_right, -r / (2 * a))
            add_hop(crossed_right, left, -r / (2 * a))

    result = sparse.coo_matrix(
        (data, (rows, cols)), shape=(len(basis), len(basis)),
        dtype=np.complex128,
    ).tocsr()
    result += sparse.diags(diagonal, format="csr")
    require(
        sparse.linalg.norm(result - result.getH()) < TOL,
        "Constructed Hamiltonian is not Hermitian",
    )
    return result


def annihilation_matrix(source, target, mode):
    index = {bits: row for row, bits in enumerate(target)}
    rows, cols, data = [], [], []
    for col, bits in enumerate(source):
        removed = annihilation(bits, mode)
        if removed is not None:
            new_bits, sign = removed
            require(new_bits in index, "Intermediate charge sector is incomplete")
            rows.append(index[new_bits])
            cols.append(col)
            data.append(sign)
    return sparse.csr_matrix(
        (data, (rows, cols)), shape=(len(target), len(source)),
        dtype=np.complex128,
    )


def diagonalize(H):
    values, vectors = linalg.eigh(H.toarray(), check_finite=True)
    require(np.all(np.isfinite(values)), "Nonfinite Hamiltonian eigenvalue")
    return values, vectors


def energy_variance(H, vector, energy):
    residual = H @ vector - energy * vector
    return float(max(0.0, np.vdot(residual, residual).real))


def isolated(values, position, name):
    scale = max(1.0, abs(float(values[position])))
    threshold = TOL * scale
    if position:
        require(values[position] - values[position - 1] > threshold,
                f"Degenerate {name}: state identity is unresolved")
    if position + 1 < len(values):
        require(values[position + 1] - values[position] > threshold,
                f"Degenerate {name}: state identity is unresolved")


def reference(contract, spec):
    g, m, a, r, L = parameter_values(contract)
    labels = validate_states(contract)
    terms = validate_observable(spec)
    sites = tuple(range(-(L // 2), L // 2 + 1))
    samples = sampling_assignments(spec, sites)

    bases = sector_bases(L)
    require(len(bases[L]) > 1, "Q=0 sector has no level-1 eigenstate")
    hamiltonians = {
        particles: build_hamiltonian(basis, sites, m, g, a, r)
        for particles, basis in bases.items()
    }

    # The full fermionic Hilbert space is the direct sum of these sectors.
    require(sum(map(len, bases.values())) == 1 << (2 * L),
            "Physical fermionic basis is incomplete")
    spectra = {particles: diagonalize(H)
               for particles, H in hamiltonians.items()}

    vacuum_energy = min(float(values[0]) for values, _ in spectra.values())
    winners = [
        particles for particles, (values, _) in spectra.items()
        if abs(float(values[0]) - vacuum_energy)
        <= TOL * max(1.0, abs(vacuum_energy))
    ]
    require(len(winners) == 1,
            "Unrestricted vacuum is degenerate across charge sectors")
    vacuum_particles = winners[0]
    isolated(spectra[vacuum_particles][0], 0, "vacuum")
    isolated(spectra[L][0], 1, "Q=0 level-1 hadron")

    states = {
        "hadron": (L, 1),
        "vacuum": (vacuum_particles, 0),
    }
    for label in states:
        particles, position = states[label]
        require(particles >= 1,
                f"{label} cannot support the ordered annihilation insertion")

    state_results = {}
    for label in labels:
        particles, position = states[label]
        energies, vectors = spectra[particles]
        energy = float(energies[position])
        variance = energy_variance(
            hamiltonians[particles], vectors[:, position], energy
        )
        require(variance <= TOL, f"{label} eigenstate residual is too large")
        state_results[label] = {
            "energy": energy,
            "energy_variance": variance,
        }

    origin_mode = 2 * sites.index(0) + 1
    annihilators = {}

    def get_annihilator(particles, mode):
        key = (particles, mode)
        if key not in annihilators:
            annihilators[key] = annihilation_matrix(
                bases[particles], bases[particles - 1], mode
            )
        return annihilators[key]

    def matrix_element(bra_label, ket_label, z):
        bra_particles, bra_position = states[bra_label]
        ket_particles, ket_position = states[ket_label]
        if bra_particles != ket_particles:
            return 0j

        particles = ket_particles
        intermediate = particles - 1
        bra_energies, bra_vectors = spectra[bra_particles]
        ket_vectors = spectra[ket_particles][1]
        middle_energies, middle_vectors = spectra[intermediate]
        t = z * a
        annihilated = get_annihilator(
            particles, origin_mode
        ) @ ket_vectors[:, ket_position]
        amplitudes = middle_vectors.conj().T @ annihilated
        evolved = middle_vectors @ (
            np.exp(-1j * middle_energies * t) * amplitudes
        )
        z_mode = 2 * sites.index(z) + 1
        left = get_annihilator(
            bra_particles, z_mode
        ) @ bra_vectors[:, bra_position]
        return (
            (2.0 / a)
            * np.exp(1j * bra_energies[bra_position] * t)
            * np.vdot(left, evolved)
        )

    output_samples = []
    for number, assignment in enumerate(samples):
        z = assignment["z_index"]
        contributions = [
            coefficient * matrix_element(bra, ket, z)
            for bra, ket, coefficient in terms
        ]
        value = sum(contributions, 0j)
        require(np.isfinite(value.real) and np.isfinite(value.imag),
                "Nonfinite observable value")
        roundoff = 5e-12 * (1.0 + sum(abs(x) for x in contributions))
        output_samples.append({
            "sample_id": f"sample_{number:04d}",
            "sample_values": dict(assignment),
            "observable_real": float(value.real),
            "observable_imag": float(value.imag),
            "uncertainty_real": float(roundoff),
            "uncertainty_imag": float(roundoff),
        })

    return {
        "reference_schema_version": "1.0",
        "method": "scipy_exact",
        "ground_state_energy": vacuum_energy,
        "energy_variance": state_results["vacuum"]["energy_variance"],
        "state_results": state_results,
        "observable_samples": output_samples,
        "convergence": {
            "passed": True,
            "details": {
                "basis": "full finite fermionic Fock space, diagonalized by charge sector",
                "time_evolution": "spectral exact-Hamiltonian evolution",
                "boundary": "centered open chain; no wrap-around hopping",
                "maximum_state_energy_variance": max(
                    result["energy_variance"]
                    for result in state_results.values()
                ),
                "lightcone_convention": "gamma^- = gamma^0 - gamma^1; normalization 1",
            },
        },
    }


def atomic_json_write(path, result):
    destination = os.path.abspath(path)
    directory = os.path.dirname(destination)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=directory,
            prefix=".scipy_exact_", suffix=".json", delete=False
        ) as handle:
            temporary = handle.name
            json.dump(result, handle, allow_nan=False, separators=(",", ":"))
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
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
    result = reference(
        load_json(args.parameter_contract),
        load_json(args.observable_spec),
    )
    atomic_json_write(args.output, result)


if __name__ == "__main__":
    main()
