"""Batch structural preflight; existing scientific validators remain authoritative."""
from parameter_contract import ParameterContractError


class BatchValidationError(ParameterContractError):
    def __init__(self, findings, candidate=None):
        self.findings = findings
        self.candidate = candidate
        super().__init__("Contract validation found {} issue(s):\n{}".format(
            len(findings), "\n".join("- " + f["message"] for f in findings)))


def error_findings(error):
    return getattr(error, "findings", None) or [{"severity": "fatal", "message": str(error)}]


def contract_findings(contract, kind, expected_parameter_contract=None, expected_observable_specification=None):
    """Inspect independent fields and every list entry without repairing physics.

    A malformed parent blocks only its descendants, not unrelated sections.
    This preflight collects interface errors, not proof of scientific correctness.
    """
    findings = []
    def check(ok, path, requirement):
        if not ok:
            findings.append({"severity": "fatal", "object": path,
                             "message": path + " " + requirement})
        return ok
    def obj(value, path):
        return check(isinstance(value, dict), path, "must be an object.")
    def text(value, path):
        return check(isinstance(value, str) and bool(value.strip()), path, "must be nonempty text.")
    def boolean(value, path):
        return check(isinstance(value, bool), path, "must be boolean.")
    def sequence(value, path, nonempty=False):
        return check(isinstance(value, list) and (bool(value) or not nonempty), path,
                     "must be a {}list.".format("nonempty " if nonempty else ""))
    def strings(value, path, nonempty=True):
        if sequence(value, path, nonempty):
            for i, item in enumerate(value):
                text(item, f"{path}[{i}]")
    def fields(value, path, schema):
        if obj(value, path):
            for key, test in schema.items():
                test(value.get(key), f"{path}.{key}" if path else key)
    def definitions(value, path):
        if sequence(value, path, True):
            for i, item in enumerate(value):
                fields(item, f"{path}[{i}]", dict.fromkeys(("id", "kind", "canonical_expression"), text))
    def integer(value, path):
        return check(isinstance(value, int) and not isinstance(value, bool) and value >= 0,
                     path, "must be a nonnegative integer.")
    if not obj(contract, "contract"):
        return findings
    if kind in ("continuum_theory", "parameter_contract"):
        fields(contract.get("model"), "model", {"name": text, "gauge_structure": text})
    if kind in ("continuum_theory", "lattice_discretization"):
        definitions(contract.get("definitions"), "definitions")
    if kind == "parameter_contract":
        if sequence(contract.get("parameters"), "parameters"):
            for i, item in enumerate(contract["parameters"]):
                path = f"parameters[{i}]"
                fields(item, path, {"name": text, "type": text, "required_for_run": boolean})
                if isinstance(item, dict):
                    check("selected_value" in item, path + ".selected_value", "must be explicitly present.")
        for name in ("constraints", "validation_obligations"):
            items = contract.get(name)
            if sequence(items, name):
                for i, item in enumerate(items):
                    fields(item, f"{name}[{i}]", {"id": text})
        items = contract.get("discretizations")
        if items is not None and sequence(items, "discretizations", True):
            for i, item in enumerate(items):
                fields(item, f"discretizations[{i}]", {"sector": text, "scheme": text, "settings": obj})
    if kind == "lattice_discretization":
        fields(contract.get("lattice"), "lattice", {"geometry": text, "spatial_boundary_condition": text})
        items = contract.get("field_encodings")
        if sequence(items, "field_encodings", True):
            for i, item in enumerate(items):
                if obj(item, f"field_encodings[{i}]"):
                    for key in ("sector", "scheme", "degrees_of_freedom", "truncation"):
                        check(key in item, f"field_encodings[{i}].{key}", "must be present.")
    if kind == "qubit_mapping":
        qubits = contract.get("qubits")
        fields(qubits, "qubits", {"count": integer, "ordering": strings})
        count = qubits.get("count") if isinstance(qubits, dict) else None
        hamiltonian = contract.get("hamiltonian")
        if obj(hamiltonian, "hamiltonian") and sequence(hamiltonian.get("terms"), "hamiltonian.terms", True):
            for i, term in enumerate(hamiltonian["terms"]):
                path = f"hamiltonian.terms[{i}]"
                if obj(term, path):
                    coefficient = term.get("coefficient")
                    check((isinstance(coefficient, (int, float)) and not isinstance(coefficient, bool))
                          or (isinstance(coefficient, str) and bool(coefficient.strip())),
                          path + ".coefficient", "must be numeric or symbolic text.")
                    pauli = term.get("pauli")
                    check(isinstance(pauli, str) and len(pauli) == count and set(pauli) <= set("IXYZ"),
                          path + ".pauli", f"must contain exactly {count} I/X/Y/Z characters; got {pauli!r}.")
        fields(contract.get("observable"), "observable", {"representation": text, "terms": lambda v,p: sequence(v,p,True)})
        fields(contract.get("physical_sector"), "physical_sector", {"required": boolean, "basis_rule": text, "validation_tests": sequence})
    if kind in ("state_preparation", "observable_measurement"):
        strings(contract.get("state_labels"), "state_labels")
    if kind == "state_preparation":
        ansatz = contract.get("ansatz")
        fields(ansatz, "ansatz", {**dict.fromkeys(("family_id", "depth_symbol", "depth_extension_rule", "parameter_order_rule", "reference_state_rule"), text), "nested_by_depth": boolean})
        if isinstance(ansatz, dict):
            fields(ansatz.get("physical_sector"), "ansatz.physical_sector", {"required": boolean, "preserved_exactly": boolean, "rule": text})
        fields(contract.get("adapter_interface"), "adapter_interface", dict.fromkeys(("unitary", "supports_inverse", "supports_controlled"), boolean))
    if kind == "observable_measurement":
        fields(contract.get("state_preparation_interface"), "state_preparation_interface", {"treat_as_black_box": boolean, "required_operations": strings})
        measurement = contract.get("measurement")
        fields(measurement, "measurement", {"protocol_id": text, "components": strings,
               "ancilla_qubits": integer, "circuit_recipe_ids": strings})
        evolution = contract.get("time_evolution")
        fields(evolution, "time_evolution", {"required": boolean})
        fields(contract.get("reconstruction"), "reconstruction", {"rule": text, "output_components": sequence})
        if isinstance(evolution, dict) and evolution.get("required") is True:
            text(evolution.get("method"), "time_evolution.method")
            steps = evolution.get("recommended_test_steps")
            if sequence(steps, "time_evolution.recommended_test_steps", True):
                for i, step in enumerate(steps):
                    check(isinstance(step, int) and not isinstance(step, bool) and step > 0,
                          f"time_evolution.recommended_test_steps[{i}]", "must be a positive integer.")
        if contract.get("schema_version") == "1.1":
            operators = contract.get("operator_recipes")
            if sequence(operators, "operator_recipes", True):
                for i, item in enumerate(operators):
                    fields(item, f"operator_recipes[{i}]", {"id": text, "operations": sequence})
            if isinstance(measurement, dict):
                recipes = measurement.get("circuit_recipes")
                if sequence(recipes, "measurement.circuit_recipes"):
                    for i, item in enumerate(recipes):
                        fields(item, f"measurement.circuit_recipes[{i}]", {"recipe_id": text, "component": text, "operations": sequence})
    # Cross-field and collection rules are checked independently as well, so a
    # valid shape cannot hide several duplicate IDs or inconsistent interfaces.
    def unique(values, path):
        if isinstance(values, list):
            check(len(values) == len({repr(v) for v in values}), path, "must contain unique entries.")
    def positive_schedule(values, path):
        if sequence(values, path, True):
            valid = all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in values)
            check(valid, path, "must contain positive integers.")
            if valid:
                check(values == sorted(set(values)), path, "must be increasing and unique.")
    def entries(value):
        return [(i, v) for i, v in enumerate(value) if isinstance(v, dict)] if isinstance(value, list) else []
    if kind == "parameter_contract":
        text(contract.get("schema_version"), "schema_version")
    else:
        check(contract.get("contract_type") == kind, "contract_type", f"must be {kind}.")
        versions = ("1.0", "1.1") if kind in ("state_preparation", "observable_measurement") else ("1.0",)
        check(contract.get("schema_version") in versions, "schema_version", f"must be one of {versions}.")
    definitions_list = contract.get("definitions")
    if kind in ("continuum_theory", "lattice_discretization") and isinstance(definitions_list, list):
        unique([item.get("id") for _, item in entries(definitions_list)], "definitions.id")
        required = {"hamiltonian", "observable"} if kind == "continuum_theory" else {"lattice_hamiltonian", "lattice_observable"}
        kinds = [v.get("kind") for _, v in entries(definitions_list)]
        check(all(k in kinds for k in required), "definitions.kind", f"must include {sorted(required)}.")
        for i, item in entries(definitions_list):
            if "dependencies" in item:
                dependencies = item["dependencies"]
                check(isinstance(dependencies, list) and all(isinstance(v, str) for v in dependencies),
                      f"definitions[{i}].dependencies", "must be a string list.")
    states = contract.get("external_states")
    if kind == "continuum_theory" or (kind == "parameter_contract" and states is not None):
        if obj(states, "external_states"):
            labels = states.get("labels")
            strings(labels, "external_states.labels")
            unique(labels, "external_states.labels")
            state_defs = states.get("definitions")
            if obj(state_defs, "external_states.definitions") and isinstance(labels, list) and all(isinstance(v, str) for v in labels):
                check(set(state_defs) == set(labels), "external_states.definitions", "must define every state label exactly once.")
                for label, value in state_defs.items():
                    text(value, f"external_states.definitions.{label}")
            groups = states.get("equivalent_groups")
            if sequence(groups, "external_states.equivalent_groups"):
                grouped = []
                for i, group in enumerate(groups):
                    path = f"external_states.equivalent_groups[{i}]"
                    if sequence(group, path):
                        check(len(group) >= 2, path, "must contain at least two state labels.")
                        unique(group, path)
                        if isinstance(labels, list):
                            check(all(v in labels for v in group), path, "must reference existing state labels.")
                        grouped.extend(group)
                unique(grouped, "external_states.equivalent_groups")
    if kind == "parameter_contract":
        unique([v.get("name") for _, v in entries(contract.get("parameters"))], "parameters.name")
        for name in ("constraints", "validation_obligations"):
            values = contract.get(name)
            unique([v.get("id") for _, v in entries(values)], name + ".id")
            for i, item in entries(values):
                path = f"{name}[{i}]"
                check(item.get("severity") in ("fatal", "warning"), path + ".severity", "must be fatal or warning.")
                if name == "constraints":
                    text(item.get("requirement"), path + ".requirement")
                    sequence(item.get("parameters"), path + ".parameters")
                else:
                    text(item.get("description"), path + ".description")
                    check(item.get("stage") in ("pre_simulation", "post_construction"), path + ".stage", "must be pre_simulation or post_construction.")
        components = contract.get("discretizations")
        if contract.get("schema_version") == "1.1" and components is None:
            sequence(components, "discretizations", True)
        for i, item in entries(components):
            path = f"discretizations[{i}]"
            sequence(item.get("parameter_references"), path + ".parameter_references")
            gauge = isinstance(item.get("sector"), str) and item["sector"].strip().lower() == "gauge"
            if gauge:
                check(isinstance(item.get("settings"), dict) and bool(item["settings"]), path + ".settings", "must describe the gauge representation and boundaries.")
            truncation = item.get("truncation")
            if gauge or truncation is not None:
                fields(truncation, path + ".truncation", {"scheme": text, "settings": obj})
    if kind == "qubit_mapping":
        qubits = contract.get("qubits")
        if isinstance(qubits, dict):
            count = qubits.get("count")
            check(isinstance(count, int) and not isinstance(count, bool) and count > 0, "qubits.count", "must be a positive integer.")
            ordering = qubits.get("ordering")
            if isinstance(ordering, list):
                unique(ordering, "qubits.ordering")
                check(len(ordering) == count, "qubits.ordering", "must name every qubit exactly once.")
            check(qubits.get("pauli_label_order") == "qiskit_little_endian", "qubits.pauli_label_order", "must be qiskit_little_endian.")
        hamiltonian = contract.get("hamiltonian")
        if isinstance(hamiltonian, dict):
            check(hamiltonian.get("representation") == "pauli_sum", "hamiltonian.representation", "must be pauli_sum.")
        sector = contract.get("physical_sector")
        if isinstance(sector, dict):
            tests = sector.get("validation_tests")
            if isinstance(tests, list):
                for i, item in enumerate(tests):
                    fields(item, f"physical_sector.validation_tests[{i}]", {"id": text, "rule": text})
            if isinstance(expected_parameter_contract, dict):
                from parameter_contract import requires_physical_sector
                check(sector.get("required") == requires_physical_sector(expected_parameter_contract), "physical_sector.required", "must match the requested state sector.")
        sequence(contract.get("circuit_definitions", []), "circuit_definitions")
    if kind in ("state_preparation", "observable_measurement"):
        labels = contract.get("state_labels")
        unique(labels, "state_labels")
        if isinstance(expected_parameter_contract, dict):
            check(labels == expected_parameter_contract.get("external_states", {}).get("labels"), "state_labels", "must preserve the parameter-contract order.")
    if kind == "state_preparation":
        ansatz = contract.get("ansatz")
        if isinstance(ansatz, dict):
            positive_schedule(ansatz.get("recommended_test_depths"), "ansatz.recommended_test_depths")
            if contract.get("schema_version") == "1.1":
                references = ansatz.get("reference_states")
                if obj(references, "ansatz.reference_states"):
                    if isinstance(labels, list) and all(isinstance(v, str) for v in labels):
                        check(set(references) == set(labels), "ansatz.reference_states", "must define every state label.")
                    for label, recipe in references.items():
                        fields(recipe, f"ansatz.reference_states.{label}", {"basis_state": text, "operations": sequence})
                operations = ansatz.get("layer_operations")
                if sequence(operations, "ansatz.layer_operations", True):
                    for i, item in enumerate(operations):
                        fields(item, f"ansatz.layer_operations[{i}]", {"operation": text})
            sector = ansatz.get("physical_sector")
            if isinstance(sector, dict) and isinstance(expected_parameter_contract, dict):
                from parameter_contract import requires_physical_sector
                required = requires_physical_sector(expected_parameter_contract)
                check(sector.get("required") == required, "ansatz.physical_sector.required", "must match the requested sector.")
                if required:
                    check(sector.get("preserved_exactly") is True, "ansatz.physical_sector.preserved_exactly", "must preserve the requested physical sector exactly.")
        interface = contract.get("adapter_interface")
        if isinstance(interface, dict):
            check(interface.get("unitary") is True and interface.get("supports_inverse") is True,
                  "adapter_interface", "must be unitary and invertible.")
    if kind == "observable_measurement":
        measurement = contract.get("measurement")
        evolution = contract.get("time_evolution")
        reconstruction = contract.get("reconstruction")
        if isinstance(measurement, dict):
            components = measurement.get("components")
            if isinstance(components, list):
                check(all(v in ("real", "imag") for v in components), "measurement.components", "must contain real and/or imag.")
            if isinstance(expected_observable_specification, dict):
                check(components == expected_observable_specification.get("requested_components"), "measurement.components", "must preserve requested_components order.")
            recipe_ids = measurement.get("circuit_recipe_ids")
            unique(recipe_ids, "measurement.circuit_recipe_ids")
            if isinstance(reconstruction, dict):
                check(reconstruction.get("output_components") == components, "reconstruction.output_components", "must match measurement.components.")
            if contract.get("schema_version") == "1.1":
                recipes = measurement.get("circuit_recipes")
                if isinstance(recipes, list):
                    check(all(isinstance(v, dict) for v in recipes) and [v.get("recipe_id") for _, v in entries(recipes)] == recipe_ids,
                          "measurement.circuit_recipes", "must define every recipe ID in order.")
                    for i, item in entries(recipes):
                        if isinstance(components, list):
                            check(item.get("component") in components, f"measurement.circuit_recipes[{i}].component", "must be a requested component.")
        if isinstance(evolution, dict) and evolution.get("required") is True:
            positive_schedule(evolution.get("recommended_test_steps"), "time_evolution.recommended_test_steps")
            if contract.get("schema_version") == "1.1":
                sequence(evolution.get("step_operations"), "time_evolution.step_operations", True)
        if contract.get("schema_version") == "1.1" and isinstance(reconstruction, dict):
            sequence(reconstruction.get("terms"), "reconstruction.terms", True)
    unique_findings = []
    seen = set()
    for finding in findings:
        key = (finding["object"], finding["message"])
        if key not in seen:
            seen.add(key)
            unique_findings.append(finding)
    return unique_findings


def raise_contract_findings(contract, kind, **kwargs):
    findings = contract_findings(contract, kind, **kwargs)
    # Preserve existing precise diagnostics for a single failure.
    if len(findings) > 1:
        raise BatchValidationError(findings, contract)
