using ITensors
using ITensorMPS
using JSON3

using LinearAlgebra
using Random

function option_paths(args)
    paths = Dict{String,String}()
    i = 1
    while i <= length(args)
        key = args[i]
        key in ("--parameter-contract", "--observable-spec", "--output") ||
            error("Unknown CLI option: $key")
        i < length(args) || error("Missing value for $key")
        haskey(paths, key) && error("Duplicate CLI option: $key")
        paths[key] = args[i + 1]
        i += 2
    end
    for key in ("--parameter-contract", "--observable-spec", "--output")
        haskey(paths, key) || error("Required CLI option missing: $key")
    end
    return paths
end

required(x, key) = haskey(x, key) ? x[key] : error("Missing required field: $key")

function finite_real(x, description)
    x isa Real && !(x isa Bool) ||
        error("$description must be a real number")
    y = Float64(x)
    isfinite(y) || error("$description must be finite")
    return y
end

function parameter_value(contract, name)
    matches = [p for p in required(contract, "parameters")
               if required(p, "name") == name]
    length(matches) == 1 || error("Expected one parameter named $name")
    return required(only(matches), "selected_value")
end

function discretization(contract, sector)
    matches = [d for d in required(contract, "discretizations")
               if required(d, "sector") == sector]
    length(matches) == 1 || error("Expected one $sector discretization")
    return only(matches)
end

function runtime_model(contract)
    g = finite_real(parameter_value(contract, "bare coupling: g"), "g")
    a = finite_real(parameter_value(contract, "lattice spacing: a"), "a")
    g > 0 && a > 0 || error("g and a must be positive")

    shape = parameter_value(contract, "spatial_lattice_shape")
    shape isa AbstractVector && length(shape) == 2 ||
        error("spatial_lattice_shape must have two entries")
    all(x -> x isa Integer && !(x isa Bool), shape) ||
        error("Spatial dimensions must be integers")
    lx, ly = Int.(shape)
    lx == ly && lx >= 2 ||
        error("This open-square implementation requires shape [L,L], L ≥ 2")
    nplaquettes = (lx - 1) * (ly - 1)
    nplaquettes <= 16 ||
        error("Explicit size limit: at most 16 reduced plaquette qubits")

    space = discretization(contract, "spacetime")
    settings = required(space, "settings")
    required(settings, "spatial_boundary_condition") == "open in both directions" ||
        error("This implementation requires open boundaries in both directions")

    gauge = discretization(contract, "gauge")
    required(gauge, "scheme") ==
        "exact Gauss-law reduction to open-boundary Z2 plaquette variables" ||
        error("Unsupported gauge representation: exact plaquette reduction required")

    definitions = required(required(contract, "external_states"), "definitions")
    haskey(definitions, "vacuum") && haskey(definitions, "glueball") &&
        length(keys(definitions)) == 2 ||
        error("Expected independent vacuum and glueball state definitions")
    vacuum_definition = required(definitions, "vacuum")
    glue_definition = required(definitions, "glueball")
    vacuum_definition isa AbstractString &&
        occursin("Ground state", vacuum_definition) ||
        error("Unsupported vacuum definition")
    glue_definition isa AbstractString ||
        error("Unsupported glueball definition")

    level_match = match(r"level_index\s*=\s*(\d+)", glue_definition)
    charge_match = match(r"Gauss's law[^0-9+\-]*([+\-]?\d+)", glue_definition)
    level_match === nothing && error("Missing glueball level_index")
    charge_match === nothing && error("Missing glueball Gauss-law quantum number")
    parse(Int, level_match.captures[1]) == 1 ||
        error("This solver supports the zero-based level-1 glueball")
    parse(Int, charge_match.captures[1]) == 0 ||
        error("The reduced basis supports only the physical Gauss sector")

    return (; g, a, lx, ly, nplaquettes)
end

# Link keys are (orientation, i, j), with zero-based geometric indices.
# Every link receives precisely the plaquettes whose boundaries contain it.
function link_adjacency(lx, ly)
    adjacent = Dict{Tuple{Symbol,Int,Int},Vector{Int}}()
    for i in 0:(lx - 2), j in 0:(ly - 1)
        adjacent[(:h, i, j)] = Int[]
    end
    for i in 0:(lx - 1), j in 0:(ly - 2)
        adjacent[(:v, i, j)] = Int[]
    end
    plaquette(i, j) = 1 + i * (ly - 1) + j
    for i in 0:(lx - 2), j in 0:(ly - 2)
        p = plaquette(i, j)
        for link in ((:h, i, j), (:v, i + 1, j),
                     (:h, i, j + 1), (:v, i, j))
            push!(adjacent[link], p)
        end
    end
    length(adjacent) == (lx - 1) * ly + lx * (ly - 1) ||
        error("Incorrect link construction")
    all(ps -> 1 <= length(ps) <= 2, values(adjacent)) ||
        error("Invalid open-boundary link adjacency")
    return adjacent
end

function reduced_hamiltonian(sites, model)
    links = link_adjacency(model.lx, model.ly)
    electric = -model.g / model.a
    magnetic = -1 / (model.g * model.a)
    os = OpSum()

    for link in sort!(collect(keys(links)))
        ps = links[link]
        if length(ps) == 1
            os += electric, "Z", ps[1]
        else
            os += electric, "Z", ps[1], "Z", ps[2]
        end
    end
    for p in 1:model.nplaquettes
        os += magnetic, "X", p
    end
    return MPO(os, sites), length(links)
end

function sweeps_for(nsweeps, bond, cutoff)
    sw = Sweeps(nsweeps)
    maxdim!(sw, bond)
    mindim!(sw, 1)
    cutoff!(sw, cutoff)
    noise!(sw, 1e-7, 1e-9, 0.0)
    return sw
end

function moments(H, psi)
    norm2 = real(inner(psi, psi))
    norm2 > 0 && isfinite(norm2) || error("DMRG produced a zero or invalid MPS")
    first = inner(psi', H, psi) / norm2
    abs(imag(first)) <= 1e-7 ||
        error("Complex energy for the real Hermitian Hamiltonian")
    energy = real(first)
    second = real(inner(H, psi, H, psi)) / norm2
    rawvariance = second - energy^2
    rawvariance >= -1e-7 * max(1.0, second) ||
        error("Inconsistent Hamiltonian second moment")
    variance = max(0.0, rawvariance)
    all(isfinite, (energy, variance)) || error("Nonfinite MPS diagnostics")
    return (; energy, variance)
end

function normalized_overlap(psi, phi)
    denominator = sqrt(real(inner(psi, psi)) * real(inner(phi, phi)))
    denominator > 0 || error("Zero-norm MPS")
    return abs(inner(psi, phi)) / denominator
end

function solve_stage(H, sites, stage, bond, cutoff, nsweeps, weight)
    sw = sweeps_for(nsweeps, bond, cutoff)
    candidates = NamedTuple[]

    # Independent, reproducibly seeded variational restarts. Neither MPS is
    # initialized from a dense eigensolver.
    for restart in 1:2
        Random.seed!(41000 + 1000 * stage + 17 * restart)
        ground_initial = randomMPS(sites; linkdims=4)
        _, ground = dmrg(H, ground_initial, sw;
                         eigsolve_maxiter=8, outputlevel=0)
        ground_result = moments(H, ground)

        Random.seed!(71000 + 1000 * stage + 19 * restart)
        excited_initial = randomMPS(sites; linkdims=4)
        _, excited = dmrg(H, [ground], excited_initial, sw;
                          weight=weight, eigsolve_maxiter=8, outputlevel=0)
        excited_result = moments(H, excited)
        overlap = normalized_overlap(ground, excited)
        push!(candidates, (; ground, excited, ground_result,
                            excited_result, overlap, restart))
    end

    # Choose the lowest-energy ground-state candidate, then the lowest-energy
    # excited candidate adequately orthogonal to that same ground state.
    viable = filter(c -> c.overlap <= 1e-4 &&
                         c.excited_result.energy > c.ground_result.energy + 1e-7,
                    candidates)
    pool = isempty(viable) ? candidates : viable
    return reduce((x, y) ->
                      (x.ground_result.energy, x.excited_result.energy) <=
                      (y.ground_result.energy, y.excited_result.energy) ? x : y,
                  pool)
end

function observable_terms(spec)
    required(spec, "expression") == "Hamiltonian" ||
        error("Only the global Hamiltonian observable is supported")
    insertions = required(spec, "insertions")
    length(insertions) == 1 &&
        required(insertions[1], "operator") == "H" &&
        required(insertions[1], "position") == "global" ||
        error("Expected one global H insertion")

    if haskey(spec, "matrix_elements")
        entries = required(spec, "matrix_elements")
        isempty(entries) && error("Empty matrix-element combination")
        return [(;
            bra=String(required(entry, "bra")),
            ket=String(required(entry, "ket")),
            weight=finite_real(required(entry, "coefficient"),
                               "matrix-element coefficient"))
            for entry in entries]
    end

    # Legacy single-matrix-element form, if supplied instead of the list.
    return [(;
        bra=String(required(spec, "phi")),
        ket=String(required(spec, "psi")),
        weight=1.0)]
end

function samples_from_spec(spec)
    sampling = required(spec, "sampling")
    required(sampling, "mode") == "explicit_points" ||
        error("Only explicit-point sampling is supported")
    points = required(sampling, "points")
    isempty(points) && error("Sampling list is empty")
    ids = String[]
    for point in points
        id = String(required(point, "sample_id"))
        id in ids && error("Duplicate sample_id: $id")
        push!(ids, id)
        values = required(point, "values")
        isempty(keys(values)) ||
            error("Global H has no sample-dependent coordinates or arguments")
    end
    return points
end

function atomic_json(path, object)
    directory = dirname(abspath(path))
    isdir(directory) || error("Output directory does not exist: $directory")
    temporary, io = mktemp(directory)
    try
        write(io, JSON3.write(object))
        write(io, '\n')
        close(io)
        mv(temporary, path; force=true)
    catch
        isopen(io) && close(io)
        isfile(temporary) && rm(temporary)
        rethrow()
    end
end

function main()
    paths = option_paths(ARGS)
    contract = JSON3.read(read(paths["--parameter-contract"], String))
    spec = JSON3.read(read(paths["--observable-spec"], String))
    model = runtime_model(contract)
    terms = observable_terms(spec)
    points = samples_from_spec(spec)

    for term in terms
        term.bra in ("vacuum", "glueball") ||
            error("Unsupported bra state: $(term.bra)")
        term.ket in ("vacuum", "glueball") ||
            error("Unsupported ket state: $(term.ket)")
    end

    sites = siteinds("Qubit", model.nplaquettes)
    H, nlinks = reduced_hamiltonian(sites, model)
    weight = 4 * (nlinks * model.g / model.a +
                  model.nplaquettes / (model.g * model.a)) + 10

    scan = ((12, 32, 1e-8), (20, 96, 1e-10), (28, 256, 1e-12))
    stages = [solve_stage(H, sites, k, bond, cutoff, nsweeps, weight)
              for (k, (nsweeps, bond, cutoff)) in enumerate(scan)]
    final = last(stages)
    previous = stages[end - 1]

    state_mps = Dict("vacuum" => final.ground,
                     "glueball" => final.excited)
    state_results = Dict(
        "vacuum" => Dict(
            "energy" => final.ground_result.energy,
            "energy_variance" => final.ground_result.variance),
        "glueball" => Dict(
            "energy" => final.excited_result.energy,
            "energy_variance" => final.excited_result.variance))

    # Every reduced-basis vector obeys every G_v=+1 identity exactly.
    gauss_residual = 0.0

    value = 0.0 + 0.0im
    for term in terms
        bra = state_mps[term.bra]
        ket = state_mps[term.ket]
        denominator = sqrt(real(inner(bra, bra)) * real(inner(ket, ket)))
        denominator > 0 || error("Zero-norm requested state")
        value += term.weight * inner(bra', H, ket) / denominator
    end

    ground_change =
        abs(final.ground_result.energy - previous.ground_result.energy)
    excited_change =
        abs(final.excited_result.energy - previous.excited_result.energy)
    energy_tolerance = 1e-6
    variance_tolerance = 1e-6
    orthogonality_tolerance = 1e-5

    # A conservative observable-error diagnostic combines the last scan
    # changes and residual-norm bounds sqrt(<H²>-<H>²).
    uncertainty = sum(abs(term.weight) for term in terms) *
                  (ground_change + excited_change +
                   sqrt(final.ground_result.variance) +
                   sqrt(final.excited_result.variance))
    uncertainty = max(uncertainty, 0.0)
    passed = ground_change <= energy_tolerance &&
             excited_change <= energy_tolerance &&
             final.ground_result.variance <= variance_tolerance &&
             final.excited_result.variance <= variance_tolerance &&
             final.overlap <= orthogonality_tolerance &&
             final.excited_result.energy >
                 final.ground_result.energy + energy_tolerance

    observable_samples = [
        Dict(
            "sample_id" => String(required(point, "sample_id")),
            "sample_values" => required(point, "values"),
            "observable_real" => real(value),
            "observable_imag" => imag(value),
            "uncertainty_real" => uncertainty,
            "uncertainty_imag" => uncertainty)
        for point in points
    ]

    result = Dict(
        "reference_schema_version" => "1.0",
        "method" => "itensor_mps",
        "ground_state_energy" => final.ground_result.energy,
        "energy_variance" => final.ground_result.variance,
        "state_results" => state_results,
        "observable_samples" => observable_samples,
        "convergence" => Dict(
            "passed" => passed,
            "details" => Dict(
                "scan" => [
                    Dict(
                        "sweeps" => scan[k][1],
                        "maxdim" => scan[k][2],
                        "cutoff" => scan[k][3],
                        "ground_energy" => s.ground_result.energy,
                        "excited_energy" => s.excited_result.energy,
                        "ground_variance" => s.ground_result.variance,
                        "excited_variance" => s.excited_result.variance,
                        "state_overlap" => s.overlap,
                        "selected_restart" => s.restart)
                    for (k, s) in enumerate(stages)],
                "ground_energy_change" => ground_change,
                "excited_energy_change" => excited_change,
                "energy_tolerance" => energy_tolerance,
                "variance_tolerance" => variance_tolerance,
                "orthogonality_tolerance" => orthogonality_tolerance,
                "gauss_residual" => gauss_residual,
                "gauss_treatment" =>
                    "Exact open-boundary plaquette reduction; G_v=I",
                "link_count" => nlinks,
                "plaquette_qubits" => model.nplaquettes,
                "observable_error_bound" => uncertainty)))
    atomic_json(paths["--output"], result)
end

main()
