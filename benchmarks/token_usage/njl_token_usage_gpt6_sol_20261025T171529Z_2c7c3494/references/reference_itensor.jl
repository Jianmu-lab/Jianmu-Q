using ITensors
using ITensorMPS
using JSON3
using LinearAlgebra
using Random
using Printf

# Independent, open-chain Wilson-fermion MPS reference.
#
# Validity domain: an odd number of centered sites, 1 <= L <= 7, and insertions
# on those sites. The L limit bounds the cost of scanning every charge sector.
# There are no gauge degrees of freedom or Gauss-law constraints.
#
# Real-time evolution uses a compressed MPS Taylor expansion of exp(-im*H*t).
# It requires no additional package or dense-Hilbert-space diagonalization.

function cli(args)
    opts = Dict{String,String}()
    i = 1
    while i <= length(args)
        key = args[i]
        key in ("--parameter-contract", "--observable-spec", "--output") ||
            error("Unknown option: $key")
        i < length(args) || error("Missing value for $key")
        haskey(opts, key) && error("Repeated option: $key")
        opts[key] = args[i + 1]
        i += 2
    end
    for key in ("--parameter-contract", "--observable-spec", "--output")
        haskey(opts, key) || error("Required option $key is missing")
    end
    return opts
end

function parameter_value(pc, name)
    matches = [p for p in pc["parameters"] if String(p["name"]) == name]
    length(matches) == 1 || error("Expected one parameter named $name")
    return matches[1]["selected_value"]
end

function read_inputs(pc, obs)
    g = Float64(parameter_value(pc, "bare coupling: g"))
    m = Float64(parameter_value(pc, "bare quark mass: m"))
    a = Float64(parameter_value(pc, "lattice spacing: a"))
    r = Float64(parameter_value(pc, "Wilson parameter: r"))
    L = Int(parameter_value(pc, "number of lattice site: L"))
    all(isfinite, (g, m, a, r)) && a > 0 ||
        error("Couplings must be finite and lattice spacing positive")
    isodd(L) && 1 <= L <= 7 ||
        error("This centered-chain MPS implementation supports odd 1 <= L <= 7")

    # Check only structural choices that would change the implemented model.
    String(pc["model"]["gauge_structure"]) == "none" ||
        error("Explicit or reduced gauge theories are not this implementation")
    spatial = first(d for d in pc["discretizations"] if String(d["sector"]) == "spacetime")
    settings = spatial["settings"]
    String(settings["spatial_boundary_condition"]) ==
        "open; fields outside the retained sites are zero for spatial differences" ||
        error("Only the specified open boundary is implemented")
    Int(settings["spatial_dimension"]) == 1 ||
        error("Only one spatial dimension is implemented")

    defs = pc["external_states"]["definitions"]
    labels = String.(pc["external_states"]["labels"])
    Set(labels) == Set(("hadron", "vacuum")) && length(labels) == 2 ||
        error("This implementation supports the specified hadron and vacuum states")
    hdef = String(defs["hadron"])
    vdef = String(defs["vacuum"])
    occursin(r"level_index\s*=\s*1\b", hdef) &&
        occursin(r"""["']?charge["']?\s*:\s*0\b""", hdef) ||
        error("Hadron must be zero-based level 1 in charge sector zero")
    occursin("Ground state / vacuum", vdef) ||
        error("Vacuum must be the unrestricted ground state")

    String(obs["ordering"]) == "as_written" ||
        error("Only the specified insertion ordering is implemented")
    String(obs["expression"]) ==
        raw"\bar{\psi}(z n) \gamma^- \psi(0), n^mu=(1,1), gamma^- = gamma^0 - gamma^1" ||
        error("Observable operator form has changed")
    insertions = obs["insertions"]
    length(insertions) == 2 &&
        String(insertions[1]["id"]) == "bar_psi_zn" &&
        String(insertions[1]["position"]["t_index"]) == "z_index" &&
        String(insertions[1]["position"]["x_index"]) == "z_index" &&
        String(insertions[2]["id"]) == "psi_0" &&
        insertions[2]["position"]["t_index"] == 0 &&
        insertions[2]["position"]["x_index"] == 0 ||
        error("Observable insertions have changed")

    sampling = obs["sampling"]
    String(sampling["mode"]) == "cartesian_product" ||
        error("Only cartesian-product sampling is implemented")
    variables = sampling["variables"]
    length(collect(keys(variables))) == 1 && haskey(variables, "z_index") ||
        error("Expected the z_index sampling variable")
    zs = [Int(z) for z in variables["z_index"]]
    length(zs) <= Int(sampling["maximum_points"]) ||
        error("Sampling exceeds maximum_points")
    allowed = Set(-(L ÷ 2):(L ÷ 2))
    all(z -> z in allowed, zs) ||
        error("An insertion lies outside the centered open chain")

    components = Set(String.(obs["requested_components"]))
    components == Set(("real", "imag")) ||
        error("This output requires the real and imaginary components")

    terms = Tuple{String,String,Float64}[]
    if haskey(obs, "matrix_elements")
        for term in obs["matrix_elements"]
            bra, ket = String(term["bra"]), String(term["ket"])
            bra in labels && ket in labels || error("Unknown matrix-element state")
            weight = Float64(term["coefficient"])
            isfinite(weight) || error("Nonfinite matrix-element coefficient")
            push!(terms, (bra, ket, weight))
        end
    else
        error("The specified observable requires its matrix_elements")
    end

    return (; g, m, a, r, L, labels, zs, terms)
end

mode(j, s, L) = 2 * (j + L ÷ 2) + s + 1

function hamiltonian(sites, cfg)
    (; L, g, m, a, r) = cfg
    js = -(L ÷ 2):(L ÷ 2)
    os = OpSum()

    # B_j = c†_{j0}c_{j1} + c†_{j1}c_{j0}.
    # B_j² = n_{j0} + n_{j1} - 2 n_{j0}n_{j1}, directly in CAR.
    for j in js
        u, v = mode(j, 0, L), mode(j, 1, L)
        os += (m + r / a), "Cdag", u, "C", v
        os += (m + r / a), "Cdag", v, "C", u
        os += (-g / a), "N", u
        os += (-g / a), "N", v
        os += (2g / a), "N", u, "N", v
    end

    # Each hopping term has exactly one creation and one annihilation.
    for j in first(js):(last(js) - 1)
        for s in 0:1
            u, v = mode(j, s, L), mode(j + 1, s, L)
            sigma3 = s == 0 ? 1.0 : -1.0
            os += (-im * sigma3 / (2a)), "Cdag", u, "C", v
            os += ( im * sigma3 / (2a)), "Cdag", v, "C", u
        end
        for (s, t) in ((0, 1), (1, 0))
            u, v = mode(j, s, L), mode(j + 1, t, L)
            os += (-r / (2a)), "Cdag", u, "C", v
            os += (-r / (2a)), "Cdag", v, "C", u
        end
    end
    return MPO(os, sites)
end

function number_mpo(sites)
    os = OpSum()
    for i in eachindex(sites)
        os += 1.0, "N", i
    end
    return MPO(os, sites)
end

function initial_state(sites, nparticles, seed)
    n = length(sites)
    0 <= nparticles <= n || error("Invalid particle sector")
    rng = MersenneTwister(seed)
    occupied = Set(shuffle(rng, collect(1:n))[1:nparticles])
    states = [i in occupied ? "Occ" : "Emp" for i in 1:n]
    return randomMPS(sites, states; linkdims=4)
end

function sweep_schedule(stage)
    sw = Sweeps(stage == 1 ? 8 : stage == 2 ? 16 : 28)
    maxdim!(sw, stage == 1 ? 64 : stage == 2 ? 128 : 256)
    mindim!(sw, 1)
    cutoff!(sw, stage == 1 ? 1e-9 : stage == 2 ? 1e-11 : 1e-12)
    noise!(sw, 0.0)
    return sw
end

function solve_sector(H, sites, charge, stage; orthogonal=MPS[])
    n = length(sites)
    nparticles = charge + n ÷ 2
    0 <= nparticles <= n || error("Unavailable charge sector $charge")
    best_energy = Inf
    best_state = nothing

    # Deterministic restarts; the last scan stage uses two independent starts.
    for restart in 1:(stage == 3 ? 2 : 1)
        seed = 12011 + 313 * (charge + n ÷ 2) + 37 * stage + restart
        trial = initial_state(sites, nparticles, seed)
        if isempty(orthogonal)
            _, candidate = dmrg(
                H, trial, sweep_schedule(stage);
                outputlevel=0, eigsolve_maxiter=12,
            )
        else
            # The penalty excludes already resolved, normalized states.
            _, candidate = dmrg(
                H, orthogonal, trial, sweep_schedule(stage);
                weight=1000.0, outputlevel=0, eigsolve_maxiter=12,
            )
        end
        normalize!(candidate)
        overlap = isempty(orthogonal) ? 0.0 :
            maximum(abs(inner(other, candidate)) for other in orthogonal)
        overlap < 1e-3 || continue
        energy = real(inner(candidate', H, candidate))
        if energy < best_energy
            best_energy, best_state = energy, candidate
        end
    end
    best_state === nothing &&
        error("No resolved state in charge sector $charge at scan stage $stage")
    return best_state
end

function moments(H, psi)
    n2 = real(inner(psi, psi))
    n2 > 0 || error("Zero external state")
    e = real(inner(psi', H, psi)) / n2
    e2 = real(inner(H, psi, H, psi)) / n2
    return e, max(0.0, e2 - e^2)
end

function check_number_sector(Nop, psi, expected; zero_allowed=false)
    n2 = real(inner(psi, psi))
    if n2 < 1e-26
        zero_allowed && return false
        error("Zero state in required sector")
    end
    # Normalize both moments: insertion branches are not normalized MPS.
    mean_n = real(inner(psi', Nop, psi)) / n2
    second_n = real(inner(Nop, psi, Nop, psi)) / n2
    residual = sqrt(max(0.0, second_n - 2expected * mean_n + expected^2))
    residual < 2e-5 ||
        error("Particle-sector residual $residual for expected N=$expected")
    return true
end

function local_tensor_product(A::ITensor, B::ITensor)
    # A is a single-site ITensor, not a parity-odd MPO.
    return A * B
end

function annihilate_jw(psi, sites, position)
    out = copy(psi)
    for k in 1:(position - 1)
        out[k] = noprime(local_tensor_product(op("F", sites[k]), out[k]))
    end
    out[position] =
        noprime(local_tensor_product(op("C", sites[position]), out[position]))
    return out
end

function mps_sum(x, y, cutoff, maxdim)
    return ITensorMPS.add(x, y; cutoff=cutoff, maxdim=maxdim)
end

function evolve_step(H, psi, dt; cutoff, maxdim, order=11)
    # Taylor series of exp(-im H dt). All terms retain the input QN sector.
    total = copy(psi)
    term = copy(psi)
    for k in 1:order
        term = apply(H, term; cutoff=cutoff, maxdim=maxdim)
        term = (-im * dt / k) * term
        total = mps_sum(total, term, cutoff, maxdim)
    end
    return total
end

function evolve(H, psi, time, nsteps; cutoff, maxdim)
    time == 0 && return copy(psi)
    dt = time / nsteps
    out = copy(psi)
    for _ in 1:nsteps
        out = evolve_step(H, out, dt; cutoff=cutoff, maxdim=maxdim)
    end
    return out
end

function evaluate_samples(H, Nop, sites, states, charges, energies, cfg;
                          nsteps_per_unit, cutoff, maxdim)
    (; L, a, zs, terms) = cfg
    results = ComplexF64[]
    origin = mode(0, 1, L)
    for z in zs
        position = mode(z, 1, L)
        t = z * a
        branches0 = Dict{String,Any}()
        branchesz = Dict{String,Any}()
        evolved = Dict{String,Any}()

        for label in cfg.labels
            q = charges[label]
            psi = states[label]
            check_number_sector(Nop, psi, q + L)
            b0 = annihilate_jw(psi, sites, origin)
            bz = annihilate_jw(psi, sites, position)
            has0 = check_number_sector(
                Nop, b0, q + L - 1; zero_allowed=true,
            )
            hasz = check_number_sector(
                Nop, bz, q + L - 1; zero_allowed=true,
            )
            branches0[label] = has0 ? b0 : nothing
            branchesz[label] = hasz ? bz : nothing
            if has0
                steps = max(1, ceil(Int, abs(t / a) * nsteps_per_unit))
                evolved[label] = evolve(
                    H, b0, t, steps; cutoff=cutoff, maxdim=maxdim,
                )
                check_number_sector(Nop, evolved[label], q + L - 1)
            else
                evolved[label] = nothing
            end
        end

        value = 0.0 + 0.0im
        for (bra, ket, weight) in terms
            charges[bra] == charges[ket] || continue
            branchesz[bra] === nothing && continue
            evolved[ket] === nothing && continue
            # <bra| exp(iHt)c†_{z,1} exp(-iHt)c_{0,1}|ket>.
            # Both external MPS are Hamiltonian eigenstates.
            value += weight * (2 / a) *
                exp(im * energies[bra] * t) *
                inner(branchesz[bra], evolved[ket])
        end
        push!(results, value)
    end
    return results
end

function scan_states(H, Nop, sites, cfg, stage)
    n = 2cfg.L
    sector_states = Dict{Int,MPS}()
    sector_energies = Dict{Int,Float64}()
    for q in -(n ÷ 2):(n ÷ 2)
        psi = solve_sector(H, sites, q, stage)
        check_number_sector(Nop, psi, q + cfg.L)
        sector_states[q] = psi
        sector_energies[q] = moments(H, psi)[1]
    end

    lowest = minimum(values(sector_energies))
    tied = [q for q in keys(sector_energies)
            if abs(sector_energies[q] - lowest) < 2e-7]
    length(tied) == 1 ||
        error("Unresolved vacuum degeneracy across charge sectors: $tied")
    qvac = only(tied)

    ground0 = sector_states[0]
    hadron = solve_sector(H, sites, 0, stage; orthogonal=[ground0])
    abs(inner(ground0, hadron)) < 1e-3 ||
        error("Hadron is not orthogonal to the sector-zero ground state")
    check_number_sector(Nop, hadron, cfg.L)
    ehad, _ = moments(H, hadron)
    ehad > sector_energies[0] - 2e-7 ||
        error("Unresolved zero-based level-1 hadron")

    states = Dict{String,MPS}(
        "vacuum" => sector_states[qvac], "hadron" => hadron,
    )
    charges = Dict("vacuum" => qvac, "hadron" => 0)
    energies = Dict(
        label => moments(H, states[label])[1] for label in cfg.labels
    )
    variances = Dict(
        label => moments(H, states[label])[2] for label in cfg.labels
    )
    return (; states, charges, energies, variances, sector_energies)
end

function atomic_json(path, object)
    directory = dirname(abspath(path))
    isdir(directory) || error("Output directory does not exist: $directory")
    temporary, io = mktemp(directory)
    try
        JSON3.write(io, object)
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
    opts = cli(ARGS)
    pc = JSON3.read(read(opts["--parameter-contract"], String))
    obs = JSON3.read(read(opts["--observable-spec"], String))
    cfg = read_inputs(pc, obs)

    sites = siteinds("Fermion", 2cfg.L; conserve_qns=true)
    H = hamiltonian(sites, cfg)
    Nop = number_mpo(sites)

    # Every constructed H term conserves N: [H,N]=0 term by term.
    # No approximate MPO commutator or zero-QN-operator application is used.
    coarse = scan_states(H, Nop, sites, cfg, 2)
    fine = scan_states(H, Nop, sites, cfg, 3)

    coarse_values = evaluate_samples(
        H, Nop, sites, coarse.states, coarse.charges,
        coarse.energies, cfg;
        nsteps_per_unit=8, cutoff=1e-10, maxdim=128,
    )
    fine_values = evaluate_samples(
        H, Nop, sites, fine.states, fine.charges,
        fine.energies, cfg;
        nsteps_per_unit=16, cutoff=1e-12, maxdim=256,
    )

    energy_changes = Dict(
        label => abs(fine.energies[label] - coarse.energies[label])
        for label in cfg.labels
    )
    sample_changes = abs.(fine_values .- coarse_values)
    max_variance = maximum(values(fine.variances))
    max_energy_change = maximum(values(energy_changes))
    max_sample_change = isempty(sample_changes) ? 0.0 :
        maximum(sample_changes)
    vacuum_stable = coarse.charges["vacuum"] == fine.charges["vacuum"]

    # State-eigenvector residuals additionally bound errors from replacing
    # external-state evolution by its stationary-state phase.
    max_time = isempty(cfg.zs) ? 0.0 : maximum(abs.(cfg.zs .* cfg.a))
    state_bound = 2 / cfg.a * max_time *
        sum(sqrt(fine.variances[label]) for label in cfg.labels)
    uncertainty = [
        max(d, 1e-12) + state_bound for d in sample_changes
    ]
    passed = vacuum_stable &&
        max_variance < 1e-6 &&
        max_energy_change < 1e-5 &&
        max_sample_change < 2e-4

    samples = [
        Dict(
            "sample_id" => @sprintf("sample_%04d", k - 1),
            "sample_values" => Dict("z_index" => cfg.zs[k]),
            "observable_real" => real(fine_values[k]),
            "observable_imag" => imag(fine_values[k]),
            "uncertainty_real" => uncertainty[k],
            "uncertainty_imag" => uncertainty[k],
        )
        for k in eachindex(cfg.zs)
    ]
    state_results = Dict(
        label => Dict(
            "energy" => fine.energies[label],
            "energy_variance" => fine.variances[label],
        )
        for label in cfg.labels
    )
    details = Dict(
        "vacuum_charge" => fine.charges["vacuum"],
        "vacuum_charge_stable" => vacuum_stable,
        "charge_conservation" => "analytic: every Hamiltonian term preserves N",
        "charge_sector_residuals" => "tested by normalized first and second N moments",
        "gauge_constraints" => "none",
        "coarse_sweeps" => 16,
        "fine_sweeps" => 28,
        "coarse_maxdim" => 128,
        "fine_maxdim" => 256,
        "coarse_time_steps_per_abs_z" => 8,
        "fine_time_steps_per_abs_z" => 16,
        "max_energy_change" => max_energy_change,
        "max_energy_variance" => max_variance,
        "max_observable_change" => max_sample_change,
        "energy_change_tolerance" => 1e-5,
        "energy_variance_tolerance" => 1e-6,
        "observable_change_tolerance" => 2e-4,
        "gamma_minus" => "gamma^0 - gamma^1; normalization 1",
        "insertion_coordinates" => "t = x = z_index * a",
    )
    output = Dict(
        "reference_schema_version" => "1.0",
        "method" => "itensor_mps",
        "ground_state_energy" => fine.energies["vacuum"],
        "energy_variance" => fine.variances["vacuum"],
        "state_results" => state_results,
        "observable_samples" => samples,
        "convergence" => Dict("passed" => passed, "details" => details),
    )
    atomic_json(opts["--output"], output)
end

main()
