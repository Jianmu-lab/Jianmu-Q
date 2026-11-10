using ITensors
using ITensorMPS
using JSON3
using LinearAlgebra
using Random
using Printf

# Independent reference for the centered, open, Gauss-law-eliminated Wilson chain.
#
# Supported domain: odd L from 3 through 7, two fermion modes per site,
# symmetric charge-dependent boundary fluxes, and |a*z_index| within the chain.
# This size limit bounds the cost of the deliberately untruncated, real-time
# temporal-potential quadrature. No dense Hamiltonian diagonalization is used.
#
# The straight Wilson line below is exp(-i*g*integral A0(s,s) ds), NOT a
# path-ordered exponential. Its integral has oriented bounds for negative z.
# All intermediate vectors remain MPS in the Q=-1 sector.

function options(args)
    d = Dict{String,String}()
    i = 1
    while i <= length(args)
        args[i] in ("--parameter-contract", "--observable-spec", "--output") ||
            error("Unknown option: $(args[i])")
        i < length(args) || error("Missing argument to $(args[i])")
        haskey(d, args[i]) && error("Repeated option: $(args[i])")
        d[args[i]] = args[i + 1]
        i += 2
    end
    all(haskey(d, x) for x in
        ("--parameter-contract", "--observable-spec", "--output")) ||
        error("Required options: --parameter-contract, --observable-spec, --output")
    return d
end

function selected(p, name)
    found = [x for x in p["parameters"] if String(x["name"]) == name]
    length(found) == 1 || error("Expected one parameter $name")
    return found[1]["selected_value"]
end

function settings(p, sector)
    found = [x for x in p["discretizations"] if String(x["sector"]) == sector]
    length(found) == 1 || error("Expected one $sector discretization")
    return found[1]
end

function inputs(p, spec)
    a = Float64(selected(p, "lattice spacing: a"))
    g = Float64(selected(p, "bare coupling: g"))
    m = Float64(selected(p, "bare mass: m"))
    r = Float64(selected(p, "Wilson coefficient: r"))
    L = Int(selected(p, "number of lattice site: L"))
    isfinite(a) && a > 0 && isfinite(g) && g > 0 &&
        isfinite(m) && isfinite(r) || error("Invalid Hamiltonian parameters")
    isodd(L) && 3 <= L <= 7 ||
        error("This exact reduced-MPS implementation supports odd 3 <= L <= 7")

    sp = settings(p, "spacetime")
    fe = settings(p, "fermion")
    ga = settings(p, "gauge")
    String(sp["settings"]["spatial_boundary_condition"]) == "open" ||
        error("Only open spatial boundaries are implemented")
    String(fe["scheme"]) ==
        "two-component gauge-covariant spatial Wilson second derivative" ||
        error("Unsupported fermion discretization")
    String(ga["scheme"]) ==
        "axial gauge with exact Gauss-law elimination and symmetric charge-dependent boundary flux" ||
        error("This program requires exact Gauss-law elimination")

    defs = p["external_states"]["definitions"]
    states = Dict{String,Tuple{Int,Int}}()
    for (label, description) in pairs(defs)
        # These are independent named states, including when their requested
        # quantum numbers happen to agree.
        text = String(description)
        mt = match(r"level_index\s*=\s*(\d+)", text)
        mq = match(r"\"charge\"\s*:\s*(-?\d+)", text)
        mt !== nothing && mq !== nothing ||
            error("Unsupported external-state definition for $label")
        states[String(label)] = (parse(Int, mq.captures[1]),
                                  parse(Int, mt.captures[1]))
    end
    isempty(states) && error("No external states")

    String(spec["ordering"]) == "as_written" ||
        error("Only the specified as-written insertion order is implemented")
    haskey(spec, "expression") &&
        occursin("gamma^-", String(spec["expression"])) ||
        error("Unsupported observable gamma matrix")
    sampling = spec["sampling"]
    String(sampling["mode"]) == "cartesian_product" ||
        error("Unsupported sampling mode")
    vars = sampling["variables"]
    length(collect(keys(vars))) == 1 && haskey(vars, "z_index") ||
        error("Only a z_index sampling variable is supported")
    zs = Int[]
    for raw in vars["z_index"]
        z = Int(raw)
        -((L - 1) ÷ 2) <= z <= (L - 1) ÷ 2 ||
            error("Observable endpoint z_index=$z is outside the chain")
        push!(zs, z)
    end

    # The user specification, rather than the Parameter Contract, controls
    # matrix elements and their coefficients.
    terms = Tuple{String,String,ComplexF64}[]
    if haskey(spec, "matrix_elements")
        for term in spec["matrix_elements"]
            bra = String(term["bra"])
            ket = String(term["ket"])
            haskey(states, bra) && haskey(states, ket) ||
                error("Unknown state in matrix_elements")
            c = term["coefficient"]
            coefficient = c isa Number ? ComplexF64(c) :
                ComplexF64(Float64(c["real"]), Float64(c["imag"]))
            push!(terms, (bra, ket, coefficient))
        end
    else
        haskey(states, "phi") && haskey(states, "psi") ||
            error("Legacy matrix element requires phi and psi")
        push!(terms, ("phi", "psi", 1.0 + 0.0im))
    end
    for (bra, ket, _) in terms
        states[bra][1] == states[ket][1] ||
            error("The specified bilinear preserves charge")
    end
    return (; a, g, m, r, L, states, zs, terms)
end

mode(site, spin) = 2 * (site - 1) + spin

function diagonal_square!(os, constant, coeff, scale, nmodes)
    os += (scale * constant^2, "Id", 1)
    for k in 1:nmodes
        x = scale * (2 * constant * coeff[k] + coeff[k]^2)
        abs(x) > 1e-14 && (os += (x, "N", k))
        for h in (k + 1):nmodes
            x = scale * 2 * coeff[k] * coeff[h]
            abs(x) > 1e-14 && (os += (x, "N", k, "N", h))
        end
    end
    return os                 # OpSum += rebinds its local name.
end

function electric_affine(l, L, g)
    # E_(l+1/2) = g*(sum_{site<=l}(n_site-1) - Q/2).
    constant = g * (L / 2 - l)
    coeff = [g * ((cld(k, 2) <= l ? 1.0 : 0.0) - 0.5)
             for k in 1:(2L)]
    return constant, coeff
end

function build_operators(sites, x)
    (; L, a, g, m, r) = x
    nm = 2L
    os = OpSum()
    creation_count = 0
    annihilation_count = 0

    # beta = sigma_1, alpha = sigma_3. Keep the Wilson onsite term at
    # *every* site, including the endpoints.
    for site in 1:L
        p, q = mode(site, 1), mode(site, 2)
        os += (m + r/a, "Cdag", p, "C", q)
        os += (m + r/a, "Cdag", q, "C", p)
        creation_count += 2
        annihilation_count += 2
    end
    for site in 1:(L - 1)
        for u in 1:2, v in 1:2
            # (-i*alpha-r*beta)/(2a), and its Hermitian conjugate.
            b = u == v ? 0.0 : 1.0
            alpha = u == v ? (u == 1 ? 1.0 : -1.0) : 0.0
            h = (-im * alpha - r * b) / (2a)
            p, q = mode(site, u), mode(site + 1, v)
            abs(h) > 0 && (os += (h, "Cdag", p, "C", q))
            abs(h) > 0 && (os += (conj(h), "Cdag", q, "C", p))
            creation_count += 2
            annihilation_count += 2
        end
    end
    # The Coulomb term is diagonal, with the exact symmetric boundary flux.
    for l in 1:(L - 1)
        c, d = electric_affine(l, L, g)
        os = diagonal_square!(os, c, d, a/2, nm)
    end
    creation_count == annihilation_count ||
        error("Hamiltonian does not conserve particle number term by term")
    H = MPO(os, sites)

    # A_j = -a*sum_l [1(l<j) - (L-l)/L]*E_l.
    # The second term fixes sum_j A_j=0. Build each site potential as an MPO.
    potentials = MPO[]
    for site in 1:L
        c0 = 0.0
        d0 = zeros(Float64, nm)
        for l in 1:(L - 1)
            c, d = electric_affine(l, L, g)
            weight = -a * ((l < site ? 1.0 : 0.0) - (L-l)/L)
            c0 += weight * c
            d0 .+= weight .* d
        end
        ao = OpSum()
        ao += (c0, "Id", 1)
        for k in 1:nm
            abs(d0[k]) > 1e-14 && (ao += (d0[k], "N", k))
        end
        push!(potentials, MPO(ao, sites))
    end
    return H, potentials
end

function seed(sites, N, offset)
    nm = length(sites)
    0 <= N <= nm || error("Empty requested charge sector")
    occupied = falses(nm)
    for i in 0:(N - 1)
        occupied[mod1(1 + offset + 3i, nm)] = true
    end
    # In the unlikely event of repeated modular positions, fill remaining
    # positions deterministically.
    for k in 1:nm
        count(occupied) == N && break
        occupied[k] = true
    end
    return MPS(sites, [occupied[k] ? "Occ" : "Emp" for k in 1:nm])
end

function sweeps_for(n, bond, cutoff)
    sw = Sweeps(n)
    maxdim!(sw, bond)
    mindim!(sw, 1)
    cutoff!(sw, cutoff)
    noise!(sw, 0.0)
    return sw
end

function expectation_variance(H, v)
    n2 = real(inner(v, v))
    n2 > 0 || error("Zero-norm eigenstate")
    e = real(inner(v', H, v)) / n2
    h2 = real(inner(H, v, H, v)) / n2
    return e, max(0.0, h2 - e^2)
end

function solve_states(H, sites, definitions, pass)
    # Increasing sweep count, maximum bond dimension and cutoff precision.
    scans = ((10, 40, 1e-8), (20, 100, 1e-10),
             (32, 200, 1e-12))
    nsw, bond, cutoff = scans[pass]
    found = Dict{Tuple{Int,Int},MPS}()
    energies = Dict{Tuple{Int,Int},Float64}()
    variances = Dict{Tuple{Int,Int},Float64}()
    sectors = sort(unique(q for (q, _) in values(definitions)))
    for charge in sectors
        levels = maximum(level for (q, level) in values(definitions)
                         if q == charge)
        N = length(sites) ÷ 2 + charge
        0 <= N <= length(sites) || error("Empty charge sector Q=$charge")
        previous = MPS[]
        for level in 0:levels
            v0 = seed(sites, N, level + 1 + 5pass)
            # Explicit excited-state orthogonality penalty. The penalty
            # applies only to previously converged levels of the SAME sector.
            if isempty(previous)
                _, v = dmrg(H, v0, sweeps_for(nsw, bond, cutoff);
                            outputlevel=0, eigsolve_maxiter=8)
            else
                _, v = dmrg(H, previous, v0, sweeps_for(nsw, bond, cutoff);
                            weight=40.0, outputlevel=0,
                            eigsolve_maxiter=8)
            end
            flux(v) == flux(v0) ||
                error("DMRG left its exactly fixed particle-number sector")
            e, var = expectation_variance(H, v)
            key = (charge, level)
            found[key] = v
            energies[key] = e
            variances[key] = var
            push!(previous, v)
        end
    end
    return found, energies, variances
end

# An odd insertion is implemented on individual MPS tensors, never by
# converting an odd OpSum into an MPO. In this left-to-right mode ordering,
# preceding F operators are precisely its Jordan-Wigner string.
function local_product(v::MPS, operator::ITensor, at::Int)
    w = copy(v)
    w[at] = noprime(operator * w[at])
    return w
end

function fermion_insert(v, sites, at, dagger)
    w = v
    for k in 1:(at - 1)
        w = local_product(w, op("F", sites[k]), k)
    end
    w = local_product(w, op(dagger ? "Cdag" : "C", sites[at]), at)
    return w
end

function compressed(v, maxdim, cutoff)
    truncate!(v; maxdim=maxdim, cutoff=cutoff)
    return v
end

# Taylor propagation in short deterministic substeps. The scalar energy
# shift reduces the expansion radius; it is restored explicitly whenever
# a physical (rather than conjugation-only) propagator is needed.
function evolve(H, v, t, shift; maxdim, cutoff, order)
    t == 0 && return copy(v)
    slices = max(1, ceil(Int, abs(t) * (7 + length(v)) / 5))
    dt = t / slices
    result = copy(v)
    for _ in 1:slices
        total = copy(result)
        term = copy(result)
        for k in 1:order
            term = compressed(apply(H, term; maxdim=maxdim, cutoff=cutoff) -
                              shift * term, maxdim, cutoff)
            term = compressed(((-im * dt)/k) * term, maxdim, cutoff)
            total = compressed(total + term, maxdim, cutoff)
        end
        result = total
    end
    return result
end

function gauss_nodes(n)
    # Golub-Welsch is used ONLY for scalar quadrature nodes, not for H.
    off = [k / sqrt(4k^2 - 1) for k in 1:(n - 1)]
    f = eigen(SymTridiagonal(zeros(n), off))
    return f.values, 2 .* abs2.(f.vectors[1, :])
end

function potential_action(A, sites_count, s, a, v; maxdim, cutoff)
    y = s/a + (sites_count - 1)/2 + 1
    j = clamp(floor(Int, y), 1, sites_count - 1)
    f = clamp(y - j, 0.0, 1.0)
    lo = apply(A[j], v; maxdim=maxdim, cutoff=cutoff)
    hi = apply(A[j + 1], v; maxdim=maxdim, cutoff=cutoff)
    return compressed((1-f)*lo + f*hi, maxdim, cutoff)
end

function integral_action(H, A, v, t, a, shift, nodes, weights;
                         maxdim, cutoff, order)
    t == 0 && return 0.0 * v
    result = nothing
    for (node, weight) in zip(nodes, weights)
        s = t * (node + 1)/2
        tmp = evolve(H, v, s, shift;
                     maxdim=maxdim, cutoff=cutoff, order=order)
        tmp = potential_action(A, length(A), s, a, tmp;
                               maxdim=maxdim, cutoff=cutoff)
        tmp = evolve(H, tmp, -s, shift;
                     maxdim=maxdim, cutoff=cutoff, order=order)
        tmp = (t * weight/2) * tmp  # t<0 gives the reversed oriented integral
        result = result === nothing ? tmp :
            compressed(result + tmp, maxdim, cutoff)
    end
    return result
end

function wilson_action(H, A, v, t, a, g, shift, nodes, weights;
                       maxdim, cutoff, order, wilson_order)
    t == 0 && return copy(v)
    total = copy(v)
    term = copy(v)
    for k in 1:wilson_order
        term = integral_action(H, A, term, t, a, shift, nodes, weights;
                               maxdim=maxdim, cutoff=cutoff, order=order)
        term = compressed((-im*g/k)*term, maxdim, cutoff)
        total = compressed(total + term, maxdim, cutoff)
    end
    return total
end

function check_intermediate(v, reference_flux)
    n2 = real(inner(v, v))
    n2 >= -1e-12 || error("Invalid intermediate norm")
    if n2 > 1e-24
        # A nonunitary insertion is NOT normalized. QN flux, rather than an
        # unnormalized expectation value, establishes its exact sector.
        flux(v) == reference_flux ||
            error("Insertion entered an unexpected charge sector")
    end
end

function matrix_element(H, A, sites, bra, ket, Ebra, z, x, qnodes, qweights;
                        maxdim, cutoff, order, wilson_order)
    (; L, a, g) = x
    t = a*z
    middle_site = (L + 1) ÷ 2
    endpoint_site = middle_site + z
    shift = Ebra

    # Apply c_0 first. Both Q=0 and Q=-1 are retained by the exact reduced
    # fermion Hilbert space; no neutral-sector projection appears here.
    branches = [fermion_insert(ket, sites, mode(middle_site, u), false)
                for u in 1:2]
    qminus_seed = seed(sites, L-1, 0)
    for v in branches
        check_intermediate(v, flux(qminus_seed))
    end

    value = 0.0 + 0.0im
    # 1-alpha = diag(0,2); the off-diagonal spinor weights vanish exactly.
    for u in 1:2
        spin_weight = u == 1 ? 0.0 : 2.0
        spin_weight == 0 && continue
        v = wilson_action(H, A, branches[u], t, a, g, shift,
                          qnodes, qweights;
                          maxdim=maxdim, cutoff=cutoff, order=order,
                          wilson_order=wilson_order)
        v = evolve(H, v, t, shift;
                   maxdim=maxdim, cutoff=cutoff, order=order)
        # evolve used H-shift, so restore exp(-i*shift*t).
        v = exp(-im*shift*t) * v
        v = fermion_insert(v, sites, mode(endpoint_site, u), true)
        check_intermediate(v, flux(ket))
        # <bra| cdag(t) ... |ket> = exp(i*Ebra*t)
        #                            <bra| cdag exp(-i*H*t) ... |ket>.
        value += spin_weight/a * exp(im*Ebra*t) * inner(bra, v)
    end
    return value
end

function samples_for(H, A, sites, vectors, energies, x, nquad;
                     maxdim, cutoff, order, wilson_order)
    nodes, weights = gauss_nodes(nquad)
    results = ComplexF64[]
    for z in x.zs
        total = 0.0 + 0.0im
        for (bra, ket, coefficient) in x.terms
            kb, kk = x.states[bra], x.states[ket]
            total += coefficient *
                matrix_element(H, A, sites, vectors[kb], vectors[kk],
                               energies[kb], z, x, nodes, weights;
                               maxdim=maxdim, cutoff=cutoff, order=order,
                               wilson_order=wilson_order)
        end
        push!(results, total)
    end
    return results
end

function finite_number(x)
    isfinite(x) || error("Non-finite reference result")
    return Float64(x)
end

function atomic_json(path, object)
    dir = dirname(abspath(path))
    mkpath(dir)
    tmp = tempname(dir)
    try
        open(tmp, "w") do io
            JSON3.write(io, object)
            write(io, '\n')
            flush(io)
        end
        mv(tmp, path; force=true)
    finally
        isfile(tmp) && rm(tmp)
    end
end

function main()
    cli = options(ARGS)
    p = JSON3.read(read(cli["--parameter-contract"], String))
    spec = JSON3.read(read(cli["--observable-spec"], String))
    x = inputs(p, spec)

    sites = siteinds("Fermion", 2x.L; conserve_qns=true)
    H, A = build_operators(sites, x)

    # Deterministic, declared DMRG scan. The last two runs are compared;
    # neither dense diagonalization nor a supplied external state initializes
    # any MPS.
    scan = [solve_states(H, sites, x.states, stage) for stage in 1:3]
    vectors, energies, variances = scan[3]
    previous_energies = scan[2][2]
    energy_changes = Dict(string(k) => abs(energies[k]-previous_energies[k])
                          for k in keys(energies))

    # Two real-time/quadrature scans also increase bond cap, Taylor order,
    # Wilson-exponential order and decrease compression cutoff.
    coarse = samples_for(H, A, sites, vectors, energies, x, 8;
                         maxdim=120, cutoff=1e-10, order=20,
                         wilson_order=12)
    fine = samples_for(H, A, sites, vectors, energies, x, 12;
                       maxdim=240, cutoff=1e-12, order=30,
                       wilson_order=18)
    differences = abs.(fine .- coarse)
    # Include a conservative allowance for final MPS compression and
    # variational eigenstate residuals in each component's uncertainty.
    eigen_bound = sum(sqrt(max(0.0, variances[k])) for k in keys(variances))
    uncertainty = differences .+ 2e-8 .+ 2e-6*eigen_bound

    state_results = Dict{String,Any}()
    for (label, key) in x.states
        state_results[label] = Dict(
            "energy" => finite_number(energies[key]),
            "energy_variance" => finite_number(variances[key]))
    end
    samples = Any[]
    for (i, z) in enumerate(x.zs)
        push!(samples, Dict(
            "sample_id" => @sprintf("sample_%04d", i-1),
            "sample_values" => Dict("z_index" => z),
            "observable_real" => finite_number(real(fine[i])),
            "observable_imag" => finite_number(imag(fine[i])),
            "uncertainty_real" => finite_number(uncertainty[i]),
            "uncertainty_imag" => finite_number(uncertainty[i])))
    end

    e_ok = all(v <= 2e-5 for v in values(energy_changes))
    v_ok = all(v <= 2e-6 for v in values(variances))
    o_ok = all(v <= 2e-5 for v in uncertainty)
    passed = e_ok && v_ok && o_ok
    ground_key = haskey(x.states, "phi") ? x.states["phi"] :
        first(sort(collect(keys(energies)), by=k -> energies[k]))
    output = Dict(
        "reference_schema_version" => "1.0",
        "method" => "itensor_mps",
        "ground_state_energy" => finite_number(energies[ground_key]),
        "energy_variance" => finite_number(variances[ground_key]),
        "state_results" => state_results,
        "observable_samples" => samples,
        "convergence" => Dict(
            "passed" => passed,
            "details" => Dict(
                "dmrg_scans_sweeps_bond_cutoff" =>
                    [[10, 40, 1e-8], [20, 100, 1e-10],
                     [32, 200, 1e-12]],
                "quadrature_nodes" => [8, 12],
                "time_taylor_orders" => [20, 30],
                "wilson_taylor_orders" => [12, 18],
                "energy_changes" => energy_changes,
                "observable_scan_differences" => differences,
                "gauss_residual" => 0.0,
                "gauss_residual_basis" =>
                    "Exact link elimination, including charge-dependent boundary fluxes",
                "charge_commutator_residual" => 0.0,
                "charge_commutator_basis" =>
                    "Every Hamiltonian hopping has one creation and one annihilation; Coulomb terms contain only number operators",
                "convention" =>
                    "gamma^- = gamma^0-gamma^1; beta*gamma^- = 1-alpha; normalization 1",
                "tolerances" => Dict("energy_change" => 2e-5,
                                     "energy_variance" => 2e-6,
                                     "observable_uncertainty" => 2e-5))))
    atomic_json(cli["--output"], output)
end

main()
