using ITensors, ITensorMPS, CUDA, Adapt, LinearAlgebra
BLAS.set_num_threads(1)
function initial_state(path, sites)
    open(path) do io
        n = parse(Int, readline(io))
        @assert n == length(sites)
        links = Index[]
        for i in 1:n-1
            blocks = Pair{QN,Int}[]
            for _ in 1:parse(Int, readline(io))
                nf, sz, d = parse.(Int, split(readline(io)))
                push!(blocks, QN(("Sz",sz),("Nf",nf,-1))=>d)
            end
            push!(links,Index(blocks;tags="Link,l=$i"))
        end
        tensors = ITensor[]
        for i in 1:n
            inds = Index[]
            i > 1 && push!(inds, links[i-1])
            push!(inds, sites[i])
            i < n && push!(inds, dag(links[i]))
            flux = i == n ? QN(("Sz",0),("Nf",n,-1)) : QN()
            t = ITensor(Float64, flux, inds...)
            for _ in 1:parse(Int, readline(io))
                a,b,c,v = split(readline(io))
                indices = Int[]
                i > 1 && push!(indices,parse(Int,a))
                push!(indices,parse(Int,b))
                i < n && push!(indices,parse(Int,c))
                t[indices...] = parse(Float64,v)
            end
            push!(tensors,t)
        end
        MPS(tensors)
    end
end

function benchmark(path,lx,ly,rounds,expected)
    sites = siteinds("Electron",lx*ly;conserve_qns=true)
    psi = initial_state(path,sites)
    ops = OpSum()
    label(x,y) = (y-1)*lx + (isodd(y) ? x : lx-x+1)
    for y in 1:ly,x in 1:lx
        i = label(x,y)
        ops += 4.,"Nupdn",i
        for (a,b) in ((x+1,y),(x,y+1))
            (a>lx || b>ly) && continue
            j=label(a,b)
            for (create,destroy) in (("Cdagup","Cup"),("Cdagdn","Cdn"))
                ops += -1.,create,i,destroy,j
                ops += -1.,create,j,destroy,i
            end
        end
    end
    h = MPO(ops,sites)
    initial = inner(psi',h,psi)/inner(psi,psi)
    println("initial_energy ",initial," initial_norm ",inner(psi,psi)); flush(stdout)
    @assert abs(initial-expected) < 1e-8
    gh,gpsi = adapt(CuArray,h),adapt(CuArray,psi)
    gpu_block(t) = ITensors.NDTensors.data(ITensors.storage(t)) isa CuArray
    @assert all(gpu_block,gh) && all(gpu_block,gpsi)
    @assert eltype(gh[1]) == Float64 && eltype(gpsi[1]) == Float64
    CUDA.synchronize()
    start = time_ns()
    e,out = dmrg(gh,gpsi;nsweeps=rounds,maxdim=79,cutoff=1e-10,
                 eigsolve_tol=1e-7,eigsolve_krylovdim=12,eigsolve_maxiter=40,outputlevel=1)
    CUDA.synchronize()
    seconds=(time_ns()-start)/1e9
    @assert all(gpu_block,out)
    result=adapt(Array,out)
    norm2=inner(result,result)
    energy=inner(result',h,result)/norm2
    println("seconds ",seconds," energy ",energy," norm ",norm2," maxdim ",maxlinkdim(out))
    @assert abs(norm2-1)<1e-8 && maxlinkdim(out)<=79
end
for (file,lx,ly,rounds,expected) in (("tiny.txt",2,2,1,parse(Float64,ARGS[1])),("state.txt",6,6,4,-21.211155692792))
    benchmark(file,lx,ly,rounds,expected)
end
