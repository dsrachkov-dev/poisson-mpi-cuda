#include "solver.hpp"
#include <iostream>

struct Options {
    int m=80, n=80, max_iterations=0;
    double delta=1e-8;
    std::string output, history;
    bool help=false;
};

int positive_int(const std::string& text) {
    std::size_t end=0;
    const int value=std::stoi(text,&end);
    if (end!=text.size() || value<=0) throw std::runtime_error("Expected a positive integer: "+text);
    return value;
}

Options parse(int argc, char** argv) {
    Options o;
    for (int k=1; k<argc; ++k) {
        const std::string key=argv[k];
        if (key=="--help") { o.help=true; continue; }
        if (++k==argc) throw std::runtime_error("Missing value for "+key);
        const std::string value=argv[k];
        if (key=="--m") o.m=positive_int(value);
        else if (key=="--n") o.n=positive_int(value);
        else if (key=="--max-iterations") o.max_iterations=positive_int(value);
        else if (key=="--delta") {
            std::size_t end=0;
            o.delta=std::stod(value,&end);
            if (end!=value.size() || !std::isfinite(o.delta) || o.delta<=0)
                throw std::runtime_error("delta must be finite and positive");
        } else if (key=="--output") o.output=value;
        else if (key=="--history") o.history=value;
        else throw std::runtime_error("Unknown option: "+key);
    }
    if (o.m<2 || o.n<2 || (static_cast<long long>(o.m)+1)*(static_cast<long long>(o.n)+1)>std::numeric_limits<int>::max())
        throw std::runtime_error("Invalid grid size");
    const int unknowns=(o.m-1)*(o.n-1);
    if (o.max_iterations==0) o.max_iterations=unknowns;
    if (o.max_iterations>unknowns) throw std::runtime_error("Iteration limit exceeds number of unknowns");
    return o;
}

int run(int argc, char** argv) {
    const Options o=parse(argc,argv);
    int rank=0;
#ifdef USE_MPI
    MPI_Comm_rank(MPI_COMM_WORLD,&rank);
#endif
    if (o.help) {
        if (rank==0) std::cout<<"Options: --m 80 --n 80 --delta 1e-8 --max-iterations K "
                                 "--output solution.csv --history history.csv\n";
        return 0;
    }
    int threads=1;
#ifdef _OPENMP
    omp_set_dynamic(0);
#pragma omp parallel
    {
#pragma omp single
        threads=omp_get_num_threads();
    }
#endif
    const Domain d(o.m,o.n);
    const Result result=solve(d,o.delta,o.max_iterations,!o.history.empty());
    if (!o.output.empty()) {
        const Vector global=d.gather(result.solution);
        if (d.rank==0) write_solution(d,global,o.output);
    }
    if (d.rank==0) {
        if (!o.history.empty()) {
            std::ofstream out(o.history);
            if (!out) throw std::runtime_error("Cannot open history: "+o.history);
            out<<"iteration,restarts,step_norm,energy\n"<<std::setprecision(17);
            for (const auto& h : result.history)
                out<<h.number<<','<<h.restarts<<','<<h.step<<','<<h.energy<<'\n';
            if (!out) throw std::runtime_error("Failed to write history");
        }
#if defined(USE_MPI) && defined(_OPENMP)
        const char* mode="hybrid";
#elif defined(USE_MPI)
        const char* mode="mpi";
#elif defined(_OPENMP)
        const char* mode="omp";
#else
        const char* mode="seq";
#endif
        std::cout<<"mode,m,n,processes,threads,px,py,delta,epsilon,iterations,restarts,seconds,step_norm,relative_residual,converged\n";
        std::cout<<std::setprecision(17)<<mode<<','<<o.m<<','<<o.n<<','<<d.processes<<','<<threads
                 <<','<<d.px<<','<<d.py<<','<<o.delta<<','<<d.epsilon<<','<<result.iterations
                 <<','<<result.restarts<<','<<result.seconds<<','<<result.step
                 <<','<<result.relative_residual<<','<<int(result.converged)<<'\n';
    }
    return result.converged ? 0 : 2;
}

int main(int argc, char** argv) {
#ifdef USE_MPI
    int provided=0;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    if (provided<MPI_THREAD_FUNNELED) {
        std::cerr<<"MPI_THREAD_FUNNELED is required\n";
        MPI_Abort(MPI_COMM_WORLD,1);
    }
#endif
    int status=0;
    try { status=run(argc,argv); }
    catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        status=1;
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD,status);
#endif
    }
#ifdef USE_MPI
    MPI_Finalize();
#endif
    return status;
}
