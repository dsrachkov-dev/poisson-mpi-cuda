#include "solver.hpp"
#include <iostream>
#include <sstream>

static std::ostringstream metrics;
static double programStart, solveEnd;
#ifdef USE_GPU
#include "gpu.cuh"
#endif

struct Options {
    int m=80, n=80, max_iterations=0;
    double delta=1e-8;
    std::string output, history;
    bool help=false, fixed=false;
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
        if (key=="--fixed-steps") { o.fixed=true; continue; }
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
    if (o.fixed && !o.max_iterations) throw std::runtime_error("--fixed-steps requires --max-iterations");
    if (o.max_iterations==0) o.max_iterations=unknowns;
    if (o.max_iterations>unknowns) throw std::runtime_error("Iteration limit exceeds number of unknowns");
    return o;
}

int run(int argc, char** argv) {
    double begin=now();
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
    phaseTime[SETUP]=now()-begin;
#ifdef USE_GPU
    const Result result=solve_gpu(d,o.delta,o.max_iterations,!o.history.empty());
#else
    const Result result=solve(d,o.delta,o.max_iterations,!o.history.empty());
#endif
    solveEnd=now();
    double elapsed=d.max_time(now()-begin);
#ifdef USE_MPI
    MPI_Allreduce(MPI_IN_PLACE,phaseTime,PHASES,MPI_DOUBLE,MPI_MAX,d.comm);
#endif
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
#ifdef USE_GPU
        const char* mode="gpu";
#elif defined(USE_MPI) && defined(_OPENMP)
        const char* mode="hybrid";
#elif defined(USE_MPI)
        const char* mode="mpi";
#elif defined(_OPENMP)
        const char* mode="omp";
#else
        const char* mode="seq";
#endif
        metrics<<"mode,m,n,processes,threads,px,py,delta,epsilon,iterations,restarts,seconds,step_norm,relative_residual,converged,total,setup,init,apply,reduce,update,direction,halo,global,h2d,d2h,finish,program,mpi_init,teardown,mpi_finalize\n";
        metrics<<std::setprecision(17)<<mode<<','<<o.m<<','<<o.n<<','<<d.processes<<','<<threads
                 <<','<<d.px<<','<<d.py<<','<<o.delta<<','<<d.epsilon<<','<<result.iterations
                 <<','<<result.restarts<<','<<result.seconds<<','<<result.step
                 <<','<<result.relative_residual<<','<<int(result.converged)<<','<<elapsed;
        for (double t:phaseTime) metrics<<','<<t;

    }
    if (o.fixed) return result.iterations==o.max_iterations && !result.restarts ? 0 : 2;
    return result.converged ? 0 : 2;
}

int main(int argc, char** argv) {
    programStart=now();
#ifdef USE_MPI
    int provided=0;
    MPI_Init_thread(&argc,&argv,MPI_THREAD_FUNNELED,&provided);
    if (provided<MPI_THREAD_FUNNELED) {
        std::cerr<<"MPI_THREAD_FUNNELED is required\n";
        MPI_Abort(MPI_COMM_WORLD,1);
    }
#endif
    const double ready=now();
    int status=0;
    try { status=run(argc,argv); }
    catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        status=1;
#ifdef USE_MPI
        MPI_Abort(MPI_COMM_WORLD,status);
#endif
    }
    double endRun=now(), init=0, finalize=0;
#ifdef USE_MPI
    init=ready-programStart;
    MPI_Finalize();
    finalize=now()-endRun;
#else
    (void)ready;
#endif
    const double end=now();
    if (!metrics.str().empty())
        std::cout<<metrics.str()<<std::setprecision(17)<<','<<end-programStart<<','<<init
                 <<','<<endRun-solveEnd<<','<<finalize<<'\n';
    return status;
}
