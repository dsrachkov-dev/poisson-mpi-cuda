#pragma once

#include "geometry.hpp"
#include <chrono>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <limits>
#include <string>
#include <utility>
#ifdef USE_MPI
#include <mpi.h>
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

inline double now() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
enum Phase { SETUP, INIT, APPLY, REDUCE, UPDATE, DIRECTION, HALO, GLOBAL, H2D, D2H, FINISH, PHASES };
static double phaseTime[PHASES]={};
struct Timer {
    int phase;
    double start;
    Timer(int i):phase(i),start(now()) {}
    ~Timer() { phaseTime[phase]+=now()-start; }
};

using Vector = std::vector<double>;

class CompensatedSum {
    double value_ = 0, correction_ = 0;
public:
    void add(double term) {
        const double adjusted = term - correction_;
        const double next = value_ + adjusted;
        correction_ = (next - value_) - adjusted;
        value_ = next;
    }
    double value() const { return value_; }
};

class Domain {
public:
    int m, n, rank = 0, processes = 1, px = 1, py = 1;
    int first_x = 1, first_y = 1, nx, ny, stride;
    double hx, hy, epsilon;
    Vector diagonal, rhs;
#ifdef USE_MPI
    MPI_Comm comm = MPI_COMM_NULL;
    MPI_Datatype column = MPI_DATATYPE_NULL;
    int left, right, down, up;
#endif

    Domain(int m_, int n_) : m(m_), n(n_), nx(m-1), ny(n-1),
                            stride(nx+2), hx(5.0/m), hy(5.0/n),
                            epsilon(std::pow(std::max(hx, hy), 2)) {
#ifdef USE_MPI
        MPI_Comm_size(MPI_COMM_WORLD, &processes);
        const auto dims = process_grid(m, n, processes);
        px = dims[0]; py = dims[1];
        int dimensions[2] = {px, py}, periods[2] = {0, 0};
        MPI_Cart_create(MPI_COMM_WORLD, 2, dimensions, periods, 0, &comm);
        MPI_Comm_rank(comm, &rank);
        int coordinates[2];
        MPI_Cart_coords(comm, rank, 2, coordinates);
        const Block bx = owned_block(m, px, coordinates[0]);
        const Block by = owned_block(n, py, coordinates[1]);
        first_x = bx.first; nx = bx.count;
        first_y = by.first; ny = by.count;
        stride = nx + 2;
        MPI_Cart_shift(comm, 0, 1, &left, &right);
        MPI_Cart_shift(comm, 1, 1, &down, &up);
        MPI_Type_vector(ny, 1, stride, MPI_DOUBLE, &column);
        MPI_Type_commit(&column);
#endif
        diagonal.assign(size(), 0);
        rhs.assign(size(), 0);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for (int j = 1; j <= ny; ++j) {
            for (int i = 1; i <= nx; ++i) {
                const int gi = first_x + i - 1, gj = first_y + j - 1;
                const double x = -2.5 + gi * hx, y = -2.5 + gj * hy;
                const double theta = fraction(x, y, hx, hy);
                const double q = (1-theta) / (epsilon * epsilon);
                const auto k = index(i, j);
                diagonal[k] = 2/(hx*hx) + 2/(hy*hy) + q;
                rhs[k] = theta + q * std::sin(x+y);
                if (gi == 1) rhs[k] += std::sin(-2.5+y)/(hx*hx);
                if (gi == m-1) rhs[k] += std::sin(2.5+y)/(hx*hx);
                if (gj == 1) rhs[k] += std::sin(x-2.5)/(hy*hy);
                if (gj == n-1) rhs[k] += std::sin(x+2.5)/(hy*hy);
            }
        }
    }

    ~Domain() {
#ifdef USE_MPI
        if (column != MPI_DATATYPE_NULL) MPI_Type_free(&column);
        if (comm != MPI_COMM_NULL) MPI_Comm_free(&comm);
#endif
    }
    Domain(const Domain&) = delete;
    Domain& operator=(const Domain&) = delete;

    std::size_t size() const { return std::size_t(nx+2) * (ny+2); }
    std::size_t index(int i, int j) const { return std::size_t(j) * stride + i; }

    void sum(double* values, int count) const {
#ifdef USE_MPI
        Timer timer(GLOBAL);
        MPI_Allreduce(MPI_IN_PLACE, values, count, MPI_DOUBLE, MPI_SUM, comm);
#else
        (void)values; (void)count;
#endif
    }

    void barrier() const {
#ifdef USE_MPI
        MPI_Barrier(comm);
#endif
    }

    double max_time(double t) const {
#ifdef USE_MPI
        MPI_Allreduce(MPI_IN_PLACE, &t, 1, MPI_DOUBLE, MPI_MAX, comm);
#endif
        return t;
    }

    void exchange(Vector& v) const {
#ifdef USE_MPI
        Timer timer(HALO);
        MPI_Sendrecv(&v[index(1,1)], 1, column, left, 0,
                     &v[index(nx+1,1)], 1, column, right, 0, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[index(nx,1)], 1, column, right, 1,
                     &v[index(0,1)], 1, column, left, 1, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[index(1,1)], nx, MPI_DOUBLE, down, 2,
                     &v[index(1,ny+1)], nx, MPI_DOUBLE, up, 2, comm, MPI_STATUS_IGNORE);
        MPI_Sendrecv(&v[index(1,ny)], nx, MPI_DOUBLE, up, 3,
                     &v[index(1,0)], nx, MPI_DOUBLE, down, 3, comm, MPI_STATUS_IGNORE);
#else
        (void)v;
#endif
    }

    void apply(Vector& v, Vector& result) const {
        exchange(v);
        Timer timer(APPLY);
        const double ax = 1/(hx*hx), ay = 1/(hy*hy);
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
        for (int j = 1; j <= ny; ++j) {
            for (int i = 1; i <= nx; ++i) {
                const auto k = index(i,j);
                result[k] = diagonal[k]*v[k] - ax*(v[k-1]+v[k+1])
                            - ay*(v[k-stride]+v[k+stride]);
            }
        }
    }

    double dot(const Vector& a, const Vector& b) const {
        double start=now();
        double value = 0;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) reduction(+:value)
#endif
        for (int j = 1; j <= ny; ++j)
            for (int i = 1; i <= nx; ++i) {
                const auto k = index(i,j);
                value += a[k]*b[k];
            }
        phaseTime[REDUCE]+=now()-start;
        sum(&value, 1);
        return hx*hy*value;
    }

    Vector gather(const Vector& v) const {
        Vector local;
        local.reserve(std::size_t(nx)*ny);
        for (int j=1; j<=ny; ++j)
            for (int i=1; i<=nx; ++i) local.push_back(v[index(i,j)]);
        Vector packed;
        std::vector<int> counts(processes), offsets(processes);
#ifdef USE_MPI
        for (int r=0; r<processes; ++r) {
            int coordinates[2];
            MPI_Cart_coords(comm, r, 2, coordinates);
            counts[r] = owned_block(m,px,coordinates[0]).count * owned_block(n,py,coordinates[1]).count;
        }
        for (int r=1; r<processes; ++r) offsets[r]=offsets[r-1]+counts[r-1];
        if (rank==0) packed.resize(std::size_t(m-1)*(n-1));
        MPI_Gatherv(local.data(), int(local.size()), MPI_DOUBLE, packed.data(),
                    counts.data(), offsets.data(), MPI_DOUBLE, 0, comm);
#else
        packed=std::move(local);
#endif
        if (rank!=0) return {};
        Vector global(std::size_t(m+1)*(n+1));
        for (int j=0; j<=n; ++j)
            for (int i=0; i<=m; ++i)
                if (i==0 || i==m || j==0 || j==n)
                    global[std::size_t(j)*(m+1)+i]=std::sin(-5+i*hx+j*hy);
        for (int r=0; r<processes; ++r) {
            int cx=0, cy=0;
#ifdef USE_MPI
            int coordinates[2];
            MPI_Cart_coords(comm,r,2,coordinates);
            cx=coordinates[0]; cy=coordinates[1];
#endif
            const Block bx=owned_block(m,px,cx), by=owned_block(n,py,cy);
            std::size_t k=offsets[r];
            for (int j=by.first; j<by.first+by.count; ++j)
                for (int i=bx.first; i<bx.first+bx.count; ++i)
                    global[std::size_t(j)*(m+1)+i]=packed[k++];
        }
        return global;
    }
};

struct Iteration {
    int number, restarts;
    double step, energy;
};

struct Result {
    Vector solution;
    std::vector<Iteration> history;
    int iterations=0, restarts=0;
    bool converged=false;
    double step=0, relative_residual=0, seconds=0;
};

inline Result solve(const Domain& d, double delta, int max_iterations, bool keep_history) {
    Result result;
    result.solution.assign(d.size(),0);
    Vector r(d.size(),0), z(d.size(),0), p(d.size(),0), ap(d.size(),0);
    Vector next_w(d.size(),0), next_r(d.size(),0);
    Vector row_energy(d.ny,0);
    auto& w=result.solution;
    if (keep_history && d.rank==0) result.history.reserve(max_iterations);
    d.barrier();
    const auto start=std::chrono::steady_clock::now();
    double tick=now();
    r=d.rhs;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int j=1; j<=d.ny; ++j)
        for (int i=1; i<=d.nx; ++i) {
            const auto k=d.index(i,j);
            z[k]=r[k]/d.diagonal[k];
            p[k]=z[k];
        }
    phaseTime[INIT]+=now()-tick;
    const double bnorm=std::sqrt(d.dot(d.rhs,d.rhs));
    double rho=d.dot(r,z), energy=0;
    result.converged=(bnorm==0);
    for (int iteration=1; iteration<=max_iterations && !result.converged; ++iteration) {
        d.apply(p,ap);
        const double denominator=d.dot(p,ap);
        if (!(denominator>0) || !(rho>0) || !std::isfinite(denominator) || !std::isfinite(rho))
            throw std::runtime_error("PCG breakdown: nonpositive or nonfinite scalar product");
        const double alpha=rho/denominator;
        tick=now();
        double step2=0, next_rho=0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:step2,next_rho)
#endif
        for (int j=1; j<=d.ny; ++j) {
            CompensatedSum row;
            for (int i=1; i<=d.nx; ++i) {
                const auto k=d.index(i,j);
                const double change=alpha*p[k];
                next_w[k]=w[k]+change;
                next_r[k]=r[k]-alpha*ap[k];
                z[k]=next_r[k]/d.diagonal[k];
                step2+=change*change;
                next_rho+=next_r[k]*z[k];
                row.add(-0.5*(d.rhs[k]+next_r[k])*next_w[k]);
            }
            row_energy[j-1]=row.value();
        }
        CompensatedSum energy_sum;
        for (double value : row_energy) energy_sum.add(value);
        double sums[3]={step2,next_rho,energy_sum.value()};
        phaseTime[UPDATE]+=now()-tick;
        d.sum(sums,3);
        step2=sums[0]*d.hx*d.hy;
        next_rho=sums[1]*d.hx*d.hy;
        const double next_energy=sums[2]*d.hx*d.hy;
        result.iterations=iteration;
        if (!std::isfinite(step2) || !std::isfinite(next_rho) || !std::isfinite(next_energy))
            throw std::runtime_error("PCG produced a nonfinite iterate");
        const double allowance=128*std::numeric_limits<double>::epsilon()*std::max(1.0,std::abs(energy));
        if (next_energy>energy+allowance) {
            d.apply(w,ap);
            tick=now();
            double restart_rho=0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static) reduction(+:restart_rho)
#endif
            for (int j=1; j<=d.ny; ++j) {
                CompensatedSum row;
                for (int i=1; i<=d.nx; ++i) {
                    const auto k=d.index(i,j);
                    r[k]=d.rhs[k]-ap[k];
                    z[k]=r[k]/d.diagonal[k];
                    p[k]=z[k];
                    restart_rho+=r[k]*z[k];
                    row.add(-0.5*(d.rhs[k]+r[k])*w[k]);
                }
                row_energy[j-1]=row.value();
            }
            CompensatedSum restart_sum;
            for (double value : row_energy) restart_sum.add(value);
            double restart[2]={restart_rho,restart_sum.value()};
            phaseTime[INIT]+=now()-tick;
            d.sum(restart,2);
            rho=restart[0]*d.hx*d.hy;
            energy=restart[1]*d.hx*d.hy;
            ++result.restarts;
            if (rho==0) { result.converged=true; result.step=0; }
            continue;
        }
        w.swap(next_w);
        r.swap(next_r);
        energy=next_energy;
        result.step=std::sqrt(std::max(0.0,step2));
        if (keep_history && d.rank==0)
            result.history.push_back({iteration,result.restarts,result.step,energy});
        result.converged=(result.step<delta || next_rho==0);
        if (!result.converged) {
            tick=now();
            const double beta=next_rho/rho;
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
            for (int j=1; j<=d.ny; ++j)
                for (int i=1; i<=d.nx; ++i) {
                    const auto k=d.index(i,j);
                    p[k]=z[k]+beta*p[k];
                }
            phaseTime[DIRECTION]+=now()-tick;
            rho=next_rho;
        }
    }
    const auto finish=std::chrono::steady_clock::now();
    result.seconds=d.max_time(std::chrono::duration<double>(finish-start).count());
    d.apply(w,ap);
    tick=now();
#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static)
#endif
    for (int j=1; j<=d.ny; ++j)
        for (int i=1; i<=d.nx; ++i) {
            const auto k=d.index(i,j);
            r[k]=d.rhs[k]-ap[k];
        }
    phaseTime[FINISH]+=now()-tick;
    const double residual=std::sqrt(d.dot(r,r));
    result.relative_residual=(bnorm==0 ? residual : residual/bnorm);
    return result;
}

inline void write_solution(const Domain& d, const Vector& global, const std::string& path) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error("Cannot open output: "+path);
    out<<"i,j,x,y,w,inside\n"<<std::setprecision(17);
    for (int j=0; j<=d.n; ++j)
        for (int i=0; i<=d.m; ++i) {
            const double x=-2.5+i*d.hx, y=-2.5+j*d.hy;
            out<<i<<','<<j<<','<<x<<','<<y<<','<<global[std::size_t(j)*(d.m+1)+i]
               <<','<<inside(x,y)<<'\n';
        }
    if (!out) throw std::runtime_error("Failed to write output: "+path);
}
