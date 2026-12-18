#include "solver.hpp"
#include <iostream>

void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}

void test_geometry() {
    require(fraction(0,0,0.2,0.2)==1,"interior cell");
    require(fraction(2.3,2.3,0.1,0.1)==0,"exterior cell");
    require(std::abs(fraction(0,1,0.2,0.2)-0.5)<1e-14,"horizontal cut");
    require(std::abs(fraction(1,1,0.2,0.2)-0.375)<1e-14,"two intersecting cuts");
    require(std::abs(fraction(1.5,0.5,0.2,0.2)-0.5)<1e-14,"diagonal cut");
    for (int n : {20,37,40,80,160}) {
        const double h=5.0/n;
        double area=0;
        for (int j=1; j<n; ++j)
            for (int i=1; i<n; ++i) area+=h*h*fraction(-2.5+i*h,-2.5+j*h,h,h);
        require(std::abs(area-7)<1e-10,"total polygon area");
    }
}

void test_partition() {
    for (auto grid : {std::array<int,2>{{80,80}}, {{400,600}}, {{800,1200}}}) {
        for (int processes : {1,2,4,8,16,32}) {
            const auto dims=process_grid(grid[0],grid[1],processes);
            long long total=0;
            int minx=1000000,maxx=0,miny=1000000,maxy=0;
            for (int cx=0; cx<dims[0]; ++cx)
                for (int cy=0; cy<dims[1]; ++cy) {
                    const Block bx=owned_block(grid[0],dims[0],cx);
                    const Block by=owned_block(grid[1],dims[1],cy);
                    total+=bx.count*by.count;
                    minx=std::min(minx,bx.count); maxx=std::max(maxx,bx.count);
                    miny=std::min(miny,by.count); maxy=std::max(maxy,by.count);
                    const int dx=cut(grid[0],dims[0],cx+1)-cut(grid[0],dims[0],cx)+1;
                    const int dy=cut(grid[1],dims[1],cy+1)-cut(grid[1],dims[1],cy)+1;
                    require(2*dx>=dy && 2*dy>=dx,"domain aspect ratio");
                }
            require(total==static_cast<long long>(grid[0]-1)*(grid[1]-1),"coverage");
            require(maxx-minx<=1 && maxy-miny<=1,"balanced ownership");
            for (int axis=0; axis<2; ++axis) {
                int next=1;
                for (int c=0; c<dims[axis]; ++c) {
                    const Block b=owned_block(grid[axis],dims[axis],c);
                    require(b.first==next,"partition has gap or overlap");
                    next+=b.count;
                }
                require(next==grid[axis],"partition endpoint");
            }
        }
    }
}

void test_operator_and_solver() {
    Domain d(24,30);
    Vector a(d.size(),0), b(d.size(),0), aa(d.size(),0), ab(d.size(),0);
    for (int j=1; j<=d.ny; ++j)
        for (int i=1; i<=d.nx; ++i) {
            a[d.index(i,j)]=std::sin(0.13*i+0.21*j);
            b[d.index(i,j)]=std::cos(0.17*i-0.31*j);
        }
    d.apply(a,aa); d.apply(b,ab);
    const double lhs=d.dot(a,ab), rhs=d.dot(aa,b);
    require(std::abs(lhs-rhs)<1e-10*std::max(1.0,std::abs(lhs)),"operator symmetry");
    require(d.dot(a,aa)>0,"positive definiteness");
    double energy=0;
    for (int j=1; j<=d.ny; ++j)
        for (int i=0; i<=d.nx; ++i)
            energy+=std::pow(a[d.index(i+1,j)]-a[d.index(i,j)],2)/(d.hx*d.hx);
    for (int j=0; j<=d.ny; ++j)
        for (int i=1; i<=d.nx; ++i)
            energy+=std::pow(a[d.index(i,j+1)]-a[d.index(i,j)],2)/(d.hy*d.hy);
    for (int j=1; j<=d.ny; ++j)
        for (int i=1; i<=d.nx; ++i) {
            const auto k=d.index(i,j);
            energy+=(d.diagonal[k]-2/(d.hx*d.hx)-2/(d.hy*d.hy))*a[k]*a[k];
        }
    require(std::abs(energy*d.hx*d.hy-d.dot(a,aa))<1e-9,"discrete energy identity");
    d.rhs=aa;
    const Result result=solve(d,1e-12,(d.m-1)*(d.n-1),true);
    require(result.converged,"manufactured discrete solve convergence");
    double error=0;
    for (int j=1; j<=d.ny; ++j)
        for (int i=1; i<=d.nx; ++i) {
            const auto k=d.index(i,j);
            error=std::max(error,std::abs(result.solution[k]-a[k]));
        }
    require(error<1e-10,"manufactured discrete solution error");
    require(result.relative_residual<1e-11,"true residual");
    d.rhs.assign(d.size(),0);
    const Result zero=solve(d,1e-8,(d.m-1)*(d.n-1),false);
    require(zero.converged && zero.iterations==0,"zero rhs");
}

int main() {
    try {
        test_geometry(); test_partition(); test_operator_and_solver();
        std::cout<<"Geometry, decomposition, operator and PCG: OK\n";
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n'; return 1;
    }
}
