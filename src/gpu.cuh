#pragma once
#include <cuda_runtime.h>

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

struct Buffer {
    double *v;
    explicit Buffer(size_t n) { check(cudaMalloc(&v,n*sizeof(double))); }
    ~Buffer() { cudaFree(v); }
    Buffer(const Buffer&)=delete;
    Buffer& operator=(const Buffer&)=delete;
};

struct Triple { double a,b,c; };

__device__ double warpSum(double x) {
    for (int d=16;d;d/=2) x+=__shfl_down_sync(0xffffffffu,x,d);
    return x;
}

__device__ void emit(double *out,double a,double b,double c) {
    a=warpSum(a); b=warpSum(b); c=warpSum(c);
    int i=(((blockIdx.y*gridDim.x+blockIdx.x)*blockDim.y+threadIdx.y)*blockDim.x+threadIdx.x)/32;
    if ((threadIdx.x&31)==0) {
        out[3*i]=a; out[3*i+1]=b; out[3*i+2]=c;
    }
}

__global__ void reduceTriples(const double *in,int count,double *out) {
    double a=0,b=0,c=0;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<count;i+=blockDim.x*gridDim.x) {
        a+=in[3*i]; b+=in[3*i+1]; c+=in[3*i+2];
    }
    emit(out,a,b,c);
}

__global__ void stencil(int nx,int ny,double ax,double ay,const double *diag,
                        const double *v,double *ap,double *out) {
    int i=blockIdx.x*blockDim.x+threadIdx.x+1;
    int j=blockIdx.y*blockDim.y+threadIdx.y+1;
    double dot=0;
    if (i<=nx && j<=ny) {
        int s=nx+2,k=j*s+i;
        double q=diag[k]*v[k]-ax*(v[k-1]+v[k+1])-ay*(v[k-s]+v[k+s]);
        ap[k]=q;
        dot=q*v[k];
    }
    emit(out,dot,0,0);
}

__global__ void initialize(int n,const double *b,const double *diag,const double *aw,
                           double *r,double *p,double *out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    double a=0,c=0;
    if (k<n && diag[k]>0) {
        double x=b[k]-(aw?aw[k]:0);
        r[k]=x; p[k]=x/diag[k]; a=x*p[k]; c=x*x;
    }
    emit(out,a,c,0);
}

__global__ void update(int n,const double *diag,const double *b,const double *w,
                       const double *r,const double *p,const double *ap,double alpha,
                       double *nw,double *nr,double *out) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    double a=0,h=0,e=0;
    if (k<n && diag[k]>0) {
        double dx=alpha*p[k],x=w[k]+dx,y=r[k]-alpha*ap[k];
        nw[k]=x; nr[k]=y;
        a=y*(y/diag[k]); h=dx*dx; e=-0.5*(b[k]+y)*x;
    }
    emit(out,a,h,e);
}

__global__ void direction(int n,const double *diag,const double *r,double beta,double *p) {
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if (k<n && diag[k]>0) p[k]=r[k]/diag[k]+beta*p[k];
}

struct DeviceSolver {
    const Domain& d;
    int n,blocks,warps;
    dim3 grid;
    Buffer b,diag,w,r,p,ap,nw,nr,partial,temp;
    Vector host;
    DeviceSolver(const Domain& domain):
        d(domain),n(d.size()),blocks((n+255)/256),
        warps(std::max(blocks,((d.nx+31)/32)*((d.ny+7)/8))*8),
        grid((d.nx+31)/32,(d.ny+7)/8),
        b(n),diag(n),w(n),r(n),p(n),ap(n),nw(n),nr(n),
        partial(3*warps),temp(3*((warps+255)/256)*8),host(n,0) {
        double start=now();
        copy(b.v,d.rhs.data(),n,cudaMemcpyHostToDevice);
        copy(diag.v,d.diagonal.data(),n,cudaMemcpyHostToDevice);
        for (double *v : {w.v,p.v,nw.v,r.v,nr.v}) check(cudaMemset(v,0,n*sizeof(double)));
        synced(start,INIT);
    }
    void synced(double start,int phase) {
        check(cudaGetLastError());
        check(cudaDeviceSynchronize());
        phaseTime[phase]+=now()-start;
    }
    void copy(double *dst,const double *src,int count,cudaMemcpyKind kind) {
        double start=now();
        check(cudaMemcpy(dst,src,count*sizeof(double),kind));
        phaseTime[kind==cudaMemcpyHostToDevice?H2D:D2H]+=now()-start;
    }
    Triple reduce(int count) {
        double start=now();
        double *in=partial.v,*out=temp.v;
        while (count>32) {
            int nb=(count+255)/256;
            reduceTriples<<<nb,256>>>(in,count,out);
            count=nb*8;
            std::swap(in,out);
        }
        reduceTriples<<<1,32>>>(in,count,out);
        synced(start,REDUCE);
        double x[3];
        copy(x,out,3,cudaMemcpyDeviceToHost);
        d.sum(x,3);
        double h=d.hx*d.hy;
        return {x[0]*h,x[1]*h,x[2]*h};
    }
    void halo(double *v,bool send) {
        double start=now();
        for (int side=0;side<4;++side) {
            int peer=side==0?d.left:side==1?d.right:side==2?d.down:d.up;
            if (peer==MPI_PROC_NULL) continue;
            bool col=side<2;
            int edge=side%2?(col?d.nx:d.ny)+(send?0:1):(send?1:0);
            size_t k=col?d.index(edge,1):d.index(1,edge);
            double *a=v+k,*h=host.data()+k;
            size_t pitch=d.stride*sizeof(double);
            check(cudaMemcpy2D(send?h:a,pitch,send?a:h,pitch,
                (col?1:d.nx)*sizeof(double),col?d.ny:1,
                send?cudaMemcpyDeviceToHost:cudaMemcpyHostToDevice));
        }
        phaseTime[send?D2H:H2D]+=now()-start;
    }
    void apply(double *v) {
        if (d.processes>1) {
            halo(v,true);
            d.exchange(host);
            halo(v,false);
        }
        double start=now();
        stencil<<<grid,dim3(32,8)>>>(d.nx,d.ny,1/(d.hx*d.hx),1/(d.hy*d.hy),
                                     diag.v,v,ap.v,partial.v);
        synced(start,APPLY);
    }
    Triple reset(bool from_w) {
        if (from_w) apply(w.v);
        double start=now();
        initialize<<<blocks,256>>>(n,b.v,diag.v,from_w?ap.v:nullptr,r.v,p.v,partial.v);
        synced(start,INIT);
        return reduce(blocks*8);
    }
};

inline Result solve_gpu(const Domain& d,double delta,int limit,bool history) {
    int devices=0;
    check(cudaGetDeviceCount(&devices));
    MPI_Comm local;
    MPI_Comm_split_type(d.comm,MPI_COMM_TYPE_SHARED,d.rank,MPI_INFO_NULL,&local);
    int id,workers;
    MPI_Comm_rank(local,&id);
    MPI_Comm_size(local,&workers);
    MPI_Comm_free(&local);
    if (devices<workers) throw std::runtime_error("Need one visible GPU per local rank");
    check(cudaSetDevice(id));
    cudaDeviceProp prop;
    check(cudaGetDeviceProperties(&prop,id));
    std::cerr<<"rank "<<d.rank<<" GPU "<<id<<" "<<prop.name<<" bytes "<<prop.totalGlobalMem<<"\n";
    Result result;
    DeviceSolver g(d);
    d.barrier();
    double begin=now();
    Triple initial=g.reset(false);
    double rho=initial.a,energy=0;
    result.converged=initial.b==0;
    for (int it=1;it<=limit && !result.converged;++it) {
        result.iterations=it;
        g.apply(g.p.v);
        double denom=g.reduce(g.grid.x*g.grid.y*8).a;
        if (!(rho>0 && denom>0)) throw std::runtime_error("Invalid PCG product");
        double start=now();
        update<<<g.blocks,256>>>(g.n,g.diag.v,g.b.v,g.w.v,g.r.v,g.p.v,g.ap.v,
                                  rho/denom,g.nw.v,g.nr.v,g.partial.v);
        g.synced(start,UPDATE);
        Triple next=g.reduce(g.blocks*8);
        if (!std::isfinite(next.a+next.b+next.c)) throw std::runtime_error("Invalid GPU iterate");
        if (next.c>energy+128*std::numeric_limits<double>::epsilon()*std::max(1.,std::abs(energy))) {
            rho=g.reset(true).a;
            ++result.restarts;
            if (rho==0) result.converged=true;
            continue;
        }
        std::swap(g.w.v,g.nw.v);
        std::swap(g.r.v,g.nr.v);
        energy=next.c;
        result.step=std::sqrt(next.b);
        if (history && !d.rank) result.history.push_back({it,result.restarts,result.step,energy});
        result.converged=result.step<delta || next.a==0;
        if (!result.converged) {
            start=now();
            direction<<<g.blocks,256>>>(g.n,g.diag.v,g.r.v,next.a/rho,g.p.v);
            g.synced(start,DIRECTION);
            rho=next.a;
        }
    }
    result.seconds=d.max_time(now()-begin);
    double norm2=g.reset(true).b;
    result.relative_residual=std::sqrt(initial.b?norm2/initial.b:norm2);
    result.solution.resize(g.n);
    g.copy(result.solution.data(),g.w.v,g.n,cudaMemcpyDeviceToHost);
    return result;
}
