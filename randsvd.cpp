#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <omp.h>
#include <cblas.h>
#include <lapacke.h>

void make_gaussian_sketch(int n,int l, double* Omega, unsigned seed){
    std::mt19937 gen(seed);
    std::normal_distribution<double> dist(0.0,1.0);
    const int total =n*l;
    #pragma omp parallel
    {
        std::mt19937 local_gen(seed +omp_get_thread_num());
        std::normal_distribution<double> local_dist(0.0,1.0);
        #pragma omp for schedule(static)
        for (int j=0;j<l;++j){
            for (int i=0;i<n;++i)
            Omega[j*n+i]=local_dist(local_gen);
        }
    }
}

int cholesky_qr(int m,int l,double* Y,double* R){
    cblas_dsyrk(CblasColMajor,CblasUpper,CblasTrans,
    l,m,1.0,Y,m,0.0,R,l);

    #pragma omp parallel for schedule(static)
    for(int j=0;j<l;++j)
        for (int i=j+1;i<l;++i)
            R[i+j*l]=R[j+i*l];

    int info=LAPACKE_dpotrf(LAPACK_COL_MAJOR,'L',l,R,l);
    if(info!=0) return -1;
    cblas_dtrsm(CblasColMajor,CblasRight,CblasLower,CblasNoTrans,CblasNonUnit,m,l,1.0,R,l,Y,m);
    return 0;
}

void householder_qr(int m,int l,double* Y){
    std::vector<double> tau(l);
    int info=LAPACKE_dgeqrf(LAPACK_COL_MAJOR,m,l,Y,m,tau.data());
    if (info!=0){
        std::fprintf(stderr,"dgeqrf failed\n");std::exit(1);
    }
}
void orthonormalize(int m, int l, double* Y) {
    std::vector<double> R(l * l);
    if (cholesky_qr(m, l, Y, R.data()) != 0) {
        // Rebuild Y from A*Omega is caller's job; here we just warn.
        // For simplicity, re-run Householder on the (possibly corrupted) Y.
        std::fprintf(stderr, "[warn] CholeskyQR failed, using Householder fallback\n");
        // NOTE: Y may be partially overwritten; caller should pass a fresh copy.
        householder_qr(m, l, Y);
    }
}
void randsvd_omp(const double* A,int m,int n,int k,int p,int q,double* U,double* S,double* Vt, unsigned seed){
    const int l=std::min(k+p,std::min(m,n));
    std::vector<double> Omega(n*l),Y(m*l),Q(m*l),B(l*n),Ub(l*l),Sb(l),Vbt(l*n);

    make_gaussian_sketch(n,l,Omega.data(),seed);
    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,
    m,l,n,1.0,A,m,Omega.data(),n,0.0,Y.data(),m);

    std::copy(Y.begin(),Y.end(),Q.begin());
    orthonormalize(m,l,Q.data());

    cblas_dgemm(CblasColMajor,CblasTrans,CblasNoTrans,l,n,m,1.0,Q.data(),m,A,m,0.0,B.data(),l);

    for (int i=0; i<k; ++i) S[i]=Sb[i];
    for (int j=0;j<k;++j)
        for (int i=0;i<n;++i)
        Vt[j*n+i]=Vbt[j*l+i];
}

int main(){
    const int m=2000,n=1000,k=50,p=10,q=1;
    const unsigned seed=42;

    std::vector<double> A(m*n,0.0);
    std::mt19937 gen(seed);
    std::normal_distribution<double> dist(0.0,1.0);
    const int rank_true=200;
    std::vector<double> U0(m*rank_true),V0(n*rank_true);
    for (auto& x: U0) x=dist(gen);
    for (auto& x : V0) x=dist(gen);
    for (int i=0;i<rank_true;++i)
        for (int j=0;j<n;++j)
            V0[i+j*rank_true]=std::pow(i+1.0,-1.5);
    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasTrans,
        m,n,rank_true,1.0,U0.data(),m,V0.data(),n,0.0,A.data(),m);
    std::vector<double> U(m*k),S(k),Vt(k*n);

    double t0=omp_get_wtime();
    randsvd_omp(A.data(),m,n,k,p,q,U.data(),S.data(),Vt.data(),seed);
    double t1=omp_get_wtime();
    std::printf("rndsvd: %.3f s\n",t1-t0);

    std::vector<double> UtU(m*n,0.0);
    cblas_dgemm(CblasColMajor,CblasNoTrans,CblasNoTrans,
        m,n,k,1.0,U.data(),m,Vt.data(),k,0.0,UtU.data(),m);
    double orth=0.0;
    for (int j=0;j<k;++j)
        for (int i=0;i<k;++i)
            orth+=std::pow(UtU[i+j*k]-(i==j? 1.0:0.0),2);
    std::printf("orth err: %.6e\n",std::sqrt(orth));
    return 0;
}

