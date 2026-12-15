// July geometry. Complex object, pupil, gains and backgrounds all have adjoints.
// Uses the project's pupil, interpolation weights, pixel transfer and LED parameters.
// Build with build.sh. FFTW3 single-precision shared library required.
#include <cmath>
#include <cstdint>
#include <cstring>
#include <cassert>
#include <algorithm>
struct C {float re,im;};
inline C operator+(C a,C b){return {a.re+b.re,a.im+b.im};}
inline C operator*(C a,C b){return {a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re};}
inline C operator*(C a,float b){return {a.re*b,a.im*b};}
inline C conj(C a){return {a.re,-a.im};}
inline C& operator+=(C&a,C b){a=a+b;return a;}
extern "C"{
int fftwf_init_threads();
void fftwf_plan_with_nthreads(int);
using Plan=void*;
Plan fftwf_plan_many_dft(int,const int*,int,C*,const int*,int,int,C*,const int*,int,int,int,unsigned);
Plan fftwf_plan_dft_2d(int,int,C*,C*,int,unsigned);
Plan fftwf_plan_dft_r2c_2d(int,int,float*,C*,unsigned);
Plan fftwf_plan_dft_c2r_2d(int,int,C*,float*,unsigned);
void fftwf_execute(Plan);
}
constexpr int G=1440, F=2*G, N=360, M=N*N, Q=N*(N/2+1), K=132, L=270, D=97;
constexpr int R=G/N;
// Prune rows of the zero-padded oversampled FFT and columns outside every LED stencil.
constexpr int U=640;
alignas(64) static C lines[G*F],columns[U*F],data[U*U],adj[U*U],unp[K*K],buf[M],small[Q],field[M],tmp[K*L];
alignas(64) static float pix[M];
static Plan of,ob,yf,yb,cf,cb,rf,rb;
static int loc[G*G],win[K*K],left[D*K],top[D*K],xr[D*L],yr[D*L];
static C coeff[D*K*K],transfer[Q];
static float pre[G*G];
static float wy[D*K][8],wx[D*K][8],target[D*M];
struct alignas(64) Worker {
alignas(64) C unp[K*K],buf[M],small[Q],field[M],tmp[K*L];
alignas(64) float pix[M];
Plan cf,cb,rf,rb;
};
static Worker workers[2];
alignas(64) static C adj2[U*U],dp2[K*K];
static int init=0;
extern "C" void prepare(const float* pre0,const C* coeff0,const C* trans,const int* xs,const int* ys,
                         const float* w_x,const float* w_y,const float* obs){
    if(!init){
        fftwf_init_threads();fftwf_plan_with_nthreads(2);
        of=fftwf_plan_many_dft(1,&F,G,lines,nullptr,1,F,lines,nullptr,1,F,-1,64);
        ob=fftwf_plan_many_dft(1,&F,G,lines,nullptr,1,F,lines,nullptr,1,F,1,64);
        yf=fftwf_plan_many_dft(1,&F,U,columns,nullptr,1,F,columns,nullptr,1,F,-1,64);
        yb=fftwf_plan_many_dft(1,&F,U,columns,nullptr,1,F,columns,nullptr,1,F,1,64);
        fftwf_plan_with_nthreads(1);
        for(int h=0;h<2;h++){
            auto &a=workers[h];auto &[unp,buf,small,field,tmp,pix,cf,cb,rf,rb]=a;
        cf=fftwf_plan_dft_2d(N,N,buf,buf,-1,64);
        cb=fftwf_plan_dft_2d(N,N,buf,buf,1,64);
        rf=fftwf_plan_dft_r2c_2d(N,N,pix,small,64);
        rb=fftwf_plan_dft_c2r_2d(N,N,small,pix,64);
        }
        init=1;
    }
    for(int n=0;n<G*G;n++){
        loc[n]=(n/G)*F+(n%G+F-G/2)%F;
        pre[n]=pre0[n]*(1.f/G);
    }
    for(int n=0;n<K*K;n++){
        int i=n/K,j=n%K;
        win[n]=(i<K/2?i:i+N-K)*N+(j<K/2?j:j+N-K);
    }
    for(int n=0;n<Q;n++)transfer[n]=trans[n]*(1.f/M);
    for(int n=0;n<D*K*K;n++)coeff[n]=coeff0[n]*(1.f/(R*N));
    for(int n=0;n<D*L;n++){
        xr[n]=(xs[n]+U/2)%F;yr[n]=(ys[n]+U/2)%F*U;
        assert(xr[n]<U && yr[n]<U*U);
        if(n%L!=0)assert(xr[n]==xr[n-1]+1);
    }
    for(int n=0;n<D*K;n++){
        int start_x=0,start_y=0;
        while(start_x<L-8 && w_x[n*L+start_x]==0)start_x++;
        while(start_y<L-8 && w_y[n*L+start_y]==0)start_y++;
        // Some on-grid tiles have a zero at an endpoint of the 8-tap stencil.
        for(int k=start_x+8;k<L;k++)assert(w_x[n*L+k]==0);
        for(int k=start_y+8;k<L;k++)assert(w_y[n*L+k]==0);
        left[n]=start_x;top[n]=start_y;
        for(int k=0;k<8;k++){wx[n][k]=w_x[n*L+start_x+k];wy[n][k]=w_y[n*L+start_y+k];}
    }
    std::memcpy(target,obs,sizeof(target));
}
extern "C" double evaluate(const C* obj,const C* pupil,const float* gain,const float* off,
                  C* dz,C* dp,float* dg,float* db){
    std::memset(lines,0,sizeof(lines));std::memset(dp,0,sizeof(C)*K*K);std::memset(adj,0,sizeof(adj));
    for(int n=0;n<G*G;n++)lines[loc[n]]=obj[n]*pre[n];
    fftwf_execute(of);
    std::memset(columns,0,sizeof(columns));
    for(int i=0;i<G;i+=16)for(int j=0;j<U;j++)
        for(int r=i;r<i+16;r++)columns[j*F+(r+F-G/2)%F]=lines[r*F+(j+F-U/2)%F];
    fftwf_execute(yf);
    for(int i=0;i<U;i+=16)for(int j=0;j<U;j++)
        for(int r=i;r<i+16;r++)data[r*U+j]=columns[j*F+(r+F-U/2)%F];
    double loss=0;
    std::memset(adj2,0,sizeof(adj2));std::memset(dp2,0,sizeof(dp2));
    C* dpbase=dp;
    #pragma omp parallel for num_threads(2) reduction(+:loss)
    for(int h=0;h<2;h++){
    auto &[unp,buf,small,field,tmp,pix,cf,cb,rf,rb]=workers[h];
    C* adj=h?adj2: ::adj; C* dp=h?dp2:dpbase;
    for(int d=h*D/2;d<(h+1)*D/2;d++){
        const int *xs=xr+d*L,*ys=yr+d*L;
        const C* cf0=coeff+d*K*K;
        // Interpolate on the y axis and then on x.
        for(int i=0;i<K;i++){
            int m=d*K+i;
            C *row=tmp+i*L;
            std::memset(row,0,L*sizeof(C));
            for(int t=0;t<8;t++){
                const C* src=data+ys[top[m]+t];float w=wy[m][t];
                int a=std::min(L,F-xs[0]);
                for(int q=0;q<a;q++)row[q]+=src[xs[0]+q]*w;
                for(int q=a;q<L;q++)row[q]+=src[q-a]*w;
            }
        }
        std::memset(buf,0,sizeof(buf));
        for(int i=0;i<K;i++)for(int j=0;j<K;j++){
            int q=d*K+j,ij=i*K+j;
            C z={};const C* u=tmp+i*L+left[q];
            for(int t=0;t<8;t++)z+=u[t]*wx[q][t];
            unp[ij]=z*cf0[ij];buf[win[ij]]=unp[ij]*pupil[ij];
        }
        fftwf_execute(cb);
        std::memcpy(field,buf,sizeof(field));
        for(int n=0;n<M;n++)pix[n]=buf[n].re*buf[n].re+buf[n].im*buf[n].im;
        fftwf_execute(rf);
        for(int n=0;n<Q;n++)small[n]=small[n]*transfer[n];
        fftwf_execute(rb);
        double sum=0,gs=0,bs=0;
        for(int n=0;n<M;n++){
            float v=std::sqrt(pix[n]*gain[d]+off[d]+.01f);
            float err=v-target[d*M+n];sum+=err*err;
            float bgrad=err/v;gs+=pix[n]*bgrad;bs+=bgrad;pix[n]=bgrad*gain[d];
        }
        loss+=sum;dg[d]=gs/(D*M);db[d]=bs/(D*M);
        fftwf_execute(rf);
        for(int n=0;n<Q;n++)small[n]=small[n]*conj(transfer[n]);
        fftwf_execute(rb);
        for(int n=0;n<M;n++)buf[n]=field[n]*(2.f*pix[n]);
        fftwf_execute(cf);
        std::memset(tmp,0,sizeof(tmp));
        for(int i=0;i<K;i++)for(int j=0;j<K;j++){
            int q=d*K+j,ij=i*K+j;
            dp[ij]+=buf[win[ij]]*conj(unp[ij]);
            C z=buf[win[ij]]*conj(cf0[ij]*pupil[ij]);
            C* u=tmp+i*L+left[q];
            for(int t=0;t<8;t++)u[t]+=z*wx[q][t];
        }
        for(int i=0;i<K;i++){
            int m=d*K+i;
            const C *row=tmp+i*L;
            for(int t=0;t<8;t++){
                C* dst=adj+ys[top[m]+t];float w=wy[m][t];
                int a=std::min(L,F-xs[0]);
                for(int q=0;q<a;q++)dst[xs[0]+q]+=row[q]*w;
                for(int q=a;q<L;q++)dst[q-a]+=row[q]*w;
            }
        }
    }
    }
    for(int i=0;i<U*U;i++)adj[i]+=adj2[i];
    for(int q=0;q<K*K;q++) dp[q]=(dp[q]+dp2[q])*(1.f/(D*M));
    std::memset(columns,0,sizeof(columns));
    for(int i=0;i<U;i+=16)for(int j=0;j<U;j++)
        for(int r=i;r<i+16;r++)columns[j*F+(r+F-U/2)%F]=adj[r*U+j];
    fftwf_execute(yb);
    std::memset(lines,0,sizeof(lines));
    for(int i=0;i<G;i+=16)for(int j=0;j<U;j++)
        for(int r=i;r<i+16;r++)lines[r*F+(j+F-U/2)%F]=columns[j*F+(r+F-G/2)%F];
    fftwf_execute(ob);
    for(int n=0;n<G*G;n++){
        dz[n]=lines[loc[n]]*(pre[n]/(D*M));
    }
    return loss/(D*M);
}
