// Fixed-geometry CPU implementation of the ImAGeD forward model and its amplitude adjoint.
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
using Plan=void*;
Plan fftwf_plan_dft_2d(int,int,C*,C*,int,unsigned);
Plan fftwf_plan_dft_r2c_2d(int,int,float*,C*,unsigned);
Plan fftwf_plan_dft_c2r_2d(int,int,C*,float*,unsigned);
void fftwf_execute(Plan);
}
constexpr int G=576, F=2*G, N=144, M=N*N, Q=N*(N/2+1), K=70, L=146, D=97;
constexpr int R=G/N;
alignas(64) static C data[F*F],adj[F*F],buf[M],small[Q],field[M],tmp[K*L];
alignas(64) static float pix[M];
static Plan of,ob,cf,cb,rf,rb;
static int loc[G*G],win[K*K],left[D*K],top[D*K],xr[D*L],yr[D*L];
static C coeff[D*K*K],pre[G*G],transfer[Q];
static float wy[D*K][8],wx[D*K][8],gain[D],off[D],target[D*M];
static int init=0;
extern "C" void prepare(const C* pre0,const C* coeff0,const C* trans,const int* xs,const int* ys,
                         const float* w_x,const float* w_y,const float* g,const float* b,const float* obs){
    if(!init){
        of=fftwf_plan_dft_2d(F,F,data,data,-1,64);
        ob=fftwf_plan_dft_2d(F,F,adj,adj,1,64);
        cf=fftwf_plan_dft_2d(N,N,buf,buf,-1,64);
        cb=fftwf_plan_dft_2d(N,N,buf,buf,1,64);
        rf=fftwf_plan_dft_r2c_2d(N,N,pix,small,64);
        rb=fftwf_plan_dft_c2r_2d(N,N,small,pix,64);
        init=1;
    }
    for(int n=0;n<G*G;n++){
        loc[n]=((n/G+F-G/2)%F)*F+(n%G+F-G/2)%F;
        pre[n]=pre0[n]*(1.f/G);
    }
    for(int n=0;n<K*K;n++){
        int i=n/K,j=n%K;
        win[n]=(i<K/2?i:i+N-K)*N+(j<K/2?j:j+N-K);
    }
    for(int n=0;n<Q;n++)transfer[n]=trans[n]*(1.f/M);
    for(int n=0;n<D*K*K;n++)coeff[n]=coeff0[n]*(1.f/(R*N));
    for(int n=0;n<D*L;n++){xr[n]=xs[n];yr[n]=ys[n]*F;}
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
    std::memcpy(gain,g,sizeof(gain));std::memcpy(off,b,sizeof(off));std::memcpy(target,obs,sizeof(target));
}
extern "C" double evaluate(const float* amp,float* da){
    std::memset(data,0,sizeof(data));std::memset(adj,0,sizeof(adj));
    for(int n=0;n<G*G;n++)data[loc[n]]=pre[n]*amp[n];
    fftwf_execute(of);
    double loss=0;
    for(int d=0;d<D;d++){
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
            buf[win[ij]]=z*cf0[ij];
        }
        fftwf_execute(cb);
        std::memcpy(field,buf,sizeof(field));
        for(int n=0;n<M;n++)pix[n]=buf[n].re*buf[n].re+buf[n].im*buf[n].im;
        fftwf_execute(rf);
        for(int n=0;n<Q;n++)small[n]=small[n]*transfer[n];
        fftwf_execute(rb);
        float sum=0;
        for(int n=0;n<M;n++){
            float v=std::sqrt(pix[n]*gain[d]+off[d]+.01f);
            float err=v-target[d*M+n];sum+=err*err;
            pix[n]=err/v*gain[d];
        }
        loss+=sum;
        fftwf_execute(rf);
        for(int n=0;n<Q;n++)small[n]=small[n]*conj(transfer[n]);
        fftwf_execute(rb);
        for(int n=0;n<M;n++)buf[n]=field[n]*(2.f*pix[n]);
        fftwf_execute(cf);
        std::memset(tmp,0,sizeof(tmp));
        for(int i=0;i<K;i++)for(int j=0;j<K;j++){
            int q=d*K+j,ij=i*K+j;
            C z=buf[win[ij]]*conj(cf0[ij]);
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
    fftwf_execute(ob);
    for(int n=0;n<G*G;n++){
        C z=adj[loc[n]];da[n]=(z.re*pre[n].re+z.im*pre[n].im)/(D*M);
    }
    return loss/(D*M);
}
