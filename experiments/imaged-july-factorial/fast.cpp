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
using Plan=void*;
Plan fftwf_plan_many_dft(int,const int*,int,C*,const int*,int,int,C*,const int*,int,int,int,unsigned);
Plan fftwf_plan_dft_2d(int,int,C*,C*,int,unsigned);
Plan fftwf_plan_dft_r2c_2d(int,int,float*,C*,unsigned);
Plan fftwf_plan_dft_c2r_2d(int,int,C*,float*,unsigned);
void fftwf_execute(Plan);
}
constexpr int G=896,F=1792,N=224,M=N*N,Q=N*(N/2+1),K=80,L=2*K+6,D=97,U=480,S=4;
constexpr int P=92;
alignas(64) static C lines[G*F],columns[U*F],data[U*U],adj[U*U],unp[S][K*K],buf[M],small[Q],field[S][M],tmp[K*L];
alignas(64) static float pix[M],pre[G*G],target[D*M];
static C transfer[Q];
static Plan of,ob,yf,yb,cf,cb,rf,rb;
static int loc[G*G],win[K*K],pidx[K*K],init=0;
constexpr int T=8192;
static float kw[T+1][8],kd[T+1][8];
static float coeff[K*K];
extern "C" void prepare(const float* pre0,const C* trans,const float* obs){
 if(!init){
    of=fftwf_plan_many_dft(1,&F,G,lines,nullptr,1,F,lines,nullptr,1,F,-1,64);
    ob=fftwf_plan_many_dft(1,&F,G,lines,nullptr,1,F,lines,nullptr,1,F,1,64);
    yf=fftwf_plan_many_dft(1,&F,U,columns,nullptr,1,F,columns,nullptr,1,F,-1,64);
    yb=fftwf_plan_many_dft(1,&F,U,columns,nullptr,1,F,columns,nullptr,1,F,1,64);
    cf=fftwf_plan_dft_2d(N,N,buf,buf,-1,64);
    cb=fftwf_plan_dft_2d(N,N,buf,buf,1,64);
    rf=fftwf_plan_dft_r2c_2d(N,N,pix,small,64);
    rb=fftwf_plan_dft_c2r_2d(N,N,small,pix,64);
    const double beta=M_PI*std::sqrt(36.-.8);
    for(int j=0;j<=T;j++)for(int t=0;t<8;t++){
        double x=j*1./T+3-t,r=std::sqrt(std::max(0.,1-x*x/16)),u=beta*r;
        kw[j][t]=std::cyl_bessel_i(0.,u);
        kd[j][t]=beta*x/8*(r>0?std::cyl_bessel_i(1.,u)/r:beta*.5);
    }
    for(int n=0;n<G*G;n++)loc[n]=(n/G)*F+(n%G+F-G/2)%F;
    for(int n=0;n<K*K;n++){
        int i=n/K-K/2,j=n%K-K/2;
        win[n]=((i+N)%N)*N+(j+N)%N;
        pidx[n]=((i+P)%P)*P+(j+P)%P;
        coeff[n]=((i+j)&1?-1.f:1.f)/G;
    }
    init=1;
 }
 for(int n=0;n<G*G;n++)pre[n]=pre0[n]*(1.f/G);
 for(int n=0;n<Q;n++)transfer[n]=trans[n]*(1.f/M);
 std::memcpy(target,obs,sizeof(target));
}
struct Interp{
    float w[8],grad[8];int first;
    void set(double shift){
        double u=-2*shift,fl=std::floor(u),v=(u-fl)*T;
        int j=std::min(T-1,(int)v);
        first=U/2-K+(int)fl-3;
        assert(first>=0 && first+L<=U);
        for(int t=0;t<8;t++){
            w[t]=kw[j][t]+(kw[j+1][t]-kw[j][t])*(v-j);
            grad[t]=kd[j][t]+(kd[j+1][t]-kd[j][t])*(v-j);
        }
    }
};
inline float dot(C a,C b){return a.re*b.re+a.im*b.im;}
extern "C" double evaluate(const C* obj,const C* pupil,const float* gain,const float* off,const float* shifts,
                  C* dz,C* dp,float* dg,float* db,float* dk,int count){
    assert(count==1||count==S);
    std::memset(lines,0,sizeof(lines));std::memset(dp,0,sizeof(C)*P*P);std::memset(adj,0,sizeof(adj));
    for(int n=0;n<G*G;n++)lines[loc[n]]=obj[n]*pre[n];
    fftwf_execute(of);
    std::memset(columns,0,sizeof(columns));
    for(int i=0;i<G;i+=16)for(int j=0;j<U;j++)
        for(int r=i;r<i+16;r++)columns[j*F+(r+F-G/2)%F]=lines[r*F+(j+F-U/2)%F];
    fftwf_execute(yf);
    for(int i=0;i<U;i+=16)for(int j=0;j<U;j++)
        for(int r=i;r<i+16;r++)data[r*U+j]=columns[j*F+(r+F-U/2)%F];
    double loss=0;
    const float wt=1.f/count;
    for(int d=0;d<D;d++){
        Interp x[S],y[S];
        for(int l=0;l<count;l++){
            x[l].set(shifts[2*(d*count+l)]); y[l].set(shifts[2*(d*count+l)+1]);
            const auto &a=x[l],&b=y[l];
            for(int i=0;i<K;i++){
                const C* src=data+(b.first+2*i)*U+a.first;
                C* row=tmp+i*L;
                for(int q=0;q<L;q++){
                    C v={};
                    for(int t=0;t<8;t++)v+=src[t*U+q]*b.w[t];
                    row[q]=v;
                }
            }
            std::memset(buf,0,sizeof(buf));
            for(int i=0;i<K;i++)for(int j=0;j<K;j++){
                C z={};const C* u=tmp+i*L+2*j;
                for(int t=0;t<8;t++)z+=u[t]*a.w[t];
                int ij=i*K+j;
                unp[l][ij]=z*coeff[ij];buf[win[ij]]=unp[l][ij]*pupil[pidx[ij]];
            }
            fftwf_execute(cb);
            std::memcpy(field[l],buf,sizeof(buf));
            if(l==0)for(int n=0;n<M;n++)pix[n]=dot(buf[n],buf[n])*wt;
            else for(int n=0;n<M;n++)pix[n]+=dot(buf[n],buf[n])*wt;
        }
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
        for(int l=0;l<count;l++){
            const auto &a=x[l],&b=y[l];
            for(int n=0;n<M;n++)buf[n]=field[l][n]*(2.f*wt*pix[n]);
            fftwf_execute(cf);
            std::memset(tmp,0,sizeof(tmp));
            // Accumulate derivatives for the two shared, separable interpolation stencils.
            double gx=0,gy=0;
            for(int i=0;i<K;i++)for(int j=0;j<K;j++){
                int ij=i*K+j;
                dp[pidx[ij]]+=buf[win[ij]]*conj(unp[l][ij]);
                C z=buf[win[ij]]*conj(pupil[pidx[ij]])*coeff[ij];
                C* u=tmp+i*L+2*j;
                for(int t=0;t<8;t++)u[t]+=z*a.w[t];
            }
            // Regenerate the unfiltered x-interpolation inputs for the direction derivative.
            for(int i=0;i<K;i++){
                C* row=tmp+i*L;
                const int base=(b.first+2*i)*U+a.first;
                C h[L];
                for(int q=0;q<L;q++){
                    C v={},der={};
                    for(int t=0;t<8;t++){
                        C u=data[base+t*U+q];
                        der+=u*b.grad[t];v+=u*b.w[t];
                        adj[base+t*U+q]+=row[q]*b.w[t];
                    }
                    gy+=dot(row[q],der);h[q]=v;
                }
                for(int j=0;j<K;j++){
                    int ij=i*K+j; C der={};
                    for(int t=0;t<8;t++)der+=h[j*2+t]*a.grad[t];
                    gx+=dot(der,buf[win[ij]]*conj(pupil[pidx[ij]])*coeff[ij]);
                }
            }
            dk[2*(d*count+l)]=gx/(D*M);dk[2*(d*count+l)+1]=gy/(D*M);
        }
    }
    for(int q=0;q<P*P;q++) dp[q]=dp[q]*(1.f/(D*M));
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
