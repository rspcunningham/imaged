// Training-only approximation to the change in the full-frame amplitude derivative.
// A periodic 96 x 96 object patch, nominal shifted pupils, 24 x 24 sensor samples.
// FFTW single-precision transforms are unnormalized in both directions.
#include <cmath>
#include <cstring>
#include <algorithm>
using namespace std;
struct C{float re,im;};
inline C operator*(C a,C b){return {a.re*b.re-a.im*b.im,a.re*b.im+a.im*b.re};}
inline C operator*(C a,float b){return {a.re*b,a.im*b};}
inline C& operator+=(C&a,C b){a.re+=b.re;a.im+=b.im;return a;}
inline C conj(C a){return {a.re,-a.im};}
extern "C"{
using Plan=void*;
Plan fftwf_plan_dft_2d(int,int,C*,C*,int,unsigned);
void fftwf_execute(Plan);
}
constexpr int N=24,G=N*4,M=N*N,L=G*G,D=97;
static Plan fft,back,cap,reverse_cap;
alignas(64) static C b[L],a[L],q[M];
static C filt[D][M];
static int pos[D][M],ids[D][M],len[D];
static float pedestal[D];
extern "C" void init(const float* k,const float* offset,float cutoff){
    fft=fftwf_plan_dft_2d(G,G,a,a,-1,64);
    back=fftwf_plan_dft_2d(G,G,b,b,1,64);
    cap=fftwf_plan_dft_2d(N,N,q,q,1,64);
    reverse_cap=fftwf_plan_dft_2d(N,N,q,q,-1,64);
    for(int d=0;d<D;d++){
        pedestal[d]=offset[d]+.01f;
        len[d]=0;
        for(int i=-N/2;i<N/2;i++)for(int j=-N/2;j<N/2;j++){
            // Keep the fractional illumination shift in the pupil. Demodulating
            // the output field leaves intensity invariant.
            float rho=hypotf(i+k[129+d]*N,j+k[d]*N);
            float w=1.f/(1.f+expf((rho-cutoff*G)/(.5f*N/144.f)));
            if(w<1.e-6f)continue;
            float phase=2.f*3.14159265359f*(i+j)*1.5f/G;
            int t=len[d]++;
            pos[d][t]=(i+G)%G*G+(j+G)%G;
            ids[d][t]=(i+N)%N*N+(j+N)%N;
            filt[d][t]=C{cosf(phase)*w,sinf(phase)*w};
        }
    }
}
extern "C" double grad(int num,const float* amp,const float* obs,float *out){
    double loss=0.;
    for(int h=0;h<num;h++){
        for(int i=0;i<L;i++)a[i]={amp[h*L+i],0};
        fftwf_execute(fft);
        memset(b,0,sizeof(b));
        for(int d=0;d<D;d++){
            memset(q,0,sizeof(q));
            for(int u=0;u<len[d];u++)q[ids[d][u]]=a[pos[d][u]]*filt[d][u]*(1.f/L);
            fftwf_execute(cap);
            auto y=obs+(h*D+d)*M;
            float c=pedestal[d];
            double e=0;
            for(int i=0;i<M;i++){
                float p=sqrtf(q[i].re*q[i].re+q[i].im*q[i].im+c);
                float r=p-y[i];e+=r*r;
                q[i]=q[i]*(2.f*r/p);
            }
            loss+=e;
            fftwf_execute(reverse_cap);
            for(int u=0;u<len[d];u++)b[pos[d][u]]+=q[ids[d][u]]*conj(filt[d][u]);
        }
        fftwf_execute(back);
        for(int i=0;i<L;i++)out[h*L+i]=b[i].re*(16.f/(D*L));
    }
    return loss*(16./D);
}
