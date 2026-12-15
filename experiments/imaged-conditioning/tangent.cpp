// Analytical field perturbations. Integer frequency shifts on the full object grid.
// Raw moments for exact local Schur complement in the fitted photometric model.
#include <cmath>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cassert>
struct C {float a,b;};
inline C operator+(C a,C b){return {a.a+b.a,a.b+b.b};}
inline C operator*(C a,C b){return {a.a*b.a-a.b*b.b,a.a*b.b+a.b*b.a};}
inline C operator*(C a,float b){return {a.a*b,a.b*b};}
inline C conj(C a){return {a.a,-a.b};}
extern "C"{
using Plan=void*;
Plan fftwf_plan_dft_2d(int,int,C*,C*,int,unsigned);
void fftwf_execute(Plan);
}
constexpr int G=896,N=224,L=N*N,K=92,Q=K*K;
alignas(64) static C obj[G*G],tmp[L],field[L],savep[L],pupil[Q],transfer[L],xphase[G],yphase[G];
alignas(64) static float signal[L],w[L];
static int sx[Q],sy[Q],dest[Q];
static double gn,bg;
static Plan zf,sf,sb;
static bool init=false;
static void setup(){
 if(init)return;
 zf=fftwf_plan_dft_2d(G,G,obj,obj,-1,64);
 sf=fftwf_plan_dft_2d(N,N,tmp,tmp,-1,64);
 sb=fftwf_plan_dft_2d(N,N,tmp,tmp,1,64);
 C axis[N];
 for(int j=0;j<N;j++){
  double x=2*M_PI*(j<N/2?j:j-N)/G;
  axis[j]={};
  for(int a=0;a<4;a++)axis[j]=axis[j]+C{float(cos(x*a)*.25),float(sin(x*a)*.25)};
 }
 for(int i=0;i<N;i++)for(int j=0;j<N;j++)transfer[i*N+j]=axis[i]*axis[j]*(1.f/L);
 for(int i=0;i<K;i++)for(int j=0;j<K;j++){
  int a=i<K/2?i:i-K,b=j<K/2?j:j-K,m=i*K+j;
  sy[m]=a; sx[m]=b; dest[m]=((a+N)%N)*N+(b+N)%N;
 }
 init=true;
}
static void field_fft(int dx,int dy){
 std::memset(tmp,0,sizeof(tmp));
 for(int t=0;t<Q;t++){
  int i=(sy[t]-dy+G)%G,j=(sx[t]-dx+G)%G;
  tmp[dest[t]]=obj[i*G+j]*pupil[t];
 }
 fftwf_execute(sb);
}
static void pixel(){
 fftwf_execute(sf);
 for(int m=0;m<L;m++)tmp[m]=tmp[m]*transfer[m];
 fftwf_execute(sb);
}
static void tilt(const C* z){
 for(int i=0;i<G;i++)for(int j=0;j<G;j++)obj[i*G+j]=z[i*G+j]*xphase[j]*yphase[i];
 fftwf_execute(zf);
}
extern "C" void prepare(const C* z,const C* p,double fx,double fy,double g,double b,float* s){
 setup();
 gn=g;bg=b;
 for(int i=0;i<G;i++){
  double x=2*M_PI*fx*i/G,y=2*M_PI*fy*i/G;
  xphase[i]={float(cos(x)),float(sin(x))};yphase[i]={float(cos(y)),float(sin(y))};
 }
 for(int i=0;i<Q;i++)pupil[i]=p[i]*(1.f/(G*G));
 tilt(z);field_fft(0,0);std::memcpy(field,tmp,sizeof(field));
 for(int m=0;m<L;m++)tmp[m]=conj(field[m])*field[m];
 pixel();
 for(int m=0;m<L;m++){
  signal[m]=s[m]=tmp[m].a;
  w[m]=.25/(g*signal[m]+b+.01);
 }
}
// Output order [sqrt MSE or raw intensity,6,6]. Gram entries are spatial means.
template<bool pair> static void moments(double* out,float* preview){
 double a[2][6][6]={};
 for(int m=0;m<L;m++){
  double v[6];
  if(pair){
   v[0]=gn*(savep[m].a+tmp[m].a);
   v[1]=gn*(savep[m].b-tmp[m].b);
   v[2]=-gn*(savep[m].b+tmp[m].b);
   v[3]=gn*(savep[m].a-tmp[m].a);
  }else{
   v[0]=2*gn*tmp[m].a;
   v[1]=-2*gn*tmp[m].b;
   v[2]=v[3]=0;
  }
  v[4]=gn*signal[m];v[5]=1.;
  if(preview)for(int i=0;i<4;i++)preview[i*L+m]=v[i];
  for(int i=0;i<6;i++){
   double r=v[i]*w[m];
   for(int j=0;j<=i;j++){
    a[0][i][j]+=r*v[j];a[1][i][j]+=v[i]*v[j];
   }
  }
 }
 for(int k=0;k<2;k++)for(int i=0;i<6;i++)for(int j=0;j<6;j++){
  out[k*36+i*6+j]=a[k][std::max(i,j)][std::min(i,j)]/L;
 }
}
static void deriv(int dx,int dy){
 field_fft(dx,dy);
 for(int m=0;m<L;m++)tmp[m]=conj(field[m])*tmp[m];
 pixel();
}
extern "C" void gratings(int n,const int* xy,double* out,float* preview){
 for(int t=0;t<n;t++){
  int x=xy[2*t],y=xy[2*t+1];
  deriv(x,y);std::memcpy(savep,tmp,sizeof(tmp));
  deriv(-x,-y);
  moments<true>(out+t*72,preview?preview+t*4*L:nullptr);
 }
}
extern "C" void custom(const C* dz,double* out,float* preview){
 tilt(dz);deriv(0,0);
 moments<false>(out,preview);
}
// Interpolate a stack of fine-grid spectra with the original 8-tap Kaiser kernel.
extern "C" void bands(int n,const C* stack,const C* p,const int* xx,const int* yy,
                      const C* wx,const C* wy,double g,double b,float* J,float* pred){
 setup();
 constexpr int U=512;
 static C buff[K*U];
 for(int t=0;t<n;t++){
  const C* z=stack+t*U*U;
  for(int i=0;i<K;i++){
   C* row=buff+i*U;
   std::memset(row,0,U*sizeof(C));
   for(int r=0;r<8;r++){
    const C* src=z+yy[i*8+r]*U;
    C w=wy[i*8+r];
    for(int j=0;j<U;j++)row[j]=row[j]+src[j]*w;
   }
  }
  std::memset(tmp,0,sizeof(tmp));
  for(int i=0;i<K;i++)for(int j=0;j<K;j++){
   C q={};
   for(int r=0;r<8;r++)q=q+buff[i*U+xx[j*8+r]]*wx[j*8+r];
   tmp[dest[i*K+j]]=q*p[i*K+j];
  }
  fftwf_execute(sb);
  if(t==0)std::memcpy(field,tmp,sizeof(field));
  for(int m=0;m<L;m++)tmp[m]=conj(field[m])*tmp[m];
  pixel();
  if(t==0){
   for(int m=0;m<L;m++){
    float s=tmp[m].a;
    pred[m]=s;w[m]=.5f/std::sqrt(g*s+b+.01);
    J[(2*n-2)*L+m]=g*s*w[m];
    J[(2*n-1)*L+m]=w[m];
   }
  }else{
   for(int m=0;m<L;m++){
    J[(2*t-2)*L+m]=2*g*tmp[m].a*w[m];
    J[(2*t-1)*L+m]=-2*g*tmp[m].b*w[m];
   }
  }
 }
}
