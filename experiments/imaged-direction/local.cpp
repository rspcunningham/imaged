// CPU implementation of valid sliding dot-product attention.
// qkv is [batch, height, width, 3, heads, d], q is sampled at the anchor.
// Each thread owns an example and its input gradients, so neighbors may overlap.
#include <cmath>
#include <algorithm>
#include <omp.h>
template<int N,int A,int D,bool back>
void compute(int B,int H,int W,int anchor,int threads,
  const float* __restrict__ x,const float* __restrict__ bias,float* __restrict__ p,
  float* __restrict__ out,const float* __restrict__ grad,float* __restrict__ dx,float* __restrict__ db){
    constexpr int K=N*N,C=A*D;
    const int OH=H-N+1,OW=W-N+1;
    const float inv=1/std::sqrt(float(D));
    #pragma omp parallel for num_threads(threads) schedule(static)
    for(int b=0;b<B;b++){
        for(int i=0;i<OH;i++)for(int j=0;j<OW;j++){
          for(int a=0;a<A;a++){
            const int u=((b*OH+i)*OW+j)*A+a;
            const int root=(((b*H+i)*W+j)*3)*C+a*D;
            const int center=root+anchor*(W+1)*3*C;
            const float* q=x+center;
            float* z=p+u*K;
            if constexpr (!back) {
                float mx=-INFINITY;
                for(int t=0;t<K;t++){
                    const float* k=x+root+((t/N*W+t%N)*3+1)*C;
                    float dot=0;
                    #pragma omp simd reduction(+:dot)
                    for(int l=0;l<D;l++)dot+=q[l]*k[l];
                    z[t]=dot*inv+bias[a*K+t]; mx=std::max(mx,z[t]);
                }
                float sum=0;
                #pragma omp simd reduction(+:sum)
                for(int t=0;t<K;t++){z[t]=std::exp(z[t]-mx);sum+=z[t];}
                float vout[D]={};
                for(int t=0;t<K;t++){
                    const float* v=x+root+((t/N*W+t%N)*3+2)*C;
                    z[t]/=sum;
                    #pragma omp simd
                    for(int l=0;l<D;l++)vout[l]+=z[t]*v[l];
                }
                std::copy(vout,vout+D,out+u*D);
            }else{
                const float* g=grad+u*D;
                float dot=0;
                #pragma omp simd reduction(+:dot)
                for(int l=0;l<D;l++)dot+=g[l]*out[u*D+l];
                float dq[D]={};
                for(int t=0;t<K;t++){
                    const int nk=root+((t/N*W+t%N)*3+1)*C;
                    const float* k=x+nk;
                    float dp=0;
                    #pragma omp simd reduction(+:dp)
                    for(int l=0;l<D;l++)dp+=g[l]*k[C+l];
                    const float ds=(dp-dot)*z[t];
                    db[(b*A+a)*K+t]+=ds;
                    #pragma omp simd
                    for(int l=0;l<D;l++){
                        dq[l]+=ds*inv*k[l];
                        dx[nk+l]+=ds*inv*q[l];
                        dx[nk+C+l]+=z[t]*g[l];
                    }
                }
                std::copy(dq,dq+D,dx+center);
            }
          }
        }
    }
}
extern "C" int apply(int n,int a,int d,int b,int h,int w,int anchor,int nt,int backward,
  const float* x,const float* bias,float* p,float* out,const float* grad,float* dx,float* db){
#define MODE(N,A,D) if(n==N && a==A && d==D){if(backward)compute<N,A,D,true>(b,h,w,anchor,nt,x,bias,p,out,grad,dx,db);else compute<N,A,D,false>(b,h,w,anchor,nt,x,bias,p,out,grad,dx,db);return 0;}
    MODE(5,4,16) MODE(3,1,4)
    MODE(4,8,49)
    MODE(7,8,13)
    return 1;
}
