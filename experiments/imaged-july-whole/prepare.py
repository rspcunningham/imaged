from pathlib import Path
src=Path('../imaged-july-comparison')
s=(src/'model.py').read_text().split('def test(')[0]
s=s.replace('896,224','1440,360').replace('92,190','132,270').replace('92,92','132,132')
s=s.replace("src=ROOT/'inputs'/f'fold{k}'","src=ROOT.parent/'imaged-july-comparison/inputs/fold0'").replace("src/'observed.npy'","ROOT/'observations.npy'")
s=s[:s.index('    native=')]+s[s.index("    direct=tag"):]
s=s.replace('        assert fw.weights_x.shape','        print(fw.weights_x.shape,pre.shape,flush=True)\n        assert fw.weights_x.shape')
Path('model.py').write_text(s)
s=(src/'fast.cpp').read_text().replace('G=896','G=1440').replace('N=224','N=360').replace('K=92, L=190','K=132, L=270').replace('U=512','U=640')
s=s.replace('extern "C"{','extern "C"{\nint fftwf_init_threads();\nvoid fftwf_plan_with_nthreads(int);')
s=s.replace('        of=fftwf','        fftwf_init_threads();fftwf_plan_with_nthreads(2);\n        of=fftwf').replace('        cf=fftwf','        fftwf_plan_with_nthreads(1);\n        cf=fftwf')
i=s.index('        cf=fftwf');j=s.index('        init=1;')
s=s[:i]+'''        for(int h=0;h<2;h++){
            auto &a=workers[h];auto &[unp,buf,small,field,tmp,pix,cf,cb,rf,rb]=a;
'''+s[i:j]+'''        }
'''+s[j:]
s=s.replace('static int init=0;', '''struct alignas(64) Worker {
alignas(64) C unp[K*K],buf[M],small[Q],field[M],tmp[K*L];
alignas(64) float pix[M];
Plan cf,cb,rf,rb;
};
static Worker workers[2];
alignas(64) static C adj2[U*U],dp2[K*K];
static int init=0;''')
s=s.replace('    double loss=0;\n    for(int d=0;d<D;d++){','''    double loss=0;
    std::memset(adj2,0,sizeof(adj2));std::memset(dp2,0,sizeof(dp2));
    C* dpbase=dp;
    #pragma omp parallel for num_threads(2) reduction(+:loss)
    for(int h=0;h<2;h++){
    auto &[unp,buf,small,field,tmp,pix,cf,cb,rf,rb]=workers[h];
    C* adj=h?adj2: ::adj; C* dp=h?dp2:dpbase;
    for(int d=h*D/2;d<(h+1)*D/2;d++){''')
s=s.replace('    for(int q=0;q<K*K;q++) dp[q]=dp[q]*','''    }
    for(int i=0;i<U*U;i++)adj[i]+=adj2[i];
    for(int q=0;q<K*K;q++) dp[q]=(dp[q]+dp2[q])*''')
Path('fast.cpp').write_text(s)
Path('build.sh').write_text((src/'build.sh').read_text().replace('-l:libfftw3f.so.3','-fopenmp -l:libfftw3f_threads.so.3 -l:libfftw3f.so.3'))
s=Path('../imaged-july-inverse/compare_fit.py').read_text()
s=s.replace("sys.path[:0]=[str(J),str(J/'vendor/src')]","sys.path.insert(0,str(J/'vendor/src'))").replace('from fit import metrics','').replace('torch.set_num_threads(1)','torch.set_num_threads(2)')
s=s.replace('**metrics(z[0],g),','').replace('if i in [0,10,50,100,200,500,1000]','if i in [0,200,500,1000]').replace(' halo %.4f','').replace("q['halo'],",'').replace('i%100','i%50')
s=s.replace("            if i<steps:torch.autograd.backward(v,grads)",'''            if i==0:
                t=tuple(f.detach().requires_grad_() for f in v)
                ref=exact(m.forward_model,t,y[None,:97])
                real_grad=torch.autograd.grad(ref,t)
                errs=[float((f-g).norm()/g.norm()) for f,g in zip(grads,real_grad)]
                print('relative gradient errors',errs,flush=True)
                assert max(errs)<.001
                del ref,real_grad,t
            if i<steps:torch.autograd.backward(v,grads)''')
Path('fit_wide.py').write_text(s)
