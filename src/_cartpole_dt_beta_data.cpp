// Matched state/action transitions for observation-interval ablation.
// Physics, reward, failure event grid and quadrature are unchanged.
#include "_cartpole_smooth.cpp"

extern "C" void cp_generate_matched(const double* starts,const int* actions,int n,
 double dt,double maxh,double beta,double* next,double* elapsed,
 double* rewards,double* integrals,double* discounted,int* done) {
    int steps=std::max(1,(int)std::ceil(dt/maxh-1e-10)); double h=dt/steps;
    for(int i=0;i<n;++i) {
        double s[4];for(int j=0;j<4;++j)s[j]=starts[i*4+j];
        rewards[i]=cp::reward(s);double sum=0,disc=0,t=0;bool fail=false;
        for(int k=0;k<steps;++k) {
            cp::step(s,50.*(actions[i]-1),h,beta,k*h,sum,disc);t=(k+1)*h;
            if(cp::failed(s)){fail=true;break;}
        }
        for(int j=0;j<4;++j)next[i*4+j]=s[j];
        elapsed[i]=t;integrals[i]=sum;discounted[i]=disc;done[i]=fail?1:0;
    }
}
