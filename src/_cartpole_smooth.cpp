// Full CartPole, held force, RK4. All controller/logging intervals must be
// integer multiples of the shared integration step. Failure is checked after
// every internal step; its time resolution is therefore h, independent of hold.
#include <algorithm>
#include <cmath>
#include <vector>

namespace cp {
constexpr double TH = 3.14159265358979323846/15.;
double reward(const double* s) {
    return .01+.99*std::exp(-3*std::pow(s[2]/TH,2)-3*std::pow(s[0]/2.4,2));
}
bool failed(const double* s) {
    return !std::isfinite(s[0]+s[1]+s[2]+s[3]) || std::abs(s[0])>=2.4 || std::abs(s[2])>=TH;
}
void rhs(const double* s, double force, double* ds) {
    double sn=std::sin(s[2]), cs=std::cos(s[2]);
    double tmp=(force+s[3]*s[3]*sn)/10.;
    double acc=(9.8*sn-cs*tmp)/(.5*(4./3.-.2*cs*cs));
    ds[0]=s[1]; ds[1]=tmp-.1*acc*cs; ds[2]=s[3]; ds[3]=acc;
}
void step(double* s,double f,double h,double beta,double t,double& total,double& discounted) {
    double k[4][4], stage[4][4];
    for(int j=0;j<4;++j)stage[0][j]=s[j];
    rhs(stage[0],f,k[0]);
    for(int j=0;j<4;++j)stage[1][j]=s[j]+.5*h*k[0][j];
    rhs(stage[1],f,k[1]);
    for(int j=0;j<4;++j)stage[2][j]=s[j]+.5*h*k[1][j];
    rhs(stage[2],f,k[2]);
    for(int j=0;j<4;++j)stage[3][j]=s[j]+h*k[2][j];
    rhs(stage[3],f,k[3]);
    double r[4];for(int z=0;z<4;++z)r[z]=reward(stage[z]);
    total+=h*(r[0]+2*r[1]+2*r[2]+r[3])/6.;
    discounted+=h*(std::exp(-beta*t)*r[0]+2*std::exp(-beta*(t+h*.5))*(r[1]+r[2])+std::exp(-beta*(t+h))*r[3])/6.;
    for(int j=0;j<4;++j)s[j]+=h*(k[0][j]+2*k[1][j]+2*k[2][j]+k[3][j])/6.;
}
int action(const double* s,const double* weights,const double* centers,const double* scales,int m,double width) {
    double q[3]={weights[0],weights[m],weights[2*m]};
    for(int b=1;b<m;++b) {
        double z=0;
        for(int j=0;j<4;++j){double d=s[j]/scales[j]-centers[4*(b-1)+j];z+=d*d;}
        double f=std::exp(-.5*z/(width*width));
        for(int a=0;a<3;++a)q[a]+=weights[a*m+b]*f;
    }
    int best=1;for(int a=0;a<3;++a)if(q[a]>q[best])best=a;
    return best;
}
}

extern "C" void cp_generate(const double* resets,const int* actions,int n,
 double dt,double maxh,double beta,double* states,double* next,double* elapsed,
 double* rewards,double* integrals,double* discounted,int* done) {
    double s[4];for(int j=0;j<4;++j)s[j]=resets[j];
    int steps=std::max(1,(int)std::ceil(dt/maxh-1e-10)); double h=dt/steps;
    for(int i=0;i<n;++i) {
        for(int j=0;j<4;++j)states[i*4+j]=s[j];
        rewards[i]=cp::reward(s);double sum=0,disc=0,t=0;bool fail=false;
        for(int k=0;k<steps;++k) {
            cp::step(s,50.*(actions[i]-1),h,beta,k*h,sum,disc);t=(k+1)*h;
            if(cp::failed(s)){fail=true;break;}
        }
        for(int j=0;j<4;++j)next[i*4+j]=s[j];
        elapsed[i]=t;integrals[i]=sum;discounted[i]=disc;done[i]=fail?1:0;
        if(fail&&i+1<n)for(int j=0;j<4;++j)s[j]=resets[(i+1)*4+j];
    }
}

// Return seven metrics per initial condition and per logging interval, from
// one shared physical trajectory. Primary integrals never depend on logging.
// Occupancy uses time weights for the first nhist trajectories only, across
// the full permitted angle/position domain, rather than a cropped density.
extern "C" void cp_evaluate(const double* initial,int n,const double* weights,
 const double* centers,const double* scales,int m,double width,double horizon,
 double h,int control_stride,const int* log_strides,int nlog,double beta,
 int nbins,int nhist,double* output,double* angle_hist,double* position_hist) {
    int nsteps=(int)std::llround(horizon/h);
    std::fill(angle_hist,angle_hist+nbins,0.);std::fill(position_hist,position_hist+nbins,0.);
    for(int e=0;e<n;++e) {
        double s[4];for(int j=0;j<4;++j)s[j]=initial[e*4+j];
        std::vector<double> lr(nlog,0),la(nlog,0),lx(nlog,0);std::vector<int> count(nlog,0);
        double sum=0,disc=0,t=0;bool fail=cp::failed(s);int a=1;
        for(int k=0;k<nsteps&&!fail;++k) {
            for(int z=0;z<nlog;++z)if(k%log_strides[z]==0) {
                lr[z]+=cp::reward(s);la[z]+=std::abs(s[2]);lx[z]+=std::abs(s[0]);++count[z];
            }
            if(k%control_stride==0)a=cp::action(s,weights,centers,scales,m,width);
            if(e<nhist) {
                int ba=std::min(nbins-1,(int)(std::abs(s[2])/cp::TH*nbins));
                int bx=std::min(nbins-1,(int)(std::abs(s[0])/2.4*nbins));
                angle_hist[ba]+=h;position_hist[bx]+=h;
            }
            cp::step(s,50.*(a-1),h,beta,k*h,sum,disc);t=(k+1)*h;
            fail=cp::failed(s);
        }
        for(int z=0;z<nlog;++z) {
            double* out=output+(e*nlog+z)*7;
            out[0]=count[z]?lr[z]/count[z]:0;out[1]=count[z]?la[z]/count[z]:0;
            out[2]=count[z]?lx[z]/count[z]:0;out[3]=t;out[4]=fail?1.:0.;
            out[5]=sum/horizon;out[6]=disc;
        }
    }
}
