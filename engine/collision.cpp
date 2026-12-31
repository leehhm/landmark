// Triangle intersections using a sweep-and-prune broad phase and SAT narrow phase.
// Output only pairs not sharing a vertex; coplanar cases checked in-plane too.
#include <cmath>
#include <vector>
#include <algorithm>
#include <array>
#include <numeric>
struct V{double a[3];};
V operator-(V a,V b){return {{a.a[0]-b.a[0],a.a[1]-b.a[1],a.a[2]-b.a[2]}};}
V cross(V a,V b){return {{a.a[1]*b.a[2]-a.a[2]*b.a[1],a.a[2]*b.a[0]-a.a[0]*b.a[2],a.a[0]*b.a[1]-a.a[1]*b.a[0]}};}
double dot(V a,V b){return a.a[0]*b.a[0]+a.a[1]*b.a[1]+a.a[2]*b.a[2];}
struct Tri {int id[3];V p[3],e[3],n;V lo,hi;};
bool disjoint(const Tri&a,const Tri&b,V r){
    if(dot(r,r)<1e-28)return false;
    double m1=1e20,M1=-1e20,m2=m1,M2=M1;
    for(int i=0;i<3;i++){
        double u=dot(a.p[i],r),v=dot(b.p[i],r);
        m1=std::min(m1,u);M1=std::max(M1,u);
        m2=std::min(m2,v);M2=std::max(M2,v);
    }
    double eps=1e-9*std::sqrt(dot(r,r));
    return (m2>M1+eps)||(m1>M2+eps);
}
bool overlaps(const Tri&a,const Tri&b){
    if(disjoint(a,b,a.n)||disjoint(a,b,b.n))return false;
    for(int i=0;i<3;i++)for(int j=0;j<3;j++)
        if(disjoint(a,b,cross(a.e[i],b.e[j])))return false;
    for(int i=0;i<3;i++)
        if(disjoint(a,b,cross(a.n,a.e[i]))||disjoint(a,b,cross(b.n,b.e[i])))return false;
    return true;
}
extern "C" int intersections(const V *v,const int *f,int nf,int* out,int cap){
    std::vector<Tri> t(nf);
    std::vector<int> ord(nf);std::iota(ord.begin(),ord.end(),0);
    for(int i=0;i<nf;i++){
        auto& q=t[i];
        for(int k=0;k<3;k++)q.p[k]=v[q.id[k]=f[3*i+k]];
        for(int k=0;k<3;k++){
            q.e[k]=q.p[(k+1)%3]-q.p[k];
            q.lo.a[k]=std::min({q.p[0].a[k],q.p[1].a[k],q.p[2].a[k]});
            q.hi.a[k]=std::max({q.p[0].a[k],q.p[1].a[k],q.p[2].a[k]});
        }
        q.n=cross(q.e[0],q.e[1]);
    }
    std::sort(ord.begin(),ord.end(),[&](int i,int j){return t[i].lo.a[0]<t[j].lo.a[0];});
    int count=0;
    #pragma omp parallel for schedule(dynamic,128)
    for(int u=0;u<nf;u++){
        const auto& a=t[ord[u]];
        for(int w=u+1;w<nf;w++){
            const auto& b=t[ord[w]];
            if(b.lo.a[0]>a.hi.a[0]+1e-9)break;
            if(b.lo.a[1]>a.hi.a[1]+1e-9||a.lo.a[1]>b.hi.a[1]+1e-9||b.lo.a[2]>a.hi.a[2]+1e-9||a.lo.a[2]>b.hi.a[2]+1e-9)continue;
            bool adj=false;
            for(auto i:a.id)for(auto j:b.id)if(i==j)adj=true;
            if(adj||!overlaps(a,b)) continue;
            #pragma omp critical
            { if(count<cap){out[2*count]=std::min(ord[u],ord[w]);out[2*count+1]=std::max(ord[u],ord[w]);}count++; }
        }
    }
    return count;
}
