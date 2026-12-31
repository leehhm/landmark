// Exact closest point on a triangle soup, no distance cap.
// Return the support face and barycentrics for symmetric fitting and fixed labels.
#include <array>
#include <vector>
#include <algorithm>
#include <cmath>
#include <numeric>
#include <stdexcept>

namespace head_bvh {
using V3=std::array<double,3>;
static V3 operator-(const V3 &a,const V3 &b) {
    return {a[0]-b[0],a[1]-b[1],a[2]-b[2]};
}
static V3 operator*(const V3 &a,double t) {
    return {a[0]*t,a[1]*t,a[2]*t};
}
static double dot(const V3 &a,const V3& b) {
    return a[0]*b[0]+a[1]*b[1]+a[2]*b[2];
}
static void closest(V3 a,V3 b,V3 c,int f,double* hit) {
    // a,b,c relative to query. Test unconstrained plane projection first.
    const V3 u=b-a,v=c-a;
    double A=dot(u,u),B=dot(u,v),C=dot(v,v),d=dot(a,u),e=dot(a,v);
    double det=A*C-B*B;
    auto take=[&](V3 x,double i,double j) {
        double d2=dot(x,x);
        if (d2<hit[0] || (d2==hit[0] && f<hit[1])) {
            hit[0]=d2;hit[1]=f;
            for(int k=0;k<3;++k)hit[2+k]=x[k];
            hit[5]=1-i-j;hit[6]=i;hit[7]=j;
        }
    };
    if(det>1.e-15*A*C){
        double i=(e*B-d*C)/det,j=(d*B-e*A)/det;
        if(i>=0 && j>=0 && i+j<=1.) {
            take(a-u*(-i)-v*(-j),i,j);return;
        }
    }
    auto line=[](double b,double a){return a>0?std::clamp(-b/a,0.,1.):0.;};
    double i=line(d,A),j=line(e,C);
    take(a-u*(-i),i,0);
    take(a-v*(-j),0,j);
    V3 w=c-b;
    double t=line(dot(b,w),dot(w,w));
    take(b-w*(-t),1.-t,t);
}
struct Box {
    V3 lo={INFINITY,INFINITY,INFINITY},hi={-INFINITY,-INFINITY,-INFINITY};
    int left=-1,right=-1,start=0,stop=0;
    double bound(V3 p) const {
        double q=0;
        for(int i=0;i<3;++i) {double d=std::max(0.,std::max(lo[i]-p[i],p[i]-hi[i])); q+=d*d;}
        return q;
    }
};
struct Tree {
    const double *v;
    const int *f;
    std::vector<int> ids;
    std::vector<Box> boxes;
    Tree(const double *v,const int *f,int nf):v(v),f(f),ids(nf) {
        std::iota(ids.begin(),ids.end(),0);
        boxes.reserve(nf/2+4);
        build(0,nf);
    }
    const double *pt(int i,int k) const {return v+3*f[i*3+k];}
    V3 vec(int i,int k) const {const double *a=pt(i,k);return {a[0],a[1],a[2]};}
    int build(int l,int r){
        int n=boxes.size();boxes.emplace_back();
        Box b; b.start=l;b.stop=r;
        for(int i=l;i<r;i++)for(int k=0;k<3;++k) {
            const double* p=pt(ids[i],k);
            for(int d=0;d<3;++d) {
                b.lo[d]=std::min(b.lo[d],p[d]);
                b.hi[d]=std::max(b.hi[d],p[d]);
            }
        }
        if(r-l>10) {
            int a=0;
            for(int d=1;d<3;d++)if(b.hi[d]-b.lo[d]>b.hi[a]-b.lo[a])a=d;
            int m=(l+r)/2;
            auto centroid=[&](int i){return pt(i,0)[a]+pt(i,1)[a]+pt(i,2)[a];};
            std::nth_element(ids.begin()+l,ids.begin()+m,ids.begin()+r,
               [&](int i,int j){return centroid(i)<centroid(j);});
            b.left=build(l,m);b.right=build(m,r);
        }
        boxes[n]=b;return n;
    }
    void nearest(V3 p,int n,double*hit) const {
        const Box&b=boxes[n];
        if(b.left<0){
            for(int u=b.start;u<b.stop;u++) {
                int i=ids[u];closest(vec(i,0)-p,vec(i,1)-p,vec(i,2)-p,i,hit);
            }
            return;
        }
        int l=b.left,r=b.right;
        double d=boxes[l].bound(p),e=boxes[r].bound(p);
        if(d>e) {std::swap(l,r);std::swap(d,e);}
        if(d<=hit[0])nearest(p,l,hit);
        if(e<=hit[0])nearest(p,r,hit);
    }
};
}
extern "C" void *ev_build(const double*v,const int*f,int nf) {
    try{return new head_bvh::Tree(v,f,nf);}catch(...){return nullptr;}
}
extern "C" void ev_destroy(void *t) {delete static_cast<head_bvh::Tree*>(t);}
extern "C" void ev_query(void *tree,int n,const double*points,double*out) {
    auto t=static_cast<const head_bvh::Tree*>(tree);
    #pragma omp parallel for schedule(dynamic,256)
    for(int i=0;i<n;i++){
        const double*a=points+3*i;
        double*hit=out+i*8;
        hit[0]=INFINITY;hit[1]=-1;
        t->nearest({a[0],a[1],a[2]},0,hit);
        hit[0]=std::sqrt(hit[0]);
    }
}
