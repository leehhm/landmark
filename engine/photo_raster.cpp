#include <algorithm>
#include <cmath>
using namespace std;
extern "C" void draw(int w, int h, int count, const double *xy, const double *depth,int *id, float* weights, float *z){
 for(int f=0; f<count; f++) {
    auto a=xy+6*f,b=a+2,c=b+2;
    auto dep=depth+3*f;
    double dx=b[0]-a[0],dy=b[1]-a[1],ex=c[0]-a[0],ey=c[1]-a[1],det=dx*ey-dy*ex;
    if(fabs(det)<1e-11)continue;
    int x0=max(0,(int)ceil(min({a[0],b[0],c[0]}))),x1=min(w-1,(int)floor(max({a[0],b[0],c[0]})));
    int y0=max(0,(int)ceil(min({a[1],b[1],c[1]}))),y1=min(h-1,(int)floor(max({a[1],b[1],c[1]})));
    for(int y=y0;y<=y1;y++) for(int x=x0;x<=x1;x++) {
       double i=((x-a[0])*ey-(y-a[1])*ex)/det,j=((y-a[1])*dx-(x-a[0])*dy)/det;
       if(i< -1e-8||j< -1e-8||i+j>1+1e-8)continue;
       int k=y*w+x;
       double wi=i/dep[1],wj=j/dep[2],d=1./((1.-i-j)/dep[0]+wi+wj);
       if(d>=z[k])continue;
       z[k]=d;id[k]=f;weights[3*k]=1.-(wi+wj)*d;weights[3*k+1]=wi*d;weights[3*k+2]=wj*d;
    }
 }
}
