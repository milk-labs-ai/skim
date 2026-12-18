#include <vector>
#include <algorithm>
#include <cmath>
extern "C" int place(int n,int k,const double *s,const int *a,int *out,int w,int dur,double pen){
  if(k<=0 || n<=0 || w<0) return 0;
  int stride=2*w+1;
  std::vector<int> trace(k*stride),arg(n);
  std::vector<double> values(n),best(n);
  int prevL=0,prevR=0,last=0;
  for(int i=0;i<k;++i){
    int l=std::max(0,a[i]-w),r=std::min(n-1,a[i]+w);
    if(r<l)return 0;
    double top=-1e18;
    for(int j=l;j<=r;++j){
      double val=s[j*2+(i&1)]-pen*std::abs(j-a[i]);
      if(i){
        int q=std::min(prevR,j-((i&1)?dur:0));
        if(q<prevL || best[q]<-5e17)val=-1e18;
        else{val+=best[q];trace[i*stride+j-l]=arg[q];}
      }
      values[j]=val;
      if(val>top){top=val;last=j;}
    }
    if(top<-5e17)return 0;
    for(int j=l;j<=r;++j){
      if(j==l || values[j]>=best[j-1])arg[j]=j;
      else arg[j]=arg[j-1];
      best[j]=values[arg[j]];
    }
    prevL=l;prevR=r;
  }
  for(int i=k-1;i>=0;--i){out[i]=last;if(i)last=trace[i*stride+last-std::max(0,a[i]-w)];}
  return 1;
}
