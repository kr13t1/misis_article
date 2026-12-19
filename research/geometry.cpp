// Correlation sums and common-scale regressions on causal delay vectors.
// Input pairs are distinct, already sampled without replacement with Theiler exclusion.
#include <algorithm>
#include <cmath>
#include <vector>
#include <limits>
extern "C" void geometry(const double*x,int n,int lag,const int*ii,const int*jj,int pairs,double*out){
 constexpr int K=40,M=7;
 double lr[K],rad[K],c[M][K],ly[M][K];int bins[M][K+1]={};
 double mean=0,sd=0;
 for(int i=0;i<n;++i)mean+=x[i]/n;
 for(int i=0;i<n;++i)sd+=(x[i]-mean)*(x[i]-mean)/n;
 sd=std::sqrt(sd);
 for(int j=0;j<20;j++)out[j]=NAN;
 if(sd<1e-10||pairs<30)return;
 for(int k=0;k<K;k++){lr[k]=std::log(.04)+k*std::log(2.5/.04)/(K-1);rad[k]=std::exp(lr[k])*sd;}
 for(int z=0;z<pairs;z++){
  double mx=-1;int bin=0;
  for(int e=0;e<8;e++){
   double d=std::abs(x[ii[z]+e*lag]-x[jj[z]+e*lag]);
   if(d>mx){mx=d;bin=std::lower_bound(rad,rad+K,d)-rad;}
   if(e>=1)bins[e-1][bin]++;
  }
 }
 for(int m=0;m<M;m++){int sum=0;for(int k=0;k<K;k++){sum+=bins[m][k];c[m][k]=double(sum)/pairs;ly[m][k]=std::log((sum+.5)/(pairs+1.));}}
 // Finite-radius recurrence estimates are descriptive and defined without a plateau.
 for(int k=0;k<3;k++)out[14+k]=ly[2][17+5*k];
 out[17]=ly[4][22]-ly[0][22];
 auto fit=[&](int m,int l,int h,double r2)->double{
  double xx=0,xy=0,yy=0,ym=0,xm=(lr[l]+lr[h])/2;
  for(int k=l;k<=h;k++)ym+=std::log(c[m][k])/(h-l+1);
  for(int k=l;k<=h;k++){double a=lr[k]-xm,b=std::log(c[m][k])-ym;xx+=a*a;xy+=a*b;yy+=b*b;}
  return yy>0&&xy*xy>=r2*xx*yy?xy/xx:NAN;
 };
 for(int rule=0;rule<2;rule++){
  int off=rule*7;
  double width=rule?.4:.25,r2=rule?.98:.96,tol=rule?.2:.35;
  for(int m=0;m<M;m++){
   int l=0,h=K-1;
   while(l<K&&(c[m][l]<.01||c[m][l]*pairs<25))l++;
   while(h>=0&&c[m][h]>.22)h--;
   if(h-l>=4&&(lr[h]-lr[l])/std::log(10.)>=width&&(m==0||m==2||m==4))out[off+m/2]=fit(m,l,h,r2);
  }
  out[off+3]=0;
  for(int start=0;start<=M-3;start++){
   int l=0,h=K-1; // C_m decreases as m increases; use the same radii for all tail regressions.
   while(l<K&&(c[M-1][l]<.01||c[M-1][l]*pairs<25))l++;
   while(h>=0&&c[start][h]>.22)h--;
   if(h-l<4||(lr[h]-lr[l])/std::log(10.)<width)continue;
   std::vector<double> v;
   for(int m=start;m<M;m++){double s=fit(m,l,h,r2);if(std::isfinite(s))v.push_back(s);}
   if(int(v.size())!=M-start)continue;
   if(*std::max_element(v.begin(),v.end())-*std::min_element(v.begin(),v.end())<=tol){
    out[off+3]=1;out[off+4]=start+2;double a=0;for(double b:v)a+=b/v.size();out[off+5]=a;break;
   }
  }
 }
}
