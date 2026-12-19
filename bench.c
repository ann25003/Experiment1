#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <stdint.h>
#include <time.h>
#define N 180001
static double T[N]; static float Y[N];
static float W1[5][8],B1[8],W2[8][8],B2[8],W3[8],B3,MU[5],SD[5];
static int8_t Q1[5][8],Q2[8][8],Q3[8]; static int32_t QB1[8],QB2[8],QB3; static float SA[3],SW[3];
typedef struct{int f;float th;int l,r;float v;}Node; static Node TR[63];
static float TAU=0.01f; static float LTAU=-2.f;
static inline float trapw(const double*t,const float*y){float s=0;for(int i=0;i<4;i++)s+=0.5f*(y[i]+y[i+1])*(float)(t[i+1]-t[i]);return s;}
static inline float simpw(const double*t,const float*y){float s=0;for(int a=0;a<4;a+=2){float h0=(float)(t[a+1]-t[a]),h1=(float)(t[a+2]-t[a+1]);s+=(h0+h1)/6.f*((2.f-h1/h0)*y[a]+(h0+h1)*(h0+h1)/(h0*h1)*y[a+1]+(2.f-h0/h1)*y[a+2]);}return s;}
static inline void feats(const double*t,const float*y,float IT,float IS,float*f){
 f[0]=log10f(fabsf(IT-IS)+1e-12f);
 float h[4],s[4],m=0;for(int i=0;i<4;i++){h[i]=(float)(t[i+1]-t[i]);s[i]=(y[i+1]-y[i])/h[i];}
 for(int i=0;i<3;i++){float dd=fabsf(2.f*(s[i+1]-s[i])/(h[i]+h[i+1]));if(dd>m)m=dd;}
 f[1]=log10f(m+1e-12f);
 float mh=(h[0]+h[1]+h[2]+h[3])*.25f,v=0;for(int i=0;i<4;i++)v+=(h[i]-mh)*(h[i]-mh);f[2]=sqrtf(v*.25f)/0.05f;
 f[3]=log10f(fabsf(y[0]-4*y[1]+6*y[2]-4*y[3]+y[4])/8.3666f+1e-12f);
 float my=0;for(int i=0;i<5;i++)my+=y[i];my/=5;float vv=0;for(int i=0;i<5;i++)vv+=(y[i]-my)*(y[i]-my);f[4]=log10f(vv/5+1e-12f);}
static inline float mlpf(const float*f){float a[5],h1[8],h2[8];for(int i=0;i<5;i++)a[i]=(f[i]-MU[i])/SD[i];
 for(int j=0;j<8;j++){float s=B1[j];for(int i=0;i<5;i++)s+=a[i]*W1[i][j];h1[j]=s>0?s:0;}
 for(int j=0;j<8;j++){float s=B2[j];for(int i=0;i<8;i++)s+=h1[i]*W2[i][j];h2[j]=s>0?s:0;}
 float s=B3;for(int i=0;i<8;i++)s+=h2[i]*W3[i];return s;}
static inline float mlpq(const float*f){int8_t a[5],h1[8],h2[8];
 for(int i=0;i<5;i++){int q=(int)lrintf(((f[i]-MU[i])/SD[i])/SA[0]);a[i]=q>127?127:q<-127?-127:q;}
 for(int j=0;j<8;j++){int32_t s=QB1[j];for(int i=0;i<5;i++)s+=a[i]*Q1[i][j];float r=s*SA[0]*SW[0];if(r<0)r=0;int q=(int)lrintf(r/SA[1]);h1[j]=q>127?127:q;}
 for(int j=0;j<8;j++){int32_t s=QB2[j];for(int i=0;i<8;i++)s+=h1[i]*Q2[i][j];float r=s*SA[1]*SW[1];if(r<0)r=0;int q=(int)lrintf(r/SA[2]);h2[j]=q>127?127:q;}
 int32_t s=QB3;for(int i=0;i<8;i++)s+=h2[i]*Q3[i];return s*SA[2]*SW[2];}
static inline float dtree(const float*f){int n=0;while(TR[n].f>=0)n=f[TR[n].f]<=TR[n].th?TR[n].l:TR[n].r;return TR[n].v;}
static inline float romb(const double*t,const float*y){
 double t0=t[0],h=(t[4]-t[0])*0.25;float u[5];int k=0;for(int m=0;m<5;m++){double x=t0+m*h;while(k<3&&t[k+1]<x)k++;float w=(float)((x-t[k])/(t[k+1]-t[k]));u[m]=y[k]+w*(y[k+1]-y[k]);}
 return (float)(2*h/45)*(7*u[0]+32*u[1]+12*u[2]+32*u[3]+7*u[4]);}
static double now(){struct timespec ts;clock_gettime(CLOCK_MONOTONIC,&ts);return ts.tv_sec+ts.tv_nsec*1e-9;}
static volatile float sink;
int main(){
 FILE*f=fopen("t.bin","rb");fread(T,8,N,f);fclose(f);f=fopen("y.bin","rb");fread(Y,4,N,f);fclose(f);
 srand(1);for(int i=0;i<5;i++){MU[i]=0;SD[i]=1+i*.1f;for(int j=0;j<8;j++)W1[i][j]=(rand()/(float)RAND_MAX-.5f);}
 for(int j=0;j<8;j++){B1[j]=.1f;B2[j]=.1f;W3[j]=rand()/(float)RAND_MAX-.5f;for(int i=0;i<8;i++)W2[i][j]=rand()/(float)RAND_MAX-.5f;}
 B3=-2.f;SA[0]=.03f;SA[1]=.03f;SA[2]=.03f;SW[0]=SW[1]=SW[2]=.004f;
 for(int i=0;i<5;i++)for(int j=0;j<8;j++)Q1[i][j]=(int8_t)(rand()%255-127);for(int i=0;i<8;i++){for(int j=0;j<8;j++)Q2[i][j]=(int8_t)(rand()%255-127);Q3[i]=(int8_t)(rand()%255-127);}
 for(int j=0;j<8;j++){QB1[j]=QB2[j]=100;}QB3=-500;

 for(int n=0;n<31;n++){TR[n].f=n%5;TR[n].th=(n%7)*.3f-1.f;TR[n].l=2*n+1;TR[n].r=2*n+2;}for(int n=31;n<63;n++){TR[n].f=-1;TR[n].v=-3.f+(n%9)*.4f;}
 const char*nm[]={"Trapezoidal","Non-uniform Simpson","Romberg + resampling","Classical adaptive","Adaptive + DT","Adaptive + float32 MLP","Adaptive + int8 MLP"};
 int nw=(N-1)/4;
 for(int m=0;m<7;m++){double best=1e9;float acc=0;long ns=0;
  for(int trial=0;trial<5;trial++){double t0=now();for(int rep=0;rep<40;rep++){acc=0;ns=0;
   for(int w=0;w<nw;w++){const double*t=T+4*w;const float*y=Y+4*w;float v;
    if(m==0)v=trapw(t,y);else if(m==1)v=simpw(t,y);else if(m==2)v=romb(t,y);
    else{float IT=trapw(t,y),IS=simpw(t,y);if(m==3)v=fabsf(IT-IS)>TAU?(ns++,IS):IT;
     else{float ft[5];feats(t,y,IT,IS,ft);float z=m==4?dtree(ft):m==5?mlpf(ft):mlpq(ft);v=z>LTAU?(ns++,IS):IT;}}
    acc+=v;}}
   double dt=(now()-t0);if(dt<best)best=dt;}
  sink=acc;printf("%-24s %6.1f ns/sample  (Simpson fraction %.2f)\n",nm[m],best/40/(nw*4.0)*1e9,ns/(double)nw);}
 return 0;}
