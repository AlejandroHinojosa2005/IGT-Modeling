/* The third Carnival, fast part (called by scripts/78_carnival3.py): twelve learning styles, six kinds of update rule.
 * ll_session: log-probability of one player's choices for many settings at once. sim_round: one simulated player plays one round.
 * par: 13 rows x K (stride st). x: outcomes / 100 (net). reset[t]=1: new decks from this trial on, everything learned starts again.
 * kinds and rows
 *  0 ORL family  Arew Apun keep bF bPw bPl alpha Q0 D bH b2 b3 b4      (NOVA, NOVA + habit, loss reactor)
 *  6 the same, amounts ignored                                       (win counter, no learning)
 *  1 VSE family  theta Delta aE phi C start                            (explorer, forgetter)
 *  2 WSLS        p(stay after a win) p(leave after a loss)
 *  3 averages    A alpha lambda C wWorst wBest fade                    (averager, extremes)
 *  4 Kalman      alpha s2 q m0 C bU bT                                 (scientist)
 *  5 instances   alpha d Q0 C lambda                                   (rememberer) */
#include <math.h>
#include <string.h>
#include <stdint.h>
#include <stdlib.h>
#define B 256
#define TM 200
static inline float fexp(float x){           /* Cephes polynomial, relative error about 1e-7 */
  x = x > 80.f ? 80.f : x; x = x < -80.f ? -80.f : x;
  float n = floorf(x*1.44269504088896341f + 0.5f);
  x -= n*0.693359375f; x -= n*-2.12194440e-4f;
  float z = x*x;
  float y = ((((1.9875691500E-4f*x+1.3981999507E-3f)*x+8.3334519073E-3f)*x+4.1665795894E-2f)*x+1.6666665459E-1f)*x+5.0000001201E-1f;
  y = y*z + x + 1.f;
  union{int32_t i; float f;} u; u.i = ((int32_t)n + 127) << 23;
  return y*u.f;
}
static inline float flog(float v){
  union{float f; int32_t i;} u; u.f = v;
  int32_t e = ((u.i >> 23) & 255) - 126; u.i = (u.i & 0x007fffff) | 0x3f000000;
  float m = u.f, fe = (float)e; int s = m < 0.707106781186547524f;
  fe -= s ? 1.f : 0.f; m = (s ? m + m : m) - 1.f;
  float z = m*m;
  float y = ((((((((7.0376836292E-2f*m-1.1514610310E-1f)*m+1.1676998740E-1f)*m-1.2420140846E-1f)*m+1.4249322787E-1f)*m
     -1.6668057665E-1f)*m+2.0000714765E-1f)*m-2.4999993993E-1f)*m+3.3333331174E-1f)*m*z;
  y += -2.12194440e-4f*fe - 0.5f*z;
  return m + y + 0.693359375f*fe;
}
static inline void softmax_ll(float V[4][B], int j, float *ll, int n){
  int a=(j+1)&3,b=(j+2)&3,c=(j+3)&3;
  for (int k=0;k<n;k++) ll[k] -= flog(1.f + fexp(V[a][k]-V[j][k]) + fexp(V[b][k]-V[j][k]) + fexp(V[c][k]-V[j][k]));
}
#define SPLIT(xx) float ax_=fabsf(xx), lx = ax_>1e-6f ? logf(ax_) : -1e9f, sg = (xx)>1e-6f?1.f:((xx)<-1e-6f?-1.f:0.f)
#define SAVE if (ic<ncp && cp[ic]==t+1){ memcpy(out+(long)ic*K+k0, ll, n*sizeof(float)); ic++; }
#define ROW(i) (par+(long)(i)*st+k0)

void ll_session(int kind, const float *par, long K, long st, const float *x, const int *choice, const int *reset, int T,
                const int *cp, int ncp, float *out){
  static __thread float U[TM][B], W[TM+1][B];
  for (long k0=0; k0<K; k0+=B){
    int n=(int)(K-k0<B?K-k0:B), ic=0; float ll[B]; memset(ll,0,sizeof ll); float V[4][B];
    if (kind==0||kind==6){ const float wE = kind==6 ? 0.f : 1.f;
      const float *Ar=ROW(0),*Ap=ROW(1),*kp=ROW(2),*bF=ROW(3),*bw=ROW(4),*bl=ROW(5),*al=ROW(6),*Q0=ROW(7),*D=ROW(8),*bH=ROW(9),*b2=ROW(10),*b3=ROW(11),*b4=ROW(12);
      float Ev[4][B],EF[4][B],Pw[4][B],Pl[4][B],H[4]={0,0,0,0};
      for (int t=0;t<T;t++){
        int j=choice[t];
        if (t==0||reset[t]){ memset(EF,0,sizeof EF); memset(Pw,0,sizeof Pw); memset(Pl,0,sizeof Pl); for(int d=0;d<4;d++){H[d]=0; for(int k=0;k<n;k++)Ev[d][k]=Q0[k];} }
        for (int d=0;d<4;d++) for (int k=0;k<n;k++) V[d][k]=wE*Ev[d][k]+EF[d][k]*bF[k]+Pw[d][k]*bw[k]+Pl[d][k]*bl[k]+H[d]*bH[k];
        for (int k=0;k<n;k++){ V[1][k]+=b2[k]; V[2][k]+=b3[k]; V[3][k]+=b4[k]; }
        softmax_ll(V,j,ll,n);
        SPLIT(x[t]); const float *A=sg>=0?Ar:Ap,*N=sg>=0?Ap:Ar;
        for (int k=0;k<n;k++){ float u=sg*fexp(al[k]*lx); Ev[j][k]+=A[k]*(u-Ev[j][k]); EF[j][k]+=A[k]*(sg-EF[j][k]); }
        for (int d=0;d<4;d++) if(d!=j) for (int k=0;k<n;k++){ Ev[d][k]*=D[k]; EF[d][k]+=N[k]*(-sg/3.f-EF[d][k]); }
        for (int d=0;d<4;d++) for (int k=0;k<n;k++){ Pw[d][k]*=kp[k]; Pl[d][k]*=kp[k]; }
        for (int k=0;k<n;k++){ Pw[j][k]= sg>=0?kp[k]:0.f; Pl[j][k]= sg>=0?0.f:kp[k]; }
        H[j]+=0.01f; SAVE
      }
    } else if (kind==1){
      const float *th=ROW(0),*De=ROW(1),*aE=ROW(2),*ph=ROW(3),*C=ROW(4),*s0=ROW(5); float Q[4][B],E[4][B];
      for (int t=0;t<T;t++){
        int j=choice[t];
        if (t==0||reset[t]) for(int d=0;d<4;d++) for(int k=0;k<n;k++){Q[d][k]=0.f;E[d][k]=s0[k];}
        for (int d=0;d<4;d++) for(int k=0;k<n;k++) V[d][k]=(Q[d][k]+E[d][k])*C[k];
        softmax_ll(V,j,ll,n); SPLIT(x[t]);
        for (int d=0;d<4;d++) for(int k=0;k<n;k++){ Q[d][k]*=De[k]; E[d][k]+=aE[k]*(ph[k]-E[d][k]); }
        for (int k=0;k<n;k++){ Q[j][k]+=sg*fexp(th[k]*lx); E[j][k]=0.f; }
        SAVE
      }
    } else if (kind==2){
      const float *pw=ROW(0),*pl=ROW(1); float g[4][B];                      /* stay/leave after a win, after a loss */
      for (int k=0;k<n;k++){ g[0][k]=flog(pw[k]); g[1][k]=flog((1.f-pw[k])/3.f); g[2][k]=flog(1.f-pl[k]); g[3][k]=flog(pl[k]/3.f); }
      for (int t=0;t<T;t++){
        if (t==0||reset[t]) for(int k=0;k<n;k++) ll[k]-=1.3862943611f;
        else { int m=(x[t-1]<-1e-6f?2:0)+(choice[t]!=choice[t-1]); for(int k=0;k<n;k++) ll[k]+=g[m][k]; }
        SAVE
      }
    } else if (kind==3){
      const float *A=ROW(0),*al=ROW(1),*la=ROW(2),*C=ROW(3),*wW=ROW(4),*wB=ROW(5),*fa=ROW(6); float M[4][B],Wo[4][B],Be[4][B];
      for (int t=0;t<T;t++){
        int j=choice[t];
        if (t==0||reset[t]){ memset(M,0,sizeof M); memset(Wo,0,sizeof Wo); memset(Be,0,sizeof Be); }
        for (int d=0;d<4;d++) for(int k=0;k<n;k++) V[d][k]=C[k]*(M[d][k]+wW[k]*Wo[d][k]+wB[k]*Be[d][k]);
        softmax_ll(V,j,ll,n); SPLIT(x[t]);
        for (int d=0;d<4;d++) for(int k=0;k<n;k++){ Wo[d][k]*=fa[k]; Be[d][k]*=fa[k]; }
        for (int k=0;k<n;k++){ float u=fexp(al[k]*lx)*(sg<0?-la[k]:sg); M[j][k]+=A[k]*(u-M[j][k]); Wo[j][k]=u<Wo[j][k]?u:Wo[j][k]; Be[j][k]=u>Be[j][k]?u:Be[j][k]; }
        SAVE
      }
    } else if (kind==4){
      const float *al=ROW(0),*s2=ROW(1),*q=ROW(2),*m0=ROW(3),*C=ROW(4),*bU=ROW(5),*bT=ROW(6); float M[4][B],S[4][B];
      for (int t=0;t<T;t++){
        int j=choice[t];
        if (t==0||reset[t]) for(int d=0;d<4;d++) for(int k=0;k<n;k++){M[d][k]=m0[k];S[d][k]=1.f;}
        float tot[B]; for (int k=0;k<n;k++) tot[k]=C[k]+bT[k]/sqrtf(S[0][k]+S[1][k]+S[2][k]+S[3][k]);
        for (int d=0;d<4;d++) for(int k=0;k<n;k++) V[d][k]=M[d][k]*tot[k]+bU[k]*sqrtf(S[d][k]);
        softmax_ll(V,j,ll,n); SPLIT(x[t]);
        for (int k=0;k<n;k++){ float g=S[j][k]/(S[j][k]+s2[k]); M[j][k]+=g*(sg*fexp(al[k]*lx)-M[j][k]); S[j][k]*=1.f-g; }
        for (int d=0;d<4;d++) for(int k=0;k<n;k++) S[d][k]+=q[k];
        SAVE
      }
    } else {
      const float *al=ROW(0),*de=ROW(1),*Q0=ROW(2),*C=ROW(3),*la=ROW(4); int t0=0;
      for (int l=1;l<=T;l++){ float lg=logf((float)l); for(int k=0;k<n;k++) W[l][k]=fexp(-de[k]*lg); }
      for (int t=0;t<T;t++){
        int j=choice[t]; if (t==0||reset[t]) t0=t;
        float Nu[4][B],De[4][B]; const float *w0=W[t-t0+1];
        for (int d=0;d<4;d++) for(int k=0;k<n;k++){ Nu[d][k]=w0[k]*Q0[k]; De[d][k]=w0[k]; }
        for (int i=t0;i<t;i++){ const float *w=W[t-i],*u=U[i]; float *a=Nu[choice[i]],*b=De[choice[i]]; for(int k=0;k<n;k++){ a[k]+=w[k]*u[k]; b[k]+=w[k]; } }
        for (int d=0;d<4;d++) for(int k=0;k<n;k++) V[d][k]=C[k]*Nu[d][k]/De[d][k];
        softmax_ll(V,j,ll,n); SPLIT(x[t]);
        for (int k=0;k<n;k++) U[t][k]=fexp(al[k]*lx)*(sg<0?-la[k]:sg);
        SAVE
      }
    }
  }
}

/* One player plays one round of T picks: cards is T x 4 (the card on top of each deck at each trial if it is a drifting game, or the
 * d-th deck's cards in order if drift = 0). unif: T uniform numbers. Returns the choices, the outcomes and their log-probability. */
double sim_round(int kind, const float *par, long st, const float *cards, int drift, const float *unif, int T, int *ch, float *xo){
  double lp=0; double p0[13]; for(int i=0;i<13;i++) p0[i]=par[i*st];
  double Ev[4],EF[4]={0},Pw[4]={0},Pl[4]={0},H[4]={0},Q[4]={0},E[4],M[4]={0},Wo[4]={0},Be[4]={0},S[4]={1,1,1,1}; int drawn[4]={0};
  for (int d=0;d<4;d++){ Ev[d]=p0[7]; E[d]=p0[5]; if(kind==4) M[d]=p0[3]; }
  for (int t=0;t<T;t++){
    double V[4],P[4],s=0,mx=-1e300;
    if (kind==2){
      if (t==0) for(int d=0;d<4;d++) P[d]=.25;
      else { double st_=xo[t-1]<-1e-6f?1-p0[1]:p0[0]; for(int d=0;d<4;d++) P[d]= d==ch[t-1]?st_:(1-st_)/3; }
    } else {
      for (int d=0;d<4;d++){
        if (kind==0||kind==6) V[d]=(kind==6?0:Ev[d])+EF[d]*p0[3]+Pw[d]*p0[4]+Pl[d]*p0[5]+H[d]*p0[9]+(d?p0[9+d]:0);
        else if (kind==1) V[d]=(Q[d]+E[d])*p0[4];
        else if (kind==3) V[d]=p0[3]*(M[d]+p0[4]*Wo[d]+p0[5]*Be[d]);
        else if (kind==4) V[d]=p0[4]*M[d]+p0[5]*sqrt(S[d])+p0[6]*M[d]/sqrt(S[0]+S[1]+S[2]+S[3]);
        else { double a=pow(t+1,-p0[1]), nu=a*p0[2], de=a; for(int i=0;i<t;i++) if(ch[i]==d){ double w=pow(t-i,-p0[1]), v=xo[i]; double u=v>1e-6?pow(v,p0[0]):(v<-1e-6?-p0[4]*pow(-v,p0[0]):0); nu+=w*u; de+=w; } V[d]=p0[3]*nu/de; }
        if (V[d]>mx) mx=V[d];
      }
      for (int d=0;d<4;d++){ P[d]=exp(V[d]-mx); s+=P[d]; } for (int d=0;d<4;d++) P[d]/=s;
    }
    double c=0; int j=3; for (int d=0;d<4;d++){ c+=P[d]; if (unif[t]<c){ j=d; break; } }
    lp+=log(P[j]); ch[t]=j; double v=drift?cards[4*t+j]:cards[4*drawn[j]+j]; drawn[j]++; xo[t]=(float)v;
    double sg=v>1e-6?1:(v<-1e-6?-1:0), av=fabs(v);
    if (kind==0||kind==6){
      double u=sg*(sg!=0?pow(av,p0[6]):0), a=sg>=0?p0[0]:p0[1], un=sg>=0?p0[1]:p0[0];
      for (int d=0;d<4;d++){ if(d!=j){ Ev[d]*=p0[8]; EF[d]+=un*(-sg/3-EF[d]); } Pw[d]*=p0[2]; Pl[d]*=p0[2]; }
      Ev[j]+=a*(u-Ev[j]); EF[j]+=a*(sg-EF[j]); Pw[j]=sg>=0?p0[2]:0; Pl[j]=sg>=0?0:p0[2]; H[j]+=.01;
    } else if (kind==1){
      for (int d=0;d<4;d++){ Q[d]*=p0[1]; E[d]+=p0[2]*(p0[3]-E[d]); } Q[j]+=sg*(sg!=0?pow(av,p0[0]):0); E[j]=0;
    } else if (kind==3){
      for (int d=0;d<4;d++){ Wo[d]*=p0[6]; Be[d]*=p0[6]; } double u=(sg!=0?pow(av,p0[1]):0)*(sg<0?-p0[2]:1); M[j]+=p0[0]*(u-M[j]); if(u<Wo[j])Wo[j]=u; if(u>Be[j])Be[j]=u;
    } else if (kind==4){
      double g=S[j]/(S[j]+p0[1]); M[j]+=g*(sg*(sg!=0?pow(av,p0[0]):0)-M[j]); S[j]*=1-g; for (int d=0;d<4;d++) S[d]+=p0[2];
    }
  }
  return lp;
}
