/* The new games, fast part (called by scripts/76_newgames.py): the log-probability of one player's choices for many parameter
 * sets at once, under NOVA + habit (script 66) or with the choice kernel in place of perseverance (script 68).
 * New here: games with several rounds, trials without outcomes, and a tenth parameter.
 * par: 10 rows x K: Arew Apun keep betaF betaP alpha Q0 D betaH kappa. kappa (0 to 1): how much a pick made because the game
 * said so counts toward habit and perseverance, next to a free pick (1).
 * reset[t] = 1: new decks from this trial on: values, perseverance and habit start again.
 * told[t] = 1: the game says which deck to pick; the pick is not scored. show[t] = 1: the pick's outcome is shown and learned;
 * if 0, values stay as they are. x: outcomes / 100, T x 4. out: ncp x K, the running log-likelihood after trial cp[i]. */
#include <math.h>
#include <string.h>
#include <stdint.h>
#define B 512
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
void newgames_ll(const float *par, long K, const float *x, const int *choice, const int *told, const int *show, const int *reset,
                 int T, int kernel, const int *cp, int ncp, float *out){
  for (long k0 = 0; k0 < K; k0 += B){
    int n = (int)(K - k0 < B ? K - k0 : B);
    float Ev[4][B], EF[4][B], PS[4][B], F[4] = {0,0,0,0}, G[4] = {0,0,0,0}, ll[B];
    const float *Ar=par+k0,*Ap=par+K+k0,*kp=par+2*K+k0,*bF=par+3*K+k0,*bP=par+4*K+k0,*al=par+5*K+k0,*Q0=par+6*K+k0,
                *D=par+7*K+k0,*bH=par+8*K+k0,*ka=par+9*K+k0;
    memset(ll,0,sizeof ll); int ic = 0;
    for (int t=0; t<T; t++){
      int j = choice[t];
      if (t==0 || reset[t]){
        memset(EF,0,sizeof EF); memset(PS,0,sizeof PS);
        for (int d=0; d<4; d++){ F[d]=G[d]=0.f; for (int k=0;k<n;k++) Ev[d][k]=Q0[k]; }
      }
      if (!told[t]){
        int a=(j+1)&3,b=(j+2)&3,c=(j+3)&3;
        float fa=F[a]-F[j],fb=F[b]-F[j],fc=F[c]-F[j], ga=G[a]-G[j],gb=G[b]-G[j],gc=G[c]-G[j];
        for (int k=0;k<n;k++){
          float vj = Ev[j][k]+EF[j][k]*bF[k]+PS[j][k]*bP[k];
          float s = 1.f + fexp(Ev[a][k]+EF[a][k]*bF[k]+PS[a][k]*bP[k]+(fa+ga*ka[k])*bH[k]-vj)
                        + fexp(Ev[b][k]+EF[b][k]*bF[k]+PS[b][k]*bP[k]+(fb+gb*ka[k])*bH[k]-vj)
                        + fexp(Ev[c][k]+EF[c][k]*bF[k]+PS[c][k]*bP[k]+(fc+gc*ka[k])*bH[k]-vj);
          ll[k] -= flog(s);
        }
      }
      if (show[t]){
        float xx = x[4*t+j], ax = fabsf(xx), lx = ax>1e-6f ? logf(ax) : -1e9f, sg = xx>1e-6f?1.f:(xx<-1e-6f?-1.f:0.f);
        const float *A = sg>=0 ? Ar : Ap, *U = sg>=0 ? Ap : Ar;
        for (int k=0;k<n;k++){
          float u = sg*fexp(al[k]*lx);
          Ev[j][k] += A[k]*(u-Ev[j][k]); EF[j][k] += A[k]*(sg-EF[j][k]);
        }
        for (int d=0; d<4; d++) if (d!=j) for (int k=0;k<n;k++){ Ev[d][k] *= D[k]; EF[d][k] += U[k]*(-sg/3.f-EF[d][k]); }
      }
      for (int d=0; d<4; d++) for (int k=0;k<n;k++) PS[d][k]*=kp[k];
      for (int k=0;k<n;k++){
        float w = told[t] ? ka[k] : 1.f;
        PS[j][k] += kernel ? w*(1.f-kp[k]) : w*(kp[k]-PS[j][k]);
      }
      if (told[t]) G[j]+=0.01f; else F[j]+=0.01f;
      if (ic<ncp && cp[ic]==t+1){ memcpy(out+(long)ic*K+k0, ll, n*sizeof(float)); ic++; }
    }
  }
}
