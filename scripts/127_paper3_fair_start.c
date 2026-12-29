/* Paper 3 (scripts/127_paper3_fair_start.R): NOVA, habit, the loss chaser, the choice kernel and Ping Pong, in C so that the fits take
   minutes. The equations are those of scripts 50, 66 and 68; the R script checks this file against them before it is used. */
#include <R.h>
#include <Rinternals.h>
#include <math.h>

/* kind 0: NOVA's eight parameters, then betaH if flag[0], then betaL if flag[1].
   kind 1 (choice kernel) and 2 (Ping Pong): Arew, Apun, betaF, alpha, Q0, D, betaH, rho, betaT. */
static void model_lp(const double *p, const int *choice, const double *win, const double *loss, int T, const int *flag, double *lp) {
  int kind = flag[2];
  double Arew = p[0], Apun = p[1], fade = 0, bF, bP = 0, alpha, Q0, D, bH = 0, bL = 0, rho = 0, bT = 0;
  if (kind == 0) { fade = 1.0 / pow(3.0, p[2]); bF = p[3]; bP = p[4]; alpha = p[5]; Q0 = p[6]; D = p[7]; int k = 8; if (flag[0]) bH = p[k++]; if (flag[1]) bL = p[k++]; }
  else { bF = p[2]; alpha = p[3]; Q0 = p[4]; D = p[5]; bH = p[6]; rho = p[7]; bT = p[8]; }
  double ev[4], ef[4] = {0, 0, 0, 0}, ps[4] = {0, 0, 0, 0}, h[4] = {0, 0, 0, 0}, l[4] = {0, 0, 0, 0}, tr[4] = {0, 0, 0, 0};
  for (int j = 0; j < 4; j++) ev[j] = Q0;
  for (int t = 0; t < T; t++) {
    double v[4], mx = R_NegInf, s = 0;
    int c = choice[t] - 1;
    for (int j = 0; j < 4; j++) { v[j] = ev[j] + ef[j] * bF + ps[j] * bP + h[j] * bH + l[j] * bL + tr[j] * bT; if (v[j] > mx) mx = v[j]; }
    for (int j = 0; j < 4; j++) s += exp(v[j] - mx);
    lp[t] = v[c] - mx - log(s);
    double x = (win[t] + loss[t]) / 100, sgn = (x > 0) - (x < 0), u = sgn * pow(fabs(x), alpha);
    double a = x >= 0 ? Arew : Apun, b = x >= 0 ? Apun : Arew;
    if (kind == 2 && t > 0 && choice[t - 1] != choice[t]) tr[choice[t - 1] - 1] = -tr[choice[t - 1] - 1];
    for (int j = 0; j < 4; j++) {
      if (j == c) { ev[j] += a * (u - ev[j]); ef[j] += a * (sgn - ef[j]); ps[j] = fade; }
      else { ev[j] *= D; ef[j] += b * (-sgn / 3 - ef[j]); ps[j] *= fade; }
      tr[j] *= 1 - rho; l[j] = 0;
    }
    tr[c] += rho; h[c] += 0.01; if (x < 0) l[c] = 1;
  }
}

SEXP fair_lp(SEXP p, SEXP choice, SEXP win, SEXP loss, SEXP flag) {
  int T = length(choice);
  SEXP out = PROTECT(allocVector(REALSXP, T));
  model_lp(REAL(p), INTEGER(choice), REAL(win), REAL(loss), T, INTEGER(flag), REAL(out));
  UNPROTECT(1);
  return out;
}

/* What the fits minimize: minus the log-likelihood of the training trials, plus the distance from the group prior */
SEXP fair_obj(SEXP x, SEXP lo, SEXP hi, SEXP choice, SEXP win, SEXP loss, SEXP train, SEXP flag, SEXP mu, SEXP sig2) {
  int K = length(x), T = length(choice);
  double p[16], lp[400], out = 0;
  if (K > 16 || T > 400) error("too many parameters or trials");
  for (int k = 0; k < K; k++) p[k] = REAL(lo)[k] + (REAL(hi)[k] - REAL(lo)[k]) / (1 + exp(-REAL(x)[k]));
  model_lp(p, INTEGER(choice), REAL(win), REAL(loss), T, INTEGER(flag), lp);
  for (int t = 0; t < T; t++) if (LOGICAL(train)[t]) out -= lp[t];
  for (int k = 0; k < K; k++) { double d = REAL(x)[k] - REAL(mu)[k]; out += d * d / (2 * REAL(sig2)[k]); }
  return ScalarReal(out);
}
