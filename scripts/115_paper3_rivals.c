/* Paper 3 (scripts/115_paper3_rivals.R): NOVA, habit and four rivals of habit, in C so that the fits take minutes.
   NOVA's equations are those of scripts/50_hybrid_model.R and habit is that of scripts/66_nova_variants.R; the R script
   checks both against those scripts before it uses this file. */
#include <R.h>
#include <Rinternals.h>
#include <math.h>

/* p: NOVA's eight parameters, then the extras that are switched on, in the order habit (1), like (3), steady (1),
   record (1), average (1). flags: which are on. Fills lp[0..T-1] with the log-probability of each choice. */
static void nova_lp(const double *p, const int *choice, const double *win, const double *loss, int T, const int *flag,
                    double *lp) {
  double Arew = p[0], Apun = p[1], fade = 1.0 / pow(3.0, p[2]), bF = p[3], bP = p[4], alpha = p[5], Q0 = p[6], D = p[7];
  int k = 8;
  double bH = flag[0] ? p[k++] : 0;
  double like[4] = {0, 0, 0, 0};
  if (flag[1]) { like[1] = p[k++]; like[2] = p[k++]; like[3] = p[k++]; }
  double grow = flag[2] ? p[k++] : 0;
  double bR = flag[3] ? p[k++] : 0;
  double bM = flag[4] ? p[k++] : 0;
  double ev[4], ef[4] = {0, 0, 0, 0}, ps[4] = {0, 0, 0, 0}, h[4] = {0, 0, 0, 0}, rec[4] = {0, 0, 0, 0}, sum[4] = {0, 0, 0, 0};
  int n[4] = {0, 0, 0, 0};
  for (int j = 0; j < 4; j++) ev[j] = Q0;
  for (int t = 0; t < T; t++) {
    double v[4], mx = R_NegInf, s = 0, steady = flag[2] ? pow((t + 1) / 10.0, grow) : 1.0;
    int c = choice[t] - 1;
    for (int j = 0; j < 4; j++) {
      v[j] = steady * (ev[j] + ef[j] * bF + ps[j] * bP) + h[j] * bH + like[j] + rec[j] * bR + (n[j] ? sum[j] / n[j] : 0) * bM;
      if (v[j] > mx) mx = v[j];
    }
    for (int j = 0; j < 4; j++) s += exp(v[j] - mx);
    lp[t] = v[c] - mx - log(s);
    double x = (win[t] + loss[t]) / 100, sgn = (x > 0) - (x < 0), u = sgn * pow(fabs(x), alpha);
    double a = x >= 0 ? Arew : Apun, b = x >= 0 ? Apun : Arew;
    for (int j = 0; j < 4; j++) {
      if (j == c) { ev[j] += a * (u - ev[j]); ef[j] += a * (sgn - ef[j]); ps[j] = fade; }
      else { ev[j] *= D; ef[j] += b * (-sgn / 3 - ef[j]); ps[j] *= fade; }
    }
    h[c] += 0.01; rec[c] += sgn / 100; sum[c] += u; n[c]++;
  }
}

SEXP rivals_lp(SEXP p, SEXP choice, SEXP win, SEXP loss, SEXP flag) {
  int T = length(choice);
  SEXP out = PROTECT(allocVector(REALSXP, T));
  nova_lp(REAL(p), INTEGER(choice), REAL(win), REAL(loss), T, INTEGER(flag), REAL(out));
  UNPROTECT(1);
  return out;
}

/* What the fits minimize: minus the log-likelihood of the training trials, plus the distance from the group prior */
SEXP rivals_obj(SEXP x, SEXP lo, SEXP hi, SEXP choice, SEXP win, SEXP loss, SEXP train, SEXP flag, SEXP mu, SEXP sig2) {
  int K = length(x), T = length(choice);
  double p[16], lp[400], out = 0;
  if (K > 16 || T > 400) error("too many parameters or trials");
  for (int k = 0; k < K; k++) p[k] = REAL(lo)[k] + (REAL(hi)[k] - REAL(lo)[k]) / (1 + exp(-REAL(x)[k]));
  nova_lp(p, INTEGER(choice), REAL(win), REAL(loss), T, INTEGER(flag), lp);
  for (int t = 0; t < T; t++) if (LOGICAL(train)[t]) out -= lp[t];
  for (int k = 0; k < K; k++) { double d = REAL(x)[k] - REAL(mu)[k]; out += d * d / (2 * REAL(sig2)[k]); }
  return ScalarReal(out);
}
