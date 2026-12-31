#!/usr/bin/env python3
"""Post hoc design check of replication rule R2 (aggregate inputs only, no patient data).
How often would "95% Newcombe CI of the difference within +-5 points" be met if BOTH sets had the SAME true rate?
Exact sum over the two binomial distributions; also the CI half-width when only the new sample grows."""
from math import exp, lgamma, log, sqrt
Z = 1.959964
def wilson(x, n):
    p = x / n; d = 1 + Z*Z/n; c = (p + Z*Z/(2*n)) / d
    h = Z * sqrt(p*(1-p)/n + Z*Z/(4*n*n)) / d
    return p, c - h, c + h
def newcombe(x0, n0, x1, n1):
    a, b = wilson(x0, n0), wilson(x1, n1); d = b[0] - a[0]
    return d, d - sqrt((b[0]-b[1])**2 + (a[2]-a[0])**2), d + sqrt((b[2]-b[0])**2 + (a[0]-a[1])**2)
def pmf(n, p):
    return [exp(lgamma(n+1)-lgamma(k+1)-lgamma(n-k+1)+k*log(p)+(n-k)*log(1-p)) for k in range(n+1)]
def p_pass(p, n0, n1, m=0.05):
    f0, f1 = pmf(n0, p), pmf(n1, p); s = 0.0
    for i, a in enumerate(f0):
        if a < 1e-9: continue
        for j, b in enumerate(f1):
            if b < 1e-9: continue
            _, lo, hi = newcombe(i, n0, j, n1)
            if lo >= -m and hi <= m: s += a*b
    return s
if __name__ == "__main__":
    print("observed 61/480 vs 81/480 (points):", [round(100*v, 1) for v in newcombe(61, 480, 81, 480)])
    print("observed 81/480 Wilson (points):", [round(100*v, 1) for v in wilson(81, 480)])
    for p in (0.127, 0.148, 0.169):
        print(f"identical true rate {p:.3f}: P(rule met), 480 vs 480 = {p_pass(p, 480, 480):.3f}")
    for n in (480, 1000, 2000, 5000, 10000):
        h = Z*100*sqrt(0.15*0.85/n); h0 = Z*100*sqrt(61/480*(1-61/480)/480 + 0.15*0.85/n)
        print(f"new n={n:>5}: half-width single proportion (p=0.15) {h:.1f}; difference vs original {h0:.1f}")
