# UNTESTED here (R was not installed in the build environment). Multigroup invariance for the A-GII.
# Run on the CFA half (or full sample). Reverse-code D items first (6 - x for items 3,4,8,9,13,14,18,19,23,24).
library(lavaan); library(semTools)
d <- read.csv("data/YOUR_DATA.csv")
Ditems <- c("COG3","COG4","ACA3","ACA4","CRE3","CRE4","SOC3","SOC4","PRO3","PRO4")
d[Ditems] <- 6 - d[Ditems]
model <- '
 COG =~ COG1+COG2+COG3+COG4+COG5
 ACA =~ ACA1+ACA2+ACA3+ACA4+ACA5
 CRE =~ CRE1+CRE2+CRE3+CRE4+CRE5
 SOC =~ SOC1+SOC2+SOC3+SOC4+SOC5
 PRO =~ PRO1+PRO2+PRO3+PRO4+PRO5'
for (g in c("GENDER","EDU","RES")) {
  dd <- d; if (g == "GENDER") dd <- subset(d, GENDER %in% c(1,2))     # n=14 'other' is too small for MG-CFA
  cat("\n==== grouping:", g, "====\n")
  cfg <- cfa(model, dd, group = g, estimator = "MLR")
  met <- cfa(model, dd, group = g, estimator = "MLR", group.equal = "loadings")
  sca <- cfa(model, dd, group = g, estimator = "MLR", group.equal = c("loadings","intercepts"))
  print(compareFit(cfg, met, sca))                                       # report dCFI, dRMSEA per step (the manuscript omitted these)
  print(fitMeasures(sca, c("cfi.robust","rmsea.robust","srmr")))
}
# second-order model + omega
so <- paste0(model, "\n GII =~ COG+ACA+CRE+SOC+PRO")
fit <- cfa(so, d, estimator = "MLR"); print(fitMeasures(fit, c("chisq","df","cfi.robust","tli.robust","rmsea.robust","srmr")))
print(compRelSEM(cfa(model, d)))
