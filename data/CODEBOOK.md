# Codebook (mirrors manuscript Annexure B)
Item columns COG1-5, ACA1-5, CRE1-5, SOC1-5, PRO1-5: integers 1-5 (strongly disagree - strongly agree), RAW (do not reverse-code in the file).
Dependence-worded (D) items, reverse-coded inside the code: 3,4,8,9,13,14,18,19,23,24 = COG3,COG4,ACA3,ACA4,CRE3,CRE4,SOC3,SOC4,PRO3,PRO4.
Grouping: GENDER 1=M 2=F 3=Other | EDU 1=Upper secondary 2=UG 3=PG | RES 1=Urban 2=Semi-urban 3=Rural | REGION 1=N 2=S 3=E 4=W 5=C 6=NE.
Criterion variables used by 04_criterion_and_groups.py are PLACEHOLDER names (ANX, SKILL, DISPL, INDEP): rename in the script to your real columns.
Check that your own coding of GENDER/EDU/RES/REGION matches this table before running R/invariance_lavaan.R.
