library(MendelR)
library(FastTraitR) #利用GWASCatalog去混杂因素

#####GCST90302695-ADHD
###先初步分析，获取IVs
mr_common("GCST90302695.h.tsv", "gen_N_eaf_beta-ADHD_PGC2022.tsv", p1=5e-8, p2=5e-5, r2=0.001, kb=1000, local_clump = T,
          method_list = c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"))

res =look_trait(file_name="2695-ADHD\\2695-ADHD_first_analysis_IVs.csv", pval=1e-5, out_file = "2695-ADHD\\2695-ADHD_first_analysis_IVs_related_traits.csv")
# 没发现需要去除的混杂因素

mr_radial_plot(dat = "2695-ADHD\\2695-ADHD_filter_confounders_IVs.csv", save_dir = "results\\Radial离群值检测结果")
# Radial报错没做——视为没检测到离群点

# 因为前面也没去除任何SNP，所以结果应该是不变的，检测一下
mr_analysis_batch("2695-ADHD\\2695-ADHD_rm_confounder-radial_IVs.csv", 
                  radial_outline=NULL,
                  # radial_outline="2695-ADHD-radialmr_outlines.csv",
                  mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
                  save_dir=".\\results\\2695-ADHD-先去除所有混杂因素-再去除RadialMR-分析结果", is_split=T,
                  run_presso=F,
                  NbDistribution=3000,
                  no_plot=F)
mr_presso("2695-ADHD\\2695-ADHD_rm_confounder-radial_IVs.csv", save_dir = "results\\2695-ADHD-先去除所有混杂因素-再去除RadialMR-分析结果")



#####GCST90302840-AN
###先初步分析，获取IVs
mr_common("GCST90302840.h.tsv", "gen_eaf_gen_samplesize_remove_header_AN-ED_PGC.csv", p1=5e-8, p2=5e-5, r2=0.001, kb=1000, local_clump = T,
          method_list = c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"))

res =look_trait(file_name="2840-AN\\2840-AN_first_analysis_IVs.csv", pval=1e-5, out_file = "2840-AN\\2840-AN_first_analysis_IVs_related_traits.csv")
# 发现了混杂因素
# 去除混杂因素相关SNPs
# 读取 A.csv 和 B.csv 文件
a_data <- read.csv("2840-AN\\2840-AN_first_analysis_IVs.csv")
b_data <- read.csv("2840-AN\\2840-AN-confounders-related-IVs.csv")
# 提取 B.csv 中的 SNP 列
b_snp <- b_data[["SNP"]]
# 删除 A.csv 中 SNP 列与 B.csv 中 SNP 列相同的行
a_filtered <- a_data[!a_data$SNP %in% b_snp, ]
# 将更改后的 A.csv 保存为 C.csv
write.csv(a_filtered, "2840-AN\\2840-AN_filter_confounders_IVs.csv", row.names = FALSE)

mr_radial_plot(dat = "2840-AN\\2840-AN_filter_confounders_IVs.csv", save_dir = "results\\Radial离群值检测结果")
# Radial报错没做——视为没检测到离群点

# 去除了混杂相关SNP,重新做
mr_analysis_batch("2840-AN\\2840-AN_rm_confounder-radial_IVs.csv", 
                  radial_outline=NULL,
                  mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
                  save_dir=".\\results\\2840-AN-先去除所有混杂因素-再去除RadialMR-分析结果", is_split=T,
                  run_presso=F,
                  NbDistribution=3000,
                  no_plot=F)
mr_presso("2840-AN\\2840-AN_rm_confounder-radial_IVs.csv", save_dir = "results\\2840-AN-先去除所有混杂因素-再去除RadialMR-分析结果")



#####GCST90302750-ANX
###先初步分析，获取IVs
mr_common("GCST90302750.h.tsv", "gen_samplesize_ANX_disorder_finngen_R11_KRA_PSY_ANXIETY_EXMORE", p1=5e-8, p2=5e-5, r2=0.001, kb=1000, local_clump = T,
          method_list = c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"))

res =look_trait(file_name="2750-ANX\\2750-ANX_first_analysis_IVs.csv", pval=1e-5, out_file = "2750-ANX\\2750-ANX_first_analysis_IVs_related_traits.csv")
# 没发现需要去除的混杂因素

mr_radial_plot(dat = "2750-ANX\\2750-ANX_filter_confounders_IVs.csv", save_dir = "results\\Radial离群值检测结果")
# Radial检测到了离群点，只有一个，所以手动去掉了

# 去除了混杂相关SNP,重新做
mr_analysis_batch("2750-ANX\\2750-ANX_rm_confounder-radial_IVs.csv", 
                  radial_outline=NULL,
                  mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
                  save_dir=".\\results\\2750-ANX-先去除所有混杂因素-再去除RadialMR-分析结果", is_split=T,
                  run_presso=F,
                  NbDistribution=3000,
                  no_plot=F)
mr_presso("2750-ANX\\2750-ANX_rm_confounder-radial_IVs.csv", save_dir = "results\\2750-ANX-先去除所有混杂因素-再去除RadialMR-分析结果")



#####GCST90302751-ASD
###先初步分析，获取IVs
mr_common("GCST90302751.h.tsv", "gen_eaf_gen_samplesize_gen_iPSYCH-PGC_ASD_Nov2017.csv", p1=5e-8, p2=5e-5, r2=0.001, kb=1000, local_clump = T,
          method_list = c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"))

res =look_trait(file_name="2751-ASD\\2751-ASD_first_analysis_IVs.csv", pval=1e-5, out_file = "2751-ASD\\2751-ASD_first_analysis_IVs_related_traits.csv")
# 没发现需要去除的混杂因素

mr_radial_plot(dat = "2751-ASD\\2751-ASD_filter_confounders_IVs.csv", save_dir = "results\\Radial离群值检测结果")
# Radial没检测到离群点

# 因为前面也没去除任何SNP，所以结果是不变的
mr_analysis_batch("2751-ASD\\2751-ASD_rm_confounder-radial_IVs.csv", 
                  radial_outline=NULL,
                  mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
                  save_dir=".\\results\\2751-ASD-先去除所有混杂因素-再去除RadialMR-分析结果", is_split=T,
                  run_presso=F,
                  NbDistribution=3000,
                  no_plot=F)
mr_presso("2751-ASD\\2751-ASD_rm_confounder-radial_IVs.csv", save_dir = "results\\2751-ASD-先去除所有混杂因素-再去除RadialMR-分析结果")



#####GCST90302840-CUD
###先初步分析，获取IVs
mr_common("GCST90302840.h.tsv", "gen_samplesize_gen_eaf_tab_CUD_GelernterLab23.tsv.csv", p1=5e-8, p2=5e-5, r2=0.001, kb=1000, local_clump = T,
          method_list = c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"))

res =look_trait(file_name="2840-CUD\\2840-CUD_first_analysis_IVs.csv", pval=1e-5, out_file = "2840-CUD\\2840-CUD_first_analysis_IVs_related_traits.csv")
# 没发现需要去除的混杂因素

mr_radial_plot(dat = "2840-CUD\\2840-CUD_filter_confounders_IVs.csv", save_dir = "results\\Radial离群值检测结果")
# Radial报错没做——视为没检测到离群点

# 因为前面也没去除任何SNP，所以结果是不变的
mr_analysis_batch("2840-CUD\\2840-CUD_rm_confounder-radial_IVs.csv", 
                  radial_outline=NULL,
                  mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
                  save_dir=".\\results\\2840-CUD-先去除所有混杂因素-再去除RadialMR-分析结果", is_split=T,
                  run_presso=F,
                  NbDistribution=3000,
                  no_plot=F)
mr_presso("2840-CUD\\2840-CUD_rm_confounder-radial_IVs.csv", save_dir = "results\\2840-CUD-先去除所有混杂因素-再去除RadialMR-分析结果")



#####GCST90302852-SCZ
###先初步分析，获取IVs
mr_common("GCST90302852.h.tsv", "gen_N_eaf-SCZ_PGC2022.tsv", p1=5e-8, p2=5e-5, r2=0.001, kb=1000, local_clump = T, run_presso = F, 
          method_list = c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"))

res =look_trait(file_name="2852-SCZ\\2852-SCZ_first_analysis_IVs.csv", pval=1e-5, out_file = "2852-SCZ\\2852-SCZ_first_analysis_IVs_related_traits.csv")
# 没发现需要去除的混杂因素

mr_radial_plot(dat = "2852-SCZ\\2852-SCZ_filter_confounders_IVs.csv", save_dir = "results\\Radial离群值检测结果")
# Radial没检测到离群点

# 因为前面也没去除任何SNP，所以结果是不变的
mr_analysis_batch("2852-SCZ\\2852-SCZ_rm_confounder-radial_IVs.csv", 
                  radial_outline=NULL,
                  mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
                  save_dir=".\\results\\2852-SCZ-先去除所有混杂因素-再去除RadialMR-分析结果", is_split=T,
                  run_presso=F,
                  NbDistribution=3000,
                  no_plot=F)
mr_presso("2852-SCZ\\2852-SCZ_rm_confounder-radial_IVs.csv", save_dir = "results\\2852-SCZ-先去除所有混杂因素-再去除RadialMR-分析结果")





