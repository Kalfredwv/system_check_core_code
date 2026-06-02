library(MendelR)
library(FastTraitR) #利用GWASCatalog去混杂因素



#####AN-2665
###先初步分析，获取IVs
mr_common("gen_eaf_gen_samplesize_remove_header_AN-ED_PGC.csv", "GCST90302665.h.tsv", p1=5e-8, p2=5e-5, r2=0.001, kb=1000, local_clump = T,
          method_list = c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"))

res =look_trait(file_name="AN-2665\\AN-2665_first_analysis_IVs.csv", pval=1e-5, out_file = "AN-2665\\AN-2665_first_analysis_IVs_related_traits.csv")
# 没发现需要去除的混杂因素

mr_radial_plot(dat = "AN-2665\\AN-2665_filter_confounders_IVs.csv", save_dir = "results\\Radial离群值检测结果")
# Radial检测到一个离群点，手动去除了

# 因为前面也没去除任何SNP，所以结果应该是不变的，检测一下
mr_analysis_batch("AN-2665\\AN-2665_rm_confounder-radial_IVs.csv", 
                  radial_outline=NULL,
                  # radial_outline="AN-2665-radialmr_outlines.csv",
                  mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
                  save_dir=".\\results\\AN-2665-先去除所有混杂因素-再去除RadialMR-分析结果", is_split=T,
                  run_presso=F,
                  NbDistribution=3000,
                  no_plot=F)
mr_presso("AN-2665\\AN-2665_rm_confounder-radial_IVs.csv", save_dir = "results\\AN-2665-先去除所有混杂因素-再去除RadialMR-分析结果")



#####SCZ-2769
###先初步分析，获取IVs
mr_common("gen_N_eaf-SCZ_PGC2022.tsv", "GCST90302769.h.tsv", p1=5e-8, p2=5e-5, r2=0.001, kb=1000, local_clump = T,
          method_list = c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"))

##################################做到还没检查混杂因素
res =look_trait(file_name="SCZ-2769\\SCZ-2769_first_analysis_IVs.csv", pval=1e-5, out_file = "SCZ-2769\\SCZ-2769_first_analysis_IVs_related_traits.csv")
# 发现了混杂因素
# 去除混杂因素相关SNPs
# 读取 A.csv 和 B.csv 文件
a_data <- read.csv("SCZ-2769\\SCZ-2769_first_analysis_IVs.csv")
b_data <- read.csv("SCZ-2769\\SCZ-2769-confounders-related-IVs.csv")
# 提取 B.csv 中的 SNP 列
b_snp <- b_data[["SNP"]]
# 删除 A.csv 中 SNP 列与 B.csv 中 SNP 列相同的行
a_filtered <- a_data[!a_data$SNP %in% b_snp, ]
# 将更改后的 A.csv 保存为 C.csv
write.csv(a_filtered, "SCZ-2769\\SCZ-2769_filter_confounders_IVs.csv", row.names = FALSE)

mr_radial_plot(dat = "SCZ-2769\\SCZ-2769_filter_confounders_IVs.csv", save_dir = "results\\Radial离群值检测结果")
# Radial检测到了离群点
# 只去除IVW-Radial检测到的SNPs
# 读取 A.csv 和 B.csv 文件
a_data <- read.csv("SCZ-2769\\SCZ-2769_filter_confounders_IVs.csv")
b_data <- read.csv("SCZ-2769\\SCZ-2769-ivw-outlines.csv")
# 提取 B.csv 中的 SNP 列
b_snp <- b_data[["SNP"]]
# 删除 A.csv 中 SNP 列与 B.csv 中 SNP 列相同的行
a_filtered <- a_data[!a_data$SNP %in% b_snp, ]
# 将更改后的 A.csv 保存为 C.csv
write.csv(a_filtered, "SCZ-2769\\SCZ-2769_rm_confounder-ivw-radial_IVs.csv", row.names = FALSE)

# 因为前面也没去除任何SNP，所以结果应该是不变的，检测一下
mr_analysis_batch("SCZ-2769\\SCZ-2769_rm_confounder-ivw-radial_IVs.csv", 
                  radial_outline=NULL,
                  # radial_outline="SCZ-2769-radialmr_outlines.csv",
                  mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
                  save_dir=".\\results\\SCZ-2769-先去除所有混杂因素-再去除IVW-Radial-分析结果", is_split=T,
                  run_presso=F,
                  NbDistribution=3000,
                  no_plot=F)
mr_presso("SCZ-2769\\SCZ-2769_rm_confounder-ivw-radial_IVs.csv", save_dir = "results\\SCZ-2769-先去除所有混杂因素-再去除IVW-Radial-分析结果")



#####SCZ-2664
###先初步分析，获取IVs
mr_common("gen_N_eaf-SCZ_PGC2022.tsv", "GCST90302664.h.tsv", p1=5e-8, p2=5e-5, r2=0.001, kb=1000, local_clump = T, run_presso = F, 
          method_list = c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"))

res =look_trait(file_name="SCZ-2664\\SCZ-2664_first_analysis_IVs.csv", pval=1e-5, out_file = "SCZ-2664\\SCZ-2664_first_analysis_IVs_related_traits.csv")
# 发现了混杂因素
# 去除混杂因素相关SNPs
# 读取 A.csv 和 B.csv 文件
a_data <- read.csv("SCZ-2664\\SCZ-2664_first_analysis_IVs.csv")
b_data <- read.csv("SCZ-2664\\SCZ-2664-confounders-related-IVs.csv")
# 提取 B.csv 中的 SNP 列
b_snp <- b_data[["SNP"]]
# 删除 A.csv 中 SNP 列与 B.csv 中 SNP 列相同的行
a_filtered <- a_data[!a_data$SNP %in% b_snp, ]
# 将更改后的 A.csv 保存为 C.csv
write.csv(a_filtered, "SCZ-2664\\SCZ-2664_filter_confounders_IVs.csv", row.names = FALSE)


mr_radial_plot(dat = "SCZ-2664\\SCZ-2664_filter_confounders_IVs.csv", save_dir = "results\\Radial离群值检测结果")
# Radial检测到了离群点
# 只去除IVW-Radial检测到的SNPs
# 读取 A.csv 和 B.csv 文件
a_data <- read.csv("SCZ-2664\\SCZ-2664_filter_confounders_IVs.csv")
b_data <- read.csv("SCZ-2664\\SCZ-2664-ivw-outlines.csv")
# 提取 B.csv 中的 SNP 列
b_snp <- b_data[["SNP"]]
# 删除 A.csv 中 SNP 列与 B.csv 中 SNP 列相同的行
a_filtered <- a_data[!a_data$SNP %in% b_snp, ]
# 将更改后的 A.csv 保存为 C.csv
write.csv(a_filtered, "SCZ-2664\\SCZ-2664_rm_confounder-ivw-radial_IVs.csv", row.names = FALSE)

# 因为前面也没去除任何SNP，所以结果应该是不变的，检测一下
mr_analysis_batch("SCZ-2664\\SCZ-2664_rm_confounder-ivw-radial_IVs.csv", 
                  radial_outline=NULL,
                  # radial_outline="SCZ-2664-radialmr_outlines.csv",
                  mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
                  save_dir=".\\results\\SCZ-2664-先去除所有混杂因素-再去除IVW-Radial-分析结果", is_split=T,
                  run_presso=F,
                  NbDistribution=3000,
                  no_plot=F)
mr_presso("SCZ-2664\\SCZ-2664_rm_confounder-ivw-radial_IVs.csv", save_dir = "results\\SCZ-2664-先去除所有混杂因素-再去除IVW-Radial-分析结果")


#####SCZ-2832
###先初步分析，获取IVs
mr_common("gen_N_eaf-SCZ_PGC2022.tsv", "GCST90302832.h.tsv", p1=5e-8, p2=5e-5, r2=0.001, kb=1000, local_clump = T, run_presso = F,
          method_list = c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"))

res =look_trait(file_name="SCZ-2832\\SCZ-2832_first_analysis_IVs.csv", pval=1e-5, out_file = "SCZ-2832\\SCZ-2832_first_analysis_IVs_related_traits.csv")
# 发现了混杂因素
# 去除混杂因素相关SNPs
# 读取 A.csv 和 B.csv 文件
a_data <- read.csv("SCZ-2832\\SCZ-2832_first_analysis_IVs.csv")
b_data <- read.csv("SCZ-2832\\SCZ-2832-confounders-related-IVs.csv")
# 提取 B.csv 中的 SNP 列
b_snp <- b_data[["SNP"]]
# 删除 A.csv 中 SNP 列与 B.csv 中 SNP 列相同的行
a_filtered <- a_data[!a_data$SNP %in% b_snp, ]
# 将更改后的 A.csv 保存为 C.csv
write.csv(a_filtered, "SCZ-2832\\SCZ-2832_filter_confounders_IVs.csv", row.names = FALSE)


mr_radial_plot(dat = "SCZ-2832\\SCZ-2832_filter_confounders_IVs.csv", save_dir = "results\\Radial离群值检测结果")
# Radial检测到了离群点
# 只去除IVW-Radial检测到的SNPs
# 读取 A.csv 和 B.csv 文件
a_data <- read.csv("SCZ-2832\\SCZ-2832_filter_confounders_IVs.csv")
b_data <- read.csv("SCZ-2832\\SCZ-2832-ivw-outlines.csv")
# 提取 B.csv 中的 SNP 列
b_snp <- b_data[["SNP"]]
# 删除 A.csv 中 SNP 列与 B.csv 中 SNP 列相同的行
a_filtered <- a_data[!a_data$SNP %in% b_snp, ]
# 将更改后的 A.csv 保存为 C.csv
write.csv(a_filtered, "SCZ-2832\\SCZ-2832_rm_confounder-ivw-radial_IVs.csv", row.names = FALSE)

# 因为前面也没去除任何SNP，所以结果应该是不变的，检测一下
mr_analysis_batch("SCZ-2832\\SCZ-2832_rm_confounder-ivw-radial_IVs.csv", 
                  radial_outline=NULL,
                  # radial_outline="SCZ-2832-radialmr_outlines.csv",
                  mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
                  save_dir=".\\results\\SCZ-2832-先去除所有混杂因素-再去除IVW-Radial-分析结果", is_split=T,
                  run_presso=F,
                  NbDistribution=3000,
                  no_plot=F)
mr_presso("SCZ-2832\\SCZ-2832_rm_confounder-ivw-radial_IVs.csv", save_dir = "results\\SCZ-2832-先去除所有混杂因素-再去除IVW-Radial-分析结果")





























# RStudio注释代码快捷键：ctrl+shift+C
# 
# #####SCZ-2718   【云上GWAS的问题，数据不对】
# ###先初步分析，获取IVs
# mr_common("gen_N_eaf-SCZ_PGC2022.tsv", "GCST90302718.h.tsv", p1=5e-8, p2=5e-5, r2=0.001, kb=1000, local_clump = T, run_presso = F,
#           method_list = c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"))
# 
# res =look_trait(file_name="SCZ-2718\\SCZ-2718_first_analysis_IVs.csv", pval=1e-5, out_file = "SCZ-2718\\SCZ-2718_first_analysis_IVs_related_traits.csv")
# # 发现了混杂因素
# # 去除混杂因素相关SNPs
# # 读取 A.csv 和 B.csv 文件
# a_data <- read.csv("SCZ-2718\\SCZ-2718_first_analysis_IVs.csv")
# b_data <- read.csv("SCZ-2718\\SCZ-2718-confounders-related-IVs.csv")
# # 提取 B.csv 中的 SNP 列
# b_snp <- b_data[["SNP"]]
# # 删除 A.csv 中 SNP 列与 B.csv 中 SNP 列相同的行
# a_filtered <- a_data[!a_data$SNP %in% b_snp, ]
# # 将更改后的 A.csv 保存为 C.csv
# write.csv(a_filtered, "SCZ-2718\\SCZ-2718_filter_confounders_IVs.csv", row.names = FALSE)
# 
# 
# mr_radial_plot(dat = "SCZ-2718\\SCZ-2718_filter_confounders_IVs.csv", save_dir = "results\\Radial离群值检测结果")
# # Radial检测到了离群点
# # 只去除IVW-Radial检测到的SNPs
# # 读取 A.csv 和 B.csv 文件
# # a_data <- read.csv("SCZ-2718\\SCZ-2718_filter_confounders_IVs.csv")
# # b_data <- read.csv("SCZ-2718\\SCZ-2718-ivw-outlines.csv")
# a_data <- read.csv("SCZ-2718\\SCZ-2718_rm_confounder-ivw-radial_IVs.csv")
# b_data <- read.csv("SCZ-2718\\SCZ-2718-egger-outlines.csv")
# # 提取 B.csv 中的 SNP 列
# b_snp <- b_data[["SNP"]]
# # 删除 A.csv 中 SNP 列与 B.csv 中 SNP 列相同的行
# a_filtered <- a_data[!a_data$SNP %in% b_snp, ]
# # 将更改后的 A.csv 保存为 C.csv
# # write.csv(a_filtered, "SCZ-2718\\SCZ-2718_rm_confounder-ivw-radial_IVs.csv", row.names = FALSE)
# write.csv(a_filtered, "SCZ-2718\\SCZ-2718_rm_confounder-radial_IVs.csv", row.names = FALSE)
# 
# # 因为前面也没去除任何SNP，所以结果应该是不变的，检测一下
# mr_analysis_batch("SCZ-2718\\SCZ-2718_rm_confounder-ivw-radial_IVs.csv", 
#                   radial_outline=NULL,
#                   # radial_outline="SCZ-2718-radialmr_outlines.csv",
#                   mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
#                   save_dir=".\\results\\SCZ-2718-先去除所有混杂因素-再去除IVW-Radial-分析结果", is_split=T,
#                   run_presso=F,
#                   NbDistribution=3000,
#                   no_plot=F)
# mr_presso("SCZ-2718\\SCZ-2718_rm_confounder-ivw-radial_IVs.csv", save_dir = "results\\SCZ-2718-先去除所有混杂因素-再去除IVW-Radial-分析结果")
# mr_analysis_batch("SCZ-2718\\SCZ-2718_rm_confounder-radial_IVs.csv", 
#                   radial_outline=NULL,
#                   # radial_outline="SCZ-2718-radialmr_outlines.csv",
#                   mr_method_list=c("mr_wald_ratio", "mr_ivw", "mr_egger_regression", "mr_weighted_median", "mr_weighted_mode", "mr_raps", "mr_conmix", "mr_divw"),
#                   save_dir=".\\results\\SCZ-2718-先去除所有混杂因素-再去除Radial-分析结果", is_split=T,
#                   run_presso=F,
#                   NbDistribution=3000,
#                   no_plot=F)


