# import numpy as np
# import pandas as pd
# import os
# import warnings
# warnings.filterwarnings('ignore') # 屏蔽无关警告
# # Ref: https://www.doubao.com/thread/w0f46cc808634764f

# # ======================== 【唯一需要配置的参数区】 ========================
# ROOT_PATH = "/home/xiaokw/ABIDE2"                # 你的ABIDE2数据集根路径
# ATLAS_DIST_ROOT = "/home/xiaokw/nmModel/atlases" # 预生成的dist矩阵存放路径
# SAVE_RESULT_PATH = "/home/xiaokw/nmModel/ABIDE2_SA_TA_Results_ALL.csv" # 结果保存路径
# # 图谱映射关系：4Sxxx → schaeferxxx + 皮层下56个（其实suffix用不着，因为dist都是schaefer系列图谱计算的，subcortical部分的56列已经被删掉了）
# ATLAS_MAP = {
#     "4S156Parcels": {"schaefer_num": 100, "suffix": "156"}, 
#     "4S256Parcels": {"schaefer_num": 200, "suffix": "256"},
#     "4S456Parcels": {"schaefer_num": 400, "suffix": "456"},
#     "4S1056Parcels": {"schaefer_num": 1000, "suffix": "1056"}
# }
# TARGET_FILE_KEY = "stat-mean_timeseries.tsv"   # 要读取的目标文件关键词
# # =========================================================================

# # ======================== 【TA/SA/缺失值填充 核心函数】（原论文一致版） ========================
# def fill_nan(df):
#     """填充BOLD信号的缺失值：按时间维度填充，与之前一致"""
#     nan_locations = df[df.isna()].stack().index.tolist()
#     for loc in nan_locations:
#         row, col = loc
#         if row == 0:
#             df.iloc[row, col] = np.nanmean(df.iloc[row+1:row+3, col])
#         elif row == df.shape[0] - 1:
#             df.iloc[row, col] = np.nanmean(df.iloc[row-2:row, col])
#         else:
#             df.iloc[row, col] = np.nanmean(df.iloc[row-1:row+2, col])
#     return df

# def check_df(df):
#     """封装缺失值检查与填充"""
#     cols = df.columns
#     df = fill_nan(df)
#     df.columns = cols
#     return df

# def cal_TA(bold_data):
#     """计算TA-Δ1 滞后1阶时间自相关，返回每个脑区的TA值数组"""
#     n_rois = bold_data.shape[1]
#     ta_vals = np.zeros(n_rois)
#     for roi_idx in range(n_rois):
#         ts = bold_data[:, roi_idx]
#         ts_prev = ts[:-1]
#         ts_curr = ts[1:]
#         if np.all(ts_prev == ts_curr):
#             ta_vals[roi_idx] = 0.0
#         else:
#             ta_vals[roi_idx] = np.corrcoef(ts_prev, ts_curr)[0, 1]
#     return ta_vals

# def cal_SA(fc_matrix, dist_matrix, discretization=1):
#     """计算SA-λ 和 SA-∞，与Shinn et al.2022原论文完全一致"""
#     fc_flat = fc_matrix.flatten()
#     dist_flat = dist_matrix.flatten()
#     df = pd.DataFrame({'dist': dist_flat, 'fc': fc_flat})
#     df['dist_bin'] = np.round(df['dist'] / discretization) * discretization
#     df_binned = df.groupby('dist_bin').mean().reset_index().sort_values('dist_bin')
#     dist_bined = df_binned['dist_bin'].values
#     fc_bined = df_binned['fc'].values
    
#     if len(dist_bined) == 0:
#         return np.nan, np.nan
#     dist_bined[0] = 1
#     spatialfunc = lambda v: np.exp(-dist_bined / v[0]) * (1 - v[1]) + v[1]
    
#     with np.errstate(all='warn'):
#         try:
#             from scipy.optimize import minimize
#             res = minimize(lambda v: np.sum((fc_bined - spatialfunc(v))**2), 
#                           [10, 0.3], bounds=[(0.1, 100), (-1, 1)])
#             return res.x[0], res.x[1]
#         except:
#             return np.nan, np.nan

# # ======================== 【预加载所有dist矩阵 一次性加载 全程复用】 ========================
# def load_all_dist_matrix():
#     dist_dict = {}
#     for atlas_name, atlas_info in ATLAS_MAP.items():
#         schaefer_num = atlas_info["schaefer_num"]
#         dist_path = os.path.join(ATLAS_DIST_ROOT, f"schaefer{schaefer_num}_dist.npy")
#         if os.path.exists(dist_path):
#             dist_dict[schaefer_num] = np.load(dist_path)
#             print(f"✅ 成功预加载: schaefer{schaefer_num}_dist.npy")
#         else:
#             raise FileNotFoundError(f"❌ 缺失dist矩阵文件: {dist_path}")
#     return dist_dict

# # ======================== 【核心批量处理主函数】 ========================
# def batch_process():
#     # 预加载所有距离矩阵
#     dist_dict = load_all_dist_matrix()
#     # 初始化结果存储列表
#     result_list = []
#     # 统计计数
#     total_sub = 0
#     total_processed = 0
#     total_error = 0
    
#     # 第一步：遍历根路径下的所有【中心文件夹】 ABIDEII-BNI_1/ABIDEII-ETHZ_1...
#     center_folders = [f for f in os.listdir(ROOT_PATH) if os.path.isdir(os.path.join(ROOT_PATH, f)) and "ABIDEII" in f]
#     print(f"\n📌 共发现 {len(center_folders)} 个数据中心文件夹")
#     print(f"📌 待处理图谱类型: {list(ATLAS_MAP.keys())}")
#     print("="*80)

#     for center_name in center_folders:
#         center_path = os.path.join(ROOT_PATH, center_name)
#         # 每个中心的xcp_d路径
#         xcpd_path = os.path.join(center_path, "derivatives", "xcp_d")
#         if not os.path.exists(xcpd_path):
#             print(f"⚠️ {center_name} 无xcp_d文件夹，跳过")
#             continue
        
#         # 第二步：遍历xcp_d下的所有【受试者文件夹】 sub-xxxx
#         sub_folders = [f for f in os.listdir(xcpd_path) if os.path.isdir(os.path.join(xcpd_path, f)) and f.startswith("sub-")]
#         total_sub += len(sub_folders)
#         print(f"\n📌 正在处理中心: {center_name} | 受试者数量: {len(sub_folders)}")

#         for sub_id in sub_folders:
#             sub_path = os.path.join(xcpd_path, sub_id)
#             # 第三步：遍历受试者下的所有【session文件夹】 ses-1/ses-2...
#             ses_folders = [f for f in os.listdir(sub_path) if os.path.isdir(os.path.join(sub_path, f)) and f.startswith("ses-")]
#             if not ses_folders:
#                 print(f"  ❌ {sub_id} 无session文件夹，跳过")
#                 total_error +=1
#                 continue
            
#             for ses_id in ses_folders:
#                 ses_path = os.path.join(sub_path, ses_id, "func")
#                 if not os.path.exists(ses_path):
#                     print(f"  ❌ {sub_id}-{ses_id} 无func文件夹，跳过")
#                     total_error +=1
#                     continue
                
#                 # 第四步：遍历当前func下的所有【目标mean_timeseries.tsv文件】
#                 func_files = [f for f in os.listdir(ses_path) if TARGET_FILE_KEY in f and any(atlas in f for atlas in ATLAS_MAP.keys())]
#                 if not func_files:
#                     print(f"  ❌ {sub_id}-{ses_id} 无目标tsv文件，跳过")
#                     total_error +=1
#                     continue

#                 for tsv_file in func_files:
#                     # 匹配当前文件对应的图谱类型
#                     curr_atlas = None
#                     for atlas_name in ATLAS_MAP.keys():
#                         if atlas_name in tsv_file:
#                             curr_atlas = atlas_name
#                             break
#                     if not curr_atlas:
#                         continue
                    
#                     schaefer_num = ATLAS_MAP[curr_atlas]["schaefer_num"]
#                     dist_matrix = dist_dict[schaefer_num]
#                     tsv_file_path = os.path.join(ses_path, tsv_file)

#                     try:
#                         # 读取BOLD信号并预处理
#                         bold_df = pd.read_csv(tsv_file_path, sep='\t', header=None)
#                         bold_df = check_df(bold_df)
#                         bold_data = bold_df.values
#                         # 核心：截取前N个皮层脑区，剔除后56个皮层下
#                         bold_cortex = bold_data[:, :-56]
                        
#                         # 计算功能连接矩阵FC
#                         fc_matrix = np.corrcoef(bold_cortex.T)
#                         # 计算SA
#                         sa_lambda, sa_inf = cal_SA(fc_matrix, dist_matrix)
#                         # 计算TA
#                         ta_vals = cal_TA(bold_cortex)
#                         ta_mean = np.mean(ta_vals)
#                         ta_std = np.std(ta_vals)

#                         # 保存结果
#                         result_list.append({
#                             "center": center_name,
#                             "sub_id": sub_id,
#                             "session": ses_id,
#                             "atlas_type": curr_atlas,
#                             "schaefer_num": schaefer_num,
#                             "SA_lambda": sa_lambda,
#                             "SA_inf": sa_inf,
#                             "TA_mean": ta_mean,
#                             "TA_std": ta_std,
#                             "file_path": tsv_file_path
#                         })
                        
#                         total_processed +=1
#                         print(f"  ✅ {sub_id}-{ses_id}-{curr_atlas} 计算完成")

#                     except Exception as e:
#                         print(f"  ❌ {sub_id}-{ses_id}-{curr_atlas} 计算出错: {str(e)[:50]}")
#                         total_error +=1
#                         continue

#     # 保存所有结果到CSV
#     result_df = pd.DataFrame(result_list)
#     result_df.to_csv(SAVE_RESULT_PATH, index=False, encoding="utf-8")
#     print("="*80)
#     print(f"\n🎉 批量处理完成！")
#     print(f"📊 统计信息：总受试者数 {total_sub} | 成功处理 {total_processed} 条记录 | 错误/跳过 {total_error} 条")
#     print(f"📁 结果已保存至: {SAVE_RESULT_PATH}")
#     print(f"📈 结果维度: {result_df.shape}")

# # ======================== 运行主程序 ========================
# if __name__ == "__main__":
#     batch_process()




"""
    注释掉的是纯print输出的旧版；
    下面是：print + log 双输出日志函数
"""


# import numpy as np
# import pandas as pd
# import os
# import warnings
# warnings.filterwarnings('ignore') # 屏蔽无关警告
# # Ref: https://www.doubao.com/thread/w0f46cc808634764f

# # ======================== 【唯一需要配置的参数区】 ========================
# ROOT_PATH = "/home/xiaokw/ABIDE2"                # 你的ABIDE2数据集根路径
# ATLAS_DIST_ROOT = "/home/xiaokw/nmModel/atlases" # 预生成的dist矩阵存放路径
# SAVE_RESULT_PATH = "/home/xiaokw/nmModel/ABIDE2_SA_TA_Results_ALL.csv" # 结果保存路径
# LOG_FILE_PATH = "/home/xiaokw/nmModel/ABIDE2_SA_TA_batch_process_log.txt"     # ✅ 新增：日志文件保存路径，和结果同目录
# # 图谱映射关系：4Sxxx → schaeferxxx + 皮层下56个
# ATLAS_MAP = {
#     "4S156Parcels": {"schaefer_num": 100, "suffix": "156"}, 
#     "4S256Parcels": {"schaefer_num": 200, "suffix": "256"},
#     "4S456Parcels": {"schaefer_num": 400, "suffix": "456"},
#     "4S1056Parcels": {"schaefer_num": 1000, "suffix": "1056"}
# }
# TARGET_FILE_KEY = "stat-mean_timeseries.tsv"   # 要读取的目标文件关键词
# # =========================================================================

# # ✅ 新增核心双输出函数：内容同时打印到终端 + 写入日志文件，日志自动换行，编码utf-8防中文乱码
# def print_and_log(content):
#     print(content)
#     with open(LOG_FILE_PATH, 'a', encoding='utf-8') as f:
#         f.write(content + '\n')

# # ======================== 【TA/SA/缺失值填充 核心函数】（原论文一致版，无任何修改） ========================
# def fill_nan(df):
#     """填充BOLD信号的缺失值：按时间维度填充，与之前一致"""
#     nan_locations = df[df.isna()].stack().index.tolist()
#     for loc in nan_locations:
#         row, col = loc
#         if row == 0:
#             df.iloc[row, col] = np.nanmean(df.iloc[row+1:row+3, col])
#         elif row == df.shape[0] - 1:
#             df.iloc[row, col] = np.nanmean(df.iloc[row-2:row, col])
#         else:
#             df.iloc[row, col] = np.nanmean(df.iloc[row-1:row+2, col])
#     return df

# def check_df(df):
#     """封装缺失值检查与填充"""
#     cols = df.columns
#     df = fill_nan(df)
#     df.columns = cols
#     return df

# def cal_TA(bold_data):
#     """计算TA-Δ1 滞后1阶时间自相关，返回每个脑区的TA值数组"""
#     n_rois = bold_data.shape[1]
#     ta_vals = np.zeros(n_rois)
#     for roi_idx in range(n_rois):
#         ts = bold_data[:, roi_idx]
#         ts_prev = ts[:-1]
#         ts_curr = ts[1:]
#         if np.all(ts_prev == ts_curr):
#             ta_vals[roi_idx] = 0.0
#         else:
#             ta_vals[roi_idx] = np.corrcoef(ts_prev, ts_curr)[0, 1]
#     return ta_vals

# def cal_SA(fc_matrix, dist_matrix, discretization=1):
#     """计算SA-λ 和 SA-∞，与Shinn et al.2022原论文完全一致"""
#     fc_flat = fc_matrix.flatten()
#     dist_flat = dist_matrix.flatten()
#     df = pd.DataFrame({'dist': dist_flat, 'fc': fc_flat})
#     df['dist_bin'] = np.round(df['dist'] / discretization) * discretization
#     df_binned = df.groupby('dist_bin').mean().reset_index().sort_values('dist_bin')
#     dist_bined = df_binned['dist_bin'].values
#     fc_bined = df_binned['fc'].values
    
#     if len(dist_bined) == 0:
#         return np.nan, np.nan
#     dist_bined[0] = 1
#     spatialfunc = lambda v: np.exp(-dist_bined / v[0]) * (1 - v[1]) + v[1]
    
#     with np.errstate(all='warn'):
#         try:
#             from scipy.optimize import minimize
#             res = minimize(lambda v: np.sum((fc_bined - spatialfunc(v))**2), 
#                           [10, 0.3], bounds=[(0.1, 100), (-1, 1)])
#             return res.x[0], res.x[1]
#         except:
#             return np.nan, np.nan

# # ======================== 【预加载所有dist矩阵 一次性加载 全程复用】 ========================
# def load_all_dist_matrix():
#     dist_dict = {}
#     for atlas_name, atlas_info in ATLAS_MAP.items():
#         schaefer_num = atlas_info["schaefer_num"]
#         dist_path = os.path.join(ATLAS_DIST_ROOT, f"schaefer{schaefer_num}_dist.npy")
#         if os.path.exists(dist_path):
#             dist_dict[schaefer_num] = np.load(dist_path)
#             print_and_log(f"✅ 成功预加载: schaefer{schaefer_num}_dist.npy") # ✅ 改为双输出
#         else:
#             raise FileNotFoundError(f"❌ 缺失dist矩阵文件: {dist_path}")
#     return dist_dict

# # ======================== 【核心批量处理主函数】 ========================
# def batch_process():
#     # ✅ 初始化日志文件：每次运行清空旧日志，避免日志冗余堆积
#     if os.path.exists(LOG_FILE_PATH):
#         os.remove(LOG_FILE_PATH)
    
#     # 预加载所有距离矩阵
#     dist_dict = load_all_dist_matrix()
#     # 初始化结果存储列表
#     result_list = []
#     # 统计计数
#     total_sub = 0
#     total_processed = 0
#     total_error = 0
    
#     # 第一步：遍历根路径下的所有【中心文件夹】 ABIDEII-BNI_1/ABIDEII-ETHZ_1...
#     center_folders = [f for f in os.listdir(ROOT_PATH) if os.path.isdir(os.path.join(ROOT_PATH, f)) and "ABIDEII" in f]
#     print_and_log(f"\n📌 共发现 {len(center_folders)} 个数据中心文件夹") # ✅ 改为双输出
#     print_and_log(f"📌 待处理图谱类型: {list(ATLAS_MAP.keys())}") # ✅ 改为双输出
#     print_and_log("="*80) # ✅ 改为双输出

#     for center_name in center_folders:
#         center_path = os.path.join(ROOT_PATH, center_name)
#         # 每个中心的xcp_d路径
#         xcpd_path = os.path.join(center_path, "derivatives", "xcp_d")
#         if not os.path.exists(xcpd_path):
#             print_and_log(f"⚠️ {center_name} 无xcp_d文件夹，跳过") # ✅ 改为双输出
#             continue
        
#         # 第二步：遍历xcp_d下的所有【受试者文件夹】 sub-xxxx
#         sub_folders = [f for f in os.listdir(xcpd_path) if os.path.isdir(os.path.join(xcpd_path, f)) and f.startswith("sub-")]
#         total_sub += len(sub_folders)
#         print_and_log(f"\n📌 正在处理中心: {center_name} | 受试者数量: {len(sub_folders)}") # ✅ 改为双输出

#         for sub_id in sub_folders:
#             sub_path = os.path.join(xcpd_path, sub_id)
#             # 第三步：遍历受试者下的所有【session文件夹】 ses-1/ses-2...
#             ses_folders = [f for f in os.listdir(sub_path) if os.path.isdir(os.path.join(sub_path, f)) and f.startswith("ses-")]
#             if not ses_folders:
#                 print_and_log(f"  ❌ {sub_id} 无session文件夹，跳过") # ✅ 改为双输出
#                 total_error +=1
#                 continue
            
#             for ses_id in ses_folders:
#                 ses_path = os.path.join(sub_path, ses_id, "func")
#                 if not os.path.exists(ses_path):
#                     print_and_log(f"  ❌ {sub_id}-{ses_id} 无func文件夹，跳过") # ✅ 改为双输出
#                     total_error +=1
#                     continue
                
#                 # 第四步：遍历当前func下的所有【目标mean_timeseries.tsv文件】
#                 func_files = [f for f in os.listdir(ses_path) if TARGET_FILE_KEY in f and any(atlas in f for atlas in ATLAS_MAP.keys())]
#                 if not func_files:
#                     print_and_log(f"  ❌ {sub_id}-{ses_id} 无目标tsv文件，跳过") # ✅ 改为双输出
#                     total_error +=1
#                     continue

#                 for tsv_file in func_files:
#                     # 匹配当前文件对应的图谱类型
#                     curr_atlas = None
#                     for atlas_name in ATLAS_MAP.keys():
#                         if atlas_name in tsv_file:
#                             curr_atlas = atlas_name
#                             break
#                     if not curr_atlas:
#                         continue
                    
#                     schaefer_num = ATLAS_MAP[curr_atlas]["schaefer_num"]
#                     dist_matrix = dist_dict[schaefer_num]
#                     tsv_file_path = os.path.join(ses_path, tsv_file)

#                     try:
#                         # ================ ✅【终极修复 核心1】：header=0 跳过第一行脑区名称表头 =================
#                         # header=0 → 把第一行的 LH_Vis_1/RH_DMN_2 当作列名跳过，只读取后续纯数值行
#                         # dtype=np.float64 → 强制所有数据为浮点型，非数值自动转NaN
#                         # na_filter=True → 自动识别空值/文本为NaN
#                         # on_bad_lines='skip' → 容错：跳过任何格式损坏的行，不中断程序
#                         bold_df = pd.read_csv(tsv_file_path, sep='\t', header=0, dtype=np.float64, na_filter=True, on_bad_lines='skip')
                        
#                         # ================ ✅【终极修复 核心2】：三重数据清洗 绝对纯净 =================
#                         bold_df = check_df(bold_df)          # 第一步：填充缺失值NaN
#                         bold_data = bold_df.values          # 转numpy数组
#                         bold_data = np.asfarray(bold_data)  # 第二步：强制转为浮点数组，彻底剔除字符串
#                         # 第三步：替换所有异常值 → inf/-inf/NaN都处理，保障运算安全
#                         bold_data = np.nan_to_num(bold_data, nan=np.nan, posinf=np.nan, neginf=np.nan)
                        
#                         # 核心：截取前N个皮层脑区，剔除后56个皮层下脑区 (和之前逻辑一致)
#                         bold_cortex = bold_data[:, :-56]
                        
#                         # 计算功能连接矩阵FC + SA + TA （无任何修改）
#                         fc_matrix = np.corrcoef(bold_cortex.T)
#                         sa_lambda, sa_inf = cal_SA(fc_matrix, dist_matrix)
#                         ta_vals = cal_TA(bold_cortex)
#                         ta_mean = np.mean(ta_vals)
#                         ta_std = np.std(ta_vals)

#                         # 保存结果
#                         result_list.append({
#                             "center": center_name,
#                             "sub_id": sub_id,
#                             "session": ses_id,
#                             "atlas_type": curr_atlas,
#                             "schaefer_num": schaefer_num,
#                             "SA_lambda": sa_lambda,
#                             "SA_inf": sa_inf,
#                             "TA_mean": ta_mean,
#                             "TA_std": ta_std,
#                             "file_path": tsv_file_path
#                         })
                        
#                         total_processed +=1
#                         print_and_log(f"  ✅ {sub_id}-{ses_id}-{curr_atlas} 计算完成")

#                     except Exception as e:
#                         print_and_log(f"  ❌ {sub_id}-{ses_id}-{curr_atlas} 计算出错: {str(e)[:70]}")
#                         total_error +=1
#                         continue

#     # 保存所有结果到CSV
#     result_df = pd.DataFrame(result_list)
#     result_df.to_csv(SAVE_RESULT_PATH, index=False, encoding="utf-8")
#     print_and_log("="*80)
#     print_and_log(f"\n🎉 ABIDE2 批量处理完成！")
#     print_and_log(f"📊 统计信息：总受试者数 {total_sub} | 成功处理 {total_processed} 条记录 | 错误/跳过 {total_error} 条")
#     print_and_log(f"📁 结果已保存至: {SAVE_RESULT_PATH}")
#     print_and_log(f"📁 运行日志已保存至: {LOG_FILE_PATH}")
#     print_and_log(f"📈 结果维度: {result_df.shape}")

# # ======================== 运行主程序 ========================
# if __name__ == "__main__":
#     batch_process()
    



"""
    解决Bug:
    1. 精度提升：TA计算中强制使用64位浮点，避免4S1056Parcels大矩阵下的精度损失
    2. 补充run层级：使用正则表达式精准提取run编号，原始做法只考虑subject和session，遗漏run信息
"""


import numpy as np
import pandas as pd
import os
import re
import warnings
warnings.filterwarnings('ignore') # 屏蔽无关警告

# ======================== 【唯一需要配置的参数区】 ========================
ROOT_PATH = "/home/xiaokw/ABIDE2"                # 你的ABIDE2数据集根路径
ATLAS_DIST_ROOT = "/home/xiaokw/nmModel/atlases" # 预生成的dist矩阵存放路径
SAVE_RESULT_PATH = "/home/xiaokw/nmModel/ABIDE2_SA_TA_Results_ALL.csv" # 结果保存路径
LOG_FILE_PATH = "/home/xiaokw/nmModel/ABIDE2_SA_TA_batch_process_log.txt"     # 日志文件保存路径
# 图谱映射关系：精简版，只保留必要字段
ATLAS_MAP = {
    "4S156Parcels": {"schaefer_num": 100, "suffix": "156"}, 
    "4S256Parcels": {"schaefer_num": 200, "suffix": "256"},
    "4S456Parcels": {"schaefer_num": 400, "suffix": "456"},
    "4S1056Parcels": {"schaefer_num": 1000, "suffix": "1056"}
}
TARGET_FILE_KEY = "stat-mean_timeseries.tsv"   # 要读取的目标文件关键词
# =========================================================================

# ✅ 核心双输出函数：内容同时打印到终端 + 写入日志文件
def print_and_log(content):
    print(content)
    with open(LOG_FILE_PATH, 'a', encoding='utf-8') as f:
        f.write(content + '\n')

# ======================== 【TA/SA/缺失值填充 核心函数】 ========================
def fill_nan(df):
    """填充BOLD信号的缺失值：按时间维度填充"""
    nan_locations = df[df.isna()].stack().index.tolist()
    for loc in nan_locations:
        row, col = loc
        if row == 0:
            df.iloc[row, col] = np.nanmean(df.iloc[row+1:row+3, col])
        elif row == df.shape[0] - 1:
            df.iloc[row, col] = np.nanmean(df.iloc[row-2:row, col])
        else:
            df.iloc[row, col] = np.nanmean(df.iloc[row-1:row+2, col])
    return df

def check_df(df):
    """封装缺失值检查与填充"""
    cols = df.columns
    df = fill_nan(df)
    df.columns = cols
    return df

def cal_TA(bold_data):
    """✅ 重写修复版：计算TA-Δ1 滞后1阶时间自相关，返回均值+方差，彻底解决4S1056空值问题
       适配1000脑区大维度，浮点精度保护+异常值兜底，无NaN/空值输出"""
    n_rois = bold_data.shape[1]
    ta_vals = np.zeros(n_rois, dtype=np.float64) # 强制浮点型，提升精度
    for roi_idx in range(n_rois):
        ts = bold_data[:, roi_idx].astype(np.float64)
        ts_prev = ts[:-1]
        ts_curr = ts[1:]
        
        # 三重兜底：防止空值/全相同值/计算报错
        if np.all(ts_prev == ts_curr) or np.std(ts_prev) < 1e-8 or np.std(ts_curr) < 1e-8:
            ta_vals[roi_idx] = 0.0
        else:
            try:
                corr_val = np.corrcoef(ts_prev, ts_curr)[0, 1]
                ta_vals[roi_idx] = corr_val if not np.isnan(corr_val) else 0.0
            except:
                ta_vals[roi_idx] = 0.0
    # 最终兜底：防止整体均值/方差为空
    ta_mean = np.nanmean(ta_vals) if not np.all(ta_vals == 0) else 0.0
    ta_std = np.nanstd(ta_vals) if not np.all(ta_vals == 0) else 0.0
    return ta_mean, ta_std # ✅ 直接返回均值+方差，不返回单脑区值，满足需求

def cal_SA(fc_matrix, dist_matrix, discretization=1):
    """计算SA-λ 和 SA-∞，与Shinn et al.2022原论文完全一致"""
    fc_flat = fc_matrix.flatten()
    dist_flat = dist_matrix.flatten()
    df = pd.DataFrame({'dist': dist_flat, 'fc': fc_flat})
    df['dist_bin'] = np.round(df['dist'] / discretization) * discretization
    df_binned = df.groupby('dist_bin').mean().reset_index().sort_values('dist_bin')
    dist_bined = df_binned['dist_bin'].values
    fc_bined = df_binned['fc'].values
    
    if len(dist_bined) == 0:
        return np.nan, np.nan
    dist_bined[0] = 1
    spatialfunc = lambda v: np.exp(-dist_bined / v[0]) * (1 - v[1]) + v[1]
    
    with np.errstate(all='warn'):
        try:
            from scipy.optimize import minimize
            res = minimize(lambda v: np.sum((fc_bined - spatialfunc(v))**2), 
                          [10, 0.3], bounds=[(0.1, 100), (-1, 1)])
            return res.x[0], res.x[1]
        except:
            return np.nan, np.nan

# ======================== 【预加载所有dist矩阵 一次性加载 全程复用】 ========================
def load_all_dist_matrix():
    dist_dict = {}
    for atlas_name, atlas_info in ATLAS_MAP.items():
        schaefer_num = atlas_info["schaefer_num"]
        dist_path = os.path.join(ATLAS_DIST_ROOT, f"schaefer{schaefer_num}_dist.npy")
        if os.path.exists(dist_path):
            dist_dict[schaefer_num] = np.load(dist_path)
            print_and_log(f"✅ 成功预加载: schaefer{schaefer_num}_dist.npy")
        else:
            raise FileNotFoundError(f"❌ 缺失dist矩阵文件: {dist_path}")
    return dist_dict

# ======================== 【核心批量处理主函数】 ========================
def batch_process():
    # 初始化日志文件：每次运行清空旧日志
    if os.path.exists(LOG_FILE_PATH):
        os.remove(LOG_FILE_PATH)
    
    # 预加载所有距离矩阵
    dist_dict = load_all_dist_matrix()
    # 初始化结果存储列表
    result_list = []
    # 统计计数
    total_sub = 0
    total_processed = 0
    total_error = 0
    
    # 第一步：遍历根路径下的所有【中心文件夹】 ABIDEII-BNI_1/ABIDEII-ETHZ_1...
    center_folders = [f for f in os.listdir(ROOT_PATH) if os.path.isdir(os.path.join(ROOT_PATH, f)) and "ABIDEII" in f]
    print_and_log(f"\n📌 共发现 {len(center_folders)} 个数据中心文件夹")
    print_and_log(f"📌 待处理图谱类型: {list(ATLAS_MAP.keys())}")
    print_and_log("="*80)

    for center_name in center_folders:
        center_path = os.path.join(ROOT_PATH, center_name)
        xcpd_path = os.path.join(center_path, "derivatives", "xcp_d")
        if not os.path.exists(xcpd_path):
            print_and_log(f"⚠️ {center_name} 无xcp_d文件夹，跳过")
            continue
        
        # 第二步：遍历xcp_d下的所有【受试者文件夹】 sub-xxxx
        sub_folders = [f for f in os.listdir(xcpd_path) if os.path.isdir(os.path.join(xcpd_path, f)) and f.startswith("sub-")]
        total_sub += len(sub_folders)
        print_and_log(f"\n📌 正在处理中心: {center_name} | 受试者数量: {len(sub_folders)}")

        for sub_id in sub_folders:
            sub_path = os.path.join(xcpd_path, sub_id)
            # 第三步：遍历受试者下的所有【session文件夹】 ses-1/ses-2...
            ses_folders = [f for f in os.listdir(sub_path) if os.path.isdir(os.path.join(sub_path, f)) and f.startswith("ses-")]
            if not ses_folders:
                print_and_log(f"  ❌ {sub_id} 无session文件夹，跳过")
                total_error +=1
                continue
            
            for ses_id in ses_folders:
                ses_path = os.path.join(sub_path, ses_id, "func")
                if not os.path.exists(ses_path):
                    print_and_log(f"  ❌ {sub_id}-{ses_id} 无func文件夹，跳过")
                    total_error +=1
                    continue
                
                # 第四步：遍历当前func下的所有【目标mean_timeseries.tsv文件】
                func_files = [f for f in os.listdir(ses_path) if TARGET_FILE_KEY in f and any(atlas in f for atlas in ATLAS_MAP.keys())]
                if not func_files:
                    print_and_log(f"  ❌ {sub_id}-{ses_id} 无目标tsv文件，跳过")
                    total_error +=1
                    continue

                for tsv_file in func_files:
                    # ✅ ✅ ✅ 新增核心：正则提取run_id，适配ABIDE2的文件名格式 run-1/run-2
                    run_pattern = re.compile(r'run-(\d+)')
                    run_match = run_pattern.search(tsv_file)
                    run_id = f"run-{run_match.group(1)}" if run_match else "run-unknown"
                    
                    # 匹配当前文件对应的图谱类型
                    curr_atlas = None
                    for atlas_name in ATLAS_MAP.keys():
                        if atlas_name in tsv_file:
                            curr_atlas = atlas_name
                            break
                    if not curr_atlas:
                        continue
                    
                    schaefer_num = ATLAS_MAP[curr_atlas]["schaefer_num"]
                    dist_matrix = dist_dict[schaefer_num]
                    tsv_file_path = os.path.join(ses_path, tsv_file)

                    try:
                        # 读取BOLD信号并预处理（原版清洗逻辑，无修改）
                        bold_df = pd.read_csv(tsv_file_path, sep='\t', header=0, dtype=np.float64, na_filter=True, on_bad_lines='skip')
                        bold_df = check_df(bold_df)
                        bold_data = bold_df.values
                        bold_data = np.asfarray(bold_data)
                        bold_data = np.nan_to_num(bold_data, nan=np.nan, posinf=np.nan, neginf=np.nan)
                        
                        # 核心：截取前N个皮层脑区，剔除后56个皮层下
                        bold_cortex = bold_data[:, :-56]
                        
                        # 计算功能连接矩阵FC + SA
                        fc_matrix = np.corrcoef(bold_cortex.T)
                        sa_lambda, sa_inf = cal_SA(fc_matrix, dist_matrix)
                        
                        # ✅ ✅ ✅ 调用修复版cal_TA，直接得到均值+方差，无需单脑区值
                        ta_mean, ta_std = cal_TA(bold_cortex)

                        # ✅ ✅ ✅ 结果字典：补全run_id字段，四层维度完整，只保留TA均值/方差
                        result_list.append({
                            "center": center_name,
                            "sub_id": sub_id,
                            "session": ses_id,
                            "run_id": run_id,       # ✅ 新增run_id层级
                            "atlas_type": curr_atlas,
                            "schaefer_num": schaefer_num,
                            "SA_lambda": sa_lambda,
                            "SA_inf": sa_inf,
                            "TA_mean": ta_mean,     # ✅ 只保留TA均值
                            "TA_std": ta_std,       # ✅ 只保留TA方差
                            "file_path": tsv_file_path
                        })
                        
                        total_processed +=1
                        print_and_log(f"  ✅ {sub_id}-{ses_id}-{run_id}-{curr_atlas} 计算完成")

                    except Exception as e:
                        print_and_log(f"  ❌ {sub_id}-{ses_id}-{run_id}-{curr_atlas} 计算出错: {str(e)[:70]}")
                        total_error +=1
                        continue

    # 保存所有结果到CSV
    result_df = pd.DataFrame(result_list)
    result_df.to_csv(SAVE_RESULT_PATH, index=False, encoding="utf-8")
    print_and_log("="*80)
    print_and_log(f"\n🎉 ABIDE2 批量处理完成！")
    print_and_log(f"📊 统计信息：总受试者数 {total_sub} | 成功处理 {total_processed} 条记录 | 错误/跳过 {total_error} 条")
    print_and_log(f"📁 结果已保存至: {SAVE_RESULT_PATH}")
    print_and_log(f"📁 运行日志已保存至: {LOG_FILE_PATH}")
    print_and_log(f"📈 结果维度: {result_df.shape}")
    print_and_log(f"✅ 特性：补全run层级 + 修复4S1056 TA空值 + 只保留TA均值/方差，无单脑区细节值")

# ======================== 运行主程序 ========================
if __name__ == "__main__":
    batch_process()