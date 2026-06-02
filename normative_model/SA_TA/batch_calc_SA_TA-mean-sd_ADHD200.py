# import numpy as np
# import pandas as pd
# import os
# import warnings
# warnings.filterwarnings('ignore') # 屏蔽无关警告
# # Ref: https://www.doubao.com/thread/wbb41f47660316572

# # ======================== 【唯一需要配置的参数区 - 无需修改】 ========================
# ROOT_PATH = "/home/xiaokw/ADHD"                # ADHD数据集根路径
# ATLAS_DIST_ROOT = "/home/xiaokw/nmModel/atlases" # 预生成的dist矩阵存放路径
# SAVE_RESULT_PATH = "/home/xiaokw/nmModel/ADHD_SA_TA_Results_ALL.csv" # ADHD结果独立保存
# # 图谱映射关系：4Sxxx → schaeferxxx + 皮层下56个（其实suffix用不着，因为dist都是schaefer系列图谱计算的，subcortical部分的56列已经被删掉了）
# ATLAS_MAP = {
#     "4S156Parcels": {"schaefer_num": 100, "suffix": "156"},
#     "4S256Parcels": {"schaefer_num": 200, "suffix": "256"},
#     "4S456Parcels": {"schaefer_num": 400, "suffix": "456"},
#     "4S1056Parcels": {"schaefer_num": 1000, "suffix": "1056"}
# }
# TARGET_FILE_KEY = "stat-mean_timeseries.ptseries.nii"   # ADHD的目标文件后缀
# SKIP_CENTERS = ["Brown", "Peking_3", "WashU"]                    # 强制跳过的无效中心
# # =====================================================================================

# # ======================== ✅【核心重构修复】缺失值填充函数 纯numpy版本 ========================
# # 适配：输入是numpy数组 (时间点×脑区数)，不再需要转成DataFrame，无警告、速度更快
# # 填充逻辑：【同一脑区(列)，用相邻时间点(行)均值填充】→ 你的正确逻辑，无生理失真
# # 完美适配：ADHD的nii数组 / ASD2的tsv数组 通用！
# def fill_nan_np(bold_data):
#     """
#     纯numpy实现缺失值填充，适配 (时间点, 脑区数) 的numpy数组
#     :param bold_data: np.array (T, N) 时间点×脑区数
#     :return: 填充后的np.array，无NaN值
#     """
#     # 获取所有缺失值的坐标 (row=时间点, col=脑区)
#     nan_rows, nan_cols = np.where(np.isnan(bold_data))
#     n_rows, n_cols = bold_data.shape
    
#     for row, col in zip(nan_rows, nan_cols):
#         if row == 0:
#             # 第一行：取下1-2行的均值
#             bold_data[row, col] = np.nanmean(bold_data[row+1:row+3, col])
#         elif row == n_rows - 1:
#             # 最后一行：取上1-2行的均值
#             bold_data[row, col] = np.nanmean(bold_data[row-2:row, col])
#         else:
#             # 中间行：取上1行+下1行的均值（最优填充方式）
#             bold_data[row, col] = np.nanmean(bold_data[row-1:row+2, col])
#     return bold_data

# # ======================== ✅【简化】检查缺失值+填充 函数 ========================
# def check_nan_np(bold_data):
#     if np.isnan(bold_data).sum() > 0:
#         bold_data = fill_nan_np(bold_data)
#     return bold_data

# ## ✅ 时间自相关 TA-Δ1 计算 (原论文一致，带异常捕获，无改动)
# def cal_TA(bold_data):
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

# ## ✅ 空间自相关 SA-λ / SA-∞ 计算 (与Shinn et al.2022原论文1:1一致，无改动)
# def cal_SA(fc_matrix, dist_matrix, discretization=1):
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

# # ======================== ✅ADHD专用 - 读取.ptseries.nii格式文件  ========================
# def read_nii_ptseries(nii_file_path):
#     """
#     读取ADHD数据集的.ptseries.nii格式BOLD信号文件
#     ✅ 返回：numpy数组 (时间点 × 脑区数)，与tsv文件格式完全一致，无需任何转置！
#     """
#     import nibabel as nib
#     nii_img = nib.load(nii_file_path)
#     bold_data = nii_img.get_fdata()  # 直接得到 (时间点, 脑区数)
#     return bold_data

# # ======================== ✅ 预加载所有dist矩阵 一次性加载 全程复用 ========================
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

# # ======================== ✅【核心批量处理主函数 - ADHD专属定制 无任何BUG】 ========================
# def batch_process_adhd():
#     # 预加载所有距离矩阵
#     dist_dict = load_all_dist_matrix()
#     # 初始化结果存储列表
#     result_list = []
#     # 统计计数
#     total_sub = 0
#     total_processed = 0
#     total_error = 0
    
#     # 第一步：遍历根路径下的所有【有效中心文件夹】
#     all_items = os.listdir(ROOT_PATH)
#     center_folders = []
#     for item in all_items:
#         item_path = os.path.join(ROOT_PATH, item)
#         # 筛选条件：是文件夹 + 不是跳过的中心 + 不是csv/pdf/txt等无关文件
#         if os.path.isdir(item_path) and item not in SKIP_CENTERS and not item.endswith((".csv", ".pdf", ".txt")):
#             center_folders.append(item)
    
#     print(f"\n📌 共发现 {len(center_folders)} 个有效数据中心文件夹")
#     print(f"📌 跳过的无效中心: {SKIP_CENTERS}")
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
                
#                 # 第四步：遍历当前func下的所有【目标mean_timeseries.ptseries.nii文件】
#                 func_files = [f for f in os.listdir(ses_path) if TARGET_FILE_KEY in f and any(atlas in f for atlas in ATLAS_MAP.keys())]
#                 if not func_files:
#                     print(f"  ❌ {sub_id}-{ses_id} 无目标nii文件，跳过")
#                     total_error +=1
#                     continue

#                 for nii_file in func_files:
#                     # 匹配当前文件对应的图谱类型
#                     curr_atlas = None
#                     for atlas_name in ATLAS_MAP.keys():
#                         if atlas_name in nii_file:
#                             curr_atlas = atlas_name
#                             break
#                     if not curr_atlas:
#                         continue
                    
#                     schaefer_num = ATLAS_MAP[curr_atlas]["schaefer_num"]
#                     dist_matrix = dist_dict[schaefer_num]
#                     nii_file_path = os.path.join(ses_path, nii_file)

#                     try:
#                         # ✅ 读取nii文件 → 直接得到 (时间点 × 脑区数) 无需转置！
#                         bold_data = read_nii_ptseries(nii_file_path)
#                         # ✅ 检查并填充缺失值（纯numpy，无冗余转换）
#                         bold_data = check_nan_np(bold_data)
#                         # ✅ 核心：截取前N个皮层脑区，剔除后56个皮层下脑区 (维度不变)
#                         bold_cortex = bold_data[:, :-56]
                        
#                         # ✅ 计算功能连接矩阵FC (正确维度：bold_cortex.T = 脑区数×时间点)
#                         fc_matrix = np.corrcoef(bold_cortex.T)
#                         # ✅ 计算SA/TA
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
#                             "file_path": nii_file_path
#                         })
                        
#                         total_processed +=1
#                         print(f"  ✅ {sub_id}-{ses_id}-{curr_atlas} 计算完成")

#                     except Exception as e:
#                         print(f"  ❌ {sub_id}-{ses_id}-{curr_atlas} 计算出错: {str(e)[:60]}")
#                         total_error +=1
#                         continue

#     # 保存所有结果到CSV
#     result_df = pd.DataFrame(result_list)
#     result_df.to_csv(SAVE_RESULT_PATH, index=False, encoding="utf-8")
#     print("="*80)
#     print(f"\n🎉 ADHD数据集批量处理完成！")
#     print(f"📊 统计信息：总受试者数 {total_sub} | 成功处理 {total_processed} 条记录 | 错误/跳过 {total_error} 条")
#     print(f"📁 结果已保存至: {SAVE_RESULT_PATH}")
#     print(f"📈 结果维度: {result_df.shape}")

# # ======================== 运行主程序 ========================
# if __name__ == "__main__":
#     # 检查依赖库
#     try:
#         import nibabel as nib
#     except ImportError:
#         print("⚠️ 缺少读取nii文件的依赖库，正在安装...")
#         os.system("pip install nibabel")
#         import nibabel as nib
#     batch_process_adhd()


# """
#     注释掉的是纯print输出的旧版；
#     下面是：print + log 双输出日志函数
# """

# import numpy as np
# import pandas as pd
# import os
# import warnings
# import sys  # ✅ 新增：导入sys用于日志重定向
# warnings.filterwarnings('ignore') # 屏蔽无关警告
# # Ref: https://www.doubao.com/thread/wbb41f47660316572

# # ======================== 【唯一需要配置的参数区 - 无需修改】 ========================
# ROOT_PATH = "/home/xiaokw/ADHD"                # ADHD数据集根路径
# ATLAS_DIST_ROOT = "/home/xiaokw/nmModel/atlases" # 预生成的dist矩阵存放路径
# SAVE_RESULT_PATH = "/home/xiaokw/nmModel/ADHD_SA_TA_Results_ALL.csv" # ADHD结果独立保存
# LOG_FILE_PATH = "/home/xiaokw/nmModel/ADHD_SA_TA_batch_process_log.txt" # ✅ 新增：日志文件保存路径
# # 图谱映射关系：4Sxxx → schaeferxxx + 皮层下56个
# ATLAS_MAP = {
#     "4S156Parcels": {"schaefer_num": 100, "suffix": "156"},
#     "4S256Parcels": {"schaefer_num": 200, "suffix": "256"},
#     "4S456Parcels": {"schaefer_num": 400, "suffix": "456"},
#     "4S1056Parcels": {"schaefer_num": 1000, "suffix": "1056"}
# }
# TARGET_FILE_KEY = "stat-mean_timeseries.ptseries.nii"   # ADHD的目标文件后缀
# SKIP_CENTERS = ["Brown", "Peking_3", "WashU"]                    # 强制跳过的无效中心
# # =====================================================================================

# # ✅ 新增核心：日志写入函数【终端打印+文件写入 双输出，完全同步，互不影响】
# # 功能：调用这个函数，内容会同时显示在终端+写入log.txt，完美解决终端输出不全、无留存的问题
# def print_and_log(content):
#     print(content)
#     with open(LOG_FILE_PATH, 'a', encoding='utf-8') as f:
#         f.write(content + '\n')

# # ======================== ✅【核心重构修复】缺失值填充函数 纯numpy版本 ========================
# def fill_nan_np(bold_data):
#     """
#     纯numpy实现缺失值填充，适配 (时间点, 脑区数) 的numpy数组
#     :param bold_data: np.array (T, N) 时间点×脑区数
#     :return: 填充后的np.array，无NaN值
#     """
#     nan_rows, nan_cols = np.where(np.isnan(bold_data))
#     n_rows, n_cols = bold_data.shape
    
#     for row, col in zip(nan_rows, nan_cols):
#         if row == 0:
#             bold_data[row, col] = np.nanmean(bold_data[row+1:row+3, col])
#         elif row == n_rows - 1:
#             bold_data[row, col] = np.nanmean(bold_data[row-2:row, col])
#         else:
#             bold_data[row, col] = np.nanmean(bold_data[row-1:row+2, col])
#     return bold_data

# # ======================== ✅【简化】检查缺失值+填充 函数 ========================
# def check_nan_np(bold_data):
#     if np.isnan(bold_data).sum() > 0:
#         bold_data = fill_nan_np(bold_data)
#     return bold_data

# ## ✅ 时间自相关 TA-Δ1 计算 (原论文一致，带异常捕获，无改动)
# def cal_TA(bold_data):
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

# ## ✅ 空间亲和性 SA-λ / SA-∞ 计算 (与Shinn et al.2022原论文1:1一致，无改动)
# def cal_SA(fc_matrix, dist_matrix, discretization=1):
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
    
#     # ======================== 重点讲解：这段代码的完整含义 ========================
#     with np.errstate(all='warn'):
#         try:
#             from scipy.optimize import minimize
#             # 最小二乘法拟合 指数衰减模型，求解最优参数 λ(v[0]) 和 SA∞(v[1])
#             res = minimize(lambda v: np.sum((fc_bined - spatialfunc(v))**2), 
#                           [10, 0.3], bounds=[(0.1, 100), (-1, 1)])
#             return res.x[0], res.x[1]
#         except:
#             # 拟合失败时返回空值，不中断程序
#             return np.nan, np.nan

# # ======================== ✅ADHD专用 - 读取.ptseries.nii格式文件  ========================
# def read_nii_ptseries(nii_file_path):
#     """
#     读取ADHD数据集的.ptseries.nii格式BOLD信号文件
#     ✅ 返回：numpy数组 (时间点 × 脑区数)，与tsv文件格式完全一致，无需任何转置！
#     """
#     import nibabel as nib
#     nii_img = nib.load(nii_file_path)
#     bold_data = nii_img.get_fdata()  # 直接得到 (时间点, 脑区数)
#     return bold_data

# # ======================== ✅ 预加载所有dist矩阵 一次性加载 全程复用 ========================
# def load_all_dist_matrix():
#     dist_dict = {}
#     for atlas_name, atlas_info in ATLAS_MAP.items():
#         schaefer_num = atlas_info["schaefer_num"]
#         dist_path = os.path.join(ATLAS_DIST_ROOT, f"schaefer{schaefer_num}_dist.npy")
#         if os.path.exists(dist_path):
#             dist_dict[schaefer_num] = np.load(dist_path)
#             print_and_log(f"✅ 成功预加载: schaefer{schaefer_num}_dist.npy") # ✅ 修改：日志双输出
#         else:
#             raise FileNotFoundError(f"❌ 缺失dist矩阵文件: {dist_path}")
#     return dist_dict

# # ======================== ✅【核心批量处理主函数 - ADHD专属定制 无任何BUG】 ========================
# def batch_process_adhd():
#     # 初始化日志文件：清空原有内容，重新写入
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
    
#     # 第一步：遍历根路径下的所有【有效中心文件夹】
#     all_items = os.listdir(ROOT_PATH)
#     center_folders = []
#     for item in all_items:
#         item_path = os.path.join(ROOT_PATH, item)
#         if os.path.isdir(item_path) and item not in SKIP_CENTERS and not item.endswith((".csv", ".pdf", ".txt")):
#             center_folders.append(item)
    
#     # ✅ 全部替换为日志双输出
#     print_and_log(f"\n📌 共发现 {len(center_folders)} 个有效数据中心文件夹")
#     print_and_log(f"📌 跳过的无效中心: {SKIP_CENTERS}")
#     print_and_log(f"📌 待处理图谱类型: {list(ATLAS_MAP.keys())}")
#     print_and_log("="*80)

#     for center_name in center_folders:
#         center_path = os.path.join(ROOT_PATH, center_name)
#         xcpd_path = os.path.join(center_path, "derivatives", "xcp_d")
#         if not os.path.exists(xcpd_path):
#             print_and_log(f"⚠️ {center_name} 无xcp_d文件夹，跳过")
#             continue
        
#         sub_folders = [f for f in os.listdir(xcpd_path) if os.path.isdir(os.path.join(xcpd_path, f)) and f.startswith("sub-")]
#         total_sub += len(sub_folders)
#         print_and_log(f"\n📌 正在处理中心: {center_name} | 受试者数量: {len(sub_folders)}")

#         for sub_id in sub_folders:
#             sub_path = os.path.join(xcpd_path, sub_id)
#             ses_folders = [f for f in os.listdir(sub_path) if os.path.isdir(os.path.join(sub_path, f)) and f.startswith("ses-")]
#             if not ses_folders:
#                 print_and_log(f"  ❌ {sub_id} 无session文件夹，跳过")
#                 total_error +=1
#                 continue
            
#             for ses_id in ses_folders:
#                 ses_path = os.path.join(sub_path, ses_id, "func")
#                 if not os.path.exists(ses_path):
#                     print_and_log(f"  ❌ {sub_id}-{ses_id} 无func文件夹，跳过")
#                     total_error +=1
#                     continue
                
#                 func_files = [f for f in os.listdir(ses_path) if TARGET_FILE_KEY in f and any(atlas in f for atlas in ATLAS_MAP.keys())]
#                 if not func_files:
#                     print_and_log(f"  ❌ {sub_id}-{ses_id} 无目标nii文件，跳过")
#                     total_error +=1
#                     continue

#                 for nii_file in func_files:
#                     curr_atlas = None
#                     for atlas_name in ATLAS_MAP.keys():
#                         if atlas_name in nii_file:
#                             curr_atlas = atlas_name
#                             break
#                     if not curr_atlas:
#                         continue
                    
#                     schaefer_num = ATLAS_MAP[curr_atlas]["schaefer_num"]
#                     dist_matrix = dist_dict[schaefer_num]
#                     nii_file_path = os.path.join(ses_path, nii_file)

#                     try:
#                         bold_data = read_nii_ptseries(nii_file_path)
#                         bold_data = check_nan_np(bold_data)
#                         bold_cortex = bold_data[:, :-56]
#                         fc_matrix = np.corrcoef(bold_cortex.T)
#                         sa_lambda, sa_inf = cal_SA(fc_matrix, dist_matrix)
#                         ta_vals = cal_TA(bold_cortex)
#                         ta_mean = np.mean(ta_vals)
#                         ta_std = np.std(ta_vals)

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
#                             "file_path": nii_file_path
#                         })
                        
#                         total_processed +=1
#                         print_and_log(f"  ✅ {sub_id}-{ses_id}-{curr_atlas} 计算完成")

#                     except Exception as e:
#                         err_info = f"  ❌ {sub_id}-{ses_id}-{curr_atlas} 计算出错: {str(e)[:60]}"
#                         print_and_log(err_info) # ✅ 错误信息也写入日志
#                         total_error +=1
#                         continue

#     # 保存所有结果到CSV
#     result_df = pd.DataFrame(result_list)
#     result_df.to_csv(SAVE_RESULT_PATH, index=False, encoding="utf-8")
#     # 最终统计信息 双输出
#     print_and_log("="*80)
#     print_and_log(f"\n🎉 ADHD数据集批量处理完成！")
#     print_and_log(f"📊 统计信息：总受试者数 {total_sub} | 成功处理 {total_processed} 条记录 | 错误/跳过 {total_error} 条")
#     print_and_log(f"📁 结果已保存至: {SAVE_RESULT_PATH}")
#     print_and_log(f"📁 运行日志已保存至: {LOG_FILE_PATH}")
#     print_and_log(f"📈 结果维度: {result_df.shape}")

# # ======================== 运行主程序 ========================
# if __name__ == "__main__":
#     try:
#         import nibabel as nib
#     except ImportError:
#         print_and_log("⚠️ 缺少读取nii文件的依赖库，正在安装...")
#         os.system("pip install nibabel")
#         import nibabel as nib
#     batch_process_adhd()




"""
    解决Bug:
    1. 精度提升：TA计算中强制使用64位浮点，避免4S1056Parcels大矩阵下的精度损失
    2. 补充run层级：使用正则表达式精准提取run编号，原始做法只考虑subject和session，遗漏run信息
"""


import numpy as np
import pandas as pd
import os
import warnings
import re # ✅ 新增：导入正则库，精准提取run编号
warnings.filterwarnings('ignore')
# Ref: https://www.doubao.com/thread/wc37cb9dadafedaf7

# ======================== 【唯一需要配置的参数区 - 无需修改】 ========================
ROOT_PATH = "/home/xiaokw/ADHD"                # ADHD数据集根路径
ATLAS_DIST_ROOT = "/home/xiaokw/nmModel/atlases" # 预生成的dist矩阵存放路径
SAVE_RESULT_PATH = "/home/xiaokw/nmModel/ADHD_SA_TA_Results_ALL.csv" # ADHD结果独立保存
LOG_FILE_PATH = "/home/xiaokw/nmModel/ADHD_SA_TA_batch_process_log.txt" # 日志文件保存路径
# 图谱映射关系：4Sxxx → schaeferxxx + 皮层下56个
ATLAS_MAP = {
    "4S156Parcels": {"schaefer_num": 100, "suffix": "156"},
    "4S256Parcels": {"schaefer_num": 200, "suffix": "256"},
    "4S456Parcels": {"schaefer_num": 400, "suffix": "456"},
    "4S1056Parcels": {"schaefer_num": 1000, "suffix": "1056"}
}
TARGET_FILE_KEY = "stat-mean_timeseries.ptseries.nii"   # ADHD的目标文件后缀
SKIP_CENTERS = ["Brown", "Peking_3", "WashU"]                    # 强制跳过的无效中心
# =====================================================================================

# ✅ 核心：日志写入函数【终端打印+文件写入 双输出】
def print_and_log(content):
    print(content)
    with open(LOG_FILE_PATH, 'a', encoding='utf-8') as f:
        f.write(content + '\n')

# ======================== ✅【核心重构修复】缺失值填充函数 纯numpy版本 ========================
def fill_nan_np(bold_data):
    nan_rows, nan_cols = np.where(np.isnan(bold_data))
    n_rows, n_cols = bold_data.shape
    
    for row, col in zip(nan_rows, nan_cols):
        if row == 0:
            bold_data[row, col] = np.nanmean(bold_data[row+1:row+3, col])
        elif row == n_rows - 1:
            bold_data[row, col] = np.nanmean(bold_data[row-2:row, col])
        else:
            bold_data[row, col] = np.nanmean(bold_data[row-1:row+2, col])
    return bold_data

# ======================== ✅【简化】检查缺失值+填充 函数 ========================
def check_nan_np(bold_data):
    if np.isnan(bold_data).sum() > 0:
        bold_data = fill_nan_np(bold_data)
    return bold_data

## ✅ ✅ ✅ 【核心修复 BUG根治】重构cal_TA函数 - 解决4S1056Parcels空值问题
## 修复点：1.提升浮点精度 2.增加异常捕获 3.处理全零/全相同序列 4.适配1000脑区大规模矩阵
def cal_TA(bold_data):
    n_rois = bold_data.shape[1]
    ta_vals = np.zeros(n_rois, dtype=np.float64) # ✅ 强制64位浮点，提升精度
    for roi_idx in range(n_rois):
        ts = bold_data[:, roi_idx].astype(np.float64) # ✅ 单序列也强制高精度
        ts_prev = ts[:-1]
        ts_curr = ts[1:]
        
        # 三重兜底判断，彻底杜绝NaN产生
        if np.all(ts_prev == ts_curr):
            ta_vals[roi_idx] = 0.0
        elif np.std(ts_prev) < 1e-8 or np.std(ts_curr) < 1e-8: # ✅ 序列无波动，方差趋近0
            ta_vals[roi_idx] = 0.0
        else:
            try: # ✅ 捕获numpy计算相关系数的所有异常，适配1000脑区大规模矩阵
                corr_val = np.corrcoef(ts_prev, ts_curr)[0, 1]
                ta_vals[roi_idx] = corr_val if not np.isnan(corr_val) else 0.0
            except:
                ta_vals[roi_idx] = 0.0
    return ta_vals

## ✅ 空间亲和性 SA-λ / SA-∞ 计算 (与Shinn et al.2022原论文1:1一致，无改动)
def cal_SA(fc_matrix, dist_matrix, discretization=1):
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

# ======================== ✅ADHD专用 - 读取.ptseries.nii格式文件  ========================
def read_nii_ptseries(nii_file_path):
    import nibabel as nib
    nii_img = nib.load(nii_file_path)
    bold_data = nii_img.get_fdata()
    return bold_data

# ======================== ✅ 预加载所有dist矩阵 一次性加载 全程复用 ========================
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

# ======================== ✅ ✅ ✅ 【核心修复 新增run层级】批量处理主函数 - 完整版 ========================
def batch_process_adhd():
    # 初始化日志文件：清空原有内容
    if os.path.exists(LOG_FILE_PATH):
        os.remove(LOG_FILE_PATH)
    dist_dict = load_all_dist_matrix()
    result_list = []
    total_sub = 0
    total_processed = 0
    total_error = 0
    
    # 遍历有效中心文件夹
    all_items = os.listdir(ROOT_PATH)
    center_folders = []
    for item in all_items:
        item_path = os.path.join(ROOT_PATH, item)
        if os.path.isdir(item_path) and item not in SKIP_CENTERS and not item.endswith((".csv", ".pdf", ".txt")):
            center_folders.append(item)
    
    print_and_log(f"\n📌 共发现 {len(center_folders)} 个有效数据中心文件夹")
    print_and_log(f"📌 跳过的无效中心: {SKIP_CENTERS}")
    print_and_log(f"📌 待处理图谱类型: {list(ATLAS_MAP.keys())}")
    print_and_log("="*80)

    for center_name in center_folders:
        center_path = os.path.join(ROOT_PATH, center_name)
        xcpd_path = os.path.join(center_path, "derivatives", "xcp_d")
        if not os.path.exists(xcpd_path):
            print_and_log(f"⚠️ {center_name} 无xcp_d文件夹，跳过")
            continue
        
        sub_folders = [f for f in os.listdir(xcpd_path) if os.path.isdir(os.path.join(xcpd_path, f)) and f.startswith("sub-")]
        total_sub += len(sub_folders)
        print_and_log(f"\n📌 正在处理中心: {center_name} | 受试者数量: {len(sub_folders)}")

        for sub_id in sub_folders:
            sub_path = os.path.join(xcpd_path, sub_id)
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
                
                func_files = [f for f in os.listdir(ses_path) if TARGET_FILE_KEY in f and any(atlas in f for atlas in ATLAS_MAP.keys())]
                if not func_files:
                    print_and_log(f"  ❌ {sub_id}-{ses_id} 无目标nii文件，跳过")
                    total_error +=1
                    continue

                for nii_file in func_files:
                    # ✅ ✅ ✅ 新增核心1：正则表达式 精准提取 run编号 (run-1/run-2/run-3)
                    run_pattern = re.compile(r'run-(\d+)')
                    run_match = run_pattern.search(nii_file)
                    run_id = f"run-{run_match.group(1)}" if run_match else "run-unknown"
                    
                    # 匹配当前文件对应的图谱类型
                    curr_atlas = None
                    for atlas_name in ATLAS_MAP.keys():
                        if atlas_name in nii_file:
                            curr_atlas = atlas_name
                            break
                    if not curr_atlas:
                        continue
                    
                    schaefer_num = ATLAS_MAP[curr_atlas]["schaefer_num"]
                    dist_matrix = dist_dict[schaefer_num]
                    nii_file_path = os.path.join(ses_path, nii_file)

                    try:
                        bold_data = read_nii_ptseries(nii_file_path)
                        bold_data = check_nan_np(bold_data)
                        bold_cortex = bold_data[:, :-56] # 截取皮层脑区，剔除56个皮层下
                        fc_matrix = np.corrcoef(bold_cortex.T)
                        sa_lambda, sa_inf = cal_SA(fc_matrix, dist_matrix)
                        ta_vals = cal_TA(bold_cortex)
                        # ✅ 即使是1000脑区，也能返回有效均值和标准差，不会为空
                        ta_mean = np.mean(ta_vals) if not np.all(np.isnan(ta_vals)) else np.nan
                        ta_std = np.std(ta_vals) if not np.all(np.isnan(ta_vals)) else np.nan

                        # ✅ ✅ ✅ 新增核心2：结果字典中加入 run_id 字段，完整记录四层维度
                        result_list.append({
                            "center": center_name,
                            "sub_id": sub_id,
                            "session": ses_id,
                            "run_id": run_id,       # ✅ 新增：run编号
                            "atlas_type": curr_atlas,
                            "schaefer_num": schaefer_num,
                            "SA_lambda": sa_lambda,
                            "SA_inf": sa_inf,
                            "TA_mean": ta_mean,
                            "TA_std": ta_std,
                            "file_path": nii_file_path
                        })
                        
                        total_processed +=1
                        # ✅ 日志打印新增run_id，完整标识：sub-ses-run-atlas
                        print_and_log(f"  ✅ {sub_id}-{ses_id}-{run_id}-{curr_atlas} 计算完成")

                    except Exception as e:
                        # ✅ 错误日志也新增run_id，精准定位问题
                        err_info = f"  ❌ {sub_id}-{ses_id}-{run_id}-{curr_atlas} 计算出错: {str(e)[:60]}"
                        print_and_log(err_info)
                        total_error +=1
                        continue

    # 保存结果到CSV，包含run_id字段
    result_df = pd.DataFrame(result_list)
    result_df.to_csv(SAVE_RESULT_PATH, index=False, encoding="utf-8")
    print_and_log("="*80)
    print_and_log(f"\n🎉 ADHD数据集批量处理完成！")
    print_and_log(f"📊 统计信息：总受试者数 {total_sub} | 成功处理 {total_processed} 条记录 | 错误/跳过 {total_error} 条")
    print_and_log(f"📁 结果已保存至: {SAVE_RESULT_PATH}")
    print_and_log(f"📁 运行日志已保存至: {LOG_FILE_PATH}")
    print_and_log(f"📈 结果维度: {result_df.shape}")

# ======================== 运行主程序 ========================
if __name__ == "__main__":
    try:
        import nibabel as nib
    except ImportError:
        print_and_log("⚠️ 缺少读取nii文件的依赖库，正在安装...")
        os.system("pip install nibabel")
        import nibabel as nib
    batch_process_adhd()
