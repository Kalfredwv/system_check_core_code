import numpy as np
import pandas as pd
import os
import re
import warnings
warnings.filterwarnings('ignore') # 屏蔽无关警告

# REF：
# https://www.doubao.com/thread/w9dafb9347677f46e

# ======================== 【唯一需要配置的参数区 - ABIDE1专用】 ========================
ROOT_PATH = "/home/xiaokw/ABIDE1"                # 你的ABIDE1数据集根路径
ATLAS_DIST_ROOT = "/home/xiaokw/nmModel/atlases" # 预生成的dist矩阵存放路径，不变
SAVE_RESULT_PATH = "/home/xiaokw/nmModel/ABIDE1_SA_TA_Results_ALL.csv" # ABIDE1结果保存路径
LOG_FILE_PATH = "/home/xiaokw/nmModel/ABIDE1_SA_TA_batch_process_log.txt"     # ABIDE1日志路径
# 图谱映射关系：精简版，只保留必要字段，完全不变
ATLAS_MAP = {
    "4S156Parcels": {"schaefer_num": 100, "suffix": "156"}, 
    "4S256Parcels": {"schaefer_num": 200, "suffix": "256"},
    "4S456Parcels": {"schaefer_num": 400, "suffix": "456"},
    "4S1056Parcels": {"schaefer_num": 1000, "suffix": "1056"}
}
TARGET_FILE_KEY = "stat-mean_timeseries.ptseries.nii"   # ✅ 改为完整nii后缀，和ADHD一致
# =========================================================================

# ✅ 核心双输出函数：内容同时打印到终端 + 写入日志文件，完全不变
def print_and_log(content):
    print(content)
    with open(LOG_FILE_PATH, 'a', encoding='utf-8') as f:
        f.write(content + '\n')

# ======================== ✅【核心复刻ADHD代码】缺失值填充+检查 纯numpy版本 效率拉满 ========================
def fill_nan_np(bold_data):
    """✅ 纯numpy填充缺失值，和ADHD代码1:1一致，适配nii读取的numpy矩阵"""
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

def check_nan_np(bold_data):
    """✅ 封装缺失值检查与填充，和ADHD代码一致"""
    if np.isnan(bold_data).sum() > 0:
        bold_data = fill_nan_np(bold_data)
    return bold_data

# ======================== ✅【修复版TA】计算TA-Δ1 滞后1阶时间自相关，返回均值+方差 完全不变 ========================
def cal_TA(bold_data):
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
    return ta_mean, ta_std

# ======================== ✅【SA计算】与Shinn et al.2022原论文完全一致 无改动 ========================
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

# ======================== ✅ ✅ ✅ 【核心新增，复刻ADHD】ABIDE1专用 - 标准读取 .ptseries.nii 格式文件 ========================
def read_nii_ptseries(nii_file_path):
    import nibabel as nib
    nii_img = nib.load(nii_file_path)
    bold_data = nii_img.get_fdata()
    return bold_data

# ======================== ✅ 预加载所有dist矩阵 一次性加载 全程复用 - 完全不变 ========================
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

# ======================== 【核心批量处理主函数 - ABIDE1完美适配版，仅修正读取逻辑】 ========================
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
    
    # ✅ 适配ABIDE1：遍历根路径下的所有【中心文件夹】 Caltech/KKI/CMU_a 无ABIDEII前缀
    center_folders = [f for f in os.listdir(ROOT_PATH) if os.path.isdir(os.path.join(ROOT_PATH, f))]
    print_and_log(f"\n📌 共发现 {len(center_folders)} 个数据中心文件夹")
    print_and_log(f"📌 待处理图谱类型: {list(ATLAS_MAP.keys())}")
    print_and_log("="*80)

    for center_name in center_folders:
        center_path = os.path.join(ROOT_PATH, center_name)
        xcpd_path = os.path.join(center_path, "derivatives", "xcp_d")
        if not os.path.exists(xcpd_path):
            print_and_log(f"⚠️ {center_name} 无xcp_d文件夹，跳过")
            continue
        
        # ✅ 遍历xcp_d下的所有【受试者文件夹】 sub-xxxx
        sub_folders = [f for f in os.listdir(xcpd_path) if os.path.isdir(os.path.join(xcpd_path, f)) and f.startswith("sub-")]
        total_sub += len(sub_folders)
        print_and_log(f"\n📌 正在处理中心: {center_name} | 受试者数量: {len(sub_folders)}")

        for sub_id in sub_folders:
            sub_path = os.path.join(xcpd_path, sub_id)
            # ✅ ABIDE1核心适配：无 session 层级，直接定位到 func 文件夹
            func_path = os.path.join(sub_path, "func")
            if not os.path.exists(func_path):
                print_and_log(f"  ❌ {sub_id} 无func文件夹，跳过")
                total_error +=1
                continue
            
            # ✅ 匹配目标nii文件，和ADHD一致的后缀匹配规则
            func_files = [f for f in os.listdir(func_path) if TARGET_FILE_KEY in f and any(atlas in f for atlas in ATLAS_MAP.keys())]
            if not func_files:
                print_and_log(f"  ❌ {sub_id} 无目标nii文件，跳过")
                total_error +=1
                continue

            for nii_file in func_files:
                # ✅ 不变：正则精准提取run_id，适配ABIDE1的文件名格式 run-1/run-2
                run_pattern = re.compile(r'run-(\d+)')
                run_match = run_pattern.search(nii_file)
                run_id = f"run-{run_match.group(1)}" if run_match else "run-unknown"
                
                # ✅ 不变：匹配当前文件对应的图谱类型
                curr_atlas = None
                for atlas_name in ATLAS_MAP.keys():
                    if atlas_name in nii_file:
                        curr_atlas = atlas_name
                        break
                if not curr_atlas:
                    continue
                
                schaefer_num = ATLAS_MAP[curr_atlas]["schaefer_num"]
                dist_matrix = dist_dict[schaefer_num]
                nii_file_path = os.path.join(func_path, nii_file)

                try:
                    # ✅ ✅ ✅ 【本次核心修正】改用标准nii读取函数，和ADHD代码完全一致！！！
                    bold_data = read_nii_ptseries(nii_file_path)
                    # ✅ ✅ ✅ 改用numpy版缺失值填充，适配nii读取的numpy矩阵，和ADHD代码一致！！！
                    bold_data = check_nan_np(bold_data)
                    # ✅ 核心截取前N个皮层脑区，剔除后56个皮层下
                    bold_cortex = bold_data[:, :-56]
                    
                    # ✅ 计算功能连接矩阵FC + SA
                    fc_matrix = np.corrcoef(bold_cortex.T)
                    sa_lambda, sa_inf = cal_SA(fc_matrix, dist_matrix)
                    
                    # ✅ 调用修复版cal_TA，直接得到均值+方差
                    ta_mean, ta_std = cal_TA(bold_cortex)

                    # ✅ 结果字典：删除session字段，保留run_id，完美适配ABIDE1结构
                    result_list.append({
                        "center": center_name,
                        "sub_id": sub_id,
                        "run_id": run_id,
                        "atlas_type": curr_atlas,
                        "schaefer_num": schaefer_num,
                        "SA_lambda": sa_lambda,
                        "SA_inf": sa_inf,
                        "TA_mean": ta_mean,
                        "TA_std": ta_std,
                        "file_path": nii_file_path
                    })
                    
                    total_processed +=1
                    print_and_log(f"  ✅ {sub_id}-{run_id}-{curr_atlas} 计算完成")

                except Exception as e:
                    print_and_log(f"  ❌ {sub_id}-{run_id}-{curr_atlas} 计算出错: {str(e)[:70]}")
                    total_error +=1
                    continue

    # 保存所有结果到CSV
    result_df = pd.DataFrame(result_list)
    result_df.to_csv(SAVE_RESULT_PATH, index=False, encoding="utf-8")
    print_and_log("="*80)
    print_and_log(f"\n🎉 ABIDE1 批量处理完成！")
    print_and_log(f"📊 统计信息：总受试者数 {total_sub} | 成功处理 {total_processed} 条记录 | 错误/跳过 {total_error} 条")
    print_and_log(f"📁 结果已保存至: {SAVE_RESULT_PATH}")
    print_and_log(f"📁 运行日志已保存至: {LOG_FILE_PATH}")
    print_and_log(f"📈 结果维度: {result_df.shape}")
    print_and_log(f"✅ 特性：标准nii读取+numpy填充+无session结构+run-id提取+TA/SA均值方差")

# ======================== ✅ 新增依赖检查+自动安装，复刻ADHD代码的容错逻辑 ========================
if __name__ == "__main__":
    try:
        import nibabel as nib
    except ImportError:
        print_and_log("⚠️ 缺少读取nii文件的依赖库nibabel，正在自动安装...")
        os.system("pip install nibabel -i https://pypi.tuna.tsinghua.edu.cn/simple")
        import nibabel as nib
    try:
        from scipy.optimize import minimize
    except ImportError:
        print_and_log("⚠️ 缺少scipy依赖库，正在自动安装...")
        os.system("pip install scipy -i https://pypi.tuna.tsinghua.edu.cn/simple")
    batch_process()