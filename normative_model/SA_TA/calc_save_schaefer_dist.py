import numpy as np
import pandas as pd
from nilearn import image
from nilearn.plotting import find_parcellation_cut_coords
import os

# ===================== 配置项（根据你的路径修改，仅此一处） =====================
ATLAS_ROOT = "/home/xiaokw/nmModel/atlases"  # 你的图谱根目录
schaefer_roi_nums = [100, 200, 400, 1000]     # 需要预处理的四个图谱分辨率
network_type = "7"                             # 用7网络版本，和你的csv文件匹配 x7

# ===================== 批量计算+保存dist矩阵 =====================
def calc_schaefer_dist(roi_num, atlas_dir, net="7"):
    """
    计算指定schaefer图谱的脑区间欧式距离矩阵
    :param roi_num: 100/200/400/1000
    :param atlas_dir: 图谱文件夹路径
    :param net: 7/17 网络分型
    :return: dist矩阵 (roi_num, roi_num)
    """
    # 1. 加载本地图谱文件（优先本地，比nilearn下载快）
    atlas_nii_path = os.path.join(atlas_dir, f"schaefer{roi_num}x{net}_MNI.nii.gz")
    atlas_csv_path = os.path.join(atlas_dir, f"schaefer{roi_num}x{net}_MNI.csv")
    atlas_df = pd.read_csv(atlas_csv_path)
    atlas_img = image.load_img(atlas_nii_path)
    
    # 2. 提取每个脑区的MNI空间中心坐标 (roi_num, 3) x/y/z
    coords = find_parcellation_cut_coords(atlas_img)
    print(f"✅ 图谱 schaefer{roi_num}x{net} 坐标提取完成，shape: {coords.shape}")
    
    # 3. 计算两两脑区的欧式距离矩阵 (对称矩阵)
    dist = np.zeros((roi_num, roi_num))
    for i in range(roi_num):
        for j in range(i+1, roi_num):
            # 欧式距离公式 sqrt((x1-x2)² + (y1-y2)² + (z1-z2)²)
            d = np.linalg.norm(coords[i] - coords[j])
            dist[i, j] = d
    # 对称赋值，节省一半计算量
    dist = dist + dist.T
    print(f"✅ 图谱 schaefer{roi_num}x{net} 距离矩阵计算完成，shape: {dist.shape}")
    return dist

# 循环计算所有分辨率并保存
if __name__ == "__main__":
    for num in schaefer_roi_nums:
        dist_matrix = calc_schaefer_dist(num, ATLAS_ROOT, network_type)
        # 保存npy文件，占用空间小、加载速度极快
        save_path = os.path.join(ATLAS_ROOT, f"schaefer{num}_dist.npy")
        np.save(save_path, dist_matrix)
        print(f"✅ 已保存: {save_path}\n")
    
    print("🎉 所有schaefer图谱的dist矩阵计算+保存完成！")
    
    # 验证4个dist矩阵
    for roi_num in [100,200,400,1000]:
        dist_path = os.path.join(ATLAS_ROOT, f"schaefer{roi_num}_dist.npy")
        dist = np.load(dist_path)
        # 打印核心验证信息
        print(f"✅ schaefer{roi_num}: 文件存在 | 矩阵维度 {dist.shape} | 距离均值 {np.mean(dist):.2f} mm | 距离最大值 {np.max(dist):.2f} mm")