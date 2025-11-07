# ml_slice_classifier_dataset.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from kidney_simulator import KidneyEllipsoid
from probe_simulator import UltrasoundProbe
from slice_generator import SliceGenerator
import cv2
import os
from sklearn.model_selection import train_test_split

class SliceClassificationDataset:
    def __init__(self):
        # 精简特征集
        self.feature_names = [
            # 基础几何特征
            'area', 'perimeter', 'long_axis', 'short_axis', 'aspect_ratio', 'circularity',
            
            # 相对特征（在同案例中的排名）
            'area_rank', 'area_ratio_to_max', 'is_largest_area',
            'long_axis_rank', 'long_axis_ratio_to_max', 'is_largest_long_axis',
            
            # 椭球体几何约束特征
            'axis_match_score', 'orthogonal_constraint_score'
        ]
    
    def extract_slice_features(self, slice_img):
        """提取单个切片的精简特征"""
        binary_slice = (slice_img > 0).astype(np.uint8)
        
        if np.sum(binary_slice) == 0:
            return {name: 0 for name in self.feature_names}
        
        # 找到轮廓
        contours, _ = cv2.findContours(binary_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        if not contours:
            return {name: 0 for name in self.feature_names}
        
        largest_contour = max(contours, key=cv2.contourArea)
        
        # 基础几何特征
        area = cv2.contourArea(largest_contour)
        perimeter = cv2.arcLength(largest_contour, True)
        
        # 外接矩形
        x, y, w, h = cv2.boundingRect(largest_contour)
        long_axis = max(w, h)
        short_axis = min(w, h)
        aspect_ratio = long_axis / (short_axis + 1e-8)
        
        # 形状特征
        circularity = (4 * np.pi * area) / (perimeter ** 2 + 1e-8)
        
        return {
            'area': area,
            'perimeter': perimeter,
            'long_axis': long_axis,
            'short_axis': short_axis,
            'aspect_ratio': aspect_ratio,
            'circularity': circularity
        }
    
    def extract_relative_features(self, all_slices_features, slice_index):
        """提取相对特征 - 修正版"""
        if len(all_slices_features) <= 1:
            return {name: 0 for name in self.feature_names[6:12]}
        
        # 提取所有切片的特征
        areas = [f['area'] for f in all_slices_features]
        long_axes = [f['long_axis'] for f in all_slices_features]
        
        current_features = all_slices_features[slice_index]
        
        # 修正排名计算
        area_sorted_indices = np.argsort(areas)  # 从小到大排序的索引
        area_rank = np.where(area_sorted_indices == slice_index)[0][0] / len(areas)  # 当前切片的排名
        
        area_ratio_to_max = current_features['area'] / (max(areas) + 1e-8)
        is_largest_area = 1 if current_features['area'] == max(areas) else 0
        
        long_axis_sorted_indices = np.argsort(long_axes)
        long_axis_rank = np.where(long_axis_sorted_indices == slice_index)[0][0] / len(long_axes)
        long_axis_ratio_to_max = current_features['long_axis'] / (max(long_axes) + 1e-8)
        is_largest_long_axis = 1 if current_features['long_axis'] == max(long_axes) else 0
        
        return {
            'area_rank': area_rank,
            'area_ratio_to_max': area_ratio_to_max,
            'is_largest_area': is_largest_area,
            'long_axis_rank': long_axis_rank,
            'long_axis_ratio_to_max': long_axis_ratio_to_max,
            'is_largest_long_axis': is_largest_long_axis
        }
    
    def extract_geometric_constraints(self, all_slices_features, slice_index):
        """提取椭球体几何约束特征 - 修正版"""
        if len(all_slices_features) <= 1:
            return {'axis_match_score': 0, 'orthogonal_constraint_score': 0}
        
        current_features = all_slices_features[slice_index]
        areas = [f['area'] for f in all_slices_features]
        max_area_idx = np.argmax(areas)
        max_area_features = all_slices_features[max_area_idx]
        
        # 1. axis_match_score（检测最佳轴匹配）
        matches = [
            # 直接匹配
            1 - abs(current_features['long_axis'] - max_area_features['long_axis']) / (max_area_features['long_axis'] + 1e-8),
            1 - abs(current_features['short_axis'] - max_area_features['short_axis']) / (max_area_features['short_axis'] + 1e-8),
            # 交叉匹配
            1 - abs(current_features['long_axis'] - max_area_features['short_axis']) / (max_area_features['short_axis'] + 1e-8),
            1 - abs(current_features['short_axis'] - max_area_features['long_axis']) / (max_area_features['long_axis'] + 1e-8)
        ]
        axis_match_score = max(matches)
        
        # 2. orthogonal_constraint_score（修正逻辑）
        # 定义所有可能的轴对匹配
        axis_pairs = [
            # (当前长轴 vs 最大长轴, 当前短轴 vs 最大短轴)
            (('long', 'long'), ('short', 'short')),
            # (当前长轴 vs 最大短轴, 当前短轴 vs 最大长轴)  
            (('long', 'short'), ('short', 'long')),
            # (当前长轴 vs 最大长轴, 当前短轴 vs 最大长轴)
            (('long', 'long'), ('short', 'long')),
            # (当前长轴 vs 最大短轴, 当前短轴 vs 最大短轴)
            (('long', 'short'), ('short', 'short'))
        ]
        
        best_orthogonal_score = 0
        
        for (axis1_type, ref_axis1_type), (axis2_type, ref_axis2_type) in axis_pairs:
            # 获取对应的轴长
            current_axis1 = current_features[f'{axis1_type}_axis']
            ref_axis1 = max_area_features[f'{ref_axis1_type}_axis']
            current_axis2 = current_features[f'{axis2_type}_axis']  
            ref_axis2 = max_area_features[f'{ref_axis2_type}_axis']
            
            # 计算第一对轴的相似度（匹配轴）
            match_similarity = 1 - abs(current_axis1 - ref_axis1) / (ref_axis1 + 1e-8)
            
            # 只有当匹配轴相似度足够高时（>0.8），才计算正交差异度
            if match_similarity > 0.8:
                # 计算第二对轴的差异度（正交轴）
                orthogonal_diff = abs(current_axis2 - ref_axis2) / (ref_axis2 + 1e-8)
                
                # 正交评分 = 匹配轴相似度 × 正交轴差异度 × 面积重要性
                area_importance = current_features['area'] / max_area_features['area']
                orthogonal_score = match_similarity * orthogonal_diff * area_importance
                
                best_orthogonal_score = max(best_orthogonal_score, orthogonal_score)
        
        # 如果没有找到足够匹配的轴对，orthogonal_constraint_score为0
        orthogonal_constraint_score = best_orthogonal_score
        
        return {
            'axis_match_score': axis_match_score,
            'orthogonal_constraint_score': orthogonal_constraint_score
        }
    
    def generate_single_case(self, case_id, radii=None, num_slices=50):
        """生成单个案例数据"""
        if radii is None:
            base_radii = np.array([1.5, 1.0, 0.8])
            random_variation = 1.0 + (np.random.random(3) - 0.5) * 0.2
            radii = base_radii * random_variation
        
        # 创建肾脏和切片
        kidney = KidneyEllipsoid(center=(0, 0, 0), radii=radii, resolution=100)
        probe_simulator = UltrasoundProbe(kidney)
        probe_simulator.generate_probe_positions(num_slices)
        slice_generator = SliceGenerator(kidney, probe_simulator)
        
        # 生成切片
        slices = slice_generator.generate_all_slices(f'output_temp_{case_id}')
        
        # 获取关键切面索引
        key_indices = probe_simulator.get_key_slice_indices()
        transverse_idx = key_indices['transverse']
        longitudinal_idx = key_indices['longitudinal']
        
        # 提取所有切片的基础特征
        all_base_features = []
        for i, slice_img in enumerate(slices):
            base_features = self.extract_slice_features(slice_img)
            all_base_features.append(base_features)
        
        # 为每个切片生成完整特征
        case_data = []
        for i, base_features in enumerate(all_base_features):
            # 提取相对特征
            relative_features = self.extract_relative_features(all_base_features, i)
            
            # 提取几何约束特征
            geometric_features = self.extract_geometric_constraints(all_base_features, i)
            
            # 合并所有特征
            combined_features = {**base_features, **relative_features, **geometric_features}
            
            # 添加标签
            combined_features['case_id'] = case_id
            combined_features['slice_index'] = i
            combined_features['is_transverse'] = 1 if i == transverse_idx else 0
            combined_features['is_longitudinal'] = 1 if i == longitudinal_idx else 0
            
            case_data.append(combined_features)
        
        # 清理临时文件
        import shutil
        if os.path.exists(f'output_temp_{case_id}'):
            shutil.rmtree(f'output_temp_{case_id}')
        
        return case_data
    
    def generate_dataset(self, num_cases=10, output_file='slice_classification_dataset.csv'):
        """生成数据集"""
        print("=== 生成切片分类数据集 ===")
        
        all_data = []
        
        for case_id in range(num_cases):
            if case_id % 50 == 0:
                print(f"生成案例 {case_id+1}/{num_cases}")
            
            try:
                case_data = self.generate_single_case(case_id)
                all_data.extend(case_data)
            except Exception as e:
                print(f"案例 {case_id} 生成失败: {e}")
                continue
        
        # 转换为DataFrame并保存
        df = pd.DataFrame(all_data)
        df.to_csv(output_file, index=False)
        
        print(f"\n数据集生成完成!")
        print(f"总样本数: {len(df)}")
        print(f"案例数: {num_cases}")
        print(f"特征数: {len(self.feature_names)}")
        
        return df

def prepare_train_test_splits(df, test_size=0.2):
    """准备训练测试集"""
    # 特征列（排除标签和ID列）
    feature_cols = [col for col in df.columns if col not in 
                   ['case_id', 'slice_index', 'is_transverse', 'is_longitudinal']]
    
    # 按案例ID分割，确保同一案例的切片在同一集合
    case_ids = df['case_id'].unique()
    train_cases, test_cases = train_test_split(case_ids, test_size=test_size, random_state=42)
    
    train_mask = df['case_id'].isin(train_cases)
    test_mask = df['case_id'].isin(test_cases)
    
    X_train = df[train_mask][feature_cols]
    X_test = df[test_mask][feature_cols]
    y_train_transverse = df[train_mask]['is_transverse']
    y_test_transverse = df[test_mask]['is_transverse']
    y_train_longitudinal = df[train_mask]['is_longitudinal']
    y_test_longitudinal = df[test_mask]['is_longitudinal']
    
    # 保存数据集
    df[train_mask].to_csv('slice_classification_train.csv', index=False)
    df[test_mask].to_csv('slice_classification_test.csv', index=False)
    
    print(f"\n数据集分割完成:")
    print(f"训练集: {len(X_train)} 样本")
    print(f"测试集: {len(X_test)} 样本")
    print(f"特征数: {len(feature_cols)}")
    
    return (X_train, X_test, y_train_transverse, y_test_transverse, 
            y_train_longitudinal, y_test_longitudinal)

def main():
    """主函数"""
    np.random.seed(42)
    
    print("精简版切片分类数据集生成")
    print("基于椭球体几何约束：最大面积切片 + 正交轴匹配")
    
    # 生成数据集
    dataset_generator = SliceClassificationDataset()
    df = dataset_generator.generate_dataset(num_cases=500)
    
    # 准备训练测试集
    splits = prepare_train_test_splits(df)
    
    print(f"\n文件已保存:")
    print(f"- slice_classification_dataset.csv (完整数据集)")
    print(f"- slice_classification_train.csv (训练集)")
    print(f"- slice_classification_test.csv (测试集)")

if __name__ == "__main__":
    main()