# ml_slice_classifier_inference.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
import os
import cv2
from PIL import Image
import glob
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
import xgboost as xgb

class SliceClassifierInference:
    def __init__(self, model_path='slice_classifier_model.pkl'):
        """
        初始化切片分类器推理
        
        参数:
        model_path: 训练好的模型文件路径
        """
        self.model_path = model_path
        self.model = None
        self.feature_cols = None
        self.feature_importance = None
        
        # 定义特征名称（与create_dataset2.py保持一致）
        self.feature_names = [
            # 基础几何特征
            'area', 'perimeter', 'long_axis', 'short_axis', 'aspect_ratio', 'circularity',
            
            # 相对特征（在同案例中的排名）
            'area_rank', 'area_ratio_to_max', 'is_largest_area',
            'long_axis_rank', 'long_axis_ratio_to_max', 'is_largest_long_axis',
            
            # 椭球体几何约束特征
            'axis_match_score', 'orthogonal_constraint_score'
        ]
        
        # 加载模型
        self.load_model()
    
    def load_model(self):
        """加载训练好的模型"""
        if os.path.exists(self.model_path):
            model_data = joblib.load(self.model_path)
            
            # 加载两个独立的模型
            self.best_transverse_model = model_data['best_transverse_model']
            self.best_longitudinal_model = model_data['best_longitudinal_model']
            self.best_transverse_model_name = model_data['best_transverse_model_name']
            self.best_longitudinal_model_name = model_data['best_longitudinal_model_name']
            
            self.feature_cols = model_data['feature_cols']
            self.feature_importance = model_data.get('feature_importance', None)
            
            print(f"✅ 模型已从 {self.model_path} 加载")
            print(f"横切面模型: {self.best_transverse_model_name}")
            print(f"纵切面模型: {self.best_longitudinal_model_name}")
            print(f"特征数量: {len(self.feature_cols)}")
            return True
        else:
            print(f"❌ 模型文件 {self.model_path} 不存在")
            return False
    
    def extract_slice_features(self, slice_img):
        """提取单个切片的精简特征（复用create_dataset2.py的函数）"""
        if isinstance(slice_img, str):
            # 如果是文件路径，加载图像
            slice_img = cv2.imread(slice_img, cv2.IMREAD_GRAYSCALE)
            if slice_img is None:
                print(f"❌ 无法加载图像: {slice_img}")
                return None
        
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
        """提取相对特征 - 精简版（复用create_dataset2.py的函数）"""
        if len(all_slices_features) <= 1:
            return {name: 0 for name in self.feature_names[6:12]}
        
        # 提取所有切片的特征
        areas = [f['area'] for f in all_slices_features]
        long_axes = [f['long_axis'] for f in all_slices_features]
        
        current_features = all_slices_features[slice_index]
        
        # 计算排名和比例 - 已修正
        area_rank = np.argsort(np.argsort(areas))[slice_index] / len(areas)
        area_ratio_to_max = current_features['area'] / (max(areas) + 1e-8)
        is_largest_area = 1 if current_features['area'] == max(areas) else 0
        
        long_axis_rank = np.argsort(np.argsort(long_axes))[slice_index] / len(long_axes)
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
        """提取椭球体几何约束特征 - 修正版（复用create_dataset2.py的函数）"""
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
    
    def process_directory(self, directory_path, image_extensions=['.png', '.jpg', '.jpeg', '.tiff', '.bmp']):
        """
        处理包含切片图像的目录
        
        参数:
        directory_path: 包含切片图像的目录路径
        image_extensions: 支持的图像扩展名
        
        返回:
        预测结果字典
        """
        print(f"🔍 处理目录: {directory_path}")
        
        # 查找所有图像文件
        image_files = []
        for ext in image_extensions:
            image_files.extend(glob.glob(os.path.join(directory_path, f"*{ext}")))
            image_files.extend(glob.glob(os.path.join(directory_path, f"*{ext.upper()}")))
        
        if not image_files:
            print(f"❌ 在目录 {directory_path} 中未找到图像文件")
            return None
        
        print(f"📁 找到 {len(image_files)} 个图像文件")
        
        # 按文件名排序
        image_files.sort()
        
        # 提取所有切片的基础特征
        all_base_features = []
        valid_files = []
        
        for i, img_file in enumerate(image_files):
            print(f"  处理图像 {i+1}/{len(image_files)}: {os.path.basename(img_file)}")
            
            base_features = self.extract_slice_features(img_file)
            if base_features is not None:
                all_base_features.append(base_features)
                valid_files.append(img_file)
            else:
                print(f"    ⚠️ 跳过无效图像: {os.path.basename(img_file)}")
        
        if not all_base_features:
            print("❌ 没有有效的切片特征可处理")
            return None
        
        print(f"✅ 成功提取 {len(all_base_features)} 个切片的特征")
        
        # 为每个切片补充相对特征和几何约束特征
        complete_features = []
        for i, base_features in enumerate(all_base_features):
            relative_features = self.extract_relative_features(all_base_features, i)
            geometric_features = self.extract_geometric_constraints(all_base_features, i)
            
            # 合并所有特征
            combined_features = {**base_features, **relative_features, **geometric_features}
            complete_features.append(combined_features)
        
        # 转换为DataFrame
        features_df = pd.DataFrame(complete_features)
        
        # 确保特征顺序与训练时一致
        missing_cols = set(self.feature_cols) - set(features_df.columns)
        for col in missing_cols:
            features_df[col] = 0  # 用0填充缺失的特征
        
        X_inference = features_df[self.feature_cols]
        
        # 进行预测
        print("🤖 进行预测...")
        prediction_result = self.predict_slices(X_inference)
        
        # 添加文件信息到结果
        prediction_result['slice_files'] = valid_files
        prediction_result['features'] = complete_features
        
        return prediction_result
    
    def predict_slices(self, X_data):
        """
        对切片特征进行预测
        
        参数:
        X_data: 切片特征DataFrame
        
        返回:
        预测结果字典
        """
        if self.best_transverse_model is None or self.best_longitudinal_model is None:
            print("❌ 模型未加载")
            return None
        
        # 使用对应的模型分别预测横切面和纵切面
        # 预测横切面
        if self.best_transverse_model_name in ['transverse_only']:
            # 单标签横切面模型
            if hasattr(self.best_transverse_model, 'predict_proba'):
                proba_transverse = self.best_transverse_model.predict_proba(X_data)[:, 1]
            else:
                proba_transverse = self.best_transverse_model.predict(X_data)
        else:
            # 多输出模型 - 取第一个输出（横切面）
            if hasattr(self.best_transverse_model, 'predict_proba'):
                if hasattr(self.best_transverse_model, 'estimators_'):
                    proba_transverse = self.best_transverse_model.estimators_[0].predict_proba(X_data)[:, 1]
                else:
                    proba = self.best_transverse_model.predict_proba(X_data)
                    if isinstance(proba, list):
                        proba_transverse = proba[0][:, 1] if len(proba) > 0 else np.zeros(len(X_data))
                    else:
                        proba_transverse = proba[:, 1] if proba.shape[1] > 1 else proba.flatten()
            else:
                predictions = self.best_transverse_model.predict(X_data)
                proba_transverse = predictions[:, 0] if predictions.ndim > 1 else predictions
        
        # 预测纵切面
        if self.best_longitudinal_model_name in ['longitudinal_only']:
            # 单标签纵切面模型
            if hasattr(self.best_longitudinal_model, 'predict_proba'):
                proba_longitudinal = self.best_longitudinal_model.predict_proba(X_data)[:, 1]
            else:
                proba_longitudinal = self.best_longitudinal_model.predict(X_data)
        else:
            # 多输出模型 - 取第二个输出（纵切面）
            if hasattr(self.best_longitudinal_model, 'predict_proba'):
                if hasattr(self.best_longitudinal_model, 'estimators_'):
                    proba_longitudinal = self.best_longitudinal_model.estimators_[1].predict_proba(X_data)[:, 1]
                else:
                    proba = self.best_longitudinal_model.predict_proba(X_data)
                    if isinstance(proba, list):
                        proba_longitudinal = proba[1][:, 1] if len(proba) > 1 else np.zeros(len(X_data))
                    else:
                        proba_longitudinal = proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(X_data))
            else:
                predictions = self.best_longitudinal_model.predict(X_data)
                proba_longitudinal = predictions[:, 1] if predictions.ndim > 1 else np.zeros(len(X_data))
        
        # 找到概率最高的切片索引
        transverse_idx = np.argmax(proba_transverse)
        longitudinal_idx = np.argmax(proba_longitudinal)
        
        # 确保横纵切面不同
        if transverse_idx == longitudinal_idx:
            proba_longitudinal_temp = proba_longitudinal.copy()
            proba_longitudinal_temp[longitudinal_idx] = -1
            longitudinal_idx = np.argmax(proba_longitudinal_temp)
        
        result = {
            'transverse_index': transverse_idx,
            'longitudinal_index': longitudinal_idx,
            'transverse_probability': proba_transverse[transverse_idx],
            'longitudinal_probability': proba_longitudinal[longitudinal_idx],
            'all_probabilities': {
                'transverse': proba_transverse.tolist(),
                'longitudinal': proba_longitudinal.tolist()
            },
            'transverse_confidence': '高' if proba_transverse[transverse_idx] > 0.7 else 
                                '中' if proba_transverse[transverse_idx] > 0.5 else '低',
            'longitudinal_confidence': '高' if proba_longitudinal[longitudinal_idx] > 0.7 else 
                                    '中' if proba_longitudinal[longitudinal_idx] > 0.5 else '低'
        }
        
        return result
    
    def visualize_prediction(self, prediction_result, output_dir=None):
        """
        可视化预测结果
        
        参数:
        prediction_result: 预测结果字典
        output_dir: 输出目录，如果为None则不保存
        """
        if prediction_result is None:
            return
        
        transverse_idx = prediction_result['transverse_index']
        longitudinal_idx = prediction_result['longitudinal_index']
        slice_files = prediction_result['slice_files']
        
        # 创建可视化
        fig, axes = plt.subplots(2, 2, figsize=(15, 12))
        
        # 显示横切面
        if transverse_idx < len(slice_files):
            transverse_img = cv2.imread(slice_files[transverse_idx], cv2.IMREAD_GRAYSCALE)
            axes[0, 0].imshow(transverse_img, cmap='gray')
            axes[0, 0].set_title(f'预测横切面 (切片 {transverse_idx})\n'
                               f'概率: {prediction_result["transverse_probability"]:.3f} - '
                               f'置信度: {prediction_result["transverse_confidence"]}')
            axes[0, 0].axis('off')
        
        # 显示纵切面
        if longitudinal_idx < len(slice_files):
            longitudinal_img = cv2.imread(slice_files[longitudinal_idx], cv2.IMREAD_GRAYSCALE)
            axes[0, 1].imshow(longitudinal_img, cmap='gray')
            axes[0, 1].set_title(f'预测纵切面 (切片 {longitudinal_idx})\n'
                               f'概率: {prediction_result["longitudinal_probability"]:.3f} - '
                               f'置信度: {prediction_result["longitudinal_confidence"]}')
            axes[0, 1].axis('off')
        
        # 显示概率分布
        prob_transverse = prediction_result['all_probabilities']['transverse']
        prob_longitudinal = prediction_result['all_probabilities']['longitudinal']
        
        axes[1, 0].plot(prob_transverse, 'r-', label='横切面概率', linewidth=2)
        axes[1, 0].plot(prob_longitudinal, 'b-', label='纵切面概率', linewidth=2)
        axes[1, 0].scatter([transverse_idx], [prob_transverse[transverse_idx]], 
                          color='red', s=100, zorder=5)
        axes[1, 0].scatter([longitudinal_idx], [prob_longitudinal[longitudinal_idx]], 
                          color='blue', s=100, zorder=5)
        axes[1, 0].set_xlabel('切片索引')
        axes[1, 0].set_ylabel('概率')
        axes[1, 0].set_title('关键切面概率分布')
        axes[1, 0].legend()
        axes[1, 0].grid(True, alpha=0.3)
        
        # 显示特征重要性（如果可用）
        if self.feature_importance is not None:
            top_features = self.feature_importance.head(10)
            axes[1, 1].barh(range(len(top_features)), top_features['importance_avg'])
            axes[1, 1].set_yticks(range(len(top_features)))
            axes[1, 1].set_yticklabels(top_features['feature'])
            axes[1, 1].set_xlabel('特征重要性')
            axes[1, 1].set_title('Top 10 特征重要性')
        
        plt.tight_layout()
        
        if output_dir:
            os.makedirs(output_dir, exist_ok=True)
            output_path = os.path.join(output_dir, 'prediction_visualization.png')
            plt.savefig(output_path, dpi=300, bbox_inches='tight')
            print(f"📊 可视化结果已保存: {output_path}")
        
        plt.show()
    
    def save_prediction_report(self, prediction_result, output_path):
        """
        保存预测报告
        """
        if prediction_result is None:
            return
        
        transverse_idx = prediction_result['transverse_index']
        longitudinal_idx = prediction_result['longitudinal_index']
        features = prediction_result['features']
        slice_files = prediction_result['slice_files']
        
        # 获取输出目录
        output_dir = os.path.dirname(output_path)
        
        if transverse_idx < len(features) and longitudinal_idx < len(features):
            transverse_features = features[transverse_idx]
            longitudinal_features = features[longitudinal_idx]
            
            # 长径：横切面的长轴
            length_pixels = float(transverse_features['long_axis'])
            # 宽径：横切面的短轴  
            width_pixels = float(transverse_features['short_axis'])
            
            # 厚径：纵切面中与横切面两个轴都不匹配的那个轴
            transverse_axes = [transverse_features['long_axis'], transverse_features['short_axis']]
            longitudinal_axes = [longitudinal_features['long_axis'], longitudinal_features['short_axis']]
            
            # 计算纵切面每个轴与横切面两个轴的差异
            # 找出纵切面中与横切面轴最匹配的那个轴
            best_match_diff = float('inf')
            matched_axis_index = -1
            
            for i, long_axis in enumerate(longitudinal_axes):
                for trans_axis in transverse_axes:
                    diff = abs(long_axis - trans_axis)
                    if diff < best_match_diff:
                        best_match_diff = diff
                        matched_axis_index = i
            
            # 厚径就是纵切面中另一个没有匹配上的轴
            thickness_pixels = float(longitudinal_axes[1 - matched_axis_index])
            
            # 保存关键切面图像
            if transverse_idx < len(slice_files):
                transverse_file = slice_files[transverse_idx]
                transverse_img = cv2.imread(transverse_file, cv2.IMREAD_GRAYSCALE)
                cv2.imwrite(os.path.join(output_dir, 'transverse_slice.png'), transverse_img)
            
            if longitudinal_idx < len(slice_files):
                longitudinal_file = slice_files[longitudinal_idx]
                longitudinal_img = cv2.imread(longitudinal_file, cv2.IMREAD_GRAYSCALE)
                cv2.imwrite(os.path.join(output_dir, 'longitudinal_slice.png'), longitudinal_img)
            
        else:
            length_pixels = 0.0
            width_pixels = 0.0
            thickness_pixels = 0.0
        
        report = {
            'transverse_slice_index': int(prediction_result['transverse_index']),
            'longitudinal_slice_index': int(prediction_result['longitudinal_index']),
            'transverse_probability': float(prediction_result['transverse_probability']),
            'longitudinal_probability': float(prediction_result['longitudinal_probability']),
            'transverse_confidence': prediction_result['transverse_confidence'],
            'longitudinal_confidence': prediction_result['longitudinal_confidence'],
            # 关键指标
            'length_pixels': length_pixels,
            'width_pixels': width_pixels,
            'thickness_pixels': thickness_pixels,
            'slice_files': prediction_result['slice_files'],
            'timestamp': pd.Timestamp.now().isoformat()
        }
        
        import json
        with open(output_path, 'w', encoding='utf-8') as f:
            json.dump(report, f, indent=2, ensure_ascii=False)
        
        print(f"📄 预测报告已保存: {output_path}")

def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='肾脏切片关键切面预测')
    parser.add_argument('--input_dir', type=str, required=True, 
                       help='包含切片图像的输入目录')
    parser.add_argument('--model_path', type=str, default='slice_classifier_model.pkl',
                       help='模型文件路径 (默认: slice_classifier_model.pkl)')
    parser.add_argument('--output_dir', type=str, default='inference_results',
                       help='输出目录 (默认: inference_results)')
    parser.add_argument('--visualize', action='store_true',
                       help='是否显示可视化结果')
    
    args = parser.parse_args()
    
    # 创建推理器
    classifier = SliceClassifierInference(model_path=args.model_path)
    
    if classifier.best_transverse_model is None or classifier.best_longitudinal_model is None:
        return
    
    # 处理目录
    result = classifier.process_directory(args.input_dir)
    
    if result is None:
        return
    
    # 打印结果
    print("\n🎯 预测结果:")
    print(f"横切面索引: {result['transverse_index']}")
    print(f"纵切面索引: {result['longitudinal_index']}")
    print(f"横切面概率: {result['transverse_probability']:.3f} ({result['transverse_confidence']}置信度)")
    print(f"纵切面概率: {result['longitudinal_probability']:.3f} ({result['longitudinal_confidence']}置信度)")
    
    # 可视化
    if args.visualize:
        classifier.visualize_prediction(result, args.output_dir)
    
    # 保存报告
    os.makedirs(args.output_dir, exist_ok=True)
    report_path = os.path.join(args.output_dir, 'prediction_report.json')
    classifier.save_prediction_report(result, report_path)

if __name__ == "__main__":
    main()
    
    
# # 基本使用
# python ml_slice_classifier_inference.py --input_dir /path/to/slice/images

# # 指定模型路径和输出目录
# python ml_slice_classifier_inference.py --input_dir /path/to/slice/images \
#                                        --model_path /path/to/model.pkl \
#                                        --output_dir /path/to/results \
#                                        --visualize