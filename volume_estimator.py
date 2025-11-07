# volume_estimator.py
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
import os
import cv2
class VolumeEstimator:
    def __init__(self, output_dir='output'):
        self.output_dir = output_dir
        self.slices = []
        self.slice_files = []
        
    def load_slices(self):
        """从output目录加载所有切片"""
        self.slice_files = [f for f in os.listdir(self.output_dir) if f.endswith('.npy')]
        self.slice_files.sort()
        
        self.slices = []
        for file in self.slice_files:
            slice_data = np.load(os.path.join(self.output_dir, file))
            self.slices.append(slice_data)
        
        print(f"加载了 {len(self.slices)} 个切片")
        return self.slices
    
    def identify_key_slices(self):
        """识别最大横切面和纵切面"""
        if not self.slices:
            self.load_slices()
        
        slice_areas = []
        slice_properties = []
        
        for i, slice_img in enumerate(self.slices):
            # 二值化
            binary_slice = (slice_img > 0).astype(np.uint8)
            area = np.sum(binary_slice)
            
            if area > 0:  # 只处理非空切片
                # 计算形状属性
                contours, _ = cv2.findContours(binary_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)
                    
                    # 计算最小外接矩形
                    rect = cv2.minAreaRect(largest_contour)
                    width, height = rect[1]
                    aspect_ratio = max(width, height) / (min(width, height) + 1e-8)
                    
                    # 计算椭圆拟合
                    if len(largest_contour) >= 5:
                        ellipse = cv2.fitEllipse(largest_contour)
                        ellipse_width, ellipse_height = ellipse[1]
                        ellipse_aspect_ratio = max(ellipse_width, ellipse_height) / (min(ellipse_width, ellipse_height) + 1e-8)
                    else:
                        ellipse_aspect_ratio = aspect_ratio
                    
                    slice_properties.append({
                        'index': i,
                        'area': area,
                        'aspect_ratio': aspect_ratio,
                        'ellipse_aspect_ratio': ellipse_aspect_ratio,
                        'width': width,
                        'height': height,
                        'contour': largest_contour
                    })
                    slice_areas.append(area)
        
        # 识别最大横切面（面积最大，接近圆形）
        transverse_candidates = []
        longitudinal_candidates = []
        
        for prop in slice_properties:
            # 横切面：面积大，接近圆形（纵横比接近1）
            transverse_score = prop['area'] * (1 / (1 + abs(prop['ellipse_aspect_ratio'] - 1)))
            transverse_candidates.append((prop['index'], transverse_score))
            
            # 纵切面：面积大，椭圆形（纵横比明显大于1）
            longitudinal_score = prop['area'] * prop['ellipse_aspect_ratio']
            longitudinal_candidates.append((prop['index'], longitudinal_score))
        
        # 选择最佳候选
        transverse_candidates.sort(key=lambda x: x[1], reverse=True)
        longitudinal_candidates.sort(key=lambda x: x[1], reverse=True)
        
        transverse_idx = transverse_candidates[0][0] if transverse_candidates else 0
        longitudinal_idx = longitudinal_candidates[0][0] if longitudinal_candidates else 1
        
        # 获取对应的属性
        transverse_prop = next((p for p in slice_properties if p['index'] == transverse_idx), None)
        longitudinal_prop = next((p for p in slice_properties if p['index'] == longitudinal_idx), None)
        
        print(f"Result:")
        print(f"Max Horizontal: Slice {transverse_idx}, Area: {transverse_prop['area'] if transverse_prop else 0:.1f}")
        print(f"Max Vertical: Slice {longitudinal_idx}, Area: {longitudinal_prop['area'] if longitudinal_prop else 0:.1f}")
        
        return transverse_prop, longitudinal_prop
    
    def estimate_axes_lengths(self, transverse_prop, longitudinal_prop, pixel_size=0.01):
        """从关键切面估算三个轴的长度"""
        if not transverse_prop or not longitudinal_prop:
            print("无法获取关键切面信息")
            return None
        
        # 从横切面获取长轴和短轴（X和Y轴）
        # 假设横切面显示XY平面
        transverse_axes = sorted([transverse_prop['width'], transverse_prop['height']], reverse=True)
        axis_x = transverse_axes[0] * pixel_size  # 长轴
        axis_y = transverse_axes[1] * pixel_size  # 短轴
        
        # 从纵切面获取Z轴长度
        # 假设纵切面显示XZ平面，其中高度对应Z轴
        longitudinal_height = longitudinal_prop['height'] * pixel_size
        
        print(f"\n估算的轴长度:")
        print(f"X轴 (长轴): {axis_x:.3f}")
        print(f"Y轴 (短轴): {axis_y:.3f}") 
        print(f"Z轴 (厚度): {longitudinal_height:.3f}")
        
        return axis_x, axis_y, longitudinal_height
    
    def calculate_estimated_volume(self, axis_x, axis_y, axis_z):
        """计算估算体积（椭球体公式）"""
        estimated_volume = (4/3) * np.pi * axis_x * axis_y * axis_z
        return estimated_volume
    
    def compare_with_true_volume(self, true_volume, estimated_volume):
        """比较估算体积与真实体积"""
        error = abs(estimated_volume - true_volume)
        relative_error = (error / true_volume) * 100
        
        print(f"\n体积比较:")
        print(f"真实体积: {true_volume:.6f}")
        print(f"估算体积: {estimated_volume:.6f}")
        print(f"绝对误差: {error:.6f}")
        print(f"相对误差: {relative_error:.2f}%")
        
        return error, relative_error
    
    def visualize_key_slices(self, transverse_prop, longitudinal_prop):
        """可视化关键切面"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
        
        # 横切面
        if transverse_prop:
            transverse_slice = self.slices[transverse_prop['index']]
            ax1.imshow(transverse_slice, cmap='gray')
            ax1.set_title(f'Max Horizontal (Slice {transverse_prop["index"]})\n'
                         f'Area: {transverse_prop["area"]:.0f}, '
                         f'Long Axis: {transverse_prop["width"]:.1f}, Short Axis: {transverse_prop["height"]:.1f}')
            ax1.axis('off')
        
        # 纵切面
        if longitudinal_prop:
            longitudinal_slice = self.slices[longitudinal_prop['index']]
            ax2.imshow(longitudinal_slice, cmap='gray')
            ax2.set_title(f'Max Vertical (Slice {longitudinal_prop["index"]})\n'
                         f'Area: {longitudinal_prop["area"]:.0f}, '
                         f'Long Axis: {longitudinal_prop["width"]:.1f}, Short Axis: {longitudinal_prop["height"]:.1f}')
            ax2.axis('off')
        
        plt.tight_layout()
        plt.savefig('output/key_slices_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def run_volume_estimation(self, true_volume, pixel_size=0.01):
        """运行完整的体积估算流程"""
        print("=== 肾脏体积估算分析 ===")
        
        # 加载切片
        self.load_slices()
        
        # 识别关键切面
        transverse_prop, longitudinal_prop = self.identify_key_slices()
        
        if not transverse_prop or not longitudinal_prop:
            print("无法识别关键切面")
            return None
        
        # 可视化关键切面
        # self.visualize_key_slices(transverse_prop, longitudinal_prop)
        
        # 估算轴长度
        axis_x, axis_y, axis_z = self.estimate_axes_lengths(transverse_prop, longitudinal_prop, pixel_size)
        
        # 计算估算体积
        estimated_volume = self.calculate_estimated_volume(axis_x, axis_y, axis_z)
        
        # 与真实体积比较
        error, relative_error = self.compare_with_true_volume(true_volume, estimated_volume)
        
        return {
            'estimated_axes': (axis_x, axis_y, axis_z),
            'estimated_volume': estimated_volume,
            'true_volume': true_volume,
            'absolute_error': error,
            'relative_error': relative_error,
            'transverse_slice_index': transverse_prop['index'],
            'longitudinal_slice_index': longitudinal_prop['index']
        }
    def extract_all_slices_features(self):
        """提取所有切片的特征（长轴和短轴）"""
        if not self.slices:
            self.load_slices()
        
        slice_features = []
        
        for i, slice_img in enumerate(self.slices):
            binary_slice = (slice_img > 0).astype(np.uint8)
            area = np.sum(binary_slice)
            
            if area > 0:
                contours, _ = cv2.findContours(binary_slice, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    largest_contour = max(contours, key=cv2.contourArea)
                    
                    # 计算外接矩形获取轴长
                    x, y, w, h = cv2.boundingRect(largest_contour)
                    
                    # 长轴和短轴
                    long_axis = max(w, h)
                    short_axis = min(w, h)
                    
                    slice_features.append({
                        'slice_index': i,
                        'long_axis': long_axis,
                        'short_axis': short_axis,
                        'area': area
                    })
                else:
                    slice_features.append({
                        'slice_index': i,
                        'long_axis': 0,
                        'short_axis': 0,
                        'area': 0
                    })
            else:
                slice_features.append({
                    'slice_index': i,
                    'long_axis': 0,
                    'short_axis': 0,
                    'area': 0
                })
        
        return slice_features
    
    def get_50d_features(self):
        """获取50维特征向量（25个切片 × 2个轴）"""
        slice_features = self.extract_all_slices_features()
        
        # 确保有25个切片
        if len(slice_features) < 25:
            # 用0填充缺失的切片
            for i in range(len(slice_features), 25):
                slice_features.append({
                    'slice_index': i,
                    'long_axis': 0,
                    'short_axis': 0,
                    'area': 0
                })
        
        # 按切片索引排序
        slice_features.sort(key=lambda x: x['slice_index'])
        
        # 构建50维特征向量
        features_50d = []
        for feature in slice_features[:25]:  # 只取前25个切片
            features_50d.append(feature['long_axis'])
            features_50d.append(feature['short_axis'])
        
        return np.array(features_50d)