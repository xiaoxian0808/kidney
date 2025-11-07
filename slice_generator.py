import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.spatial import ConvexHull
import cv2
import os

class SliceGenerator:
    def __init__(self, kidney_ellipsoid, probe_simulator):
        """
        初始化切片生成器
        
        参数:
        kidney_ellipsoid: 肾脏椭球体实例
        probe_simulator: 探头模拟器实例
        """
        self.kidney = kidney_ellipsoid
        self.probe_simulator = probe_simulator
        self.slices = []
    
    def apply_convex_hull(self, binary_image):
        """应用凸包算法消除锯齿"""
        # 找到轮廓
        contours, _ = cv2.findContours(binary_image.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return binary_image
        
        # 找到最大的轮廓
        largest_contour = max(contours, key=cv2.contourArea)
        
        # 创建凸包
        hull = cv2.convexHull(largest_contour)
        
        # 创建新的平滑图像
        smoothed_image = np.zeros_like(binary_image)
        cv2.fillConvexPoly(smoothed_image, hull, 1)
        
        return smoothed_image
    
    def generate_slice(self, probe_position, probe_direction, angle_x=0, angle_y=0, slice_size=256):
        """
        生成单个切片
        
        参数:
        probe_position: 探头位置
        probe_direction: 探头方向
        angle_x, angle_y: 扫描角度
        slice_size: 切片图像大小
        """
        # 获取体积数据
        volume, grid_coords = self.kidney.get_volume_data(grid_size=100)  # 降低分辨率提高速度
        
        # 计算旋转矩阵
        R = self._calculate_rotation_matrix(probe_direction, angle_x, angle_y)
        
        # 创建切片平面
        slice_plane = self._create_slice_plane(volume, grid_coords, probe_position, R, slice_size)
        
        # 应用凸包平滑
        binary_slice = (slice_plane > 0).astype(np.uint8)
        smoothed_binary = self.apply_convex_hull(binary_slice)
        
        # 保持原始强度值但应用平滑的形状
        smoothed_slice = slice_plane * smoothed_binary
        
        return smoothed_slice
    
    def _calculate_rotation_matrix(self, direction, angle_x, angle_y):
        """计算旋转矩阵 - 简化版本"""
        # 将方向向量归一化
        direction = direction / np.linalg.norm(direction)
        
        # 基础方向（Z轴负方向，因为探头指向中心）
        base_direction = np.array([0, 0, -1])
        
        # 如果方向与基础方向相同，直接返回单位矩阵
        if np.allclose(direction, base_direction):
            return np.eye(3)
        
        # 计算旋转轴（叉积）
        rot_axis = np.cross(base_direction, direction)
        rot_axis = rot_axis / np.linalg.norm(rot_axis)
        
        # 计算旋转角度
        rot_angle = np.arccos(np.dot(base_direction, direction))
        
        # 使用罗德里格斯公式计算旋转矩阵
        K = np.array([[0, -rot_axis[2], rot_axis[1]],
                     [rot_axis[2], 0, -rot_axis[0]],
                     [-rot_axis[1], rot_axis[0], 0]])
        
        R_dir = np.eye(3) + np.sin(rot_angle) * K + (1 - np.cos(rot_angle)) * np.dot(K, K)
        
        # 添加额外的角度旋转（简化处理）
        if angle_x != 0 or angle_y != 0:
            angle_x_rad = np.radians(angle_x)
            angle_y_rad = np.radians(angle_y)
            
            Rx = np.array([[1, 0, 0],
                          [0, np.cos(angle_x_rad), -np.sin(angle_x_rad)],
                          [0, np.sin(angle_x_rad), np.cos(angle_x_rad)]])
            
            Ry = np.array([[np.cos(angle_y_rad), 0, np.sin(angle_y_rad)],
                          [0, 1, 0],
                          [-np.sin(angle_y_rad), 0, np.cos(angle_y_rad)]])
            
            R_dir = np.dot(Ry, np.dot(Rx, R_dir))
        
        return R_dir
    
    def _create_slice_plane(self, volume, grid_coords, probe_position, R, slice_size):
        """创建切片平面 - 改进版本"""
        x_coords, y_coords, z_coords = grid_coords
        
        # 扩大切片范围以适应肾脏大小
        kidney_radius = max(self.kidney.radii)
        slice_range = kidney_radius * 1.5  # 减小范围，确保切片在肾脏内部
        
        # 创建切片网格
        u = np.linspace(-slice_range, slice_range, slice_size)
        v = np.linspace(-slice_range, slice_range, slice_size)
        U, V = np.meshgrid(u, v)
        
        # 切片平面上的点（在探头坐标系中）
        slice_points = np.column_stack([U.flatten(), V.flatten(), np.zeros(slice_size * slice_size)])
        
        # 旋转到世界坐标系
        slice_points_world = np.dot(slice_points, R.T) + probe_position
        
        # 初始化切片图像
        slice_image = np.zeros((slice_size, slice_size))
        
        # 获取网格坐标范围
        x_min, x_max = x_coords[0], x_coords[-1]
        y_min, y_max = y_coords[0], y_coords[-1]
        z_min, z_max = z_coords[0], z_coords[-1]
        
        # 对每个切片点进行插值
        for i, point in enumerate(slice_points_world):
            # 检查点是否在体积数据范围内
            if (x_min <= point[0] <= x_max and 
                y_min <= point[1] <= y_max and 
                z_min <= point[2] <= z_max):
                
                # 找到最近的网格点（简化插值）
                x_idx = np.argmin(np.abs(x_coords - point[0]))
                y_idx = np.argmin(np.abs(y_coords - point[1]))
                z_idx = np.argmin(np.abs(z_coords - point[2]))
                
                # 安全检查
                if (0 <= x_idx < len(x_coords) and 
                    0 <= y_idx < len(y_coords) and 
                    0 <= z_idx < len(z_coords)):
                    
                    slice_image.flat[i] = volume[x_idx, y_idx, z_idx]
        
        return slice_image
    
    def generate_all_slices(self, output_dir='output'):
        """生成所有切片并保存"""
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
        
        self.slices = []
        
        # 获取关键切面索引
        key_indices = self.probe_simulator.get_key_slice_indices()
        
        for i, (position, (direction, angle_x, angle_y)) in enumerate(zip(
            self.probe_simulator.probe_positions, self.probe_simulator.probe_angles)):
            
            print(f"生成切片 {i+1}/{len(self.probe_simulator.probe_positions)}")
            
            # 对于关键切面，调整探头位置使其更接近肾脏
            if i == key_indices['transverse']:
                print("生成最大横切面...")
                # 横切面：在Z轴方向，但更接近肾脏表面
                adjusted_position = self.kidney.center + np.array([0, 0, self.kidney.radii[2] * 0.1])
                direction = np.array([0, 0, -1])
            elif i == key_indices['longitudinal']:
                print("生成最大纵切面...")
                # 纵切面：在Y轴方向，但更接近肾脏表面
                adjusted_position = self.kidney.center + np.array([0, self.kidney.radii[1] * 0.1, 0])
                direction = np.array([0, -1, 0])
            else:
                adjusted_position = position
            
            print(f"位置: {adjusted_position}, 方向: {direction}")
            
            slice_img = self.generate_slice(adjusted_position, direction, angle_x, angle_y)
            
            # 检查切片是否有效（非全黑）
            if np.sum(slice_img) > 0:
                self.slices.append(slice_img)
                self._save_slice(slice_img, i, output_dir)
                print(f"切片 {i+1} 有效，面积: {np.sum(slice_img > 0)} 像素")
            else:
                print(f"警告: 切片 {i+1} 全黑，跳过保存")
        
        print(f"成功生成 {len(self.slices)} 个有效切片")
        return self.slices
    
    def _save_slice(self, slice_img, index, output_dir):
        """保存切片图像"""
        # 归一化图像以便显示
        if np.max(slice_img) > 0:
            slice_img_normalized = slice_img / np.max(slice_img)
        else:
            slice_img_normalized = slice_img
        
        # 保存原始切片（黑白）
        plt.imsave(f'{output_dir}/slice_{index:02d}.png', slice_img_normalized, cmap='gray')
        
        # 保存为numpy数组
        np.save(f'{output_dir}/slice_{index:02d}.npy', slice_img)
    
    def plot_slices(self, num_cols=5):
        """绘制所有切片"""
        if len(self.slices) == 0:
            print("没有有效切片可显示")
            return
            
        num_slices = len(self.slices)
        num_cols = min(num_cols, num_slices)
        num_rows = (num_slices + num_cols - 1) // num_cols
        
        fig, axes = plt.subplots(num_rows, num_cols, figsize=(num_cols * 3, num_rows * 3))
        
        if num_rows == 1:
            axes = axes.reshape(1, -1)
        
        for i in range(num_slices):
            row = i // num_cols
            col = i % num_cols
            
            # 显示原始切片
            if np.max(self.slices[i]) > 0:
                img_to_show = self.slices[i] / np.max(self.slices[i])
            else:
                img_to_show = self.slices[i]
                
            axes[row, col].imshow(img_to_show, cmap='gray')
            axes[row, col].set_title(f'Slice {i+1}\nArea: {np.sum(self.slices[i] > 0)}')
            axes[row, col].axis('off')
        
        # 隐藏多余的子图
        for i in range(num_slices, num_rows * num_cols):
            row = i // num_cols
            col = i % num_cols
            axes[row, col].axis('off')
        
        plt.tight_layout()
        plt.savefig('output/all_slices.png', dpi=300, bbox_inches='tight')
        plt.show()
    
    def debug_slice_generation(self, slice_index=0):
        """调试切片生成过程"""
        if slice_index >= len(self.probe_simulator.probe_positions):
            print("切片索引超出范围")
            return
            
        position, (direction, angle_x, angle_y) = (
            self.probe_simulator.probe_positions[slice_index],
            self.probe_simulator.probe_angles[slice_index]
        )
        
        print(f"=== 调试切片 {slice_index} ===")
        print(f"探头位置: {position}")
        print(f"探头方向: {direction}")
        print(f"旋转角度: X={angle_x}, Y={angle_y}")
        
        # 获取体积数据
        volume, grid_coords = self.kidney.get_volume_data(grid_size=50)  # 低分辨率用于调试
        print(f"体积数据形状: {volume.shape}")
        print(f"体积数据非零点数: {np.sum(volume > 0)}")
        
        # 计算旋转矩阵
        R = self._calculate_rotation_matrix(direction, angle_x, angle_y)
        print(f"旋转矩阵:\n{R}")