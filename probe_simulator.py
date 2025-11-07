import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class UltrasoundProbe:
    def __init__(self, kidney_ellipsoid):
        """
        初始化超声探头模拟器
        
        参数:
        kidney_ellipsoid: 肾脏椭球体实例
        """
        self.kidney = kidney_ellipsoid
        self.probe_positions = []
        self.probe_angles = []
        self.transverse_idx = 0  # 初始化关键切面索引
        self.longitudinal_idx = 1  # 初始化关键切面索引
    
    def generate_probe_positions(self, num_positions=20, position_noise=0.05, angle_noise=3):
        """
        生成探头位置和角度，确保包含最大横切面和最大纵切面
        """
        radii = self.kidney.radii
        center = self.kidney.center
        
        # 清空之前的记录
        self.probe_positions = []
        self.probe_angles = []
        
        # 随机选择关键切面的索引位置
        all_indices = list(range(num_positions))
        np.random.shuffle(all_indices)
        self.transverse_idx = all_indices[0]  # 记录在类变量中
        self.longitudinal_idx = all_indices[1]  # 记录在类变量中
        
        # 预分配所有位置
        self.probe_positions = [None] * num_positions
        self.probe_angles = [None] * num_positions
        
        # 1. 生成最大横切面（带有轻微扰动）
        transverse_pos = center + np.array([0, 0, radii[2] * 1.2])
        pos_noise_transverse = (np.random.random(3) - 0.5) * position_noise * radii
        transverse_pos = transverse_pos.astype(np.float64) + pos_noise_transverse.astype(np.float64)
        
        transverse_dir = np.array([0, 0, -1], dtype=np.float64)
        dir_noise_transverse = (np.random.random(3) - 0.5) * angle_noise * np.pi / 180
        transverse_dir += dir_noise_transverse.astype(np.float64)
        transverse_dir = transverse_dir / np.linalg.norm(transverse_dir)
        
        angle_x = np.random.uniform(-angle_noise, angle_noise)
        angle_y = np.random.uniform(-angle_noise, angle_noise)
        
        # 2. 生成最大纵切面（带有轻微扰动）
        longitudinal_pos = center + np.array([0, radii[1] * 1.2, 0])
        pos_noise_longitudinal = (np.random.random(3) - 0.5) * position_noise * radii
        longitudinal_pos = longitudinal_pos.astype(np.float64) + pos_noise_longitudinal.astype(np.float64)
        
        longitudinal_dir = np.array([0, -1, 0], dtype=np.float64)
        dir_noise_longitudinal = (np.random.random(3) - 0.5) * angle_noise * np.pi / 180
        longitudinal_dir += dir_noise_longitudinal.astype(np.float64)
        longitudinal_dir = longitudinal_dir / np.linalg.norm(longitudinal_dir)
        
        angle_x_l = np.random.uniform(-angle_noise, angle_noise)
        angle_y_l = np.random.uniform(-angle_noise, angle_noise)
        
        # 将关键切面放在随机位置
        self.probe_positions[self.transverse_idx] = transverse_pos
        self.probe_angles[self.transverse_idx] = (transverse_dir, angle_x, angle_y)
        
        self.probe_positions[self.longitudinal_idx] = longitudinal_pos
        self.probe_angles[self.longitudinal_idx] = (longitudinal_dir, angle_x_l, angle_y_l)
        
        # 3. 生成剩余的随机位置 - 改进版本
        for i in range(num_positions):
            if self.probe_positions[i] is not None:
                continue  # 跳过已有关键切面位置
                
            # 在椭球体表面生成随机位置
            theta = np.random.uniform(0, 2 * np.pi)
            phi = np.random.uniform(0, np.pi)
            
            distance_factor = 1.0
            
            x = radii[0] * np.sin(phi) * np.cos(theta) * distance_factor + center[0]
            y = radii[1] * np.sin(phi) * np.sin(theta) * distance_factor + center[1]
            z = radii[2] * np.cos(phi) * distance_factor + center[2]
            
            position = np.array([x, y, z], dtype=np.float64)
            
            # 改进：生成随机方向，不一定指向中心
            # 基础方向指向中心
            base_direction = center - position
            base_direction = base_direction / np.linalg.norm(base_direction)
            
            # 添加随机偏移，使方向不完全指向中心
            random_offset = np.random.normal(0, 0.3, 3)  # 标准差0.3的随机偏移
            direction = base_direction + random_offset
            direction = direction / np.linalg.norm(direction)
            
            # 确保方向大致朝向肾脏（与位置向量的夹角小于90度）
            if np.dot(direction, base_direction) < 0:
                direction = -direction  # 如果方向背离，则反转
            
            # 生成扫描角度 - 增加范围
            angle_x = np.random.uniform(-30, 30)  # 扩大角度范围
            angle_y = np.random.uniform(-30, 30)
            
            self.probe_positions[i] = position
            self.probe_angles[i] = (direction, angle_x, angle_y)
        
        print(f"成功生成 {len(self.probe_positions)} 个探头位置")
        print(f"关键切面索引 - 横切面: {self.transverse_idx}, 纵切面: {self.longitudinal_idx}")
        
        return self.probe_positions, self.probe_angles
    
    def plot_probe_positions(self):
        """绘制探头位置"""
        fig = plt.figure(figsize=(12, 10))
        ax = fig.add_subplot(111, projection='3d')
        
        # 绘制肾脏
        ax.scatter(self.kidney.points[:, 0], self.kidney.points[:, 1], 
                  self.kidney.points[:, 2], c='lightblue', alpha=0.3, s=1)
        
        # 获取关键切面索引
        key_indices = self.get_key_slice_indices()
        transverse_idx = key_indices['transverse']
        longitudinal_idx = key_indices['longitudinal']
        
        # 绘制探头位置和方向
        for i, (position, (direction, angle_x, angle_y)) in enumerate(zip(self.probe_positions, self.probe_angles)):
            if i == transverse_idx:
                color = 'red'  # 最大横切面用红色
                marker = 'o'
                size = 80
            elif i == longitudinal_idx:
                color = 'blue'  # 最大纵切面用蓝色
                marker = 's'  
                size = 80
            else:
                color = 'green'  # 其他位置用绿色
                marker = '^'
                size = 50
            
            ax.scatter(position[0], position[1], position[2], c=color, s=size, marker=marker)
            
            # 绘制方向箭头
            arrow_length = 0.5
            ax.quiver(position[0], position[1], position[2],
                     direction[0], direction[1], direction[2],
                     length=arrow_length, color=color, arrow_length_ratio=0.1)
            
            label = f'P{i+1}'
            if i == transverse_idx:
                label += '(horizontal)'
            elif i == longitudinal_idx:
                label += '(vertical)'
                
            ax.text(position[0], position[1], position[2], label, fontsize=10)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title('Ultrasound Probe Positions (red=horizontal, blue=vertical, green=random)')
        
        plt.show()
    
    def get_key_slice_indices(self):
        """获取关键切面的索引"""
        return {
            'transverse': self.transverse_idx,    # 返回记录的横切面索引
            'longitudinal': self.longitudinal_idx   # 返回记录的纵切面索引
        }