import numpy as np
from scipy.spatial import ConvexHull
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

class KidneyEllipsoid:
    def __init__(self, center=(0, 0, 0), radii=(1.0, 0.6, 0.4), resolution=100):
        """
        初始化肾脏椭球体
        
        参数:
        center: 椭球体中心坐标 (x, y, z)
        radii: 椭球体三个轴的半径 (a, b, c)，设置为扁平的形状
        resolution: 生成点的分辨率
        """
        self.center = np.array(center)
        self.radii = np.array(radii)  # 设置扁平的椭球体
        self.resolution = resolution
        self.points = self.generate_points()
        self.volume = self.calculate_volume()
    
    def calculate_volume(self):
        """计算椭球体体积"""
        return (4/3) * np.pi * self.radii[0] * self.radii[1] * self.radii[2]
    
    def generate_points(self):
        """生成带有明显褶皱凹陷的肾脏椭球体表面点"""
        u = np.linspace(0, 2 * np.pi, self.resolution)
        v = np.linspace(0, np.pi, self.resolution)
        
        u, v = np.meshgrid(u, v)
        
        # 基础椭球体坐标
        x_base = self.radii[0] * np.cos(u) * np.sin(v)
        y_base = self.radii[1] * np.sin(u) * np.sin(v)
        z_base = self.radii[2] * np.cos(v)
        
        # 增强褶皱和凹陷效果
        noise_scale = 0.3  # 增加褶皱强度
        
        # 主要褶皱（低频）- 增强幅度
        primary_wrinkle = (np.sin(2*u) * np.sin(3*v) * 0.15 + 
                        np.sin(4*u) * np.cos(2*v) * 0.12)
        
        # 次要褶皱（高频）- 增强幅度
        secondary_wrinkle = (np.sin(7*u) * np.sin(5*v) * 0.08 +
                            np.cos(9*u) * np.cos(6*v) * 0.06)
        
        # 随机凹陷 - 增强幅度和复杂度
        random_indent = (np.sin(11*u + 2.0) * np.cos(8*v - 1.2) * 0.05 +
                        np.cos(14*u - 3.0) * np.sin(10*v + 2.5) * 0.04 +
                        np.sin(6*u + 1.5) * np.cos(4*v - 0.8) * 0.03)
        
        # 组合所有褶皱效果
        total_noise = (primary_wrinkle + secondary_wrinkle + random_indent) * noise_scale
        
        # 应用褶皱到半径
        radius_factor = 1 + total_noise
        
        # 生成最终坐标
        x = x_base * radius_factor + self.center[0]
        y = y_base * radius_factor + self.center[1]
        z = z_base * radius_factor + self.center[2]
        
        return np.stack([x.flatten(), y.flatten(), z.flatten()], axis=1)
    
    def plot_ellipsoid(self):
        """绘制椭球体"""
        fig = plt.figure(figsize=(10, 8))
        ax = fig.add_subplot(111, projection='3d')
        
        ax.scatter(self.points[:, 0], self.points[:, 1], self.points[:, 2], 
                  c='lightblue', alpha=0.6, s=1)
        
        ax.set_xlabel('X')
        ax.set_ylabel('Y')
        ax.set_zlabel('Z')
        ax.set_title(f'Kidney Ellipsoid Model (Volume: {self.volume:.3f} cubic units)')
        
        # 设置等比例坐标轴
        max_radius = max(self.radii)
        ax.set_xlim([self.center[0] - max_radius, self.center[0] + max_radius])
        ax.set_ylim([self.center[1] - max_radius, self.center[1] + max_radius])
        ax.set_zlim([self.center[2] - max_radius, self.center[2] + max_radius])
        
        plt.show()
    
    def get_volume_data(self, grid_size=100):
        """生成带有明显褶皱凹陷的体积数据"""
        # 创建网格
        x = np.linspace(self.center[0] - self.radii[0]*1.3, self.center[0] + self.radii[0]*1.3, grid_size)
        y = np.linspace(self.center[1] - self.radii[1]*1.3, self.center[1] + self.radii[1]*1.3, grid_size)
        z = np.linspace(self.center[2] - self.radii[2]*1.3, self.center[2] + self.radii[2]*1.3, grid_size)
        
        X, Y, Z = np.meshgrid(x, y, z, indexing='ij')
        
        # 归一化坐标到椭球体空间
        X_norm = (X - self.center[0]) / self.radii[0]
        Y_norm = (Y - self.center[1]) / self.radii[1]
        Z_norm = (Z - self.center[2]) / self.radii[2]
        
        # 计算基础椭球体距离
        base_distance = X_norm**2 + Y_norm**2 + Z_norm**2
        
        # 添加明显褶皱效果到距离场
        u = np.arctan2(Y_norm, X_norm)  # 方位角
        v = np.arccos(Z_norm / np.sqrt(X_norm**2 + Y_norm**2 + Z_norm**2 + 1e-8))  # 极角
        
        # 增强褶皱函数
        primary_wrinkle = (np.sin(2*u) * np.sin(3*v) * 0.15 + 
                        np.sin(4*u) * np.cos(2*v) * 0.12)
        secondary_wrinkle = (np.sin(7*u) * np.sin(5*v) * 0.08 +
                            np.cos(9*u) * np.cos(6*v) * 0.06)
        random_indent = (np.sin(11*u + 2.0) * np.cos(8*v - 1.2) * 0.05 +
                        np.cos(14*u - 3.0) * np.sin(10*v + 2.5) * 0.04 +
                        np.sin(6*u + 1.5) * np.cos(4*v - 0.8) * 0.03)
        
        noise_scale = 0.3
        surface_noise = (primary_wrinkle + secondary_wrinkle + random_indent) * noise_scale
        
        # 调整距离场以包含明显褶皱
        adjusted_distance = base_distance - surface_noise * 0.5
        
        # 创建体积数据
        volume = np.zeros_like(adjusted_distance)
        volume[adjusted_distance <= 1] = 1
        
        return volume, (x, y, z)