import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from kidney_simulator import KidneyEllipsoid
from probe_simulator import UltrasoundProbe
from slice_generator import SliceGenerator
from volume_estimator import VolumeEstimator

def run_single_simulation(simulation_id, radii=(1.5, 1.0, 0.8), num_probe_positions=25):
    """运行单次模拟并返回特征和标签"""
    print(f"\n=== 模拟 #{simulation_id} ===")
    
    # 创建肾脏椭球体
    kidney = KidneyEllipsoid(center=(0, 0, 0), radii=radii, resolution=100)
    
    print(f"肾脏体积: {kidney.volume:.6f} 立方单位")
    
    # 创建探头模拟器
    probe_simulator = UltrasoundProbe(kidney)
    
    # 生成探头位置
    positions, angles = probe_simulator.generate_probe_positions(num_probe_positions)
    
    # 创建切片生成器
    slice_generator = SliceGenerator(kidney, probe_simulator)
    
    # 生成所有切片
    slices = slice_generator.generate_all_slices('output')
    
    print(f"生成了 {len(slices)} 个有效切片")
    
    return kidney, slices

def extract_features_and_labels(kidney, simulation_id=0):
    """提取50维特征和对应的体积标签"""
    print(f"\n=== 模拟 #{simulation_id} 特征提取 ===")
    
    # 创建体积估算器
    estimator = VolumeEstimator('output')
    
    # 提取50维特征
    features_50d = estimator.get_50d_features()
    
    # 真实体积作为标签
    true_volume = kidney.volume
    
    print(f"提取了 {len(features_50d)} 维特征")
    print(f"特征范围: [{features_50d.min():.1f}, {features_50d.max():.1f}]")
    print(f"非零特征数量: {np.sum(features_50d > 0)}")
    
    return features_50d, true_volume

def generate_ml_dataset(num_simulations=100, output_file='kidney_volume_dataset.csv'):
    """生成机器学习数据集"""
    print("=== 开始生成机器学习数据集 ===")
    
    # 存储所有数据
    all_features = []
    all_volumes = []
    all_radii = []
    
    for i in range(num_simulations):
        # 生成随机肾脏尺寸（±20%变化）
        base_radii = np.array([1.5, 1.0, 0.8])
        random_variation = 1.0 + (np.random.random(3) - 0.5) * 0.4  # ±20%
        current_radii = base_radii * random_variation
        
        # 运行单次模拟
        kidney, slices = run_single_simulation(
            simulation_id=i, 
            radii=current_radii, 
            num_probe_positions=25
        )
        
        # 提取特征和标签
        features, volume = extract_features_and_labels(kidney, simulation_id=i)
        
        all_features.append(features)
        all_volumes.append(volume)
        all_radii.append(current_radii)
        
        print(f"完成模拟 #{i+1}/{num_simulations}")
    
    # 转换为numpy数组
    X = np.array(all_features)  # 形状: (num_simulations, 50)
    y = np.array(all_volumes)   # 形状: (num_simulations,)
    radii = np.array(all_radii) # 形状: (num_simulations, 3)
    
    # 保存数据集
    save_ml_dataset(X, y, radii, output_file)
    
    # 分析数据集
    analyze_dataset(X, y)
    
    return X, y, radii

def save_ml_dataset(X, y, radii, output_file):
    """保存机器学习数据集到CSV文件"""
    # 创建DataFrame
    data_dict = {'true_volume': y}
    
    # 添加50维特征
    for i in range(25):
        data_dict[f'slice_{i:02d}_long_axis'] = X[:, i*2]
        data_dict[f'slice_{i:02d}_short_axis'] = X[:, i*2 + 1]
    
    # 添加真实轴长
    data_dict['true_axis_x'] = radii[:, 0]
    data_dict['true_axis_y'] = radii[:, 1]
    data_dict['true_axis_z'] = radii[:, 2]
    
    df = pd.DataFrame(data_dict)
    df.to_csv(output_file, index=False)
    
    print(f"\n数据集已保存到: {output_file}")
    print(f"数据集大小: {len(df)} 个样本")
    print(f"特征维度: {X.shape[1]} 维")
    print(f"体积范围: [{y.min():.3f}, {y.max():.3f}]")

def analyze_dataset(X, y):
    """分析生成的数据集"""
    print(f"\n=== 数据集分析 ===")
    print(f"样本数量: {X.shape[0]}")
    print(f"特征维度: {X.shape[1]}")
    print(f"目标变量范围: {y.min():.3f} - {y.max():.3f}")
    print(f"目标变量均值: {y.mean():.3f} ± {y.std():.3f}")
    
    # 计算特征统计
    non_zero_features = np.sum(X > 0, axis=0)
    print(f"平均非零特征数: {np.mean(non_zero_features):.1f}")
    print(f"特征值范围: [{X.min():.1f}, {X.max():.1f}]")
    
    # 绘制目标变量分布
    plt.figure(figsize=(10, 4))
    
    plt.subplot(121)
    plt.hist(y, bins=20, alpha=0.7, color='blue', edgecolor='black')
    plt.xlabel('肾脏体积')
    plt.ylabel('频次')
    plt.title('目标变量分布')
    plt.grid(True, alpha=0.3)
    
    plt.subplot(122)
    # 绘制特征非零数量分布
    non_zero_counts = np.sum(X > 0, axis=1)
    plt.hist(non_zero_counts, bins=20, alpha=0.7, color='green', edgecolor='black')
    plt.xlabel('非零特征数量')
    plt.ylabel('频次')
    plt.title('非零特征分布')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('dataset_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def split_train_test(X, y, test_size=0.2, random_state=42):
    """分割训练集和测试集"""
    from sklearn.model_selection import train_test_split
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, shuffle=True
    )
    
    print(f"\n=== 数据集分割 ===")
    print(f"训练集: {X_train.shape[0]} 个样本")
    print(f"测试集: {X_test.shape[0]} 个样本")
    
    return X_train, X_test, y_train, y_test

def main():
    """主函数"""
    np.random.seed(42)
    
    print("肾脏体积机器学习数据集生成系统")
    print("1. 生成小型数据集 (50个样本)")
    print("2. 生成中型数据集 (200个样本)") 
    print("3. 生成大型数据集 (500个样本)")
    print("4. 自定义数据集大小")
    
    choice = input("请选择模式 (1-4): ").strip()
    
    if choice == "1":
        num_samples = 50
    elif choice == "2":
        num_samples = 200
    elif choice == "3":
        num_samples = 500
    elif choice == "4":
        num_samples = int(input("请输入样本数量: "))
    else:
        print("无效选择，使用默认50个样本")
        num_samples = 50
    
    # 生成数据集
    X, y, radii = generate_ml_dataset(num_simulations=num_samples)
    
    # 分割训练测试集
    X_train, X_test, y_train, y_test = split_train_test(X, y)
    
    # 保存分割后的数据集
    np.save('X_train.npy', X_train)
    np.save('X_test.npy', X_test) 
    np.save('y_train.npy', y_train)
    np.save('y_test.npy', y_test)
    
    print(f"\n数据集生成完成!")
    print(f"训练集已保存: X_train.npy, y_train.npy")
    print(f"测试集已保存: X_test.npy, y_test.npy")

if __name__ == "__main__":
    main()