import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from kidney_simulator import KidneyEllipsoid
from probe_simulator import UltrasoundProbe
from slice_generator import SliceGenerator
from volume_estimator import VolumeEstimator

def run_single_simulation(simulation_id, radii=(1.5, 1.0, 0.8), num_probe_positions=30):
    """运行单次模拟"""
    print(f"\n=== 模拟 #{simulation_id} ===")
    
    # 创建肾脏椭球体（可以添加随机变化）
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

def estimate_volume_from_slices(kidney: KidneyEllipsoid, simulation_id=0):
    """从切片估算体积并与真实值比较"""
    print(f"\n=== 模拟 #{simulation_id} 体积估算分析 ===")
    
    # 创建体积估算器
    estimator = VolumeEstimator('output')
    
    # 运行体积估算
    true_volume = kidney.volume
    
    results = estimator.run_volume_estimation(true_volume, pixel_size=0.01)
    
    if results:
        print(f"\n分析完成!")
        print(f"使用的关键切片: 横切面-{results['transverse_slice_index']}, 纵切面-{results['longitudinal_slice_index']}")
        
        # 返回结果
        return {
            'simulation_id': simulation_id,
            'true_volume': true_volume,
            'estimated_volume': results['estimated_volume'],
            'absolute_error': results['absolute_error'],
            'relative_error': results['relative_error'],
            'estimated_axes': results['estimated_axes'],
            'true_axes': kidney.radii,
            'transverse_slice_index': results['transverse_slice_index'],
            'longitudinal_slice_index': results['longitudinal_slice_index']
        }
    else:
        print("体积估算失败")
        return None

def run_multiple_simulations(num_simulations=10, output_file='volume_comparison_results.csv'):
    """运行多次模拟并保存结果"""
    print("=== 开始多次模拟体积估算 ===")
    
    all_results = []
    
    for i in range(num_simulations):
        # 可以设置不同的肾脏大小来测试
        base_radii = np.array([1.5, 1.0, 0.8])
        
        # 添加随机变化 (±10%)
        random_variation = 1.0 + (np.random.random(3) - 0.5) * 0.2
        current_radii = base_radii * random_variation
        
        # 运行单次模拟
        kidney, slices = run_single_simulation(
            simulation_id=i, 
            radii=current_radii, 
            num_probe_positions=25
        )
        
        # 体积估算
        result = estimate_volume_from_slices(kidney, simulation_id=i)
        
        if result:
            all_results.append(result)
        
        print(f"完成模拟 #{i+1}/{num_simulations}")
    
    # 保存结果到文件
    save_results_to_file(all_results, output_file)
    
    # 分析结果
    analyze_results(all_results)
    
    return all_results

def save_results_to_file(results, output_file):
    """保存结果到CSV文件"""
    if not results:
        print("没有结果可保存")
        return
    
    # 准备数据
    data = []
    for result in results:
        row = {
            'simulation_id': result['simulation_id'],
            'true_volume': result['true_volume'],
            'estimated_volume': result['estimated_volume'],
            # 'absolute_error': result['absolute_error'],
            'relative_error_percent': result['relative_error'],
            # 'true_axis_x': result['true_axes'][0],
            # 'true_axis_y': result['true_axes'][1],
            # 'true_axis_z': result['true_axes'][2],
            # 'estimated_axis_x': result['estimated_axes'][0],
            # 'estimated_axis_y': result['estimated_axes'][1],
            # 'estimated_axis_z': result['estimated_axes'][2],
            # 'transverse_slice_index': result['transverse_slice_index'],
            # 'longitudinal_slice_index': result['longitudinal_slice_index']
        }
        data.append(row)
    
    # 创建DataFrame并保存
    df = pd.DataFrame(data)
    df.to_csv(output_file, index=False)
    
    print(f"\n结果已保存到: {output_file}")
    print(f"总共保存了 {len(results)} 次模拟的结果")

def analyze_results(results):
    """分析多次模拟的结果"""
    if not results:
        print("没有结果可分析")
        return
    
    true_volumes = [r['true_volume'] for r in results]
    estimated_volumes = [r['estimated_volume'] for r in results]
    relative_errors = [r['relative_error'] for r in results]
    
    print(f"\n=== 多次模拟结果分析 ===")
    print(f"模拟次数: {len(results)}")
    print(f"平均相对误差: {np.mean(relative_errors):.2f}%")
    print(f"相对误差标准差: {np.std(relative_errors):.2f}%")
    print(f"最大相对误差: {np.max(relative_errors):.2f}%")
    print(f"最小相对误差: {np.min(relative_errors):.2f}%")
    
    # 绘制结果图
    plt.figure(figsize=(12, 4))
    
    # 子图1: 真实体积 vs 估算体积
    plt.subplot(131)
    plt.plot(true_volumes, estimated_volumes, 'bo', alpha=0.7)
    min_vol = min(min(true_volumes), min(estimated_volumes))
    max_vol = max(max(true_volumes), max(estimated_volumes))
    plt.plot([min_vol, max_vol], [min_vol, max_vol], 'r--', label='理想线')
    plt.xlabel('真实体积')
    plt.ylabel('估算体积')
    plt.title('真实体积 vs 估算体积')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # 子图2: 相对误差分布
    plt.subplot(132)
    plt.hist(relative_errors, bins=10, alpha=0.7, color='green', edgecolor='black')
    plt.xlabel('相对误差 (%)')
    plt.ylabel('频次')
    plt.title('相对误差分布')
    plt.grid(True, alpha=0.3)
    
    # 子图3: 误差随体积变化
    plt.subplot(133)
    plt.plot(true_volumes, relative_errors, 'ro', alpha=0.7)
    plt.xlabel('真实体积')
    plt.ylabel('相对误差 (%)')
    plt.title('误差随体积变化')
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('volume_estimation_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()

def main():
    """主函数 - 可以选择运行单次或多次模拟"""
    # 设置随机种子以确保结果可重现
    np.random.seed(42)
    
    print("肾脏体积估算模拟系统")
    print("1. 单次模拟")
    print("2. 多次模拟")
    
    choice = input("请选择模式 (1 或 2): ").strip()
    
    if choice == "1":
        # 单次模拟
        print("\n开始单次模拟...")
        kidney = KidneyEllipsoid(center=(0, 0, 0), radii=(1.5, 1.0, 0.8), resolution=100)
        
        print(f"肾脏体积: {kidney.volume:.3f} 立方单位")
        kidney.plot_ellipsoid()
        
        probe_simulator = UltrasoundProbe(kidney)
        positions, angles = probe_simulator.generate_probe_positions(30)
        probe_simulator.plot_probe_positions()
        
        slice_generator = SliceGenerator(kidney, probe_simulator)
        slices = slice_generator.generate_all_slices('output')
        slice_generator.plot_slices()
        
        print(f"\n生成了 {len(slices)} 个切片")
        # result = estimate_volume_from_slices(kidney, 0)
        
        # if result:
        #     # 保存单次结果
        #     save_results_to_file([result], 'single_simulation_result.csv')
    
    elif choice == "2":
        # 多次模拟
        num_simulations = int(input("请输入模拟次数 (默认10): ") or "10")
        run_multiple_simulations(num_simulations=num_simulations)
    
    else:
        print("无效选择，运行单次模拟")
        # 默认运行单次模拟
        kidney = KidneyEllipsoid(center=(0, 0, 0), radii=(1.5, 1.0, 0.8), resolution=100)
        
        print(f"肾脏体积: {kidney.volume:.3f} 立方单位")
        
        probe_simulator = UltrasoundProbe(kidney)
        positions, angles = probe_simulator.generate_probe_positions(25)
        
        slice_generator = SliceGenerator(kidney, probe_simulator)
        slices = slice_generator.generate_all_slices('output')
        
        print(f"\n生成了 {len(slices)} 个切片")
        # estimate_volume_from_slices(kidney, 0)

if __name__ == "__main__":
    main()