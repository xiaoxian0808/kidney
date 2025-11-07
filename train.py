# ml_slice_classifier_train.py
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import classification_report, confusion_matrix
import xgboost as xgb
from sklearn.model_selection import cross_val_score
import joblib
import os

class SliceClassifier:
    def __init__(self):
        self.models = {}
        self.feature_importance = {}
        self.scalers = {}
        
    def load_data(self):
        """加载训练和测试数据"""
        print("=== 加载数据集 ===")
        
        try:
            self.train_df = pd.read_csv('slice_classification_train.csv')
            self.test_df = pd.read_csv('slice_classification_test.csv')
            
            print(f"训练集: {len(self.train_df)} 样本")
            print(f"测试集: {len(self.test_df)} 样本")
            print(f"案例数 - 训练: {self.train_df['case_id'].nunique()}, 测试: {self.test_df['case_id'].nunique()}")
            
        except FileNotFoundError:
            print("数据集文件不存在，请先运行数据生成脚本")
            return False
        return True
    
    def prepare_features_labels(self):
        """准备特征和标签"""
        # 排除非特征列
        non_feature_cols = ['case_id', 'slice_index', 'is_transverse', 'is_longitudinal']
        self.feature_cols = [col for col in self.train_df.columns if col not in non_feature_cols]
        
        print(f"\n使用的特征 ({len(self.feature_cols)}个):")
        for i, col in enumerate(self.feature_cols):
            print(f"  {i+1:2d}. {col}")
        
        # 准备训练数据
        self.X_train = self.train_df[self.feature_cols]
        self.X_test = self.test_df[self.feature_cols]
        
        # 多标签：同时预测横切面和纵切面
        self.y_train = self.train_df[['is_transverse', 'is_longitudinal']]
        self.y_test = self.test_df[['is_transverse', 'is_longitudinal']]
        
        print(f"\n标签分布:")
        print(f"训练集 - 横切面: {self.y_train['is_transverse'].sum()}, 纵切面: {self.y_train['is_longitudinal'].sum()}")
        print(f"测试集 - 横切面: {self.y_test['is_transverse'].sum()}, 纵切面: {self.y_test['is_longitudinal'].sum()}")
    
    def train_models(self):
        """训练多个模型"""
        print("\n=== 开始训练模型 ===")
        
        # 模型1: 随机森林 (多输出)
        print("训练随机森林模型...")
        rf_model = MultiOutputClassifier(
            RandomForestClassifier(
                n_estimators=200,
                max_depth=10,
                min_samples_split=5,
                min_samples_leaf=3,
                random_state=42
            )
        )
        rf_model.fit(self.X_train, self.y_train)
        self.models['random_forest'] = rf_model
        
        # 模型2: XGBoost (多输出)
        print("训练XGBoost模型...")
        xgb_model = MultiOutputClassifier(
            xgb.XGBClassifier(
                n_estimators=200,
                max_depth=8,
                learning_rate=0.1,
                subsample=0.8,
                random_state=42
            )
        )
        xgb_model.fit(self.X_train, self.y_train)
        self.models['xgboost'] = xgb_model
        
        # 模型3: 单独的随机森林用于每个标签
        print("训练单独分类器...")
        self.models['transverse_only'] = RandomForestClassifier(n_estimators=100, random_state=42)
        self.models['longitudinal_only'] = RandomForestClassifier(n_estimators=100, random_state=42)
        
        self.models['transverse_only'].fit(self.X_train, self.y_train['is_transverse'])
        self.models['longitudinal_only'].fit(self.X_train, self.y_train['is_longitudinal'])
        
        print("模型训练完成!")
    
    def evaluate_models(self):
        """评估模型性能"""
        print("\n=== 模型评估 ===")
        
        results = {}
        
        for model_name, model in self.models.items():
            if model_name in ['transverse_only', 'longitudinal_only']:
                # 单独模型评估
                if model_name == 'transverse_only':
                    y_pred = model.predict(self.X_test)
                    y_true = self.y_test['is_transverse']
                    target_name = '横切面'
                else:
                    y_pred = model.predict(self.X_test)
                    y_true = self.y_test['is_longitudinal']
                    target_name = '纵切面'
                
                accuracy = (y_pred == y_true).mean()
                results[model_name] = accuracy
                print(f"{model_name} - {target_name}准确率: {accuracy:.3f}")
                
            else:
                # 多输出模型评估
                y_pred = model.predict(self.X_test)
                y_true = self.y_test.values
                
                # 整体准确率（两个标签都预测正确）
                both_correct = ((y_pred[:, 0] == y_true[:, 0]) & 
                            (y_pred[:, 1] == y_true[:, 1])).mean()
                results[model_name] = both_correct
                
                print(f"\n{model_name} 模型:")
                print(f"整体准确率（两个标签都正确）: {both_correct:.3f}")
                
                # 详细分类报告
                print("\n横切面分类报告:")
                print(classification_report(y_true[:, 0], y_pred[:, 0], 
                                        target_names=['非横切面', '横切面']))
                
                print("纵切面分类报告:")
                print(classification_report(y_true[:, 1], y_pred[:, 1],
                                        target_names=['非纵切面', '纵切面']))
        
        # 选择最佳模型：分别选择横切面和纵切面的最佳模型
        # 横切面最佳模型
        transverse_candidates = {k: v for k, v in results.items() 
                            if k in ['transverse_only', 'random_forest', 'xgboost']}
        if transverse_candidates:
            self.best_transverse_model_name = max(transverse_candidates, key=transverse_candidates.get)
            self.best_transverse_model = self.models[self.best_transverse_model_name]
        else:
            self.best_transverse_model_name = 'transverse_only'
            self.best_transverse_model = self.models['transverse_only']
        
        # 纵切面最佳模型
        longitudinal_candidates = {k: v for k, v in results.items() 
                                if k in ['longitudinal_only', 'random_forest', 'xgboost']}
        if longitudinal_candidates:
            self.best_longitudinal_model_name = max(longitudinal_candidates, key=longitudinal_candidates.get)
            self.best_longitudinal_model = self.models[self.best_longitudinal_model_name]
        else:
            self.best_longitudinal_model_name = 'longitudinal_only'
            self.best_longitudinal_model = self.models['longitudinal_only']
        
        print(f"\n🎯 最佳横切面模型: {self.best_transverse_model_name} (准确率: {results[self.best_transverse_model_name]:.3f})")
        print(f"🎯 最佳纵切面模型: {self.best_longitudinal_model_name} (准确率: {results[self.best_longitudinal_model_name]:.3f})")
        
        return results
    
    def analyze_feature_importance(self):
        """分析特征重要性"""
        print("\n=== 特征重要性分析 ===")
        
        if 'random_forest' in self.models:
            rf_model = self.models['random_forest']
            
            # 获取特征重要性（取两个输出的平均值）
            importance_transverse = rf_model.estimators_[0].feature_importances_
            importance_longitudinal = rf_model.estimators_[1].feature_importances_
            avg_importance = (importance_transverse + importance_longitudinal) / 2
            
            # 创建特征重要性DataFrame
            importance_df = pd.DataFrame({
                'feature': self.feature_cols,
                'importance_transverse': importance_transverse,
                'importance_longitudinal': importance_longitudinal,
                'importance_avg': avg_importance
            }).sort_values('importance_avg', ascending=False)
            
            print("Top 10 最重要特征:")
            for i, row in importance_df.head(10).iterrows():
                print(f"  {row['feature']}: {row['importance_avg']:.3f}")
            
            # 绘制特征重要性图
            plt.figure(figsize=(12, 8))
            importance_df.head(15).plot.barh(x='feature', y='importance_avg', 
                                           title='Feature Importance')
            plt.tight_layout()
            plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
            plt.show()
            
            self.feature_importance = importance_df
    
    def predict_case_slices(self, case_features):
        """
        预测单个案例的关键切面索引
        """
        if not hasattr(self, 'best_transverse_model') or not hasattr(self, 'best_longitudinal_model'):
            print("请先训练模型")
            return None
        
        # 转换为DataFrame
        case_df = pd.DataFrame(case_features)
        
        # 确保特征顺序正确
        X_case = case_df[self.feature_cols]
        
        # 使用对应的模型分别预测横切面和纵切面
        # 预测横切面
        if self.best_transverse_model_name in ['transverse_only']:
            # 单标签横切面模型
            if hasattr(self.best_transverse_model, 'predict_proba'):
                proba_transverse = self.best_transverse_model.predict_proba(X_case)[:, 1]
            else:
                proba_transverse = self.best_transverse_model.predict(X_case)
        else:
            # 多输出模型 - 取第一个输出（横切面）
            if hasattr(self.best_transverse_model, 'predict_proba'):
                if hasattr(self.best_transverse_model, 'estimators_'):
                    proba_transverse = self.best_transverse_model.estimators_[0].predict_proba(X_case)[:, 1]
                else:
                    proba = self.best_transverse_model.predict_proba(X_case)
                    if isinstance(proba, list):
                        proba_transverse = proba[0][:, 1] if len(proba) > 0 else np.zeros(len(X_case))
                    else:
                        proba_transverse = proba[:, 1] if proba.shape[1] > 1 else proba.flatten()
            else:
                predictions = self.best_transverse_model.predict(X_case)
                proba_transverse = predictions[:, 0] if predictions.ndim > 1 else predictions
        
        # 预测纵切面
        if self.best_longitudinal_model_name in ['longitudinal_only']:
            # 单标签纵切面模型
            if hasattr(self.best_longitudinal_model, 'predict_proba'):
                proba_longitudinal = self.best_longitudinal_model.predict_proba(X_case)[:, 1]
            else:
                proba_longitudinal = self.best_longitudinal_model.predict(X_case)
        else:
            # 多输出模型 - 取第二个输出（纵切面）
            if hasattr(self.best_longitudinal_model, 'predict_proba'):
                if hasattr(self.best_longitudinal_model, 'estimators_'):
                    proba_longitudinal = self.best_longitudinal_model.estimators_[1].predict_proba(X_case)[:, 1]
                else:
                    proba = self.best_longitudinal_model.predict_proba(X_case)
                    if isinstance(proba, list):
                        proba_longitudinal = proba[1][:, 1] if len(proba) > 1 else np.zeros(len(X_case))
                    else:
                        proba_longitudinal = proba[:, 1] if proba.shape[1] > 1 else np.zeros(len(X_case))
            else:
                predictions = self.best_longitudinal_model.predict(X_case)
                proba_longitudinal = predictions[:, 1] if predictions.ndim > 1 else np.zeros(len(X_case))
        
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
                'transverse': proba_transverse,
                'longitudinal': proba_longitudinal
            }
        }
        
        return result
    
    def save_model(self, filename='slice_classifier_model.pkl'):
        """保存训练好的模型"""
        model_data = {
            'best_transverse_model': self.best_transverse_model,
            'best_longitudinal_model': self.best_longitudinal_model,
            'best_transverse_model_name': self.best_transverse_model_name,
            'best_longitudinal_model_name': self.best_longitudinal_model_name,
            'feature_cols': self.feature_cols,
            'feature_importance': self.feature_importance
        }
        joblib.dump(model_data, filename)
        print(f"模型已保存到: {filename}")
    
    def load_model(self, filename='slice_classifier_model.pkl'):
        """加载训练好的模型"""
        if os.path.exists(filename):
            model_data = joblib.load(filename)
            self.best_model = model_data['model']
            self.feature_cols = model_data['feature_cols']
            self.feature_importance = model_data.get('feature_importance', None)
            print(f"模型已从 {filename} 加载")
            return True
        else:
            print(f"模型文件 {filename} 不存在")
            return False

def demonstrate_prediction(classifier, test_df):
    """演示预测功能 - 简化修正版"""
    print("\n=== 预测演示 ===")
    
    # 随机选择一个测试案例
    case_ids = test_df['case_id'].unique()
    demo_case_id = np.random.choice(case_ids)
    
    demo_case = test_df[test_df['case_id'] == demo_case_id].reset_index(drop=True)
    print(f"演示案例 ID: {demo_case_id}, 切片数: {len(demo_case)}")
    
    # 修正：重置索引后直接使用布尔索引获取位置
    true_transverse_idx = demo_case.index[demo_case['is_transverse'] == 1].tolist()
    true_longitudinal_idx = demo_case.index[demo_case['is_longitudinal'] == 1].tolist()
    
    print(f"真实关键切面 - 横切面: {true_transverse_idx}, 纵切面: {true_longitudinal_idx}")
    
    # 预测
    case_features = demo_case.to_dict('records')
    prediction = classifier.predict_case_slices(case_features)
    
    if prediction:
        print(f"预测结果:")
        print(f"  横切面索引: {prediction['transverse_index']} (概率: {prediction['transverse_probability']:.3f})")
        print(f"  纵切面索引: {prediction['longitudinal_index']} (概率: {prediction['longitudinal_probability']:.3f})")
        
        # 检查预测是否正确
        transverse_correct = prediction['transverse_index'] in true_transverse_idx
        longitudinal_correct = prediction['longitudinal_index'] in true_longitudinal_idx
        
        print(f"预测正确性: 横切面{'' if transverse_correct else '不'}正确, "
              f"纵切面{'' if longitudinal_correct else '不'}正确")

def main():
    """主函数"""
    # 创建分类器
    classifier = SliceClassifier()
    
    # 加载数据
    if not classifier.load_data():
        return
    
    # 准备特征和标签
    classifier.prepare_features_labels()
    
    # 训练模型
    classifier.train_models()
    
    # 评估模型
    classifier.evaluate_models()
    
    # 分析特征重要性
    classifier.analyze_feature_importance()
    
    # 保存模型
    classifier.save_model()
    
    # 演示预测
    demonstrate_prediction(classifier, classifier.test_df)
    
    print("\n🎉 训练完成! 模型已保存为 'slice_classifier_model.pkl'")
    print("可以使用 predict_case_slices() 方法对新案例进行预测")

if __name__ == "__main__":
    main()