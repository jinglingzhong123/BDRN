import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout, BatchNormalization
from tensorflow.keras.optimizers import Adam
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import classification_report, confusion_matrix
import json

class HRADeepLearningModel:
    def __init__(self):
        self.model = None
        self.label_encoders = {}
        self.scaler = StandardScaler()
        self.columns_to_use = [
            'DEGREE_INJURY_CD', 'CLASSIFICATION_CD', 'ACCIDENT_TYPE_CD', 
            'OCCUPATION_CD', 'ACTIVITY_CD', 'INJURY_SOURCE_CD', 
            'NATURE_INJURY_CD', 'INJ_BODY_PART_CD', 'NO_INJURIES',
            'TOT_EXPER', 'MINE_EXPER', 'JOB_EXPER'
        ]
    
    def load_data(self, file_path):
        """加载数据"""
        print("加载数据...")
        df = pd.read_csv(file_path, sep='|', low_memory=False)
        print(f"数据加载完成，共{len(df)}条记录")
        return df
    
    def preprocess_data(self, df):
        """数据预处理"""
        print("数据预处理...")
        
        # 选择需要的列
        df = df[self.columns_to_use].copy()
        
        # 处理缺失值
        df = df.replace('?', np.nan)
        df = df.replace('NO VALUE FOUND', np.nan)
        df = df.dropna()
        
        # 转换数值型列
        numeric_cols = ['NO_INJURIES', 'TOT_EXPER', 'MINE_EXPER', 'JOB_EXPER']
        for col in numeric_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        
        # 再次处理缺失值
        df = df.dropna()
        
        # 分离特征和目标变量
        X = df.drop('DEGREE_INJURY_CD', axis=1)
        y = df['DEGREE_INJURY_CD']
        
        # 标签编码
        for col in X.select_dtypes(include=['object']).columns:
            le = LabelEncoder()
            X[col] = le.fit_transform(X[col])
            self.label_encoders[col] = le
        
        # 目标变量编码
        le_y = LabelEncoder()
        y = le_y.fit_transform(y)
        self.label_encoders['DEGREE_INJURY_CD'] = le_y
        
        # 特征标准化
        X = self.scaler.fit_transform(X)
        
        # 数据分割
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        print(f"数据预处理完成，训练集大小: {len(X_train)}, 测试集大小: {len(X_test)}")
        return X_train, X_test, y_train, y_test
    
    def build_model(self, input_shape, num_classes):
        """构建模型"""
        print("构建模型...")
        
        self.model = Sequential([
            Dense(128, activation='relu', input_shape=(input_shape,)),
            BatchNormalization(),
            Dropout(0.3),
            Dense(64, activation='relu'),
            BatchNormalization(),
            Dropout(0.3),
            Dense(32, activation='relu'),
            BatchNormalization(),
            Dropout(0.2),
            Dense(num_classes, activation='softmax')
        ])
        
        self.model.compile(
            optimizer=Adam(learning_rate=0.001),
            loss='sparse_categorical_crossentropy',
            metrics=['accuracy']
        )
        
        print("模型构建完成")
        self.model.summary()
    
    def train_model(self, X_train, y_train, epochs=50, batch_size=32):
        """训练模型"""
        print("训练模型...")
        
        history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=0.2,
            verbose=1
        )
        
        print("模型训练完成")
        return history
    
    def evaluate_model(self, X_test, y_test):
        """验证模型"""
        print("验证模型...")
        
        loss, accuracy = self.model.evaluate(X_test, y_test, verbose=1)
        print(f"测试集准确率: {accuracy:.4f}")
        
        # 预测
        y_pred = np.argmax(self.model.predict(X_test), axis=1)
        
        # 生成分类报告
        class_report = classification_report(
            y_test, y_pred,
            target_names=self.label_encoders['DEGREE_INJURY_CD'].classes_
        )
        
        # 生成混淆矩阵
        conf_matrix = confusion_matrix(y_test, y_pred)
        
        print("模型验证完成")
        return accuracy, class_report, conf_matrix
    
    def save_results(self, accuracy, class_report, conf_matrix, history):
        """保存结果到txt文件"""
        print("保存结果...")
        
        with open('model_results.txt', 'w', encoding='utf-8') as f:
            f.write("=== 模型结果报告 ===\n\n")
            f.write(f"测试集准确率: {accuracy:.4f}\n\n")
            f.write("=== 分类报告 ===\n")
            f.write(class_report)
            f.write("\n=== 混淆矩阵 ===\n")
            f.write(str(conf_matrix))
            f.write("\n=== 训练历史 ===\n")
            f.write(f"训练轮数: {len(history.history['accuracy'])}\n")
            f.write(f"最终训练准确率: {history.history['accuracy'][-1]:.4f}\n")
            f.write(f"最终验证准确率: {history.history['val_accuracy'][-1]:.4f}\n")
        
        print("结果保存完成，文件名为: model_results.txt")

def main():
    # 初始化模型
    model = HRADeepLearningModel()
    
    # 加载数据
    file_path = 'data/MSHA/Accidents.txt'
    df = model.load_data(file_path)
    
    # 预处理数据
    X_train, X_test, y_train, y_test = model.preprocess_data(df)
    
    # 构建模型
    input_shape = X_train.shape[1]
    num_classes = len(np.unique(y_train))
    model.build_model(input_shape, num_classes)
    
    # 训练模型
    history = model.train_model(X_train, y_train)
    
    # 验证模型
    accuracy, class_report, conf_matrix = model.evaluate_model(X_test, y_test)
    
    # 保存结果
    model.save_results(accuracy, class_report, conf_matrix, history)
    
    print("\n=== 模型构建与验证完成 ===")

if __name__ == "__main__":
    main()