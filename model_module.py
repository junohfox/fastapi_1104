import os
import torch
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
import matplotlib.dates as mdates
from sklearn.metrics import r2_score

import pickle
from torch.utils.data import DataLoader, TensorDataset
import torch.nn as nn
from sklearn.discriminant_analysis import StandardScaler
from sklearn.preprocessing import MinMaxScaler

# 정규화
# def apply_normalization(df, is_train=True, scaler_dict=None):
#     """
#     Train일 경우 scaler를 새로 생성하고 fit_transform
#     Test일 경우 기존 scaler로 transform
#     scaler_dict: train에서 생성한 scaler를 담은 dict
#     """
#     if scaler_dict is None:
#         scaler_dict = {}

#     # 지하수위: MinMax 스케일링
#     groundwater_cols = [col for col in df.columns if 'elev' in col]
    
#     if groundwater_cols:
#         if is_train:
#             scaler_elev = MinMaxScaler()
#             df[groundwater_cols] = scaler_elev.fit_transform(df[groundwater_cols])
#             scaler_dict['elev'] = scaler_elev
#         else:
#             df[groundwater_cols] = scaler_dict['elev'].transform(df[groundwater_cols])
    
#     weather_cols = [
#     col for col in df.columns 
#     if "elev" not in col and col not in ["code_new", "ymd"]
#     ]

    
#     for col in weather_cols:
#         if col in df.columns:
#             if is_train:
#                 scaler = StandardScaler()
#                 df[col] = scaler.fit_transform(df[[col]]).flatten()
#                 scaler_dict[col] = scaler
#             else:
#                 df[col] = scaler_dict[col].transform(df[[col]]).flatten()
    
#     return df, scaler_dict


def apply_normalization(df, is_train=False, scaler_dict=None):
    if scaler_dict is None:
        scaler_dict = {}
    
    df = df.copy()
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    for col in numeric_cols:
        if col in scaler_dict:
            # scaler 적용 후 float32로 변환
            df[col] = scaler_dict[col].transform(df[[col]]).astype(np.float32).flatten()
    
    return df, scaler_dict


def create_multivariate_sequences(data, target_col, seq_length):
    xs, ys = [], []
    data_np = data.values
    target_idx = data.columns.get_loc(target_col)

    for i in range(len(data_np) - seq_length):
        x = data_np[i : i + seq_length]
        y = data_np[i + seq_length, target_idx]
        xs.append(x)
        ys.append(y)
    return np.array(xs), np.array(ys).reshape(-1, 1)

# ---------------------------
# LSTM + Transformer 모델
# ---------------------------
class LSTMTransformerModel(nn.Module):
    def __init__(self, input_size, lstm_hidden=64, lstm_layers=1, transformer_heads=4, transformer_layers=2, output_size=1, seq_length=30):
        super(LSTMTransformerModel, self).__init__()
        self.seq_length = seq_length
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=lstm_hidden,
            num_layers=lstm_layers,
            batch_first=True,
            dropout=0.2
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=lstm_hidden,
            nhead=transformer_heads,
            dim_feedforward=128,
            dropout=0.1,
            batch_first=True
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=transformer_layers)
        self.fc = nn.Linear(lstm_hidden, output_size)
    
    def forward(self, x):
        lstm_out, _ = self.lstm(x)
        trans_out = self.transformer(lstm_out)
        out = self.fc(trans_out[:, -1, :])
        return out
    
def inverse_scale_data(data, scaler_dict, target_column):
    """
    target_col만 역정규화 (다중 feature 스케일러에도 대응)
    """
    scaler = scaler_dict[target_column]

    if data.ndim == 1:
        data = data.reshape(-1, 1)

    # ✅ scaler가 feature 전체에 대해 학습된 경우 처리
    n_features = len(scaler.feature_names_in_) if hasattr(scaler, "feature_names_in_") else 1

    if n_features > 1:
        # feature 수에 맞춰 dummy array 생성
        data_full = np.zeros((data.shape[0], n_features))
        target_idx = list(scaler.feature_names_in_).index(target_column)
        data_full[:, target_idx] = data[:, 0]
        inversed = scaler.inverse_transform(data_full)
        return inversed[:, target_idx]
    else:
        # target만 학습된 scaler라면 바로 역변환
        return scaler.inverse_transform(data).flatten()


def calculate_metrics(y_true, y_pred):
    """RMSE, NSE, KGE 계산"""
    y_true = np.array(y_true).flatten()
    y_pred = np.array(y_pred).flatten()
    
    # R2
    r2 = r2_score(y_true, y_pred)

    # RMSE
    rmse = np.sqrt(np.mean((y_true - y_pred) ** 2))

    # NSE
    nse = 1 - np.sum((y_true - y_pred) ** 2) / np.sum((y_true - np.mean(y_true)) ** 2)

    # KGE
    r = np.corrcoef(y_true, y_pred)[0, 1]  # 상관계수
    alpha = np.std(y_pred) / np.std(y_true)  # 변동성 비율
    beta = np.mean(y_pred) / np.mean(y_true)  # 평균 비율
    kge = 1 - np.sqrt((r - 1) ** 2 + (alpha - 1) ** 2 + (beta - 1) ** 2)

    return {"R2": r2, "RMSE": rmse, "NSE": nse, "KGE": kge}

# --------------------------
# evaluate & visualize
# --------------------------
def evaluate_and_visualize(model, X_test, y_test, test_df, scaler_dict, target_column, seq_length, device, station_name, save_path="../figures"):
    model.eval()
    with torch.no_grad():
        test_outputs = model(X_test.to(device)).cpu().numpy()

    # 역정규화
    predicted_raw = inverse_scale_data(test_outputs, scaler_dict, target_column)
    actual_raw = inverse_scale_data(y_test.numpy(), scaler_dict, target_column)
    
    
    # figures 폴더 생성 (없으면)
    os.makedirs(save_path, exist_ok=True)
    figure_file = os.path.join(save_path, f"{station_name}_{target_column}_prediction_1.png")

    
    # ✅ 'ymd' 컬럼을 날짜로 변환
    if 'ymd' in test_df.columns:
        test_df['ymd'] = pd.to_datetime(test_df['ymd'], errors='coerce')
        date_index = test_df['ymd'].iloc[seq_length:]
    else:
        date_index = pd.to_datetime(test_df.index[seq_length:], errors='coerce')
    # 시각화
    
    plt.figure(figsize=(15,7))
    plt.plot(date_index, actual_raw, label="Actual", color="blue")
    plt.plot(date_index, predicted_raw, label="Predicted", color="red", linestyle="--")
    
    # ✅ x축 날짜 포맷
    plt.gca().xaxis.set_major_locator(mdates.AutoDateLocator())
    plt.gca().xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d'))
    plt.xticks(rotation=45)
    plt.title(f"{station_name}번 관측소 - 수위 예측 그래프", fontsize=20, fontweight='bold')
    plt.xlabel("Date")
    plt.ylabel("수위(m)")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(figure_file)  # 그래프 저장
    plt.close()  # 메모리 절약 위해 닫기
    
    print(f"Figure saved to: {figure_file}")

    return predicted_raw, actual_raw