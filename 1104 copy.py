import datetime
from fastapi import FastAPI, Query, requests
from fastapi.responses import JSONResponse
import torch
import pickle
import numpy as np
import pandas as pd

from model_module import (
    LSTMTransformerModel,
    apply_normalization,
    calculate_metrics,
    create_multivariate_sequences,
    inverse_scale_data,
)

app = FastAPI(title="Groundwater Prediction API")

# ===========================
# 1️⃣ 관측소 좌표 목록
# ===========================
stations = [
    {"code_new": "1", "lat": 35.41968333, "lon": 127.4004639},
    {"code_new": "2", "lat": 35.72276465, "lon": 127.92402},
    {"code_new": "3", "lat": 37.30698782, "lon": 127.8128007},
    {"code_new": "4", "lat": 35.29684211, "lon": 127.2033483},
    {"code_new": "5", "lat": 35.36783171, "lon": 127.1482271},
    {"code_new": "6", "lat": 36.10014444, "lon": 127.5122528},
    {"code_new": "7", "lat": 36.45866519, "lon": 128.8941926},
    {"code_new": "8", "lat": 35.49941199, "lon": 126.9925439},
    {"code_new": "9", "lat": 35.52952397, "lon": 127.6783765},
    {"code_new": "10", "lat": 37.16441512, "lon": 126.9036319},
    {"code_new": "11", "lat": 34.81025775, "lon": 126.7078621},
    {"code_new": "12", "lat": 35.52723692, "lon": 127.3271332},
    # 👉 나머지 9개 지점을 여기에 추가
]

# ===========================
# 2️⃣ 기본 요청 설정
# ===========================
url = "https://api.open-meteo.com/v1/forecast"
params_template = {
    "hourly": "temperature_2m,relativehumidity_2m,surface_pressure,windspeed_10m,precipitation,soil_temperature_0cm",
    "forecast_days": 7,
    "timezone": "Asia/Seoul"
}

# ---------------------------
# 📡 Open-Meteo에서 데이터 수집
# ---------------------------
def fetch_realtime_weather():
    dfs = []
    for st in stations:
        params = params_template.copy()
        params["latitude"] = st["lat"]
        params["longitude"] = st["lon"]

        response = requests.get(url, params=params)
        data = response.json()

        df = pd.DataFrame(data["hourly"])
        df["code_new"] = st["code_new"]
        dfs.append(df)

    return pd.concat(dfs, ignore_index=True)





# 환경 설정
SEQ_LENGTH = 30
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# 학습에 사용된 feature
TRAIN_FEATURE_COLS = ['기온(°C)', '강수량(mm)', '풍속(m/s)', '습도(%)',
                      '현지기압(hPa)', '지면온도(°C)', 'month', 'day', 'hour', 'month_sin', 
                      'month_cos', 'hour_sin', 'hour_cos', '강수량(mm)_lag_1', 
                      '강수량(mm)_lag_3', '강수량(mm)_lag_7',
                      '강수량(mm)_lag_14', '강수량(mm)_lag_30', 'elev_lag_1', 'elev_lag_3',
                      'elev_lag_7', 'elev_lag_14', 'elev_lag_30', '강수량(mm)_3d_sum',
                      '강수량(mm)_7d_sum', '기온(°C)_3d_mean', '지면온도(°C)_3d_mean',
                      'humidity_frac', 'potential_evap', 'net_precip', 'delta_pressure',
                      'delta_temp', 'K_times_precip_3', 'precip_interaction']


@app.get("/")
def root():
    return {"message": "Groundwater Level Prediction API"}


@app.get("/predict")
def predict(station: int = Query(..., description="관측소 코드 (예: 247)")):
    try:
        # ---------------------------
        # 데이터 불러오기
        # ---------------------------
        test_df = pd.read_csv("./data/test_processed_1103.csv")
        station_test = test_df[test_df['code_new'] == station].reset_index(drop=True)
        if len(station_test) == 0:
            return JSONResponse(status_code=404, content={"error": f"No data found for station {station}"})

        # ---------------------------
        # 모델 & 스케일러 로드
        # ---------------------------
        model_path = f"./model/LSTMTrans_{station}_lagTS.pt"
        checkpoint = torch.load(model_path, map_location=DEVICE)
        input_size = checkpoint["input_size"]

        model = LSTMTransformerModel(input_size=input_size).to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        scaler_path = f"./model/scaler_{station}_lagTS.pkl"
        with open(scaler_path, 'rb') as f:
            scaler_dict = pickle.load(f)

        # ---------------------------
        # 입력 데이터 준비
        # ---------------------------
        X_test_df = station_test[TRAIN_FEATURE_COLS].copy()
        X_scaled, _ = apply_normalization(X_test_df, is_train=False, scaler_dict=scaler_dict)
        X_scaled = X_scaled.values.astype(np.float32)

        # ---------------------------
        # Auto-regressive 예측
        # ---------------------------
        predictions = []
        seq_buffer = np.zeros((SEQ_LENGTH, input_size), dtype=np.float32)
        seq_buffer[-1, :] = X_scaled[0]

        for t in range(len(X_scaled)):
            X_tensor = torch.from_numpy(seq_buffer).unsqueeze(0).to(DEVICE)
            with torch.no_grad():
                y_pred = model(X_tensor).item()
            predictions.append(y_pred)

            for lag, col_name in zip([1,3,7,14,30],
                                     ['elev_lag_1','elev_lag_3','elev_lag_7','elev_lag_14','elev_lag_30']):
                col_idx = TRAIN_FEATURE_COLS.index(col_name)
                if t + 1 < len(X_scaled):
                    X_scaled[t+1, col_idx] = y_pred

            seq_buffer[:-1] = seq_buffer[1:]
            seq_buffer[-1, :] = X_scaled[t]

        # ---------------------------
        # 역정규화
        # ---------------------------
        y_scaler = scaler_dict['elev']
        predictions = np.array(predictions).reshape(-1, 1)
        predictions_rescaled = y_scaler.inverse_transform(predictions).flatten()

        station_test["predicted_elev"] = predictions_rescaled
        
        start_time = pd.to_datetime(station_test.loc[0, "ymd"])
        timestamps = [
                (start_time + datetime.timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S")
            for i in range(len(predictions_rescaled))
            ]
        

        # ---------------------------
        # 결과 반환
        # ---------------------------
        result = {
            "station": station,
            "num_predictions": len(predictions_rescaled),
            "predicted_values": [
                {"time": t, "predicted_elev": float(v)}
                for t, v in zip(timestamps, predictions_rescaled)
            ]
        }
        
        return JSONResponse(status_code= 200, content=result)

    except FileNotFoundError as e:
        return JSONResponse(status_code=404, content={"error": str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

