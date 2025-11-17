import datetime
from fastapi import FastAPI, Query, requests
from fastapi.responses import JSONResponse
import torch, datetime
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
import requests

from model_module import (
    LSTMTransformerModel,
    apply_normalization,
    calculate_metrics,
    create_multivariate_sequences,
    inverse_scale_data,
)

app = FastAPI(title="Groundwater Prediction API")

# ===========================
# 🌦 1️⃣ 실시간 데이터 전처리
# ===========================
def preprocess_realtime_data():
    # 1. Open-Meteo API에서 데이터 수집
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

    url = "https://api.open-meteo.com/v1/forecast"
    params_template = {
        "hourly": "temperature_2m,relativehumidity_2m,surface_pressure,windspeed_10m,precipitation,soil_temperature_0cm",
        "forecast_days": 7,
        "timezone": "Asia/Seoul"
    }

    dfs = []
    for st in tqdm(stations):
        params = params_template.copy()
        params["latitude"] = st["lat"]
        params["longitude"] = st["lon"]
        res = requests.get(url, params=params)
        df = pd.DataFrame(res.json()["hourly"])
        df["code_new"] = st["code_new"]
        dfs.append(df)

    all_df = pd.concat(dfs, ignore_index=True)
    all_df = all_df.rename(columns={"time": "ymd"})
    all_df["ymd"] = pd.to_datetime(all_df["ymd"].str.replace("T", " "))

    all_df = all_df.rename(columns={
        "temperature_2m": "기온(°C)",
        "relativehumidity_2m": "습도(%)",
        "surface_pressure": "현지기압(hPa)",
        "windspeed_10m": "풍속(m/s)",
        "precipitation": "강수량(mm)",
        "soil_temperature_0cm": "지면온도(°C)"
    })

    test_df = all_df.sort_values(["code_new", "ymd"])

    # 2. 상수 매핑
    k_vals = [
    0.0132, 0.01879, 0.1507, 0.0008457,
    0.004522, 0.000794, 0.0001332, 0.00159,
    0.000171, 0.000382, 0.0003328, 0.0003048
        ]
    EL_m = [108.29,
        204.58,
        59.17,
        82.07,
        84.72,
        144.22,
        128.91,
        226.849,
        218.862,
        30.203,
        8.38,
        116.75,
        ]   
    test_df["K"] = test_df["code_new"].map(dict(zip(test_df["code_new"].unique(), k_vals)))
    test_df["EL_m"] = test_df["code_new"].map(dict(zip(test_df["code_new"].unique(), EL_m)))

    # 3. 특성공학
    def feature_engineering_station(group):
        group = group.sort_values("ymd").copy()
        group["month"] = group["ymd"].dt.month
        group["day"] = group["ymd"].dt.day
        group["hour"] = group["ymd"].dt.hour
        group["month_sin"] = np.sin(2*np.pi*group["month"]/12)
        group["month_cos"] = np.cos(2*np.pi*group["month"]/12)
        group["hour_sin"] = np.sin(2*np.pi*group["hour"]/24)
        group["hour_cos"] = np.cos(2*np.pi*group["hour"]/24)
        for lag in [1,3,7,14,30]:
            group[f"강수량(mm)_lag_{lag}"] = group["강수량(mm)"].shift(lag*24)
        group["강수량(mm)_3d_sum"] = group["강수량(mm)"].rolling(3*24,1).sum()
        group["강수량(mm)_7d_sum"] = group["강수량(mm)"].rolling(7*24,1).sum()
        group["기온(°C)_3d_mean"] = group["기온(°C)"].rolling(3*24,1).mean()
        group["지면온도(°C)_3d_mean"] = group["지면온도(°C)"].rolling(3*24,1).mean()
        group["humidity_frac"] = group["습도(%)"]/100.0
        group["potential_evap"] = group["풍속(m/s)"]*(1-group["humidity_frac"])
        group["net_precip"] = group["강수량(mm)"]-group["potential_evap"]
        group["delta_pressure"] = group["현지기압(hPa)"].diff()
        group["delta_temp"] = group["지면온도(°C)"].diff()
        group["K_log"] = np.log1p(group["K"])
        group["K_times_precip_3"] = group["K_log"] * group["강수량(mm)_3d_sum"]
        group["precip_interaction"] = group["강수량(mm)"] * group["EL_m"]
        return group

    test_df_fe = test_df.groupby("code_new").apply(feature_engineering_station).reset_index(drop=True)

    # 결측치 처리
    lag_cols = [c for c in test_df_fe.columns if "lag" in c]
    diff_cols = ["delta_pressure", "delta_temp"]
    test_df_fe[lag_cols] = test_df_fe[lag_cols].fillna(0)
    test_df_fe[diff_cols] = test_df_fe[diff_cols].fillna(0)
    test_df_fe = test_df_fe.interpolate(method="linear")

    # 고정값 제거
    test_df_fe = test_df_fe.drop(columns=["K","EL_m","K_log"], errors="ignore")

    # ✅ GIMS API (지하수 lag)
    stations_gims = {
            "1" : "5724",  
            "2" :"9879",
            "3" : "11746",
            "4" : "11777",
            "5" : "65056",
            "6" : "73515",
            "7" : "73538",
            "8" : "82031",
            "9" : "82049",
            "10" : "84020",
            "11" : "514307",
            "12" : "514310"
        }
    lag_days = [1,3,7,14,30]
    all_lag_dfs = []
    for code_new, st_code in stations_gims.items():
        today = datetime.datetime.today()
        start = (today - datetime.timedelta(days=30)).strftime("%Y%m%d")
        end = today.strftime("%Y%m%d")
        api_key = "139c4f93677047c860462f944deeb9225c8eaf8962694bc87efd31a148cc8af"
        url_g = "https://www.gims.go.kr/api/data/observationStationService/getGroundwaterMonitoringNetwork"
        params = {
            "KEY": api_key,
            "type": "JSON",
            "gennum": st_code,
            "begindate": start,
            "enddate": end
        }
        res = requests.get(url_g, params=params)
        print("status:", res.status_code)
        print("text preview:", res.text[:300])  # 응답 앞부분만 출력
        if res.status_code != 200:
            continue
        df_g = pd.DataFrame(res.json()["response"]["resultData"])
        df_g["ymd"] = pd.to_datetime(df_g["ymd"])
        for lag in lag_days:
            df_g[f"elev_lag_{lag}"] = df_g["elev"].shift(lag)
        df_g["code_new"] = code_new
        all_lag_dfs.append(df_g[["ymd","code_new"]+[f"elev_lag_{lag}" for lag in lag_days]])
    lag_df_all = pd.concat(all_lag_dfs, ignore_index=True)
    test_df_fe = test_df_fe.merge(lag_df_all, on=["ymd","code_new"], how="left")
    return test_df_fe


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
        #test_df = pd.read_csv("./data/test_processed_1103.csv")
        test_df = preprocess_realtime_data()
        station_test = test_df[test_df['code_new'] == str(station)].reset_index(drop=True)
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

