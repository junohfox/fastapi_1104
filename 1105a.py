import datetime
from concurrent.futures import ThreadPoolExecutor, as_completed
from fastapi import FastAPI, Query
from fastapi.responses import JSONResponse
import requests
import torch 
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm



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
    
    def fetch_station_data(st):
        params = params_template.copy()
        params["latitude"] = st["lat"]
        params["longitude"] = st["lon"]
        try:
            res = requests.get(url, params=params, timeout=10)
            res.raise_for_status()  # 에러 발생 시 예외 처리
            df = pd.DataFrame(res.json()["hourly"])
            df["code_new"] = st["code_new"]
            return df
        except Exception as e:
            print(f"Error fetching station {st['code_new']}: {e}")
            return pd.DataFrame()  # 빈 데이터 반환
    
    # 최대 5개 스레드로 동시에 요청
    dfs = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(fetch_station_data, st) for st in stations]
        for future in tqdm(as_completed(futures), total=len(futures)):
            dfs.append(future.result())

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
    EL_m = [108.29, 204.58, 59.17,
        82.07, 84.72, 144.22, 128.91, 226.849,
        218.862, 30.203, 8.38, 116.75,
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
    api_key = "139c4f93677047c860462f944deeb9225c8eaf8962694bc87efd31a148cc8af"
    url_g = "https://www.gims.go.kr/api/data/observationStationService/getGroundwaterMonitoringNetwork"
    
    def fetch_gims(code_new, st_code):
        today = datetime.datetime.today()
        start = (today - datetime.timedelta(days=31)).strftime("%Y%m%d")
        end = today.strftime("%Y%m%d")
        params = {
            "KEY": api_key,
            "type": "JSON",
            "gennum": st_code,
            "begindate": start,
            "enddate": end
        }
        try:
            res = requests.get(url_g, params=params, timeout=10)
            res.raise_for_status()
            df_g = pd.DataFrame(res.json()["response"]["resultData"])
            df_g["ymd"] = pd.to_datetime(df_g["ymd"])
            for lag in lag_days:
                df_g[f"elev_lag_{lag}"] = df_g["elev"].shift(lag)
            df_g["code_new"] = code_new
            return df_g[["ymd","code_new"] + [f"elev_lag_{lag}" for lag in lag_days]]
        except Exception as e:
            print(f"GIMS API error for station {code_new}: {e}")
            return pd.DataFrame()
        
        
    all_lag_dfs = []
    with ThreadPoolExecutor(max_workers=5) as executor:
        futures = [executor.submit(fetch_gims, code, st_code) for code, st_code in stations_gims.items()]
        for future in tqdm(as_completed(futures), total=len(futures)):
            all_lag_dfs.append(future.result())

    lag_df_all = pd.concat(all_lag_dfs, ignore_index=True)
    test_df_fe = test_df_fe.merge(lag_df_all, on=["ymd","code_new"], how="left")
    return test_df_fe

def predict_all_internal():
    # 전체 관측소 데이터 전처리
    test_df = preprocess_realtime_data()
    station_list = sorted(test_df["code_new"].unique())

    final_results = {}

    for station in station_list:
        station_str = str(station)
        station_test = test_df[test_df["code_new"] == station_str].reset_index(drop=True)

        if len(station_test) == 0:
            continue
            
        # ✅ latest_elev 추가: 관측소 데이터의 elev_lag_1 사용
        latest_elev = None
        if "elev_lag_1" in station_test.columns:
            try:
                latest_elev = float(station_test.loc[0, "elev_lag_1"])
            except:
                latest_elev = None

        model_path = f"./model/LSTMTrans_{station_str}_lagTS.pt"
        scaler_path = f"./model/scaler_{station_str}_lagTS.pkl"

        try:
            checkpoint = torch.load(model_path, map_location=DEVICE)
        except:
            print(f"[WARN] model missing for station {station_str}")
            continue

        input_size = checkpoint["input_size"]

        model = LSTMTransformerModel(input_size=input_size).to(DEVICE)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        with open(scaler_path, 'rb') as f:
            scaler_dict = pickle.load(f)

        X_test_df = station_test[TRAIN_FEATURE_COLS].copy()
        X_scaled, _ = apply_normalization(X_test_df, is_train=False, scaler_dict=scaler_dict)
        X_scaled = X_scaled.values.astype(np.float32)

        X_tensor = torch.from_numpy(X_scaled).to(DEVICE)
        seq_buffer = torch.zeros((SEQ_LENGTH, input_size), dtype=torch.float32, device=DEVICE)
        seq_buffer[-1, :] = X_tensor[0]

        preds = []

        with torch.no_grad():
            for t in range(X_tensor.shape[0]):
                X_input = seq_buffer.unsqueeze(0)
                y_pred_tensor = model(X_input)
                y_pred = y_pred_tensor.view(-1)[0]
                preds.append(y_pred)

                if t + 1 < X_tensor.shape[0]:
                    for lag, col_name in zip([1,3,7,14,30],
                                             ['elev_lag_1','elev_lag_3','elev_lag_7','elev_lag_14','elev_lag_30']):
                        if col_name in TRAIN_FEATURE_COLS:
                            col_idx = TRAIN_FEATURE_COLS.index(col_name)
                            X_tensor[t+1, col_idx] = y_pred

                    seq_buffer = torch.roll(seq_buffer, shifts=-1, dims=0)
                    seq_buffer[-1, :] = X_tensor[t]

        predictions = torch.stack(preds).unsqueeze(1).cpu().numpy()

        y_scaler = scaler_dict['elev']
        predictions = predictions.reshape(-1, 1)
        predictions_rescaled = y_scaler.inverse_transform(predictions).flatten()

        start_time = pd.to_datetime(station_test.loc[0, "ymd"])
        timestamps = [
            (start_time + datetime.timedelta(hours=i)).strftime("%Y-%m-%d %H:%M:%S")
            for i in range(len(predictions_rescaled))
        ]

        final_results[station_str] = {
            "station": station_str,
            "num_predictions": len(predictions_rescaled),
            "latest_elev": latest_elev,
            "predicted_values": [
                {"datetime": t, "predicted_elev": float(v)}
                for t, v in zip(timestamps, predictions_rescaled)
            ]
        }

    return final_results

def make_stable_interval(predictions_rescaled, latest_elev,
                         k_std=1.5, k_range=0.25, pct_latest=0.01, min_band=0.02):
    """
    predictions_rescaled: np.array shape (T,)
    latest_elev: float or None
    returns: lower (T,), upper (T,)
    """
    preds = np.asarray(predictions_rescaled).astype(float)
    T = preds.shape[0]

    # 1) std 기반 band
    std_val = float(np.std(preds)) if T > 1 else 0.0
    band_std = k_std * std_val

    # 2) range 기반 band
    range_val = float(np.max(preds) - np.min(preds)) if T > 1 else 0.0
    band_range = k_range * range_val

    # 3) latest 기반 band (절대값 비율)
    band_latest = 0.0
    try:
        if latest_elev is not None:
            band_latest = abs(float(latest_elev)) * pct_latest
    except:
        band_latest = 0.0

    # 4) 최종 밴드 폭 (보수적으로 가장 큰 것 사용), 최소 밴드 보장
    base_band = max(band_std, band_range, band_latest, min_band)

    # 5) lower/upper arrays
    lower = preds - base_band
    upper = preds + base_band

    return lower.tolist(), upper.tolist()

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


@app.get("/api/v1/model/forecast")
def predict(station: int = Query(..., description="관측소 코드 (예: 247)")):
    try:
        # ---------------------------
        # 데이터 불러오기
        # ---------------------------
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
        # ---------------------------
        # Auto-regressive 예측 (GPU 최적화)
        # ---------------------------
        # 준비: 전체 X_scaled를 텐서로 옮기고, seq_buffer도 텐서로 생성
        X_tensor = torch.from_numpy(X_scaled).to(DEVICE)            # (T, F), float32 on DEVICE
        seq_buffer = torch.zeros((SEQ_LENGTH, input_size), dtype=torch.float32, device=DEVICE)
        # 초기 시퀀스: 마지막 historical 입력을 seq_buffer의 마지막 행에 넣기
        # (원래 코드와 동일하게 첫 행을 사용하길 원하면 X_scaled[0] 대신 X_scaled[0], 여기선 X_tensor[0] 유지)
        seq_buffer[-1, :] = X_tensor[0]

        preds = []  # will collect predictions as tensor list

        # 모델이 (1, SEQ_LENGTH, input_size) -> scalar 예측을 반환한다고 가정
        # GPU 상에서 연속적으로 수행하여 CPU/GPU 전송 최소화
        with torch.no_grad():
            for t in range(X_tensor.shape[0]):
                # 배치 차원 추가
                X_input = seq_buffer.unsqueeze(0)  # (1, SEQ_LENGTH, input_size)
                y_pred_tensor = model(X_input)     # 기대 shape: (1,) or (1,1)
                # 표준화: y_pred_tensor 가 (1,1) 혹은 (1,)일 수 있음 -> (,)로 변환
                if y_pred_tensor.dim() > 0:
                    y_pred = y_pred_tensor.view(-1)[0]  # scalar tensor on DEVICE
                else:
                    y_pred = y_pred_tensor

                preds.append(y_pred)  # tensor scalar on DEVICE

                # elev lag 컬럼들(elev_lag_1, elev_lag_3, ...)이 TRAIN_FEATURE_COLS 내 위치에 있으므로
                # 해당 컬럼 인덱스들을 찾아 X_tensor (T, F) 에 업데이트 (in-place)
                # 단, 다음 시점의 입력이 존재할 때만 업데이트
                if t + 1 < X_tensor.shape[0]:
                    for lag, col_name in zip([1,3,7,14,30],
                                            ['elev_lag_1','elev_lag_3','elev_lag_7','elev_lag_14','elev_lag_30']):
                        try:
                            col_idx = TRAIN_FEATURE_COLS.index(col_name)
                        except ValueError:
                            continue
                        # X_tensor는 DEVICE 상의 tensor? 아닙니다 — 현재 X_tensor는 DEVICE에 있음.
                        X_tensor[t+1, col_idx] = y_pred

                    # seq_buffer shift: 앞부분을 앞으로 당기고 마지막에 현재 시점의 (갱신된) X_tensor[t] 삽입
                    # torch.roll 사용하면 쉽게 구현 가능 (roll left by 1 on dim=0)
                    seq_buffer = torch.roll(seq_buffer, shifts=-1, dims=0)
                    # 마지막 행에 현재 시점의 입력을 넣음 (X_tensor[t]이 DEVICE에 있으므로 바로 대입)
                    seq_buffer[-1, :] = X_tensor[t]

            # preds: list of scalar tensors on DEVICE -> stack -> cpu numpy
            predictions = torch.stack(preds).unsqueeze(1).cpu().numpy()  # shape (T,1)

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
        # 최신 지하수위(latest_elev) = elev_lag_1 값
        # ---------------------------
        latest_elev = None
        if "elev_lag_1" in station_test.columns:
            latest_elev = float(station_test["elev_lag_1"].iloc[0])
            
            
        lower_arr, upper_arr = make_stable_interval(predictions_rescaled, latest_elev,
                                            k_std=1.5, k_range=0.25, pct_latest=0.01, min_band=0.02)

        # ---------------------------
        # 결과 반환
        # ---------------------------
        result = {
            "station": station,
            "num_predictions": len(predictions_rescaled),
            "latest_elev": latest_elev,
            "predicted_values": [
                {"datetime": t, "predicted_elev": float(v),
                 "lower_approx": float(l),
                "upper_approx": float(u)
                 }
                for t, v, l, u  in zip(timestamps, predictions_rescaled, lower_arr, upper_arr)
            ]
        }
        
        return JSONResponse(status_code= 200, content=result)

    except FileNotFoundError as e:
        return JSONResponse(status_code=404, content={"error": str(e)})
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})


@app.get("/api/v1/model/forecast/all")
def predict_all():
    try:
        final_results = predict_all_internal()
        return {
            "num_stations": len(final_results),
            "results": final_results
        }
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})
    
    
@app.get("/api/v1/model/analysis/summary")
def analyze_all_predictions():
    # ✅ 먼저 전체 예측 다시 가져오기
    all_pred = predict_all_internal()  # 너가 만든 함수 그대로 사용

    # results = all_pred["results"]  # {"1": {...}, "2": {...}, ...}

    analysis_list = []

    for station, info in all_pred.items():
        preds = [item["predicted_elev"] for item in info["predicted_values"]]

        if len(preds) == 0:
            continue

        first = preds[0]
        max_v = max(preds)
        min_v = min(preds)

        increase = max_v - first
        decrease = first - min_v
        range_val = max_v - min_v

        analysis_list.append({
            "station": station,
            "start_value": first,
            "max_value": max_v,
            "min_value": min_v,
            "increase_if_rainfall": increase,
            "decrease_if_drought": decrease,
            "range_variation": range_val
        })

    # ✅ Top5 계산
    top5_rain = sorted(analysis_list, key=lambda x: x["increase_if_rainfall"], reverse=True)[:5]
    top5_drought = sorted(analysis_list, key=lambda x: x["decrease_if_drought"], reverse=True)[:5]
    top5_variation = sorted(analysis_list, key=lambda x: x["range_variation"], reverse=True)[:5]

    return {
        "num_stations": len(analysis_list),
        "top5_rainfall_increase": top5_rain,
        "top5_drought_decrease": top5_drought,
        "top5_largest_variation": top5_variation,
        "stations_analisys" : analysis_list
    }
