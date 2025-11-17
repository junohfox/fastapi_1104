"""
pip install gradio pandas numpy matplotlib pillow
"""

import gradio as gr
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from datetime import datetime
import io
import importlib.util
from PIL import Image

spec = importlib.util.spec_from_file_location("module_1105a", "1105a.py")
module_1105a = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module_1105a)

predict_all_internal = module_1105a.predict_all_internal
preprocess_realtime_data = module_1105a.preprocess_realtime_data

def visualize_predictions(station_code: str):
    try:
        all_results = predict_all_internal()
        
        if station_code not in all_results:
            return None, f"관측소 {station_code}의 데이터를 찾을 수 없습니다."
        
        station_data = all_results[station_code]
        predicted_values = station_data["predicted_values"]
        
        if not predicted_values:
            return None, "예측 데이터가 없습니다."
        
        df = pd.DataFrame(predicted_values)
        df['datetime'] = pd.to_datetime(df['datetime'])
        
        fig, ax = plt.subplots(figsize=(12, 6))
        ax.plot(df['datetime'], df['predicted_elev'], 
                color='#2E86AB', linewidth=2, label='예측 수위')
        ax.set_xlabel('날짜', fontsize=12)
        ax.set_ylabel('수위 (m)', fontsize=12)
        ax.set_title(f'관측소 {station_code} - 지하수위 예측', fontsize=14, fontweight='bold')
        ax.grid(True, alpha=0.3)
        ax.legend()
        
        ax.xaxis.set_major_locator(mdates.AutoDateLocator())
        ax.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m-%d %H:%M'))
        plt.xticks(rotation=45)
        plt.tight_layout()
        
        buf = io.BytesIO()
        plt.savefig(buf, format='png', dpi=100, bbox_inches='tight')
        buf.seek(0)
        img = Image.open(buf)
        plt.close()
        
        latest_elev = station_data.get("latest_elev")
        latest_elev_str = f"{latest_elev:.2f}" if latest_elev is not None else "N/A"
        
        stats = f"""
관측소 {station_code} 예측 통계
- 최신 수위: {latest_elev_str} m (예측 전)
- 예측 기간: {len(predicted_values)} 시간
- 최대 예측 수위: {df['predicted_elev'].max():.2f} m
- 최소 예측 수위: {df['predicted_elev'].min():.2f} m
- 평균 예측 수위: {df['predicted_elev'].mean():.2f} m
"""
        
        return img, stats
        
    except Exception as e:
        return None, f"오류 발생: {str(e)}"


def get_station_list():
    try:
        all_results = predict_all_internal()
        stations = sorted([int(k) for k in all_results.keys() if k.isdigit()])
        return [str(s) for s in stations]
    except:
        return ["1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12"]


def create_gradio_interface():
    # 사용 가능한 관측소 목록
    available_stations = get_station_list()
    
    with gr.Blocks(title="지하수위 예측 시각화", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """
            # 지하수위 예측 시각화 대시보드
            
            관측소를 선택하면 해당 관측소의 지하수위 예측 결과를 시각화합니다.
            """
        )
        
        with gr.Row():
            with gr.Column(scale=1):
                station_dropdown = gr.Dropdown(
                    choices=available_stations,
                    label="관측소 선택",
                    value=available_stations[0] if available_stations else "1",
                    interactive=True
                )
                visualize_btn = gr.Button("시각화", variant="primary", size="lg")
                
            with gr.Column(scale=2):
                stats_output = gr.Markdown(label="통계 정보")
        
        image_output = gr.Image(label="예측 결과 그래프", type="pil")
        
        visualize_btn.click(
            fn=visualize_predictions,
            inputs=station_dropdown,
            outputs=[image_output, stats_output]
        )
        
        # 자동으로 첫 번째 관측소 시각화
        demo.load(
            fn=visualize_predictions,
            inputs=station_dropdown,
            outputs=[image_output, stats_output]
        )
    
    return demo


if __name__ == "__main__":
    demo = create_gradio_interface()
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
