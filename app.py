import os
import urllib.request

import streamlit as st
from PIL import Image, ImageDraw
from ultralytics import YOLO

st.set_page_config(page_title="影像辨識輔助租車車損檢查", layout="wide")
st.title("影像辨識輔助租車車損檢查")
st.caption("模型標記候選、人工複核判定。公開資料靜態偵測展示，非門市實測表現。")

NAMES_ZH = {
    "Front-Windscreen-Damage": "前擋風玻璃損傷", "Headlight-Damage": "頭燈損傷",
    "Major-Rear-Bumper-Dent": "後保桿大凹陷", "Rear-windscreen-Damage": "後擋風玻璃損傷",
    "RunningBoard-Dent": "側踏板凹陷", "Sidemirror-Damage": "後視鏡損傷",
    "Signlight-Damage": "方向燈損傷", "Taillight-Damage": "尾燈損傷",
    "bonnet-dent": "引擎蓋凹陷", "doorouter-dent": "車門凹陷",
    "doorouter-scratch": "車門刮痕", "fender-dent": "葉子板凹陷",
    "front-bumper-dent": "前保桿凹陷", "front-bumper-scratch": "前保桿刮痕",
    "medium-Bodypanel-Dent": "車身鈑件中凹陷", "paint-chip": "烤漆剝落",
    "paint-trace": "烤漆痕跡", "pillar-dent": "車柱凹陷",
    "quaterpanel-dent": "後葉子板凹陷", "rear-bumper-dent": "後保桿凹陷",
    "rear-bumper-scratch": "後保桿刮痕", "roof-dent": "車頂凹陷",
}

WEIGHTS_URL = "https://github.com/j3121515888-cloud/car-damage-demo/releases/download/v1/best.pt"

@st.cache_resource
def load_model():
    if not os.path.exists("best.pt"):
        urllib.request.urlretrieve(WEIGHTS_URL, "best.pt")
    return YOLO("best.pt")

model = load_model()
conf = st.slider("信心門檻", 0.05, 0.70, 0.25, 0.05)
uploaded = st.file_uploader("上傳車輛照片", type=["jpg", "jpeg", "png"])

if uploaded is None:
    st.info("上傳一張車輛照片開始偵測。刮痕類為已知弱類（訓練樣本不足），可能偵測不到。")
else:
    img = Image.open(uploaded).convert("RGB")
    result = model.predict(img, conf=conf, imgsz=640, verbose=False)[0]
    draw = ImageDraw.Draw(img)
    rows = []
    for box in result.boxes:
        cls = result.names[int(box.cls[0])]
        score = float(box.conf[0])
        x1, y1, x2, y2 = [float(v) for v in box.xyxy[0]]
        color = "green" if score >= 0.5 else "orange"
        draw.rectangle([x1, y1, x2, y2], outline=color, width=3)
        draw.text((x1, max(0, y1 - 14)), f"{cls} {score:.2f}", fill=color)
        rows.append({"類別": f"{NAMES_ZH.get(cls, cls)}（{cls}）",
                     "信心分數": round(score, 3),
                     "位置": f"({int(x1)},{int(y1)})-({int(x2)},{int(y2)})"})
    col1, col2 = st.columns(2)
    with col1:
        st.image(img, caption=f"複核候選 {len(rows)} 個", use_container_width=True)
    with col2:
        if rows:
            st.dataframe(rows, use_container_width=True)
            st.caption("綠框：信心 ≥0.5；橘框：0.25–0.5，優先人工複核。")
        else:
            st.warning("未偵測到損傷候選。可降低信心門檻再試；刮痕類為已知弱類（訓練樣本合計 39 個），降門檻也可能抓不到。")

st.divider()
st.caption("資料來源：Roboflow car-damage-zxk33（CC BY 4.0）；模型 YOLO26m，測試集 Precision 95.0%、Recall 72.1%、mAP@50 76.4%。")
