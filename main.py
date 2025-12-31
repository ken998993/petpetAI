from fastapi import FastAPI, File, UploadFile, HTTPException
import torch
import cv2
import numpy as np
from PIL import Image
import io
from model_unet import UNet  # 導入模型架構

app = FastAPI(title="PetEye-AI: Canine Ocular Diagnostic API")

# 設定設備與加載模型
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
# DogEyeSeg4 包含：背景, 角膜混濁, 結膜紅腫, 流淚, 異常突出物 (共5類)
model = UNet(n_channels=3, n_classes=5) 
# 注意：你需要將訓練好的權重放在此路徑
# model.load_state_dict(torch.load("models/dogeyeseg_v1.pth", map_location=device))
model.to(device)
model.eval()

LABELS = ["Healthy", "Corneal Cloudiness", "Scleral Redness", "Excessive Tearing", "Mass Protrusion"]

@app.post("/predict")
async def predict_eye_health(file: UploadFile = File(...)):
    # 1. 讀取圖片
    data = await file.read()
    image = Image.open(io.BytesIO(data)).convert('RGB')
    ori_w, ori_h = image.size
    
    # 2. 預處理 (Resize 到模型要求的 224x224)
    img_input = image.resize((224, 224))
    img_np = np.array(img_input).transpose(2, 0, 1) / 255.0
    img_tensor = torch.FloatTensor(img_np).unsqueeze(0).to(device)

    # 3. 推論
    with torch.no_grad():
        output = model(img_tensor)
        mask = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()

    # 4. 分析結果 (模仿 TTcare 熱點統計)
    diagnosis_results = []
    for i in range(1, 5): # 跳過背景
        score = np.sum(mask == i) / mask.size
        if score > 0.01: # 門檻值：受損區域超過 1% 則判定為有病
            diagnosis_results.append({
                "symptom": LABELS[i],
                "severity": "High" if score > 0.1 else "Low",
                "area_ratio": round(score, 4)
            })

    return {
        "status": "Success",
        "has_abnormality": len(diagnosis_results) > 0,
        "results": diagnosis_results if diagnosis_results else "Eyes appear healthy",
        "instruction": "If symptoms persist, please consult a vet."
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)