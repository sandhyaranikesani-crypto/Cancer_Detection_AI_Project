# 🚀 Deploy Cancer Detection AI to Public URL

## ⚡ Fastest Method: Replit (5 Minutes)

### 1. Go to replit.com
### 2. Create New Python Repl
### 3. Copy these files:

#### main.py (Flask App)
```python
from flask import Flask, request, render_template_string, jsonify
import torch
import torch.nn as nn
import torchvision.models as models
from PIL import Image
import io
import base64
import torchvision.transforms as transforms

app = Flask(__name__)

# Model setup
device = torch.device('cpu')
class CancerModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = models.resnet50(weights=None)
        self.backbone.fc = nn.Linear(2048, 2)
    
    def forward(self, x):
        return self.backbone(x)

model = CancerModel()
model.load_state_dict(torch.load('model.pth', map_location=device))
model.eval()

def process_image(image_bytes):
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
    ])
    image = Image.open(io.BytesIO(image_bytes)).convert('RGB')
    return transform(image).unsqueeze(0)

@app.route('/')
def home():
    return render_template_string(HTML_TEMPLATE)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        file = request.files['file']
        image_bytes = file.read()
        tensor = process_image(image_bytes)
        
        with torch.no_grad():
            outputs = model(tensor)
            probs = torch.softmax(outputs, dim=1)
            pred_class = 'Malignant' if torch.argmax(probs).item() == 1 else 'Benign'
            confidence = torch.max(probs).item() * 100
            
        return jsonify({
            'success': True,
            'predicted_class': pred_class,
            'confidence': round(confidence, 2),
            'probabilities': {
                'benign': round(probs[0][0].item() * 100, 2),
                'malignant': round(probs[0][1].item() * 100, 2)
            }
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)})

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8080)

HTML_TEMPLATE = '''
<!DOCTYPE html>
<html>
<head>
    <title>Cancer Detection AI</title>
    <style>
        body { font-family: Arial; background: linear-gradient(135deg, #667eea, #764ba2); margin: 0; padding: 20px; }
        .container { max-width: 800px; margin: 0 auto; background: white; padding: 40px; border-radius: 20px; }
        .upload-area { border: 3px dashed #667eea; padding: 40px; text-align: center; margin: 20px 0; border-radius: 15px; }
        .btn { background: #667eea; color: white; padding: 15px 30px; border: none; border-radius: 25px; cursor: pointer; font-size: 16px; }
        .result { padding: 20px; margin: 20px 0; border-radius: 15px; text-align: center; }
        .success { background: #d4edda; color: #155724; }
        .warning { background: #fff3cd; color: #856404; }
    </style>
</head>
<body>
    <div class="container">
        <h1>🔬 Cancer Detection AI</h1>
        <div class="upload-area" id="dropZone">
            <p>📸 Drag & Drop Image Here</p>
            <input type="file" id="fileInput" accept="image/*" style="display:none;">
            <button class="btn" onclick="document.getElementById('fileInput').click()">Choose Image</button>
        </div>
        <button class="btn" onclick="analyze()" id="analyzeBtn" disabled>Analyze Image</button>
        <div id="result"></div>
    </div>

    <script>
        let selectedFile = null;
        const dropZone = document.getElementById('dropZone');
        const fileInput = document.getElementById('fileInput');
        
        dropZone.onclick = () => fileInput.click();
        fileInput.onchange = (e) => handleFile(e.target.files[0]);
        
        dropZone.ondragover = (e) => { e.preventDefault(); dropZone.style.background = '#f0f0f0'; };
        dropZone.ondragleave = () => dropZone.style.background = 'white';
        dropZone.ondrop = (e) => { e.preventDefault(); dropZone.style.background = 'white'; handleFile(e.dataTransfer.files[0]); };
        
        function handleFile(file) {
            selectedFile = file;
            document.getElementById('analyzeBtn').disabled = false;
        }
        
        async function analyze() {
            if (!selectedFile) return;
            
            const formData = new FormData();
            formData.append('file', selectedFile);
            
            const response = await fetch('/predict', { method: 'POST', body: formData });
            const result = await response.json();
            
            const resultDiv = document.getElementById('result');
            if (result.success) {
                resultDiv.className = `result ${result.predicted_class === 'Malignant' ? 'warning' : 'success'}`;
                resultDiv.innerHTML = `
                    <h3>Prediction: ${result.predicted_class}</h3>
                    <p>Confidence: ${result.confidence}%</p>
                    <p>Benign: ${result.probabilities.benign}% | Malignant: ${result.probabilities.malignant}%</p>
                `;
            } else {
                resultDiv.className = 'result';
                resultDiv.innerHTML = `<p style="color: red;">Error: ${result.error}</p>`;
            }
        }
    </script>
</body>
</html>
'''
```

### 4. Add requirements.txt:
```txt
flask==2.3.3
torch==2.0.1
torchvision==0.15.2
pillow==10.0.0
```

### 5. Click "Run" 
### 6. Get your public URL! 🎉

## 🌟 Your Public URL Will Be:
`https://yourproject.yourusername.repl.co`

## 📱 Share This URL:
- Works on mobile phones
- No installation needed
- Instant AI cancer detection
- Professional appearance

## 🔥 Alternative: PythonAnywhere
1. Sign up at pythonanywhere.com
2. Upload your project
3. Install dependencies
4. Configure web app
5. Get URL: `yourusername.pythonanywhere.com`

Choose any method and get your public URL in minutes! 🚀
