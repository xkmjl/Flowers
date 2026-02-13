import io
from fastapi import FastAPI, File, UploadFile, HTTPException
import uvicorn
from PIL import Image
import torch
import torch.nn as nn
from torchvision import transforms



class CheckImage(nn.Module):
  def __init__(self):
    super().__init__()
    self.first = nn.Sequential(
      nn.Conv2d(3, 16, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.MaxPool2d(2),

      nn.Conv2d(16, 32, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.MaxPool2d(2),

      nn.Conv2d(32, 64, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.MaxPool2d(2),

      nn.Conv2d(64, 128, kernel_size=3, padding=1),
      nn.ReLU(),
      nn.MaxPool2d(2),

    )

    self.second = nn.Sequential(
        nn.Flatten(),
        nn.Linear(128 * 8* 8, 256),
        nn.ReLU(),
        nn.Linear(256, 5)
    )

  def forward(self, x):
    x = self.first(x)
    x= self.second(x)
    return x



transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = CheckImage().to(device)
model.load_state_dict(torch.load('flower_predict.pth', map_location=device))
model.eval()

classes = ['daisy', 'dandelion', 'rose', 'sunflower', 'tulip']



app = FastAPI()


@app.post('/predict/')
async def check_image(file: UploadFile = File(...)):
    try:
        image_data = await file.read()
        if not image_data:
            raise HTTPException(status_code=404, detail='File not fount')

        img = Image.open(io.BytesIO(image_data))
        img_tensor = transform(img).unsqueeze(0).to(device)

        y_pred = model(img_tensor)
        pred = y_pred.argmax(dim=1).sum().item()

        result = classes[pred]
        return f'Answer: {result}'
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8000)