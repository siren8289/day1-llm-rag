import sys, logging, yaml, warnings
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error

warnings.filterwarnings('ignore')

# ===== 로깅 설정 =====
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] %(message)s',
    handlers=[
        logging.FileHandler('logs/training.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

# ===== 설정 로드 =====
with open('config.yaml', 'r') as f:
    config = yaml.safe_load(f)

Path(config['paths']['model_save']).mkdir(parents=True, exist_ok=True)
Path(config['paths']['figures_save']).mkdir(parents=True, exist_ok=True)
Path(config['paths']['logs']).mkdir(parents=True, exist_ok=True)

logger.info("="*60)
logger.info("🚀 DAY 1: 모델 훈련 시작")
logger.info("="*60)

# ===== 데이터 로드 =====
try:
    data = pd.read_csv(config['data']['raw_path'])
    logger.info(f"✅ 데이터 로드: {data.shape}")
except FileNotFoundError:
    logger.error(f"❌ 파일 없음: {config['data']['raw_path']}")
    sys.exit(1)

# EDA
print(f"\n📊 데이터셋:\n{data.head()}\n{data.describe()}\n")

# ===== 전처리 =====
target_col = 'price'  # 🔴 자신의 타겟 컬럼명으로 변경
X = data.drop(target_col, axis=1).values
y = data[target_col].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=config['data']['test_size'], 
    random_state=config['data']['random_seed']
)

scaler = StandardScaler()
X_train = torch.FloatTensor(scaler.fit_transform(X_train))
X_test = torch.FloatTensor(scaler.transform(X_test))
y_train = torch.FloatTensor(y_train).unsqueeze(1)
y_test = torch.FloatTensor(y_test).unsqueeze(1)

logger.info(f"✅ 전처리 완료: Train {X_train.shape}, Test {X_test.shape}")

# ===== 모델 정의 =====
class LinearModel(nn.Module):
    def __init__(self, input_size):
        super().__init__()
        self.linear = nn.Linear(input_size, 1)
    
    def forward(self, x):
        return self.linear(x)

model = LinearModel(X_train.shape[1])
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model.to(device)

logger.info(f"✅ 모델 생성 (Device: {device})")

# ===== 훈련 =====
loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=config['model']['learning_rate'])

X_train, y_train = X_train.to(device), y_train.to(device)
X_test, y_test = X_test.to(device), y_test.to(device)

train_losses, test_losses = [], []
logger.info(f"\n🏋️  훈련 시작 (Epochs: {config['model']['num_epochs']})\n")

for epoch in range(config['model']['num_epochs']):
    # 훈련
    model.train()
    y_pred = model(X_train)
    loss = loss_fn(y_pred, y_train)
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    # 평가
    model.eval()
    with torch.no_grad():
        y_pred_test = model(X_test)
        loss_test = loss_fn(y_pred_test, y_test)
    
    train_losses.append(loss.item())
    test_losses.append(loss_test.item())
    
    if (epoch + 1) % 20 == 0:
        logger.info(f"Epoch [{epoch+1}] Train: {loss.item():.6f} | Test: {loss_test.item():.6f}")

logger.info("✅ 훈련 완료\n")

# ===== 평가 =====
model.eval()
with torch.no_grad():
    y_train_pred = model(X_train).cpu().numpy()
    y_test_pred = model(X_test).cpu().numpy()

train_mse = mean_squared_error(y_train.cpu().numpy(), y_train_pred)
test_mse = mean_squared_error(y_test.cpu().numpy(), y_test_pred)
test_r2 = r2_score(y_test.cpu().numpy(), y_test_pred)

logger.info("🎯 평가 결과")
logger.info(f"   Train MSE: {train_mse:.6f}")
logger.info(f"   Test MSE: {test_mse:.6f}")
logger.info(f"   Test R²: {test_r2:.6f}\n")

# ===== 시각화 =====
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_losses, label='Train')
plt.plot(test_losses, label='Test')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.title('Training History')
plt.legend()

plt.subplot(1, 2, 2)
plt.scatter(y_test.cpu().numpy(), y_test_pred, alpha=0.6)
plt.plot([y_test.cpu().numpy().min(), y_test.cpu().numpy().max()],
         [y_test.cpu().numpy().min(), y_test.cpu().numpy().max()], 'r--')
plt.xlabel('실제값')
plt.ylabel('예측값')
plt.title('Predictions')

plt.tight_layout()
plt.savefig(f"{config['paths']['figures_save']}/results.png", dpi=300)
logger.info(f"✅ 그래프 저장: {config['paths']['figures_save']}/results.png")
plt.close()

# ===== 저장 =====
torch.save(model.state_dict(), f"{config['paths']['model_save']}/model.pth")
pd.DataFrame({
    'metric': ['Train MSE', 'Test MSE', 'Test R²'],
    'value': [train_mse, test_mse, test_r2]
}).to_csv(f"{config['paths']['model_save']}/metrics.csv", index=False)

logger.info(f"✅ 모델 저장: {config['paths']['model_save']}/model.pth")
logger.info("="*60)
logger.info("✅ 모든 작업 완료!")
logger.info("="*60)