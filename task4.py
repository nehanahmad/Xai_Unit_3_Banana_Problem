import torch
import torchvision.models as models
import torchvision.transforms as transforms
import torch.nn as nn
from PIL import Image
import numpy as np
import matplotlib.pyplot as plt
import shap
from tqdm import tqdm
from scipy.ndimage import gaussian_filter

# ── Device Setup ──────────────────────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

# ── Custom BasicBlock (no inplace ops) ───────────────────────────────────────
class BasicBlockNoInplace(nn.Module):
    expansion = 1

    def __init__(self, original_block):
        super().__init__()
        self.conv1 = original_block.conv1
        self.bn1 = original_block.bn1
        self.relu = nn.ReLU(inplace=False)
        self.conv2 = original_block.conv2
        self.bn2 = original_block.bn2
        self.downsample = original_block.downsample
        self.stride = original_block.stride

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        out = out + identity
        out = self.relu(out)
        return out

# ── Model with tqdm progress tracking ────────────────────────────────────────
class ProgressResNet(nn.Module):
    def __init__(self, model, total):
        super().__init__()
        self.model = model
        self.pbar = tqdm(total=total, desc="Computing SHAP",
                         unit="pass", colour="green")

    def forward(self, x):
        self.pbar.update(1)
        return self.model(x)

    def close(self):
        self.pbar.close()

# ── Load Model ────────────────────────────────────────────────────────────────
base_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
base_model.eval()

for layer_name in ['layer1', 'layer2', 'layer3', 'layer4']:
    layer = getattr(base_model, layer_name)
    for i, block in enumerate(layer):
        layer[i] = BasicBlockNoInplace(block)

for module in base_model.modules():
    if isinstance(module, nn.ReLU):
        module.inplace = False

base_model = base_model.to(device)
base_model.eval()

# ── Load & Preprocess Image ───────────────────────────────────────────────────
img = Image.open("banana.jpg").convert('RGB').resize((224, 224))

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

input_tensor = transform(img).unsqueeze(0).to(device)

# ── ImageNet Mean Background (proper baseline) ────────────────────────────────
background = torch.zeros((5, 3, 224, 224))
background[:, 0, :, :] = 0.485   # ImageNet mean R
background[:, 1, :, :] = 0.456   # ImageNet mean G
background[:, 2, :, :] = 0.406   # ImageNet mean B
background = background.to(device)
print("Using ImageNet mean as background baseline ✅")

# ── SHAP DeepExplainer ────────────────────────────────────────────────────────
total_passes = 5 * 1
progress_model = ProgressResNet(base_model, total=total_passes)

print("Creating SHAP explainer...")
explainer = shap.DeepExplainer(progress_model, background)

print("Computing SHAP values...")
shap_values, indexes = explainer.shap_values(
    input_tensor,
    ranked_outputs=1,
    output_rank_order="max",
    check_additivity=False
)

progress_model.close()

predicted_class = indexes[0][0].item()
print(f"\nPredicted class index: {predicted_class}")

# ── Process SHAP Values ───────────────────────────────────────────────────────
img_np = np.array(img)

shap_for_class = shap_values[0][0]              # (224, 224, 1)
shap_aggregated = shap_for_class.sum(axis=-1)   # (224, 224)

# Normalize
def normalize_shap(arr):
    arr = arr - arr.mean()
    std = arr.std()
    arr = arr / (std + 1e-8)
    return arr

shap_aggregated = normalize_shap(shap_aggregated)

# Smooth out noise
shap_aggregated = gaussian_filter(shap_aggregated, sigma=3)

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 4, figsize=(20, 5))

# 1. Original image
axes[0].imshow(img_np)
axes[0].set_title('Original Banana Image')
axes[0].axis('off')

# 2. Full SHAP heatmap
vmax = np.percentile(np.abs(shap_aggregated), 99)
im = axes[1].imshow(shap_aggregated, cmap='RdBu_r', vmin=-vmax, vmax=vmax)
axes[1].set_title(f'SHAP Values\n(Class {predicted_class})')
axes[1].axis('off')
plt.colorbar(im, ax=axes[1], fraction=0.046)

# 3. Positive contributions (red)
positive_shap = np.where(shap_aggregated > 0, shap_aggregated, 0)
axes[2].imshow(img_np)
axes[2].imshow(positive_shap, cmap='Reds', alpha=0.7,
               vmin=0, vmax=np.percentile(positive_shap, 99))
axes[2].set_title('Positive Contributions\n(Red = Supports Prediction)')
axes[2].axis('off')

# 4. Negative contributions (blue)
negative_shap = np.where(shap_aggregated < 0, -shap_aggregated, 0)
axes[3].imshow(img_np)
axes[3].imshow(negative_shap, cmap='Blues', alpha=0.7,
               vmin=0, vmax=np.percentile(negative_shap, 99))
axes[3].set_title('Negative Contributions\n(Blue = Against Prediction)')
axes[3].axis('off')

plt.suptitle('Task 4: SHAP DeepExplainer — Banana Image Explanation',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('task4_shap_explanation.png', dpi=150, bbox_inches='tight')
plt.show()
print("Done! Saved as task4_shap_explanation.png")