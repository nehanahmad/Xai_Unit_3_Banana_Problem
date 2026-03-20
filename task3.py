import torch
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import matplotlib.pyplot as plt
import numpy as np
import requests
from io import BytesIO

# Load pretrained ResNet18
model = models.resnet18(pretrained=True)
model.eval()

# Hook to extract feature maps from layer4
feature_maps = {}

def hook_fn(module, input, output):
    feature_maps['layer4'] = output.detach()

# Register hook on layer4
hook = model.layer4.register_forward_hook(hook_fn)

# Load a banana image (use any banana image you have)
# Option 1: From URL

# Or use your own: img = Image.open("banana.jpg")

# Download image

img = Image.open('banana.jpg')

# Preprocess image
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
])

input_tensor = transform(img).unsqueeze(0)  # Shape: [1, 3, 224, 224]

# Forward pass
with torch.no_grad():
    output = model(input_tensor)

# Remove hook
hook.remove()

# Get feature maps from layer4
fmaps = feature_maps['layer4']  # Shape: [1, 512, 7, 7]
print(f"Feature map shape: {fmaps.shape}")

# Step 3: Find channel with maximum average activation
avg_activations = fmaps[0].mean(dim=(1, 2))  # Average over spatial dims
best_channel = avg_activations.argmax().item()
print(f"Channel with max average activation: {best_channel}")
print(f"Max activation value: {avg_activations[best_channel]:.4f}")

# Step 4: Visualize that feature map
best_fmap = fmaps[0, best_channel].numpy()

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# Original image
axes[0].imshow(img.resize((224, 224)))
axes[0].set_title('Original Banana Image')
axes[0].axis('off')

# Best feature map
im = axes[1].imshow(best_fmap, cmap='hot')
axes[1].set_title(f'Layer4 - Channel {best_channel}\n(Max Avg Activation)')
axes[1].axis('off')
plt.colorbar(im, ax=axes[1])

# Overlay feature map on original image
fmap_resized = np.array(Image.fromarray(best_fmap).resize((224, 224)))
fmap_normalized = (fmap_resized - fmap_resized.min()) / (fmap_resized.max() - fmap_resized.min())
axes[2].imshow(img.resize((224, 224)))
axes[2].imshow(fmap_normalized, cmap='hot', alpha=0.5)
axes[2].set_title(f'Feature Map Overlay\nChannel {best_channel}')
axes[2].axis('off')

plt.suptitle('Task 3: Network Dissection - ResNet18 Layer4 Feature Maps', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('task3_feature_maps.png', dpi=150, bbox_inches='tight')
plt.show()

# Print top 5 most activated channels
top5 = avg_activations.topk(5)
print("\nTop 5 most activated channels:")
for i, (val, idx) in enumerate(zip(top5.values, top5.indices)):
    print(f"  Rank {i+1}: Channel {idx.item()} — Avg activation: {val.item():.4f}")

# Get predicted class
predicted_class = output.argmax(1).item()
print(f"\nPredicted ImageNet class index: {predicted_class}")