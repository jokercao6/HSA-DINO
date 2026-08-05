import os
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms, models
from PIL import Image
from tqdm import tqdm
import matplotlib.pyplot as plt
import json
import numpy as np
import torch.nn.functional as F
from scipy.stats import gaussian_kde

try:
    from torchvision.transforms import InterpolationMode
    BICUBIC = InterpolationMode.BICUBIC
except ImportError:
    BICUBIC = Image.BICUBIC

os.environ["CUDA_VISIBLE_DEVICES"] = "0"
device = 'cuda' if torch.cuda.is_available() else 'cpu'
num_gpus = torch.cuda.device_count()
print(f"Number of GPUs available: {num_gpus}")

# 数据集配置
DATASETS = {
    "artaxor": {
        "root": "/data/weihao/HSA-DINO-main/datas/ArTaxOr/",
        "train": "train/",
        "test": "test/"
    },
    # "dior": {
    #     "root": "/data/weihao/HSA-DINO-main/datas/DIOR/",
    #     "train": "train/new_train/",
    #     "test": "test/new_test/"
    # },
    # "uodd": {
    #     "root": "/data/weihao/HSA-DINO-main/datas/UODD/",
    #     "train": "train/",
    #     "test": "test/"
    # }
}

COCO = {
    "train": "/data/weihao/OV-DINO-main/datas/coco/train2017",
    "val": "/data/weihao/OV-DINO-main/datas/coco/val2017"
}

save_root_dir = "./ae_ckpt/sar"
os.makedirs(save_root_dir, exist_ok=True)


batch_size = 32
num_epochs = 24
lr = 0.001
test_interval = 5

class ImageDataset(Dataset):
    def __init__(self, img_dir, transform=None):
        self.img_dir = img_dir
        self.transform = transform
        self.img_files = [f for f in os.listdir(img_dir) if f.endswith(('.jpg', '.jpeg', '.png'))]

    def __len__(self):
        return len(self.img_files)

    def __getitem__(self, idx):
        img_path = os.path.join(self.img_dir, self.img_files[idx])
        img = Image.open(img_path).convert('RGB')
        if self.transform:
            img = self.transform(img)
        return img

transform = transforms.Compose([
    transforms.Resize(224, interpolation=BICUBIC),
    # transforms.Resize((n_px,n_px), interpolation=BICUBIC),
    transforms.CenterCrop(224),
    # transforms.RandomApply([transforms.GaussianBlur(kernel_size=(5, 5))], p=0.3),
    lambda image: image.convert("RGB"),
    transforms.ToTensor(),
    transforms.Normalize((0.48145466, 0.4578275, 0.40821073),(0.26862954,0.26130258, 0.27577711)),
    ])

def get_style_vector(feat):
    # feat: (B, C)
    mu = feat.mean(dim=1)    # shape: [B]
    sigma = feat.std(dim=1)  # shape: [B]
    style_vec = torch.cat([mu.unsqueeze(1), sigma.unsqueeze(1)], dim=1) # shape: [B, 2]
    return style_vec

class SAR(nn.Module):
    def __init__(self, feature_dim=2048):
        super(SAR, self).__init__()
        self.encoder = nn.Sequential(
            nn.Linear(feature_dim, 512),
            nn.ReLU(),
            nn.Linear(512, 256),
            nn.ReLU()
        )
        self.decoder = nn.Sequential(
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, feature_dim)
        )

    def forward(self, x):
        mu = x.mean(dim=1, keepdim=True)   # [B, 1]
        sigma = x.std(dim=1, keepdim=True) # [B, 1]

        content = (x - mu) / (sigma + 1e-5)

        z = self.encoder(content)
        recon_content = self.decoder(z)
        # 4. 用原始风格恢复原始特征空间
        recon_x = recon_content * sigma + mu

        return recon_x

class FeatureExtractor(nn.Module):
    def __init__(self):
        super().__init__()
        backbone = models.resnet50(pretrained=True)
        # backbone = models.resnet18(pretrained=True)
        backbone.fc = nn.Identity()
        self.backbone = backbone
        self.output_dim = 2048
        # self.output_dim = 512

    def forward(self, x):
        return self.backbone(x)
    

for dataset_name, cfg in DATASETS.items():
    print(f"\n{'='*30}\n开始处理数据集: {dataset_name}\n{'='*30}")
    save_dir = os.path.join(save_root_dir, f"res50_style2_ae_{dataset_name}")
    os.makedirs(save_dir, exist_ok=True)

    train_dir = os.path.join(cfg["root"], cfg["train"])
    test_dir = os.path.join(cfg["root"], cfg["test"])

    train_dataset = ImageDataset(train_dir, transform=transform)
    test_dataset = ImageDataset(test_dir, transform=transform)
    coco_train_dataset = ImageDataset(COCO["train"], transform=transform)
    coco_val_dataset = ImageDataset(COCO["val"], transform=transform)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=64, pin_memory=True)
    train_loader_test = DataLoader(train_dataset, batch_size=1, shuffle=False, num_workers=64, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=1, shuffle=False, num_workers=64, pin_memory=True)
    coco_train_loader = DataLoader(coco_train_dataset, batch_size=1, shuffle=False, num_workers=64, pin_memory=True)
    coco_val_loader = DataLoader(coco_val_dataset, batch_size=1, shuffle=False, num_workers=64, pin_memory=True)

    feature_extractor = FeatureExtractor().to(device)
    feature_extractor.eval()
    feature_dim = feature_extractor.output_dim  # 自动获取 feature_dim

    ae = SAR(feature_dim=feature_dim).to(device)
    optimizer = optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    criterion = nn.MSELoss()

    train_epoch_losses = []
    val_epoch_losses = []
    # 训练
    for epoch in range(num_epochs):
        ae.train()
        running_loss = 0.0
        prog_bar = tqdm(train_loader, desc=f"{dataset_name} Epoch {epoch+1}/{num_epochs}")

        for images in prog_bar:
            images = images.to(device)
            with torch.no_grad():
                feats = feature_extractor(images)  # [B, 2048]

            recon = ae(feats)
            loss = criterion(recon, feats)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            running_loss += loss.item()
            prog_bar.set_postfix(loss=loss.item())

        avg_train_loss = running_loss / len(train_loader)
        train_epoch_losses.append(avg_train_loss)
        print(f"Epoch {epoch+1} Train Loss: {avg_train_loss:.6f}")

        # 测试集评估
        if (epoch + 1) % test_interval == 0:
            ae.eval()
            val_losses = []
            with torch.no_grad():
                for images in tqdm(test_loader, desc=f"{dataset_name} Testing at Epoch {epoch+1}"):
                    images = images.to(device)
                    feats = feature_extractor(images)
                    recon = ae(feats)
                    val_loss = criterion(recon, feats)
                    val_losses.append(val_loss.item())

            avg_val_loss = np.mean(val_losses)
            val_epoch_losses.append((epoch+1, avg_val_loss))
            print(f"Epoch {epoch+1} Validation Loss: {avg_val_loss:.6f}")
    # 保存模型
    torch.save(ae.state_dict(), os.path.join(save_dir, f'trained_ae_{dataset_name}.pth'))
    print("训练完成并保存模型！✅")

    # 评估重构误差
    def compute_recon_errors(loader, name):
        recon_errors = []
        for images in tqdm(loader, desc=f"{dataset_name}: Extracting {name} Errors"):
            images = images.to(device)
            with torch.no_grad():
                feats = feature_extractor(images)
                recon= ae(feats)
                val_loss = criterion(recon, feats)
                recon_errors.append(val_loss.item())
        return recon_errors

    train_errors = compute_recon_errors(train_loader_test, "Train Set")
    test_errors = compute_recon_errors(test_loader, "Test Set")
    coco_train_errors = compute_recon_errors(coco_train_loader, "COCO train Set")
    coco_val_errors = compute_recon_errors(coco_val_loader, "COCO val Set")

    recon_error_file = os.path.join(save_dir, f"ae_{dataset_name}_recon_errors.json")
    with open(recon_error_file, 'w') as f:
        json.dump({
            "train_errors": train_errors,
            "test_errors": test_errors,
            "coco_train_errors": coco_train_errors,
            "coco_val_errors": coco_val_errors
        }, f)
    print(f"保存重构误差日志到 {recon_error_file}")

    # 绘制对比图
    all_errors = train_errors + test_errors + coco_train_errors + coco_val_errors
    bins = np.linspace(0, max(all_errors), 100)
    x_grid = np.linspace(0, max(all_errors), 1000)

    plt.figure(figsize=(20, 6))
    plt.subplot(1, 2, 1)
    in_errors = train_errors + test_errors
    coco_errors = coco_train_errors + coco_val_errors
    plt.hist(in_errors, bins=bins, alpha=0.3, label=f'{dataset_name} (Train+Test)')
    plt.hist(coco_errors, bins=bins, alpha=0.3, label='COCO (Train+Val)')
    kde_in = gaussian_kde(in_errors)
    kde_coco = gaussian_kde(coco_errors)
    plt.plot(x_grid, kde_in(x_grid) * len(in_errors) * (bins[1] - bins[0]), linestyle='--', linewidth=2, label=f'{dataset_name} Smooth Outline')
    plt.plot(x_grid, kde_coco(x_grid) * len(coco_errors) * (bins[1] - bins[0]), linestyle='--', linewidth=2, label='COCO Smooth Outline')
    plt.xlabel("Reconstruction Error (MSE Loss)")
    plt.ylabel("Frequency")
    plt.title("Reconstruction Error Distribution: Two Datasets")
    plt.legend()
    plt.grid()

    plt.subplot(1, 2, 2)
    plt.hist(train_errors, bins=bins, alpha=0.3, label='Train Set')
    plt.hist(test_errors, bins=bins, alpha=0.3, label='Test Set')
    plt.hist(coco_train_errors, bins=bins, alpha=0.3, label='COCO Train Set')
    plt.hist(coco_val_errors, bins=bins, alpha=0.3, label='COCO Val Set')
    kde_train = gaussian_kde(train_errors)
    kde_test = gaussian_kde(test_errors)
    kde_coco_train = gaussian_kde(coco_train_errors)
    kde_coco_val = gaussian_kde(coco_val_errors)
    plt.plot(x_grid, kde_train(x_grid) * len(train_errors) * (bins[1] - bins[0]), linestyle='--', linewidth=2, label='Train Smooth')
    plt.plot(x_grid, kde_test(x_grid) * len(test_errors) * (bins[1] - bins[0]), linestyle='--', linewidth=2, label='Test Smooth')
    plt.plot(x_grid, kde_coco_train(x_grid) * len(coco_train_errors) * (bins[1] - bins[0]), linestyle='--', linewidth=2, label='COCO Train Smooth')
    plt.plot(x_grid, kde_coco_val(x_grid) * len(coco_val_errors) * (bins[1] - bins[0]), linestyle='--', linewidth=2, label='COCO Val Smooth')
    plt.xlabel("Reconstruction Error (MSE Loss)")
    plt.ylabel("Frequency")
    plt.title("Reconstruction Error Distribution: Four Subsets")
    plt.legend()
    plt.grid()
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"ae_{dataset_name}_recon_error_distribution.png"))
    plt.show()
    print(f"保存频次图到 {save_dir}/ae_{dataset_name}_recon_error_distribution.png ✅")

    # 只绘测试集
    plt.figure(figsize=(10, 6))
    plt.hist(test_errors, bins=bins, alpha=0.3, label=f'{dataset_name}')
    plt.hist(coco_val_errors, bins=bins, alpha=0.3, label='COCO')
    kde_test = gaussian_kde(test_errors)
    kde_coco_val = gaussian_kde(coco_val_errors)
    plt.plot(x_grid, kde_test(x_grid) * len(test_errors) * (bins[1] - bins[0]), linestyle='--', linewidth=2, label=f'{dataset_name} Smooth')
    plt.plot(x_grid, kde_coco_val(x_grid) * len(coco_val_errors) * (bins[1] - bins[0]), linestyle='--', linewidth=2, label='COCO Smooth')
    plt.xlabel("Reconstruction Error (MSE Loss)")
    plt.ylabel("Frequency")
    plt.title("Reconstruction Error Distribution: Test Sets Only")
    plt.legend()
    plt.grid()
    if dataset_name in ['artaxor', 'dior']:
        plt.ylim(0, 400)
        plt.xlim(0, 0.15)
    else:
        plt.ylim(0, 20)
        plt.xlim(0, 0.06)
    # plt.ylim(0, 400)
    # plt.xlim(0, 0.15)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, f"ae_{dataset_name}_recon_error_distribution_test_only.png"))
    plt.show()
    print(f"保存频次图到 {save_dir}/ae_{dataset_name}_recon_error_distribution_test_only.png ✅")

    # 保存 loss 日志
    full_loss_log = {
        "train_epoch_losses": train_epoch_losses,
        "val_epoch_losses": val_epoch_losses
    }
    loss_log_file = os.path.join(save_dir, f"ae_{dataset_name}_full_loss_log.json")
    with open(loss_log_file, 'w') as f:
        json.dump(full_loss_log, f)
    print(f"保存训练&验证Loss日志到 {loss_log_file}")
