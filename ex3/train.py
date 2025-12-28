import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from torchvision import datasets, transforms
import numpy as np
import matplotlib.pyplot as plt
import os
import random
from collections import Counter
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
BATCH_SIZE = 32
EPOCHS = 50
LR = 1e-3
LOG_DIR = "logs_crnn"
MODEL_PATH = "crnn_mnist.pt"
os.makedirs(LOG_DIR, exist_ok=True)

# 构造数字串数据集
transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.1307,), (0.3081,))
])
base_dataset = datasets.MNIST(root="data", train=True, transform=transform, download=True)

def create_sequence_sample(base_dataset, max_digits=20):
    num_digits = random.randint(2, max_digits)
    imgs, labels = [], []
    for _ in range(num_digits):
        img, label = random.choice(base_dataset)
        imgs.append(img.squeeze().numpy())
        labels.append(label)
    combined = np.hstack(imgs)
    combined = torch.tensor(combined, dtype=torch.float32).unsqueeze(0)
    return combined, torch.tensor(labels, dtype=torch.long)

class SequenceMNIST(Dataset):
    def __init__(self, base_dataset, n_samples=10000):
        self.samples = [create_sequence_sample(base_dataset) for _ in range(n_samples)]
    def __len__(self):
        return len(self.samples)
    def __getitem__(self, idx):
        return self.samples[idx]

def collate_fn(batch):
    imgs, labels = zip(*batch)
    # 记录每个样本的原始宽度
    original_widths = [img.shape[-1] for img in imgs]
    max_w = max(original_widths)
    padded_imgs = []
    for img in imgs:
        pad_w = max_w - img.shape[-1]
        padded = torch.nn.functional.pad(img, (0, pad_w, 0, 0), value=0)
        padded_imgs.append(padded)
    imgs_tensor = torch.stack(padded_imgs)
    return imgs_tensor, labels, original_widths

train_dataset = SequenceMNIST(base_dataset, n_samples=8000)
val_dataset = SequenceMNIST(base_dataset, n_samples=2000)
train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, collate_fn=collate_fn)
val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, collate_fn=collate_fn)

# 定义CRNN模型
class CRNN(nn.Module):
    def __init__(self, num_classes=10):
        super(CRNN, self).__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2),
            nn.Conv2d(32, 64, 3, 1, 1), nn.ReLU(), nn.MaxPool2d(2, 2)
        )
        # 经过两次 MaxPool2d(2,2)，高度从28变为7，宽度除以4
        self.rnn = nn.LSTM(64 * 7, 128, num_layers=2, bidirectional=True, batch_first=True)
        self.fc = nn.Linear(256, num_classes + 1)  # +1 for blank

    def forward(self, x, original_widths=None):
        """
        x: (B, 1, H, W)
        original_widths: 每个样本的原始宽度列表
        """
        conv_out = self.cnn(x)  # (B, 64, H/4, W/4)
        b, c, h, w = conv_out.size()
        
        # 计算每个样本经过CNN后的实际序列长度
        if original_widths is not None:
            # 经过两次 stride=2 的池化，宽度变为 original_width // 4
            output_lengths = torch.tensor(
                [max(1, ow // 4) for ow in original_widths], 
                dtype=torch.long
            )
        else:
            output_lengths = torch.full((b,), w, dtype=torch.long)
        
        # (B, C, H, W) -> (B, W, C, H) -> (B, W, C*H)
        conv_out = conv_out.permute(0, 3, 1, 2).contiguous()
        conv_out = conv_out.view(b, w, c * h)
        
        rnn_out, _ = self.rnn(conv_out)  # (B, W, 256)
        out = self.fc(rnn_out)  # (B, W, num_classes+1)
        
        return out.permute(1, 0, 2), output_lengths

model = CRNN().to(device)
criterion = nn.CTCLoss(blank=10, zero_infinity=True)
optimizer = optim.Adam(model.parameters(), lr=LR)

# 辅助函数
def labels_to_str(labels):
    return "".join([str(i.item()) for i in labels])

def decode_ctc(preds, output_lengths=None):
    """
    解码CTC输出
    preds: (T, B, C)
    output_lengths: 每个样本的有效输出长度
    """
    preds_argmax = preds.argmax(2).permute(1, 0).cpu().numpy()  # (B, T)
    results = []
    
    if output_lengths is None:
        output_lengths = [preds_argmax.shape[1]] * preds_argmax.shape[0]
    else:
        output_lengths = output_lengths.cpu().numpy()
    
    for seq, length in zip(preds_argmax, output_lengths):
        seq_out = []
        prev = -1
        for i, p in enumerate(seq[:length]):  # 只解码有效长度
            if p != prev and p != 10:  # 10 是 blank
                seq_out.append(str(p))
            prev = p
        results.append("".join(seq_out))
    return results

def compute_metrics(all_true_strs, all_pred_strs):
    # 整体匹配准确率
    exact_matches = sum(1 for t, p in zip(all_true_strs, all_pred_strs) if t == p)
    seq_accuracy = exact_matches / len(all_true_strs) if all_true_strs else 0
    
    #字符级指标
    total_chars = 0
    correct_chars = 0
    total_insertions = 0
    total_deletions = 0
    total_substitutions = 0
    
    for true_str, pred_str in zip(all_true_strs, all_pred_strs):
        # 使用动态规划计算编辑距离并获取对齐信息
        ops = edit_distance_ops(true_str, pred_str)
        total_chars += len(true_str)
        correct_chars += ops['correct']
        total_insertions += ops['insertions']
        total_deletions += ops['deletions']
        total_substitutions += ops['substitutions']
    
    # 字符级精确率: 正确预测的字符 / 预测的总字符数
    pred_total = correct_chars + total_substitutions + total_insertions
    char_precision = correct_chars / pred_total if pred_total > 0 else 0
    
    # 字符级召回率: 正确预测的字符 / 真实的总字符数
    char_recall = correct_chars / total_chars if total_chars > 0 else 0
    
    # 字符级F1
    char_f1 = 2 * char_precision * char_recall / (char_precision + char_recall) if (char_precision + char_recall) > 0 else 0
    
    #字符错误率 (CER)
    cer = (total_substitutions + total_deletions + total_insertions) / total_chars if total_chars > 0 else 0
    
    return {
        'seq_accuracy': seq_accuracy,
        'char_precision': char_precision,
        'char_recall': char_recall,
        'char_f1': char_f1,
        'cer': cer
    }

def edit_distance_ops(s1, s2):
    """
    计算编辑距离并返回各操作的数量
    s1: 真实字符串
    s2: 预测字符串
    """
    m, n = len(s1), len(s2)
    
    dp = [[None] * (n + 1) for _ in range(m + 1)]
    
    dp[0][0] = (0, 0, 0, 0, 0)
    for i in range(1, m + 1):
        dp[i][0] = (i, 0, 0, i, 0)  
    for j in range(1, n + 1):
        dp[0][j] = (j, 0, 0, 0, j) 
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if s1[i-1] == s2[j-1]:
                # 匹配
                prev = dp[i-1][j-1]
                dp[i][j] = (prev[0], prev[1] + 1, prev[2], prev[3], prev[4])
            else:
                # 替换
                sub = dp[i-1][j-1]
                sub_cost = (sub[0] + 1, sub[1], sub[2] + 1, sub[3], sub[4])
                
                # 删除
                delete = dp[i-1][j]
                del_cost = (delete[0] + 1, delete[1], delete[2], delete[3] + 1, delete[4])
                
                # 插入
                insert = dp[i][j-1]
                ins_cost = (insert[0] + 1, insert[1], insert[2], insert[3], insert[4] + 1)
                
                # 选择代价最小的操作
                dp[i][j] = min([sub_cost, del_cost, ins_cost], key=lambda x: x[0])
    
    result = dp[m][n]
    return {
        'correct': result[1],
        'substitutions': result[2],
        'deletions': result[3],
        'insertions': result[4]
    }

log_file = open(os.path.join(LOG_DIR, "training_log.txt"), "w")

train_losses, val_losses = [], []
seq_accuracies = []
char_precisions, char_recalls, char_f1s = [], [], []
cers = []

for epoch in range(EPOCHS):
    model.train()
    running_loss = 0.0
    
    for imgs, labels, original_widths in train_loader:
        imgs = imgs.to(device)
        label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
        labels_flat = torch.cat([l for l in labels]).to(device)

        outputs, output_lengths = model(imgs, original_widths)
        
        # 确保input_lengths >= label_lengths
        output_lengths = output_lengths.to(device)
        
        # 检查并修正长度问题
        for i in range(len(label_lengths)):
            if output_lengths[i] < label_lengths[i]:
                output_lengths[i] = label_lengths[i]
        
        loss = criterion(outputs, labels_flat, output_lengths.cpu(), label_lengths)

        optimizer.zero_grad()
        loss.backward()
        # 梯度裁剪，防止梯度爆炸
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        running_loss += loss.item()

    train_loss = running_loss / len(train_loader)
    train_losses.append(train_loss)

    # 验证部分
    model.eval()
    val_loss = 0.0
    all_true_strs, all_pred_strs = [], []
    
    with torch.no_grad():
        for imgs, labels, original_widths in val_loader:
            imgs = imgs.to(device)
            label_lengths = torch.tensor([len(l) for l in labels], dtype=torch.long)
            labels_flat = torch.cat([l for l in labels]).to(device)
            
            outputs, output_lengths = model(imgs, original_widths)
            output_lengths = output_lengths.to(device)
            
            # 检查并修正长度问题
            for i in range(len(label_lengths)):
                if output_lengths[i] < label_lengths[i]:
                    output_lengths[i] = label_lengths[i]
            
            loss = criterion(outputs, labels_flat, output_lengths.cpu(), label_lengths)
            val_loss += loss.item()

            # 解码预测结果
            preds = decode_ctc(outputs, output_lengths)
            
            for gt, pr in zip(labels, preds):
                gt_str = labels_to_str(gt)
                all_true_strs.append(gt_str)
                all_pred_strs.append(pr)

    val_loss /= len(val_loader)
    val_losses.append(val_loss)

    # 计算评估指标
    metrics = compute_metrics(all_true_strs, all_pred_strs)
    
    seq_accuracies.append(metrics['seq_accuracy'])
    char_precisions.append(metrics['char_precision'])
    char_recalls.append(metrics['char_recall'])
    char_f1s.append(metrics['char_f1'])
    cers.append(metrics['cer'])

    msg = (f"Epoch [{epoch+1}/{EPOCHS}] "
           f"Train Loss: {train_loss:.4f} | Val Loss: {val_loss:.4f} | "
           f"Seq Acc: {metrics['seq_accuracy']:.4f} | "
           f"Char P: {metrics['char_precision']:.4f} | "
           f"Char R: {metrics['char_recall']:.4f} | "
           f"Char F1: {metrics['char_f1']:.4f} | "
           f"CER: {metrics['cer']:.4f}")
    print(msg)
    log_file.write(msg + "\n")

log_file.close()
torch.save(model.state_dict(), MODEL_PATH)
print(f"模型已保存到 {MODEL_PATH}")

# 绘制Loss曲线
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.plot(train_losses, label="Train Loss")
plt.plot(val_losses, label="Val Loss")
plt.legend()
plt.title("CRNN Loss Curve")
plt.xlabel("Epoch")
plt.ylabel("Loss")

plt.subplot(1, 2, 2)
plt.plot(cers, label="CER", color='red')
plt.legend()
plt.title("Character Error Rate")
plt.xlabel("Epoch")
plt.ylabel("CER")

plt.tight_layout()
plt.savefig(os.path.join(LOG_DIR, "loss_curve_crnn.png"))
plt.close()

# 绘制准确率和F1曲线
plt.figure(figsize=(12, 4))
plt.subplot(1, 2, 1)
plt.plot(seq_accuracies, label="Sequence Accuracy", linewidth=2)
plt.legend()
plt.title("Sequence-Level Accuracy")
plt.xlabel("Epoch")
plt.ylabel("Accuracy")
plt.ylim(0, 1)

plt.subplot(1, 2, 2)
plt.plot(char_precisions, label="Char Precision")
plt.plot(char_recalls, label="Char Recall")
plt.plot(char_f1s, label="Char F1-score")
plt.legend()
plt.title("Character-Level Metrics")
plt.xlabel("Epoch")
plt.ylabel("Score")
plt.ylim(0, 1)

plt.tight_layout()
plt.savefig(os.path.join(LOG_DIR, "prf_curve_crnn.png"))
plt.close()

# 可视化验证结果
model.eval()
imgs, labels, original_widths = next(iter(val_loader))
with torch.no_grad():
    outputs, output_lengths = model(imgs.to(device), original_widths)
preds = decode_ctc(outputs, output_lengths)

plt.figure(figsize=(15, 5))
for i in range(min(5, len(imgs))):
    plt.subplot(1, 5, i+1)
    # 只显示有效区域
    valid_width = original_widths[i]
    img_to_show = imgs[i].squeeze()[:, :valid_width]
    plt.imshow(img_to_show, cmap="gray")
    true_str = labels_to_str(labels[i])
    pred_str = preds[i]
    match = "✓" if true_str == pred_str else "✗"
    plt.title(f"T:{true_str}\nP:{pred_str} {match}", fontsize=10)
    plt.axis("off")
plt.tight_layout()
plt.savefig(os.path.join(LOG_DIR, "val_results.png"))
plt.show()
