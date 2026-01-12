**葡萄叶片病害检测数据集 
3类
类别: ['黑腐病', '白腐病', '健康']
: 训练集 3758张, 验证集 538张, 测试集 1074张
格式: YOLO的txt格式**


![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/4a4fb76f45284efd94c59ffb587ef742.png)
：

---

### 📊 一、数据集总体信息

| 项目 | 描述 |
|------|------|
| **数据集名称** | 葡萄叶片病害检测数据集（Grape Leaf Disease Detection Dataset） |
| **任务类型** | 图像分类 / 目标检测（根据使用方式）<br>※ 注：标注为 YOLO TXT 格式，通常用于**目标检测**，但若每图仅含一种病害且覆盖全图，也可用于**图像分类** |
| **类别数量** | 3 类 |
| **图像总数** | **5,370 张** |
| **标注格式** | **YOLO TXT 格式**（每张图像对应一个 `.txt` 文件，含归一化边界框与类别 ID） |
| **图像来源** | 实地拍摄或公开农业图像库（如 PlantVillage 扩展） |
| **应用场景** | 智慧农业、病害早期预警、无人机巡检、移动端农技助手 |

---

### 🏷️ 二、类别定义与统计

| 类别 ID | 类别名称（中文） | 英文参考名 | 说明 |
|--------|------------------|------------|------|
| 0 | 黑腐病 | Black Rot | 由真菌引起，叶片出现黑褐色病斑，边缘清晰 |
| 1 | 白腐病 | White Rot | 叶片呈现灰白色腐烂区域，常伴霉层 |
| 2 | 健康 | Healthy | 无病害症状的正常葡萄叶片 |

> 🔔 注意：YOLO 格式中类别 ID 从 `0` 开始，需与训练配置一致。

---

### 📁 三、数据划分详情

| 子集 | 图像数量 | 占比 | 用途 |
|------|----------|------|------|
| **训练集（train）** | 3,758 张 | ≈ 70% | 模型训练 |
| **验证集（val）** | 538 张 | ≈ 10% | 超参数调优与早停 |
| **测试集（test）** | 1,074 张 | ≈ 20% | 最终性能评估（不可用于训练） |

> ✅ 总计：3,758 + 538 + 1,074 = **5,370 张**

---

### 📄 四、推荐项目结构（YOLO 兼容）博主建议

```bash
grape_leaf_disease_yolo/
├── dataset.yaml                # 数据集配置文件
├── train.py                    # 训练脚本
├── predict.py                  # 推理脚本
└── data/
    ├── images/
    │   ├── train/              # 3758 张
    │   ├── val/                # 538 张
    │   └── test/               # 1074 张
    └── labels/
        ├── train/              # 对应 .txt 标注
        ├── val/
        └── test/
```

---

### 📜 五、YOLO 配置文件示例 `dataset.yaml`

```yaml
# dataset.yaml
path: ./data
train: images/train
val: images/val
test: images/test

nc: 3
names: ['黑腐病', '白腐病', '健康']
```

> 💡 若用于国际项目，可将 `names` 改为英文：`['Black_Rot', 'White_Rot', 'Healthy']`

---

### 🚀 六、适用模型与框架

| 模型类型 | 代表架构 | 说明 |
|--------|--------|------|
| **目标检测** | YOLOv5 / YOLOv8 / RT-DETR | 推荐用于定位病斑区域 |
| **图像分类** | ResNet / EfficientNet / ViT | 若忽略边界框，仅用图像整体分类 |
| **轻量化部署** | MobileNetV3 + YOLO-Nano | 适用于手机/边缘设备农技APP |

---



以下是针对 **葡萄叶片病害检测数据集（3类：黑腐病、白腐病、健康）** 的完整 **YOLOv8 详细训练代码**，包含数据配置、训练脚本、验证评估和推理演示。

---

## 📁 一、项目结构（推荐）

```bash
grape_leaf_yolo/
├── dataset.yaml                # 数据集配置文件
├── train.py                    # 主训练脚本
├── val_test.py                 # 验证与测试评估
├── predict_demo.py             # 推理演示
├── export_model.py             # 模型导出（ONNX/TensorRT）
└── data/
    ├── images/
    │   ├── train/              # 3758 张
    │   ├── val/                # 538 张
    │   └── test/               # 1074 张
    └── labels/
        ├── train/              # 对应 .txt 标注
        ├── val/
        └── test/
```

---

## 📄 二、数据集配置文件 `dataset.yaml`

```yaml
# dataset.yaml
path: ./data
train: images/train
val: images/val
test: images/test

nc: 3
names: ['黑腐病', '白腐病', '健康']
```

> ✅ 确保类别顺序与标注中的 ID 一致（0=黑腐病, 1=白腐病, 2=健康）

---

## 🚀 三、主训练脚本 `train.py`

```python
# train.py
from ultralytics import YOLO
import torch

def main():
    # 自动选择设备
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 使用设备: {device}")

    # 选择基础模型（推荐 yolov8s：精度与速度平衡）
    model = YOLO("yolov8s.pt")  # 可替换为 yolov8n / yolov8m / yolov8l

    # 开始训练
    results = model.train(
        data='dataset.yaml',
        epochs=100,                 # 建议 80~150 轮
        imgsz=640,                  # 输入尺寸（葡萄叶片通常占满图像，640 足够）
        batch=32,                   # 根据 GPU 显存调整（32G 可设 64）
        name='grape_leaf_disease_det',
        device=device,
        patience=25,                # 早停机制（验证损失不再下降时停止）
        save=True,                  # 保存 best.pt 和 last.pt
        plots=True,                 # 自动生成样本可视化、PR曲线、混淆矩阵
        exist_ok=False,             # 若目录已存在则报错（避免覆盖）
        workers=8,                  # 数据加载线程数

        # 数据增强策略（提升对光照、角度、遮挡的鲁棒性）
        augment=True,
        hsv_h=0.015,                # 色调扰动
        hsv_s=0.7,                  # 饱和度
        hsv_v=0.6,                  # 亮度（模拟田间光照变化）
        degrees=15.0,               # ±15° 旋转（叶片拍摄角度多变）
        translate=0.1,
        scale=0.3,
        flipud=0.0,                 # 不上下翻转（叶片正反面可能不同）
        fliplr=0.5,                 # 左右翻转安全
        mosaic=1.0,                 # Mosaic 增强（提升小病斑检出率）
        mixup=0.1,
        copy_paste=0.2              # 复制粘贴病斑区域，缓解样本不平衡
    )

    print("✅ 训练完成！模型保存在 runs/detect/grape_leaf_disease_det/weights/best.pt")

if __name__ == '__main__':
    main()
```

运行命令：
```bash
python train.py
```

---

## 🔍 四、验证与测试评估 `val_test.py`

```python
# val_test.py
from ultralytics import YOLO

# 加载最佳模型
model = YOLO('runs/detect/grape_leaf_disease_det/weights/best.pt')

# 在验证集上评估
print("📊 验证集评估结果:")
val_metrics = model.val(data='dataset.yaml', split='val')
print(f"  mAP@0.5:         {val_metrics.box.map50:.5f}")
print(f"  mAP@0.5:0.95:    {val_metrics.box.map:.5f}")
print(f"  Precision:       {val_metrics.box.mp:.5f}")
print(f"  Recall:          {val_metrics.box.mr:.5f}")

# 在测试集上最终评估（用于论文/报告）
print("\n🔬 测试集最终评估结果:")
test_metrics = model.val(data='dataset.yaml', split='test')
print(f"  mAP@0.5:         {test_metrics.box.map50:.5f}")
print(f"  mAP@0.5:0.95:    {test_metrics.box.map:.5f}")
print(f"  Precision:       {test_metrics.box.mp:.5f}")
print(f"  Recall:          {test_metrics.box.mr:.5f}")
```

---

## 🖼️ 五、推理演示 `predict_demo.py`

```python
# predict_demo.py
from ultralytics import YOLO
import cv2

# 加载模型
model = YOLO('runs/detect/grape_leaf_disease_det/weights/best.pt')

# 推理单张图像
results = model.predict(
    source='sample_leaf.jpg',      # 替换为你的图像路径
    conf=0.25,                     # 置信度阈值（可调低以提高召回）
    iou=0.45,                      # NMS IOU 阈值
    save=True,                     # 保存带框图像到 runs/detect/...
    show=True,                     # 实时显示（需 GUI 环境）
    line_width=2,
    font_size=12
)

# 打印检测结果
class_names = ['黑腐病', '白腐病', '健康']

for result in results:
    boxes = result.boxes
    print(f"检测到 {len(boxes)} 个目标")
    for box in boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        print(f"  → {class_names[cls_id]} (置信度: {conf:.3f})")
```

---

## 📤 六、模型导出（用于部署）`export_model.py`

```python
# export_model.py
from ultralytics import YOLO

model = YOLO('runs/detect/grape_leaf_disease_det/weights/best.pt')

# 导出为 ONNX（通用格式，支持 CPU/GPU 推理）
model.export(format='onnx', imgsz=640, simplify=True)

# 导出为 TensorRT（NVIDIA Jetson / GPU 服务器，高性能）
model.export(format='engine', imgsz=640, half=True, device=0)

# 导出为 OpenVINO（Intel CPU，适合边缘设备如 NUC）
model.export(format='openvino', imgsz=640)
```

---

## ⚙️ 七、训练优化建议

| 问题 | 解决方案 |
|------|----------|
| **类别不平衡**（如“健康”样本远多于病害） | 启用 `copy_paste=0.2`；或在划分数据时对少数类过采样 |
| **小病斑漏检** | 增大 `imgsz` 至 1024（若显存允许）；启用 `mosaic=1.0` |
| **田间背景干扰** | 增强 HSV 和仿射变换，提升泛化能力 |
| **移动端部署** | 使用 `yolov8n` + TensorRT，在手机端可达 30+ FPS |

---


