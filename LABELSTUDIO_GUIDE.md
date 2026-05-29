# SAM3 伪标注 → Label Studio 完整指南

## 快速开始 (5分钟)

### 步骤1: 检查配置 ✅

配置文件已修正: [configs/dataset/sam3_pseudo_label.yaml](../configs/dataset/sam3_pseudo_label.yaml)

```bash
# 验证模型路径
ls -lh /home/sjb/sam3/models/sam3/sam3.pt      # 3.3GB ✅
ls -d /home/sjb/sam3/models/sam3-main          # ✅
```

### 步骤2: 准备输入图片

检查是否有待处理的图片:
```bash
ls /home/sjb/sam3/data/merged_images/ 
# 若为空，使用其他数据源:
# - data/object_detection_battery_box/20260526_103613/
# - data/rgb/right_hand_center_camera/
```

若需切换数据源，编辑配置:
```yaml
# configs/dataset/sam3_pseudo_label.yaml
input: data/object_detection_battery_box/20260526_103613  # 改为实际存在的目录
```

### 步骤3: 生成伪标注JSON (1-5分钟)

```bash
cd /home/sjb/sam3

# 激活环境
conda activate sam3

# 运行脚本
python scripts/make_pseudo_label_sam3.py --config configs/dataset/sam3_pseudo_label.yaml
```

**期望输出**:
```
output/sam3_pseudo_test/
├── labelstudio.json    ← 用于Label Studio导入
├── coco.json           ← COCO格式数据集
├── preview/            ← 可视化预览图
└── masks/              ← 分割mask (PNG)
```

### 步骤4: 启动Label Studio容器

```bash
# 使用启动脚本 (推荐)
bash scripts/start-labelstudio.sh

# 或使用Docker Compose
docker-compose -f docker-compose.labelstudio.yml up -d

# 或使用单条docker命令
docker run -d \
  -p 8080:8080 \
  -v /home/sjb/sam3:/label-studio/files:ro \
  --name label-studio-sam3 \
  --env LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/label-studio/files \
  heartexlabs/label-studio
```

### 步骤5: 在Label Studio中导入JSON

1. **打开Label Studio**: http://localhost:8080

2. **创建新项目**:
   - 点击 "Create New Project"
   - 输入项目名称: `SAM3 Segmentation`
   - 选择 "Segmentation" 类型 (或自定义)

3. **导入JSON任务**:
   - 点击 "Import" → "Upload Files"
   - 选择文件: `/home/sjb/sam3/output/sam3_pseudo_test/labelstudio.json`
   - 点击 "Import"

4. **配置标注界面**:
   - 进入项目 → "Settings" → "Labeling Interface"
   - 在XML编辑器中粘贴:

```xml
<View>
  <Image name="image" value="$image"/>
  
  <RectangleLabels name="bbox" toName="image">
    <Label value="workpiece" background="green"/>
  </RectangleLabels>
  
  <PolygonLabels name="mask" toName="image">
    <Label value="workpiece" background="blue"/>
  </PolygonLabels>
</View>
```

5. **开始标注**:
   - 点击 "Label" 
   - 任务已预标注，可直接调整或确认

---

## 核心路径对应关系 (必须理解)

```
宿主机文件系统
└── /home/sjb/sam3
    ├── data/merged_images/          ← SAM3输入图片 (ls_local_root)
    ├── models/sam3/sam3.pt          ← SAM3检查点
    ├── models/sam3-main/            ← SAM3官方代码
    └── output/sam3_pseudo_test/
        ├── labelstudio.json         ← 导入Label Studio的文件
        └── ...

       ↓↓↓ Docker挂载 ↓↓↓

Docker容器内
└── /label-studio/files             ← LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT
    ├── data/merged_images/
    ├── models/
    ├── output/
    └── ...

       ↓↓↓ Label Studio生成URL ↓↓↓

最终JSON中的图片URL
└── /data/local-files/?d=data/merged_images/img1.jpg
    
这个URL总是指向: /label-studio/files/data/merged_images/img1.jpg (容器内)
             = /home/sjb/sam3/data/merged_images/img1.jpg (宿主机)
```

**关键要点**:
- `ls_local_root` = `/home/sjb/sam3` (配置文件中)
- 挂载 `/home/sjb/sam3` 到容器的 `/label-studio/files`
- 环境变量 `LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/label-studio/files`

---

## JSON格式详解

### 单个任务对象结构

```json
{
  "data": {
    "image": "/data/local-files/?d=data/merged_images/img1.jpg",
    "source_path": "/data/local-files/?d=data/merged_images/img1.jpg",
    "file_name": "img1.jpg",
    "width": 1280,
    "height": 720
  },
  "predictions": [
    {
      "model_version": "sam3-segmentation",
      "score": 1.0,
      "result": [
        {
          "id": "rect-1-0",
          "from_name": "bbox",          ← 对应XML: <RectangleLabels name="bbox">
          "to_name": "image",           ← 对应XML: <Image name="image">
          "type": "rectanglelabels",
          "origin": "prediction",
          "readonly": false,
          "original_width": 1280,
          "original_height": 720,
          "score": 0.95,
          "value": {
            "x": 10.5,                  ← 相对宽度百分比 (0-100)
            "y": 20.3,                  ← 相对高度百分比 (0-100)
            "width": 15.2,              ← 宽度百分比
            "height": 18.5,             ← 高度百分比
            "rotation": 0,
            "rectanglelabels": ["workpiece"]  ← 对应XML: <Label value="workpiece">
          }
        },
        {
          "id": "poly-1-0",
          "from_name": "mask",                ← 多边形标注
          "to_name": "image",
          "type": "polygonlabels",
          "value": {
            "points": [                       ← 多边形顶点 (百分比坐标)
              [10.5, 20.3],
              [25.7, 20.3],
              [25.7, 38.8],
              [10.5, 38.8]
            ],
            "polygonlabels": ["workpiece"]    ← 多边形类别
          }
        }
      ]
    }
  ]
}
```

**坐标系统**:
- Label Studio: 0-100 范围的百分比
- COCO: 像素坐标 [x, y, width, height]

### COCO JSON对应关系

```json
{
  "images": [
    {
      "id": 1,
      "file_name": "img1.jpg",     ← 文件名方式由 coco_file_name_mode 决定
      "width": 1280,               ← 像素宽度
      "height": 720                ← 像素高度
    }
  ],
  "annotations": [
    {
      "id": 1,
      "image_id": 1,
      "category_id": 1,
      "bbox": [134.4, 146.2, 195.0, 333.0],  ← [x, y, width, height] 像素坐标
      "area": 28521.5,                        ← 面积 (像素²)
      "iscrowd": 0,
      "score": 0.95,                          ← SAM3置信度
      "segmentation": [[134.4, 146.2, ...]]   ← 多边形展平坐标
    }
  ],
  "categories": [
    {
      "id": 1,
      "name": "workpiece",
      "supercategory": "workpiece"
    }
  ]
}
```

---

## 配置参数解析

| 参数 | 值 | 说明 |
|------|-----|------|
| `task` | `segmentation` | 导出矩形框 + 多边形 (detection时仅矩形框) |
| `input` | `data/merged_images` | 输入图片目录 |
| `output` | `output/sam3_pseudo_test` | 输出目录 |
| `ls_local_root` | `/home/sjb/sam3` | Label Studio local-files根目录 (宿主机) |
| `ls_image_mode` | `source` | 引用原图 (`output`=复制到输出目录) |
| `ls_to_name` | `image` | XML中的Image控件name |
| `ls_rect_from_name` | `bbox` | XML中的RectangleLabels控件name |
| `ls_poly_from_name` | `mask` | XML中的PolygonLabels控件name |
| `class_name` | `workpiece` | 类别名称 (对应XML中的Label value) |
| `text_prompt` | `white circular disk...` | SAM3文本提示词 |
| `score_threshold` | `0.5` | 置信度阈值 (0-1) |
| `polygon_epsilon_ratio` | `0.001` | 多边形简化程度 (越大越简化) |

---

## 常见问题排查

### ❌ 问题: "找不到模型"

```
FileNotFoundError: /home/sjb/project_for_test/sam3 不存在
```

**解决**:
1. ✅ 已在 [configs/dataset/sam3_pseudo_label.yaml](../configs/dataset/sam3_pseudo_label.yaml) 中修正
2. 确认: `ls /home/sjb/sam3/models/sam3/sam3.pt`

### ❌ 问题: Docker中看不到图片

```
Label Studio: "无法加载图片"
```

**解决**:
1. 检查挂载是否正确:
   ```bash
   docker inspect label-studio-sam3 | grep Mounts -A 10
   ```

2. 验证图片文件存在:
   ```bash
   ls /home/sjb/sam3/data/merged_images/
   ```

3. 重启容器:
   ```bash
   docker restart label-studio-sam3
   ```

### ❌ 问题: JSON导入失败 "invalid format"

**解决**:
1. 验证JSON语法:
   ```bash
   python -m json.tool output/sam3_pseudo_test/labelstudio.json > /dev/null
   ```

2. 检查XML控件名是否匹配:
   ```bash
   # JSON中应包含
   grep -o '"from_name":"[^"]*"' output/sam3_pseudo_test/labelstudio.json | sort -u
   # 应该看到: bbox, mask
   ```

3. 检查URL格式:
   ```bash
   grep -o '"/data/local-files/[^"]*"' output/sam3_pseudo_test/labelstudio.json | head -3
   ```

### ❌ 问题: 坐标显示错误

**症状**: 框的位置不对或超出图片范围

**解决**:
1. 检查图片宽高是否匹配:
   ```bash
   python -c "
   import json
   with open('output/sam3_pseudo_test/labelstudio.json') as f:
       data = json.load(f)
       for task in data[:3]:
           d = task['data']
           print(f\"{d['file_name']}: {d['width']}x{d['height']}\")
   "
   ```

2. 若宽高为0，表示图片读取失败，检查输入目录

---

## 性能优化

### 如果Label Studio响应缓慢

1. **减少多边形复杂度**:
   ```yaml
   polygon_epsilon_ratio: 0.003  # 从0.001改为0.003
   ```

2. **减小图片尺寸** (可选):
   ```yaml
   # 脚本中未提供内置选项，可在输入前预处理
   # 或在Label Studio中设置缩放
   ```

3. **启用资源限制**:
   ```bash
   docker run ... --memory="4g" --cpus="2" ...
   ```

### 如果需要离线使用

改为:
```yaml
ls_image_mode: output  # 将图片复制到输出目录
```

然后:
```bash
# 图片会被复制到 output/sam3_pseudo_test/ls_images/
# JSON中会生成相对路径引用
zip -r sam3_annotations.zip output/sam3_pseudo_test/
# 可离线导入
```

---

## 文件清单

生成的关键文件:

| 文件 | 用途 | 大小 |
|-----|------|------|
| `labelstudio.json` | Label Studio任务导入 | ~100KB-10MB |
| `coco.json` | COCO Segmentation格式 | ~100KB-10MB |
| `preview/*.jpg` | 预标注可视化 | ~1-10MB |
| `masks/*.png` | 分割mask (task=segmentation) | ~1-100MB |

---

## 后续流程

1. ✅ **预标注**: SAM3自动生成框和mask
2. ✅ **导入Label Studio**: 加载JSON任务
3. 🔄 **人工验证** (在Label Studio中):
   - 调整不准确的框/mask
   - 添加遗漏的对象
   - 删除误检的结果
4. 📤 **导出最终标注**: Label Studio → JSON/COCO格式
5. 🎓 **训练**或发布数据集

---

## 技术细节

### URL编码

图片路径被URL编码以支持特殊字符:
```
原始: data/images/图片.jpg
编码: data/images/%E5%9B%BE%E7%89%87.jpg
```

这由 `urllib.parse.quote()` 自动处理。

### 坐标转换

```
SAM3输出: [x1, y1, x2, y2] (像素, xyxy格式)
    ↓
Label Studio: "x": x1/w*100, "y": y1/h*100, "width": (x2-x1)/w*100, "height": (y2-y1)/h*100
COCO: [x1, y1, x2-x1, y2-y1] (像素, xywh格式)
```

### Mask处理

1. SAM3输出: 浮点mask (0-1)
2. 后处理:
   - 应用形态学操作 (可选)
   - 二值化: `mask > threshold`
   - 多边形简化: RDP算法
3. 保存: PNG (uint8, 0/255)
4. Label Studio引用: 多边形顶点列表

