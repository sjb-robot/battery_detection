# Qwen + SAM3 实例分割脚本
pip install -e .
pip install einops pycocotools psutil

## 概述

改进版脚本，集成了 Qwen-VL 检测 + SAM3 分割的完整管道，支持：

- ✅ 单张图片或批量文件夹处理
- ✅ 统一的 SAM3 调用方法（官方 `Sam3Processor` API）
- ✅ 支持 bbox + text_prompt 组合提示
- ✅ 输出 mask 图片 + JSON 元数据
- ✅ 命令行参数覆盖配置文件

## 输出结构

```
output/qwen_sam3_results/
├── masks/                      # 分割 mask 图片
│   ├── image_000000_hash_000.png
│   ├── image_000000_hash_001.png
│   └── ...
├── preview/                    # 可视化预览图
│   ├── image_000000_hash.jpg
│   └── ...
├── results.json               # 全局结果汇总
└── image_000000_hash_result.json    # 单张图详细结果
```

### results.json 格式

```json
{
  "config": {
    "input": "data/rgb/...",
    "detect_query": "detect the whole workpiece",
    "sam3_text_prompt": "",
    ...
  },
  "images": [
    {
      "image_path": "/full/path/to/image.jpg",
      "stem": "image_000000_hash",
      "size": [1280, 720],
      "preview_file": "image_000000_hash.jpg",
      "json_file": "image_000000_hash_result.json",
      "detections": [
        {
          "mask_id": 0,
          "mask_file": "image_000000_hash_000.png",
          "bbox": [100.5, 200.3, 400.8, 600.2],
          "qwen_score": 0.92,
          "sam3_score": 0.87,
          "area_pixels": 45230
        }
      ]
    }
  ]
}
```

## 使用方法

### 1. 基础使用（使用配置文件）

```bash
cd /home/sjb/1/sam3
python test/qwen_sam3_instance_seg.py --config config/qwen_sam3.yaml
```

### 2. 命令行覆盖配置

```bash
# 指定检测问题
python test/qwen_sam3_instance_seg.py --config config/qwen_sam3.yaml \
    --detect-query "找出所有的椭圆形工件"

# 添加 SAM3 分割提示词
python test/qwen_sam3_instance_seg.py --config config/qwen_sam3.yaml \
    --detect-query "找出圆形物体" \
    --text-prompt "白色圆盘"

# 处理不同的输入文件夹
python test/qwen_sam3_instance_seg.py --config config/qwen_sam3.yaml \
    --input data/20260520_134209_ellipse_area_detection/

# 指定输出目录
python test/qwen_sam3_instance_seg.py --config config/qwen_sam3.yaml \
    --output /tmp/my_results

# 改变设备
python test/qwen_sam3_instance_seg.py --config config/qwen_sam3.yaml \
    --sam3-device cuda:1
```

### 3. 组合示例

```bash
python test/qwen_sam3_instance_seg.py \
    --config config/qwen_sam3.yaml \
    --input data/rgb/right_hand_center_camera/ \
    --output output/ellipse_results \
    --detect-query "detect elliptical objects" \
    --text-prompt "white ellipse" \
    --sam3-device cuda:0
```

## 配置文件说明

### `config/qwen_sam3.yaml`

#### 输入输出部分

```yaml
input: data/rgb/right_hand_center_camera/000000.jpg    # 单张或文件夹
output: output/qwen_sam3_results                        # 输出目录
clean_output: true                                      # 清理旧输出
save_preview: true                                      # 保存可视化
save_crops: false                                       # 保存检测框内图片
save_json: true                                         # 保存JSON结果
```

#### Qwen 检测部分

```yaml
qwen_model: models/Qwen3-VL-2B-Instruct
qwen_max_new_tokens: 64
detect_query: "detect the whole workpiece"  # 关键！控制检测内容
```

**检测问题示例：**
- 中文：`"找出所有的白色圆形工件"`
- 英文：`"find all white circular parts"`
- 混合：`"检测 defects 和 anomalies"`

#### SAM3 分割部分

```yaml
sam3_repo_dir: /home/sjb/project_for_test/sam3    # SAM3 repo 路径
sam3_checkpoint: /home/sjb/project_for_test/models/sam3.pt
sam3_device: cuda:0
sam3_use_box_prompt: true                          # 启用 bbox 提示
sam3_text_prompt: ""                               # 语义提示（可选）
sam3_score_threshold: 0.0                          # 置信度过滤
sam3_mask_threshold: 0.5                           # 二值化阈值
sam3_select_strategy: largest_in_box               # 选择策略
```

**SAM3 文本提示示例：**
- `"white circular disk"` - 当 `detect_query` 是一般性检测时
- `"elliptical workpiece"` - 用于精细化分割
- `""` - 仅使用 bbox，不用语义信息

#### 后处理

```yaml
restrict_mask_to_bbox: true    # 限制 mask 在 bbox 内
bbox_padding: 5                # bbox 扩展像素数
min_box_size: 2                # 最小检测框大小
min_mask_area: 50              # 最小 mask 面积
open_ksize: 3                  # 开操作核大小（去噪）
close_ksize: 3                 # 闭操作核大小（填孔）
```

## 工作流程

1. **加载配置**：从 YAML 文件读取参数，命令行参数覆盖
2. **初始化模型**：
   - 加载 Qwen-VL 检测器
   - 加载 SAM3 分割模型
3. **遍历图片**：
   - 读取输入图片或文件夹
   - 按顺序处理每张图
4. **检测**：使用 Qwen-VL + `detect_query` 得到 bbox 列表
5. **分割**：
   - 对每个 bbox，调用 SAM3 + `text_prompt`
   - 选择最优 mask
   - 后处理（形态学操作、面积过滤等）
6. **保存结果**：
   - 保存 mask PNG
   - 保存预览 JPG
   - 保存 JSON 元数据

## API 统一说明

### SAM3 调用方式（统一为官方 API）

```python
# 初始化
from sam3.model_builder import build_sam3_image_model
from sam3.model.sam3_image_processor import Sam3Processor

model = build_sam3_image_model(checkpoint_path="path/to/sam3.pt")
processor = Sam3Processor(model)

# 处理图片
state = processor.set_image(image_pil)

# 可选：设置文本提示
state = processor.set_text_prompt(state, "white circle")

# 设置 bbox 提示
output = processor.set_box_prompt(state, box=[x1, y1, x2, y2])

# 获取结果
masks = output["masks"]          # [N, H, W]
scores = output.get("scores")   # [N]
```

**脚本内部处理**：
- 自动尝试各种参数名变体（`checkpoint_path`, `ckpt_path`, 等）
- 自动适配 `set_box_prompt`, `set_visual_prompt` 等不同 API
- 统一管理 mask resize、score 过滤、策略选择

## 常见问题

### Q: 如何只用 bbox，不用文本提示？
A: 设置 `sam3_text_prompt: ""` 即可。脚本会自动跳过文本设置。

### Q: 如何只用文本提示，不用 bbox？
A: 虽然不推荐，但可以设置 `sam3_use_box_prompt: false`（需修改代码）

### Q: 输出的 JSON 中 bbox 坐标系是什么？
A: **图像坐标系**，左上角为 (0, 0)，格式为 `[x1, y1, x2, y2]`（左上右下）

### Q: 如何改变输出类别名称？
A: 修改配置文件的 `class_name: ellipse` 为你需要的名称

### Q: 如何跳过某些小的检测框？
A: 调整 `min_box_size` 和 `min_mask_area` 参数

## 故障排除

### SAM3 加载失败
```
RuntimeError: SAM3 model initialization failed
```
✓ 检查 `sam3_repo_dir` 和 `sam3_checkpoint` 路径
✓ 确认 `sam3.pt` 文件完整
✓ 运行 `python -c "import sam3"` 测试导入

### 检测框为空
```
[INFO] Qwen found 0 detections
```
✓ 检查 `detect_query` 是否合理（改为英文试试）
✓ 确认输入图片包含你要查找的对象
✓ 增加 `qwen_max_new_tokens` 给模型更多空间

### Mask 面积太小
```
[INFO] Skip small mask: area=5
```
✓ 降低 `min_mask_area` 阈值
✓ 检查 `bbox_padding`、`open_ksize`、`close_ksize` 设置

## 版本信息

- **更新日期**：2026-05-27
- **脚本版本**：v2.0（统一 API + JSON 输出）
- **主要改进**：
  - 移除 Transformers 风格 fallback，统一为官方 API
  - 新增 JSON 结果输出
  - 增强命令行参数支持
  - 改进日志和错误提示
