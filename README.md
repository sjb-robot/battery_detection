# 🚀 Industrial Workpiece Auto-Labeling & RF-DETR Training Pipeline

一套面向工业工件视觉任务的端到端流水线：从伪标注、人工复核、COCO 数据集构建，到 RF-DETR 训练、ONNX 导出与性能评测，显著降低数据准备和模型部署成本。

![Version](https://img.shields.io/badge/version-v1.0.0-blue)
![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/ONNX_Runtime-GPU-005CED?logo=onnx&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Label_Studio-2496ED?logo=docker&logoColor=white)
![Build](https://img.shields.io/badge/build-passing-brightgreen)
![License](https://img.shields.io/badge/license-Apache--2.0-orange)

## ✨ 主要特性

- 支持两种伪标注路径：Qwen + SAM2 / RF-DETR。
- 支持 Label Studio 人工复核闭环，提升数据质量。
- 一键将导出标注转换为 RF-DETR 可训练 COCO split 结构。
- 支持 RF-DETR 检测/实例分割训练。
- 支持 PTH -> ONNX 导出，适配部署场景。
- 提供 PTH 与 ONNX 的 GPU 计时评测脚本。
- 支持单图、目录、txt 清单三种推理输入模式。


## ⚡ 快速开始

### 1) 环境准备

```bash
# 建议：Python 3.10+
conda create -n your_env_name python=3.10 -y
conda activate your_env_name

# 根据你的环境安装依赖
cd /home/sjb/zaiban_detection_Project/src/zaiban_detection/models/rf-detr-develop
pip install rfdetr
pip install pycocotools accelerate  onnx onnxruntime-gpu pillow numpy opencv-python matplotlib supervision

```
### 2) 伪标注（Qwen + SAM2/Qwen+阈值分割/rfdetr）

脚本位置：src/zaiban_detection/core
## 示例 1 ：Qwen + SAM2 

```bash
python src/zaiban_detection/core/make_pseudo_label.py \
  --method qwen_sam2 \
  --input /home/sjb/zaiban_detection_Project/data/source_image \
  --output /home/sjb/zaiban_detection_Project/outputs/pseudo_labels/qwen_sam2_run1 \
  --qwen_model Qwen3-VL-2B-Instruct \
  --sam_model modul_sam2.1-hiera-large \
  --ls_local_root /home/sjb/zaiban_detection_Project \
  --ls_image_mode source \
  --clean_output
```

## 示例 2 ：Qwen +阈值分割

```bash

python src/zaiban_detection/core/make_pseudo_label.py \
  --method qwen_threshold \
  --input /home/sjb/zaiban_detection_Project/data/source_image \
  --output /home/sjb/zaiban_detection_Project/outputs/pseudo_labels/qwen_threshold_run1 \
  --qwen_model Qwen3-VL-2B-Instruct \
  --detect_query "detect the rough bounding box of the workpiece" \
  --threshold_value 75 \
  --open_ksize 3 \
  --close_ksize 3 \
  --ls_local_root /home/sjb/zaiban_detection_Project \
  --ls_image_mode source \
  --clean_output
```

## 示例 3 ：RF-DETR 

```
python src/zaiban_detection/core/make_pseudo_label.py \
  --method rfdetr \
  --input /home/sjb/zaiban_detection_Project/data/source_image \
  --output /home/sjb/zaiban_detection_Project/outputs/pseudo_labels/rfdetr_run1 \
  --model_path /home/sjb/zaiban_detection_Project/outputs/training/rfdetr_seg_small_v1/checkpoint_best_total.pth \
  --rfdetr_backend pth \
  --rfdetr_task segmentation \
  --size small \
  --rfdetr_threshold 0.5 \
  --ls_local_root /home/sjb/zaiban_detection_Project \
  --ls_image_mode source \
  --optimize \
  --clean_output
```

输出内容：

- masks/：每个实例对应一张二值 mask
- preview/：可视化叠加图
- coco.json：COCO 标注
- labelstudio.json：Label Studio 导入任务

### 3) 启动 Label Studio（Docker）

```bash
docker run -it --rm \
  -p 8080:8080 \
  -v /home/sjb/zaiban_detection_Project:/label-studio/files \
  -v /home/sjb/zaiban_detection_Project/labelstudio_data:/label-studio/data \
  -e LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
  -e LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/label-studio/files \
  heartexlabs/label-studio:latest
```
---
### 4) 导出标注转换为 RF-DETR 可训练 COCO split 结构

脚本位置：
/home/sjb/zaiban_detection_Project/scripts/coco_split.py

示例：

```bash
python scripts/coco_split.py \
  --source_json /home/sjb/zaiban_detection_Project/labelstudio_data/result.json \
  --output_dir /home/sjb/zaiban_detection_Project/outputs/datasets/images \
  --images_dir data/20260522_103527/rgb/right_hand_right_camera \
  --train_ratio 0.9 \
  --valid_ratio 0.1 \
  --test_ratio 0
```
### 5) 开始训练

```bash 
python src/zaiban_detection/core/train_rfdetr.py \
  --dataset_dir /home/sjb/zaiban_detection_Project/outputs/datasets/images \
  --output_dir /home/sjb/zaiban_detection_Project/outputs/training/rfdetr_seg_small_v2_detection \
  --size small \
  --epochs 100 \
  --batch_size 4 \
  --grad_accum_steps 4 \
  --lr 5e-5 \
  --segmentation \
  --pretrain_weights /home/sjb/zaiban_detection_Project/outputs/training/rfdetr_seg_small_v1_detection/checkpoint_best_total.pth 
  #检测模型不用带 --segemntation参数
  #用自己训练的模型权重采用pretrain_weights，否则默认是官方权重
```

### 6) 导出 ONNX

```bash
python scripts/export_pth_to_onnx.py \
--checkpoint /home/sjb/zaiban_detection_Project/outputs/training/rfdetr_seg_small_v2_detection/checkpoint_best_total.pth \
--output_dir /home/sjb/zaiban_detection_Project/outputs/onnx/RFDETRSMALL_onnx_detection_v2 \
--size small \
--task detection \
--shape 800 1280 \
--verbose
```

### 7) 导出 TRT

```bash

python scripts/export_onnx_to_trt.py \
--onnx_model /home/sjb/zaiban_detection_Project/outputs/onnx/RFDETRSMALL_onnx_detection_v2/inference_model.onnx \
--output_engine /home/sjb/zaiban_detection_Project/outputs/trt/RFDETRSMALL_onnx_detection_v2/inference_model.engine \
--verbose
```

### 8） 推理
### pth图像推理
```bash 
python tests/test_rfdetr.py \
--backend pth  \
--task detection \
--model_path  /home/sjb/zaiban_detection_Project/outputs/training/rfdetr_seg_small_v2_detection/checkpoint_best_total.pth \
--image /home/sjb/zaiban_detection_Project/outputs/datasets/images/valid \
--size small \
--threshold 0.6 \
--input_shape 800 1280 \
--output_image  tests/output/pth_small_center_camera_test_image_v2/
```
### onnx图像推理
``` bash 
python tests/test_rfdetr.py \
--backend onnx \
--task segmentation \
--model_path /home/sjb/zaiban_detection_Project/outputs/onnx/RFDETRSMALL_onnx_detection_v2/inference_model.onnx \
--image /home/sjb/zaiban_detection_Project/data/20260520_134209_ellipse_area_detection/20260520_134209/rgb/right_hand_right_camera/000002.jpg \
--size small \
--threshold 0.6 \
--input_shape 800 1280 \
--output_image  output/onnx_small_center_camera_test_image_v2/
```
### trt图像推理
``` bash  
python tests/test_rfdetr.py  \
--backend trt \
--task detection \
--model_path /home/sjb/zaiban_detection_Project/outputs/trt/RFDETRSMALL_onnx_detection_v2/inference_model.engine \
--image /home/sjb/zaiban_detection_Project/data/rgb/right_hand_right_camera/ \
--size small \
--threshold 0.6 \
--input_shape 800 1280 \
--output_image  output/trt_small_center_camera_test_image_v2/
```

```
预测输出：
- 一张最后一次预测结果的可视化图
- 平均时延
- 稳定平均时延
- p50/p90/p95/p99
- 全部推理耗时
- 稳定区间耗时
- 检测数量

```   
## 📘 使用说明

## How to use Label Studio

步骤 1：打开新的终端页面CTRL+ALT+T，启动 Label Studio（Docker）

先确认 docker 权限：

```bash
groups
newgrp docker
docker run --rm hello-world
```

启动 Label Studio：

```bash
docker run -it --rm \
  -p 8080:8080 \
  -v /home/sjb/zaiban_detection_Project:/label-studio/files \
  -v /home/sjb/zaiban_detection_Project/labelstudio_data:/label-studio/data \
  -e LABEL_STUDIO_LOCAL_FILES_SERVING_ENABLED=true \
  -e LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=/label-studio/files \
  heartexlabs/label-studio:latest
```
//上述改成你自己的文件夹目录
浏览器打开：
http://localhost:8080
![alt text](image-5.png)
---

步骤 2：导入伪标注到 Label Studio

在 Label Studio 中按以下路径配置：

1. Create New Project 
2. Project Settings
3. Cloud Storage
4. Add Source Storage
5. Local files
```
Create New Project （创立新项目）
建议：
Project name （按情况命名，也可不写）
Data import （如果没有伪标签，直接输入图片路径，如果有伪标签，输入json文件和图像都行，建议是json文件）
Labeling setup (选择合适模板)
```
```
Add source storage (链接本地文件夹，如果导入json文件没有图像)
建议参数：
- Storage Type: Local files
- Absolute local path: /label-studio/files/outputs/pseudo_labels/ （json文件里地址）
#如果前面Data import输入图像则用下面
- Import Method: Tasks - Treat each JSON file as a task list
- File Name Filter: ^labelstudio\.json$
#如果前面Data import输入json则用下面
- Import Method: Files 
- File Name Filter: "默认可不写”
```
步骤 3 ：审查修改错误标签并导出coco.json文件

完成导入后，点击settings->Labeling Interface 可选择多类别/单类别标注 输出类别名称 点击add
![alt text](image-2.png)
在项目中进行人工复核与修订，点击图片
![alt text](image-1.png)
点击Regions ，用于查看伪标注的结果是否正确
![alt text](image.png)
如果正确，点击submit
如果错误，删除当前标注，点击workpiece（类别名），根据目标轮廓点选实现轮廓框选。![alt text](image-3.png)
完成所有图片的审查和标注后，点击export，选择coco.json格式然后导出 result.json。没有配置Target Storage（目标存储），默认会导出该浏览器的默认下载路径。
![alt text](image-4.png)
---

## More functions
                                          
### 1)coco文件可视化
```bash
cd /home/sjb/zaiban_detection_Project/scripts
python 
```
### 2）合并文件夹
```
python scripts/merge_images.py \
  data/20260520_120510_ellipse_area_detection/20260520_120510/rgb \
  data/20260520_134209_ellipse_area_detection/20260520_134209/rgb \
  data/20260522_103527/rgb \
  data/20260522_104244/rgb \
  --output data/merged_images 

```



## COCO 格式速查

实例分割任务中，annotations 通常包含以下关键字段：

- bbox: [x, y, w, h]
- area: 分割区域面积
- segmentation: 多边形点序列

检测任务通常没有 segmentation 字段。

---

## 常见问题

### 1) 导入 Label Studio 后看不到图片

请检查两点：

1. 目录是否改成你自己文件夹下的目录
2. Absolute local path 是否在 /label-studio/files 目录树下
3. --ls_image_mode source 参数需要添加label-studio/files/data/source_image路径

### 2) 无法启动label studio

建议依次排查：
1. 先检查当前终端有没有 docker 组：groups  如果输出里 有 docker，就可以直接用。
2. 如果没有 docker，先执行： newgrp docker
3. 然后再检查一次：groups

### 3) 伪标签没有显示，是灰色的
在setting -> Labeling Interface -> code 中替换下面这段代码
注意要跟json文件中标签一致，具体导出格式可在configs/pseudo_label 中进行修改。例如将标签box改为workpiece
<View>
  <Image name="image" value="$image"/>
  <PolygonLabels name="polygon" toName="image">
    <Label value="box" background="#FF6B6B"/>
  </PolygonLabels>
</View>


---
