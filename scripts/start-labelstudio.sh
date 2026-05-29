#!/bin/bash

# Label Studio 快速启动脚本
# 用于加载SAM3生成的伪标注JSON

set -e

echo "=================================="
echo "Label Studio 启动脚本 (SAM3伪标注)"
echo "=================================="
echo ""

# 配置参数
CONTAINER_NAME="label-studio-sam3"
PORT="8080"
HOST_PATH="/home/sjb/battery_detection"
CONTAINER_PATH="/label-studio/files"
JSON_PATH="${HOST_PATH}/output/sam3_pseudo_test/labelstudio.json"

# 检查JSON文件
if [ ! -f "$JSON_PATH" ]; then
    echo "❌ 错误: 找不到JSON文件"
    echo "   期望路径: $JSON_PATH"
    echo ""
    echo "请先运行 make_pseudo_label.py 生成JSON:"
    echo "  cd /home/sjb/battery_detection"
    echo "  python scripts/pseudo_label/make_pseudo_label.py --config configs/pseudo_label/sam3_pseudo_label.yaml"
    exit 1
fi

echo "✅ 找到JSON文件: $JSON_PATH"
echo ""

# 检查Docker
if ! command -v docker &> /dev/null; then
    echo "❌ 错误: Docker未安装"
    exit 1
fi

echo "✅ Docker已安装"
echo ""

# 停止已有容器
if docker ps -a --format '{{.Names}}' | grep -q "^${CONTAINER_NAME}$"; then
    echo "⏹️  停止旧容器..."
    docker stop "$CONTAINER_NAME" 2>/dev/null || true
    docker rm "$CONTAINER_NAME" 2>/dev/null || true
fi

echo ""
echo "📦 启动Label Studio容器..."
echo ""

# 启动容器
docker run -d \
    -p "${PORT}:8080" \
    -v "${HOST_PATH}:${CONTAINER_PATH}:ro" \
    --name "$CONTAINER_NAME" \
    --env "LABEL_STUDIO_LOCAL_FILES_DOCUMENT_ROOT=${CONTAINER_PATH}" \
    heartexlabs/label-studio

# 等待容器启动
echo "⏳ 等待容器启动... (最多30秒)"
for i in {1..30}; do
    if docker exec "$CONTAINER_NAME" curl -s http://localhost:8080/health/ > /dev/null 2>&1; then
        echo "✅ 容器已就绪"
        break
    fi
    echo -n "."
    sleep 1
done

echo ""
echo "=================================="
echo "✅ Label Studio启动成功!"
echo "=================================="
echo ""
echo "📋 访问地址:"
echo "   http://localhost:${PORT}"
echo ""
echo "📂 挂载信息:"
echo "   宿主机: $HOST_PATH"
echo "   容器内: $CONTAINER_PATH"
echo ""
echo "📊 JSON文件位置:"
echo "   $JSON_PATH"
echo ""
echo "🔧 后续操作:"
echo "   1. 访问 http://localhost:${PORT}"
echo "   2. 登录或创建账户"
echo "   3. 创建新项目"
echo "   4. 导入上述JSON文件"
echo "   5. 在XML编辑器中添加标注界面 (见下方)"
echo ""
echo "📝 标注界面XML (复制到项目设置):"
echo "=================================="
cat << 'EOF'
<View>
  <Image name="image" value="$image"/>
  
  <RectangleLabels name="bbox" toName="image">
    <Label value="workpiece" background="green"/>
  </RectangleLabels>
  
  <PolygonLabels name="mask" toName="image">
    <Label value="workpiece" background="blue"/>
  </PolygonLabels>
</View>
EOF
echo "=================================="
echo ""
echo "🛑 停止容器命令:"
echo "   docker stop $CONTAINER_NAME"
echo ""
echo "📋 查看日志命令:"
echo "   docker logs -f $CONTAINER_NAME"
echo ""
