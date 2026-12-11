#!/bin/bash
# supervisor 在首次启动 app 前执行本脚本（装依赖 + 必要时构建前端）。
set -e
cd "$(dirname "$0")"

# 后端 Python 依赖照常安装。
pip install -r requirements.txt

# 前端：优先使用已随包上传的 ui/dist（astribot app deploy 会在本地构建好再上传，
# 见 deploy.py 的 _build_ui）。只有当 dist 缺失时才在机器上兜底 npm build——
# 机器上的 node 工具链/私有包依赖未必齐全，本地构建更可靠。
if [ -f ui/package.json ]; then
  if [ -f ui/dist/component.js ]; then
    echo "ui/dist 已存在（部署时本地构建），跳过 npm build。"
  else
    echo "ui/dist 缺失，尝试在机器上构建前端 ..."
    (cd ui && npm install && npm run build)
  fi
fi
