# 魔搭 AI 公开赛 2027（课题 4.2）双端开源提交指南

> 赛事要求：**作品须可运行、可复现，并在魔搭社区（ModelScope）和 GitHub 同步开源、互附链接。**

## 一、上传到 GitHub
1. 打开 https://github.com/new 新建公开仓库 `stock_rsi_agent`（账号 `gongbaojiding-1123`）。
2. 上传 `c:\Users\23609\Documents\ChatGPT\股神之路\stock_rsi_agent` 下的全部文件（跳过 `__pycache__`）。
3. 隐藏目录 `.github/workflows/ci.yml` 通过 GitHub 网页 `Add file → Create new file` 粘贴创建，即可自动跑通全绿 CI。
4. 仓库地址：`https://github.com/gongbaojiding-1123/stock_rsi_agent`

## 二、同步开源到魔搭社区（ModelScope）
1. 打开 https://modelscope.cn/profile/gongbaojiding12 → 点击右上角 **创建 → 创空间 / 模型或代码库**（选择公开）。
2. 上传本项目源码，并在 README 顶部附上 GitHub 链接：`https://github.com/gongbaojiding-1123/stock_rsi_agent`。
3. 回到 GitHub README，补上你的魔搭项目链接，实现**双端互附链接**！

## 三、本地复现命令（供评审复核）
```bash
python -m unittest discover -s tests -v
python -m stock_rsi_agent.cli --rounds 3 --out rsi_report.json
```
