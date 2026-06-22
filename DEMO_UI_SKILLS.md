# Demo UI 优化 — Skill 准备清单

> 本文件仅记录可用于 full_demo_app.py UI 优化的外部 skill 参考。
> 不修改任何项目代码，不运行模型，不重新训练。

---

## 本次可用 Skill（已安装到 Cowork）

| Skill | 用途 | 优化时的调用顺序 |
| --- | --- | :-: |
| `frontend-design` | 整体 UI 信息架构 + 科研展示风格设计 | Step 1 |
| `web-design-engineer` | 像素级精修、设计系统声明、5 维度自检、Anti-AI-Cliché | Step 2 |
| `accessibility` | WCAG 2.2 可访问性（对比度、焦点态、键盘导航） | Step 3 |
| `performance` | 性能预算、图片优化、字体加载、运行时性能 | Step 4 |

## 缺失但可替代的 Skill

| 需求 | 缺失 | 替代 |
|------|------|------|
| CSS 间距/阴影/卡片微调 (impeccable) | 无公开 SKILL.md | `web-design-engineer` 的 Craft 维度 |
| 前端代码审查 | 不存在 | `web-design-engineer` 的 Pre-delivery Checklist |
| 最终渲染 QA / 截图检查 | 不存在 | 手动浏览器截图 |

---

## 三、优化 full_demo_app.py 时的调用顺序

```
Step 1: frontend-design
  → 定义整体美学方向（农业科研 × AI 表型平台）
  → 选定色彩系统、字体方案、空间节奏

Step 2: web-design-engineer
  → 精修每页面的信息架构和组件
  → 建立 CSS 自定义属性（oklch 色彩 + 间距 + 阴影 + 圆角）
  → 逐页走 5 维度自检

Step 3: accessibility
  → 检查颜色对比度、focus 可见性、表单 label
  → 确保科研图表和数据表对屏幕阅读器可用

Step 4: performance
  → 检查 base64 图片预览的性能
  → 确保批量上传和多图渲染不卡顿

Step 5: 最终验证
  → python -m py_compile full_demo_app.py
  → git diff --check
  → 启动 full_demo_app.py 检查页面文字
  → 浏览器手动截图（16:9 投影 + 打印 PDF）
```
