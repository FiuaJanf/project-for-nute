# NUtE 项目模型框架图绘制参考

## 推荐画成一张横向流程图

```mermaid
flowchart LR
    A["田间小区取样<br/>两株长势相近植株"] --> B["二维码与样品袋编号<br/>保证材料可追溯"]
    B --> C["标准化黑底拍照<br/>单株/叶片图像"]
    B --> D["合并称重与制样<br/>测定氮浓度"]
    D --> E["6.11 corrected 表型表<br/>Yield / TotalN / NUtE"]
    C --> F["文件名解析<br/>plot / rep / nitrogen / view / plant"]
    E --> G["图像与表型标签匹配"]
    F --> G
    G --> H["叶片 mask 提取"]
    H --> I["hand_701 图像特征<br/>颜色/植被指数/纹理/形态/黄化"]
    I --> J["无泄漏 group split<br/>按 group_plot_rep_n 分组"]
    J --> K["基线模型比较<br/>SVM/RF/ExtraTrees/Boosting"]
    K --> L["正式 high/low 模型<br/>Linear SVM"]
    L --> M["证据验证<br/>回归排序/高置信/未见品种/特征解释"]
    M --> N["Web Demo<br/>样品袋/小区级 NUtE 潜力初筛"]
```

## PPT 画图建议

不要画成“AI 大脑”或复杂神经网络图。老师关心的是数据和实验逻辑是否成立，所以图里要突出三条线：

1. **样品来源线**：田间小区 → 两株取样 → 样品袋编号。
2. **图像特征线**：标准化拍照 → mask → hand_701 特征。
3. **表型标签线**：合并称重/制样/测氮 → Yield / TotalN / NUtE。

最后三条线汇合到：

> group split → 多模型基线比较 → Linear SVM high/low 筛查 → demo。

## 可以放在框架图旁边的短句

- 图像是单株/叶片水平采集。
- NUtE 标签来自样品袋/小区级表型测定。
- group split 用于避免同组样本泄漏到训练和测试两端。
- 任务定位为高/低潜力初筛，不替代实验室测定。

## 图中建议保留的关键数字

- 6.11 corrected 表型数据。
- 701 维 hand-crafted image features。
- high/low test accuracy：0.687。
- leakage count：0。

## 图中不要放

- 旧 NUtE R2 0.460。
- “精确预测 NUtE”。
- “同一植株多视角”。
- 没有证据的复杂 CNN 结构。
