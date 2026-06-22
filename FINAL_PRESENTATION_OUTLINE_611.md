# 6.11 corrected NUtE 最终汇报页纲

## 总体口径

最终汇报主线不要讲成“拍一张图精确测出 NUtE 数值”，而要讲成：

> 标准化玉米叶片 RGB 图像中是否存在与氮利用效率 NUtE 相关的表型信号，并能否用于高/低 NUtE 潜力材料的初筛？

`Leaf nitrogen concentration` 保留为田间氮素诊断应用线，`TotalN` 保留为对照线。旧标签下的 NUtE R2 `0.460` 必须标为 historical / superseded，正式结果全部使用 `表型数据（6.11）(1).xlsx`。

## 第 1 页：题目和一句话结论

标题建议：

> 基于标准化玉米叶片图像的氮利用效率高/低潜力筛查

页面放：
- 一张 demo 上传结果截图。
- 一句话结论：图像不能精确替代实验室 NUtE 测定，但能提供弱到中等的连续排序信号，并支持高/低潜力初筛。

口头讲法：

> 我们最后没有把项目包装成精确测量工具，而是把它定位为科研筛查原型：用叶片图像判断材料是否更可能属于高 NUtE 或低 NUtE。

## 第 2 页：老师提出的科研问题

页面放：
- 输入 X：玉米叶片图像，包括颜色、纹理、形态、黄化等表型信息。
- 输出 Y：叶氮浓度、TotalN、NUtE。
- 重点问题：图像更能反映氮浓度、氮吸收量，还是氮利用效率？

口头讲法：

> 老师真正关心的不是单纯做一个 AI demo，而是图像表型能不能回答氮吸收和氮利用效率相关的科研问题。

## 第 3 页：6.11 标签修正和结果口径

页面放：
- `表型数据（6.11）(1).xlsx` 修正了 TotalN / NUtE。
- 旧 NUtE R2 `0.460` 标记为 historical / superseded。
- 当前正式口径：fixed group split、validation-selected，不用 test best observed 作为主数。

口头讲法：

> 数据修正后，我们没有继续使用旧高分，而是重新生成 split 并重跑。这样分数降低了，但可信度更高。

## 第 4 页：数据和方法流程

页面放：
- 文件名解析：view / plant / plot / rep / nitrogen。
- 黑底叶片 mask。
- 701 维手工特征：颜色、植被指数、纹理、形态、黄化比例。
- 模型：ExtraTrees / SVM / Ridge 等传统机器学习。
- 划分：`plot_id + rep + nitrogen` 分组，避免同一生物学组跨训练和测试。

口头讲法：

> 我们重点控制了数据泄漏：同一 plot、重复和氮处理下的相关图片不会同时出现在训练集和测试集两边。

## 第 5 页：连续回归结果

页面放表格：

| 任务 | R2 | RMSE | Pearson | Spearman |
| --- | ---: | ---: | ---: | ---: |
| NUtE V10/PL1 单图 | 0.188 | 6.565 | 0.439 | 0.455 |
| unseen-variety stress test | 0.170 | 6.371 | 0.419 | 0.427 |

推荐图：
- `reports/figures/regression_supports_binary_screening_611/regression_true_vs_pred.png`

口头讲法：

> R2 只有约 0.19，所以不能说精确预测 NUtE。但 Pearson 和 Spearman 约 0.42 到 0.46，说明预测值和真实 NUtE 有方向性关系，尤其支持排序信号存在。

## 第 6 页：为什么转成 high/low 筛查

页面放：
- 连续回归：用于证明有方向性信号。
- 二分类：用于育种或材料初筛，更符合“高端/低端”判断。
- 不建议说“精确预测”，建议说“潜力筛查”。

核心数字：
- regression score cut high/low：accuracy `0.677`，AUC `0.739`。
- overfit-controlled binary median_all：accuracy `0.687`，balanced accuracy `0.691`。
- extreme high/low：accuracy `0.742-0.744`。

口头讲法：

> 我们不是因为回归不好就硬转分类，而是先用回归证明图像有连续排序信号，再把这个信号转化成更适合初筛的 high/low 任务。

## 第 7 页：二分类不是“硬切标签碰巧对”

页面放：
- 模型预测 high / low 两组的真实 NUtE 分布箱线图。
- predicted high true NUtE mean `39.627`，predicted low true NUtE mean `33.873`。

推荐图：
- `reports/figures/regression_supports_binary_screening_611/binary_true_nute_by_predicted_class.png`
- 可选：`reports/figures/regression_supports_binary_screening_611/binary_high_score_bins_true_nute.png`

口头讲法：

> 模型判 high 的样本，真实 NUtE 均值确实更高。这比单独报 accuracy 更能说明分类结果背后有连续生物学信号。

## 第 8 页：深度学习路线检查

页面放表格：

| 输入 | 回归 R2 | Spearman | 二分类 AUC | 结论 |
| --- | ---: | ---: | ---: | --- |
| hand_701 | 0.195 | 0.464 | 0.728 | 当前最好 |
| deep_embedding_only | -0.020 | 0.196 | 0.618 | 明显较弱 |
| hand_701_plus_deep_embedding | 0.175 | 0.440 | 0.720 | 拼接无稳定增益 |

口头讲法：

> 我们不是没有试深度学习。TinyCNN 和 ResNet18 预训练 embedding 都做过小规模检查，但在 corrected 6.11 标签和当前黑底叶片图条件下没有超过手工特征路线，所以当前主线仍然是 hand_701 + 稳健机器学习。

## 第 9 页：demo 展示方式

页面放：
- demo 上传入口截图。
- 多图选项：同一植株多视角 / 同一区域多株。
- 输出：叶氮浓度参考、NUtE 高/低潜力等级、每张图 mask 和参考分数。

口头讲法：

> 如果上传同一植株不同视角，输出的是该植株的综合氮水平和 NUtE 潜力；如果上传同一区域多株，输出的是该小区或采样区域的综合判断。

## 第 10 页：边界、价值和下一步

页面放：
- 当前边界：黑底标准化叶片图，不是田间整株冠层；不替代实验室测定。
- 当前价值：证明叶片图像中存在 NUtE 相关表型信号，可做高/低潜力初筛。
- 下一步：接入师兄同一 split 的 0.8 二分类路线；扩展到田间复杂背景；增加多光谱或更完整株型图像。

口头讲法：

> 这个项目现阶段最大的价值，不是把某个分数刷到最高，而是把老师的问题变成了可验证的机器学习问题，并给出了谨慎但有用的证据链。

## 老师追问时的短答

**问：为什么 R2 不高还说有价值？**

答：R2 不高说明不能精确测量 NUtE，但 Pearson/Spearman 和 high/low 结果说明图像有排序信号。我们把它定位为初筛，不替代实测。

**问：为什么不用深度学习？**

答：我们试过 TinyCNN 和 ResNet18 预训练 embedding。当前样本量和黑底叶片图下，深度 embedding 没有超过 701 维手工特征，所以暂时不作为主线。

**问：师兄说能到 0.8，你们为什么不到？**

答：要比较同一 6.11 标签、同一 fixed group split 和同一 high/low 定义。我们在随机或极端样本条件下也能出现 0.8 左右，但正式口径采用更严格的 fixed group split；如果师兄路线在同一口径下稳定 0.8，后续应接入我们的流程公平复现。

**问：U-Net 还有没有用？**

答：有用，但不是当前最强单图分类主线。U-Net 对叶片区域提取和后续田间复杂背景扩展有价值，在 corrected NUtE 组级多图回归中也有小幅正向增益。
