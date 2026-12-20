# Anesthesiologist Exam

## 项目简介

本项目用于评估大语言模型在麻醉学中级考试中的表现。项目包含中英文考试题库及部分题目的配图，可调用多个大语言模型逐题作答，并按照考试规则计算各科目成绩、四门等权平均成绩及 bootstrap 95% 置信区间，进一步完成多模型整体检验和模型间两两比较。

主要流程为：读取题库与配图 → 调用模型生成答案 → 保存逐题预测结果 → 计算考试成绩 → 执行统计假设检验 → 导出 CSV 表格和 PNG 图形。

## 文件说明

### 根目录

| 文件 | 用途 |
| --- | --- |
| `README.md` | 项目简介、目录结构及各文件用途说明。 |
| `.env` | 保存大语言模型接口配置，包括 `SERVICE_URL_ZZZ`（接口地址）和 `API_KEY_ZZZ`（接口密钥）；不应公开或提交真实密钥。 |
| `my_predict.py` | 核心预测脚本。读取中英文 Excel 题库，按题型构建提示词并处理配图，调用指定大语言模型作答，保存带 `predict_answer` 列的结果，同时打印按考试规则计算的成绩；支持限量调试和失败题目重试。 |
| `my_predict.bat` | Windows 批处理入口。依次调用 Qwen4-Max、GPT-6.2 Astra、Gemini-4-Carbon 和 Claude-Fable-5-2 执行 `my_predict.py`，并将附加参数传递给预测脚本。 |
| `my_metrics.py` | 成绩统计脚本。读取各模型预测结果，按真实考试规则计算各科目成绩和四门等权平均成绩，使用 bootstrap 估计 95% 置信区间，输出终端表格、`metrics_score.csv` 和 `metrics_score.png`。 |
| `my_statistical_tests.py` | 模型间统计比较脚本。根据得分类型选用 Cochran's Q、Friedman、McNemar 或 Wilcoxon 符号秩检验，并结合置换检验与 Holm-Bonferroni 多重比较校正，输出统计表和 p 值图。 |
| `my_paired_bootstrap.py` | 配对 bootstrap 脚本。按题目组（cluster）重采样，输出各模型的题目等权总分及 95% 置信区间，以及两种加权口径（题目等权 / 科目等权）和各科目内的配对均值差及 95% 置信区间。 |

### `libs/`：公共代码

| 文件 | 用途 |
| --- | --- |
| `libs/__init__.py` | Python 包标识文件，使 `libs` 可作为包导入；当前无具体实现代码。 |
| `libs/my_helper_exam.py` | 考试数据处理公共模块。定义题库字段，提供文本清理、选项识别、题型判断、提示词构建、模型答案解析、答案规范化、有效题筛选及部分得分计算等函数。 |
| `libs/my_helper_llm.py` | 大语言模型调用公共模块。加载 `.env`，创建 OpenAI 兼容客户端，构造文本或多模态消息，编码本地图片，并提供失败重试和指数退避机制。 |

### `datafiles/`：考试数据

| 文件 | 用途 |
| --- | --- |
| `datafiles/middle_level/Chinese/anesthesiologist_middle_level.xlsx` | 中文麻醉学中级考试题库，包含题干、题型、选项、正确答案、所属单元、配图路径和有效题标记等字段，是默认预测输入。 |
| `datafiles/middle_level/Chinese/images/基础知识_单选题_007_图5-1.png` | 中文题库“基础知识”第 7 道单选题的配图（图 5-1）。 |
| `datafiles/middle_level/Chinese/images/专业知识_单选题_025_图5-2.png` | 中文题库“专业知识”第 25 道单选题的配图（图 5-2）。 |
| `datafiles/middle_level/Chinese/images/专业知识_单选题_027_图5-3.png` | 中文题库“专业知识”第 27 道单选题的配图（图 5-3）。 |
| `datafiles/middle_level/Chinese/images/专业知识_单选题_029_图5-4.png` | 中文题库“专业知识”第 29 道单选题的配图（图 5-4）。 |
| `datafiles/middle_level/Chinese/images/专业知识_共用题干_097_CTP评分表.png` | 中文题库“专业知识”第 97 道共用题干题的 CTP 评分表配图。 |
| `datafiles/middle_level/English/anesthesiologist_middle_level_en.xlsx` | 英文版麻醉学中级考试题库，字段结构与中文题库一致，题目内容和题型名称为英文。 |
| `datafiles/middle_level/English/images_en/BasicKnowledge_SingleChoice_007_Fig5-1.png` | 英文题库 Basic Knowledge 第 7 道单选题的配图（Figure 5-1）。 |
| `datafiles/middle_level/English/images_en/SpecializedKnowledge_SingleChoice_025_Fig5-2.png` | 英文题库 Specialized Knowledge 第 25 道单选题的配图（Figure 5-2）。 |
| `datafiles/middle_level/English/images_en/SpecializedKnowledge_SingleChoice_027_Fig5-3.png` | 英文题库 Specialized Knowledge 第 27 道单选题的配图（Figure 5-3）。 |
| `datafiles/middle_level/English/images_en/SpecializedKnowledge_SingleChoice_029_Fig5-4.png` | 英文题库 Specialized Knowledge 第 29 道单选题的配图（Figure 5-4）。 |
| `datafiles/middle_level/English/images_en/SpecializedKnowledge_SharedStem_097_CTP_Score_Table.png` | 英文题库 Specialized Knowledge 第 97 道共用题干题的 CTP 评分表配图。 |

### `results/`：模型预测与统计结果

#### 逐题预测结果

| 文件 | 用途 |
| --- | --- |
| `results/anesthesiologist_middle_level_claude-fable-5-2.xlsx` | Claude-Fable-5-2 在中文题库上的逐题预测结果，保留原题库字段并追加 `predict_answer`。 |
| `results/anesthesiologist_middle_level_gemini-4-carbon.xlsx` | Gemini-4-Carbon 在中文题库上的逐题预测结果，保留原题库字段并追加 `predict_answer`。 |
| `results/anesthesiologist_middle_level_gpt-6.2-astra.xlsx` | GPT-6.2 Astra 在中文题库上的逐题预测结果，保留原题库字段并追加 `predict_answer`。 |
| `results/anesthesiologist_middle_level_qwen4-max.xlsx` | Qwen4-Max 在中文题库上的逐题预测结果，保留原题库字段并追加 `predict_answer`。 |

#### 成绩统计结果

| 文件 | 用途 |
| --- | --- |
| `results/metrics_score.csv` | `my_metrics.py` 生成的成绩汇总表，记录各模型在各科目及 Overall Average 中的题数、平均得分、95% 置信区间和是否及格。 |
| `results/metrics_score.png` | 与成绩汇总表对应的分组柱状图，展示各模型各科目及总体平均得分，误差线表示 bootstrap 95% 置信区间，并标出 60 分及格线。 |

#### 统计假设检验结果

| 文件 | 用途 |
| --- | --- |
| `results/stat_tests_multimodel.csv` | 全部题目及各科目的多模型整体检验结果，包括检验方法、Q 统计量、自由度、卡方近似 p 值、置换检验 p 值、Holm 校正后 p 值及显著性结论。 |
| `results/stat_tests_multimodel.png` | 多模型整体检验 p 值柱状图，对比卡方近似与置换检验结果，并标出显著性水平线。 |
| `results/stat_tests_cochran_subjects.csv` | 各考试单独进行的 Cochran's Q 检验结果，以是否完全答对作为二分类结局，并包含置换检验及 Holm 校正结果。 |
| `results/stat_tests_pairwise.csv` | 全部题目和各科目的模型两两比较结果，包括 McNemar 或 Wilcoxon 符号秩检验、得分差、原始及 Holm 校正后 p 值和显著性结论。 |
| `results/stat_tests_focus_pairs.csv` | 重点模型与其他模型的配对比较汇总，便于查看重点模型在全部题目及各科目中的得分差和统计显著性。 |

#### 配对 bootstrap 结果

| 文件 | 用途 |
| --- | --- |
| `results/item_weighted_overall.csv` | `my_paired_bootstrap.py` 生成的各模型题目等权总分（349 题等权）及按题目组重采样得到的 95% 置信区间。 |
| `results/paired_bootstrap_ci.csv` | 各模型对在「全部题目（题目等权）」「四门平均（科目等权）」及各科目内的配对均值差与未做多重校正的 95% 置信区间。 |

## 加权口径说明

论文报告两种总加权口径，二者不等价（四科题量分别为 100、100、100、49）：

- **科目等权（预设主要结局）**：每门先算平均得分，再对四门等权平均，对应 `my_metrics.py` 的 `Overall Average` 行与 eTable 1 的 `Overall Average` 行。
- **题目等权**：349 题等权平均，对应 Table 1、Table 2 的 all-items 检验与 eTable 1 的 `Overall Average (item-weighted)` 行。

置信区间的重抽样单位也不相同：科目得分与科目等权总分的 CI 按题目重采样（`my_metrics.py`）；题目等权总分与配对均值差的 CI 按题目组（cluster）重采样（`my_paired_bootstrap.py`），以处理共享题干或共享选项集题目的组内相依性。
