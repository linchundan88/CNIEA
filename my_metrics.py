# -*- coding: utf-8 -*-
"""按真实考试规则统计各模型四门考试的成绩与 95% 置信区间。

考试规则（每门 100 分，60 分及格）：
    基础知识 / 相关专业知识 / 专业知识：单选题，答对得满分，答错 0 分。
    专业实践能力（案例分析题）：多项选择，按“选对得分、选错倒扣、扣到本题 0 分为止”
    计算部分得分；每门内各题满分相同，例如本题满分 2 分、正确答案 ABDE 时：
        ABDE -> 2；ABD -> 1.5；ABCDE -> 1.5；AB -> 1；A -> 0.5；ABDF -> 1；ABCF -> 0。

单元得分 = 100 × 该单元各题得分比例的平均值；
“四门平均” = 四门得分的等权平均（每门权重相同，不按题数加权）。
置信区间采用 bootstrap 重采样（默认 10000 次，percentile 法）。

数据来源：results 目录下 my_predict.py / my_predict.bat 生成的结果文件，
文件名形如 <原文件名>_<模型名>.xlsx，其中含 Unit、predict_answer 与 Correct_Answer 列。

用法：
    python my_metrics.py                          # 统计 results 下的模型（默认排除 gpt-6.1-sol）
    python my_metrics.py --n-bootstrap 20000      # 改 bootstrap 次数（默认 10000）
    python my_metrics.py --results-dir other_dir  # 指定结果目录
    python my_metrics.py --filter _en_            # 只统计英文版数据的结果文件
    python my_metrics.py --exclude-filter _en_    # 只统计中文版数据的结果文件
    python my_metrics.py --no-plot                # 只出表，不画柱状图
    python my_metrics.py --no-default-exclude     # 让 gpt-6.1-sol 也参与统计

说明：gpt-6.1-sol 已被 gpt-6.2-astra 替代，默认不计算其指标；也可用 --exclude 追加要排除的模型。

结果同时打印到终端，并保存为：
    results/metrics_score.csv   成绩表（全英文表头与考试名称：Model / Subject / N /
                                Mean score / 95% CI / Passed）
    results/metrics_score.png   柱状图（图中文字全部为英文；各模型各单元 + Overall Average，误差线为 95%CI）
"""

import argparse
import glob
import os
import sys
import unicodedata

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from libs.my_helper_exam import (
    answer_score_ratio,
    get_option_letters,
    is_row_valid,
    normalize_answer,
)

RESULTS_DIR = os.path.join(BASE_DIR, 'results')
OUTPUT_FILE = os.path.join(RESULTS_DIR, 'metrics_score.csv')
CHART_FILE = os.path.join(RESULTS_DIR, 'metrics_score.png')

UNIT_COLUMN = 'Unit'
PREDICT_COLUMN = 'predict_answer'
TRUTH_COLUMN = 'Correct_Answer'
ALL_UNITS_LABEL = '四门平均'
UNKNOWN_UNIT_LABEL = '未标注单元'

N_BOOTSTRAP = 10000
SEED = 42
ALPHA = 0.05
PASS_SCORE = 60.0
# gpt-6.1-sol 已被 gpt-6.2-astra 替代，默认不参与性能指标统计
DEFAULT_EXCLUDED_MODELS = ('gpt-6.1-sol',)
REFERENCE_LINE = PASS_SCORE  # 柱状图上的红色点线基准线（及格线，%）
# 输出（终端表格、CSV、图形）中使用的模型显示名，文件匹配仍用原始模型名
MODEL_DISPLAY_NAMES = {
    'gemini-4-carbon': 'Gemini-4-Carbon',
    'gpt-6.2-astra': 'GPT-6.2 Astra',
    'qwen4-max': 'Qwen4-Max',
    'claude-fable-5-2': 'Claude-Fable-5.2',
    'gpt-6.1-sol': 'GPT-6.1 Sol',
}
# 单元的考试顺序（中文、英文数据都适用），用于表格与图形排序
UNIT_ORDER = {
    '基础知识': 0, 'Basic Knowledge': 0,
    '相关专业知识': 1, 'Related Specialized Knowledge': 1,
    '专业知识': 2, 'Specialized Knowledge': 2,
    '专业实践能力': 3, 'Professional Practice Ability': 3,
}
# 柱状图只用英文，避免 matplotlib 缺少中文字体
UNIT_DISPLAY_NAMES = {
    '基础知识': 'Basic Knowledge',
    '相关专业知识': 'Related Professional Knowledge',
    '专业知识': 'Professional Knowledge',
    '专业实践能力': 'Professional Practice Ability',
    'Basic Knowledge': 'Basic Knowledge',
    'Related Specialized Knowledge': 'Related Professional Knowledge',
    'Related Professional Knowledge': 'Related Professional Knowledge',
    'Specialized Knowledge': 'Professional Knowledge',
    'Professional Knowledge': 'Professional Knowledge',
    'Professional Practice Ability': 'Professional Practice Ability',
}


def display_model_name(model):
    """把原始模型名（取自结果文件名）转换成输出用的显示名。"""
    return MODEL_DISPLAY_NAMES.get(model, model)


def display_unit_name(unit):
    """柱状图 x 轴使用的英文单元名；未知单元返回空串，由调用方编号显示。"""
    text = str(unit).strip()
    if text in UNIT_DISPLAY_NAMES:
        return UNIT_DISPLAY_NAMES[text]
    if text and text.isascii():
        return text
    return ''


# CSV 输出使用全英文表头、英文考试名称和 Yes/No
CSV_COLUMN_NAMES = {
    '模型': 'Model',
    '单元': 'Subject',
    '题数': 'N',
    '平均得分(%)': 'Mean score (%)',
    '95%CI下限(%)': '95% CI lower (%)',
    '95%CI上限(%)': '95% CI upper (%)',
    '及格': 'Passed',
}


def build_english_csv_table(metrics):
    """Return a copy of the metrics table with English headers/values for CSV output."""
    table = metrics.rename(columns=CSV_COLUMN_NAMES).copy()

    subjects = list(dict.fromkeys(table['Subject'].tolist()))
    subject_names = {}
    for index, unit in enumerate(subjects):
        if unit == ALL_UNITS_LABEL:
            subject_names[unit] = 'Overall Average'
        else:
            subject_names[unit] = display_unit_name(unit) or f'Subject {index + 1}'
    table['Subject'] = table['Subject'].map(subject_names)
    table['Passed'] = table['Passed'].map({'是': 'Yes', '否': 'No'}).fillna(table['Passed'])
    return table


def list_result_files(results_dir, excluded=(), name_filter='', exclude_filter=''):
    """返回 [(模型名, 文件路径)]，模型名取自文件名最后一个下划线之后的部分。

    excluded 中的模型不参与统计（默认排除 gpt-6.1-sol：它已被 gpt-6.2-astra 替代）。
    name_filter / exclude_filter 不为空时按文件名子串过滤，用于区分中英文数据。
    """
    excluded = set(excluded)
    files = []
    for path in glob.glob(os.path.join(results_dir, '*.xlsx')):
        name = os.path.basename(path)
        if name.startswith('~$'):
            continue  # Excel 打开时产生的临时锁文件
        if name_filter and name_filter not in name:
            continue
        if exclude_filter and exclude_filter in name:
            continue
        stem = os.path.splitext(name)[0]
        if '_' not in stem:
            continue
        model = stem.rsplit('_', 1)[1]
        if model in excluded:
            continue
        files.append((model, path))
    return sorted(files)


def bootstrap_ci(values, rng, n_bootstrap=N_BOOTSTRAP, alpha=ALPHA):
    """bootstrap 重采样估计均值的 95% 置信区间（percentile 法）。"""
    values = np.asarray(values, dtype=float)
    n = values.size
    if n == 0:
        return float('nan'), float('nan')

    resampled_means = values[rng.integers(0, n, size=(n_bootstrap, n))].mean(axis=1)
    lower, upper = np.percentile(resampled_means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(lower), float(upper)


def load_scores(path):
    """读取结果文件，返回含 Unit、score 两列的数据框（只保留可评分题目）。

    score 为本题得分比例（0~1）：单选答对为 1，案例分析题按“选对得分、选错倒扣、
    扣到 0 分为止”计算。答案先按题目实际的选项范围做规范化；
    is_valid=0 和没有正确答案的题目不参与统计。
    """
    df = pd.read_excel(path)
    missing = [column for column in (UNIT_COLUMN, PREDICT_COLUMN, TRUTH_COLUMN)
               if column not in df.columns]
    if missing:
        raise ValueError(f'结果文件缺少列 {", ".join(missing)}：{path}')

    units = []
    scores = []
    for index in range(len(df)):
        record = df.iloc[index].to_dict()
        if not is_row_valid(record):
            continue
        valid_letters = get_option_letters(record) or None
        truth = normalize_answer(record.get(TRUTH_COLUMN), valid_letters)
        if not truth:
            continue
        predicted = normalize_answer(record.get(PREDICT_COLUMN), valid_letters)

        unit = record.get(UNIT_COLUMN)
        if unit is None or (isinstance(unit, float) and np.isnan(unit)) \
                or str(unit).strip() in ('', 'nan'):
            unit = UNKNOWN_UNIT_LABEL
        units.append(str(unit).strip())
        scores.append(answer_score_ratio(predicted, truth, valid_letters))

    if not scores:
        raise ValueError(f'结果文件中没有可评分的题目（缺少正确答案或全部题目无效）：{path}')
    return pd.DataFrame({UNIT_COLUMN: units, 'score': scores})


def unit_sort_key(unit):
    """单元按考试顺序排列，未知单元排在后面（数值型优先，其次按字符串）。"""
    text = str(unit).strip()
    if text in UNIT_ORDER:
        return (0, UNIT_ORDER[text])
    try:
        return (1, float(text))
    except (TypeError, ValueError):
        return (2, text)


def make_summary_row(model, unit_label, n, mean_ratio, lower, upper, passed=None):
    """把得分比例与置信区间整理成一行指标；比例统一换算成百分制得分。

    passed 为 None 时按本行得分是否达到 60 分判断；四门平均行传入“四门是否均及格”。
    """
    score = mean_ratio * 100
    if passed is None:
        passed = score >= PASS_SCORE
    return {
        '模型': model,
        '单元': unit_label,
        '题数': n,
        '平均得分(%)': round(score, 2),
        '95%CI下限(%)': round(lower * 100, 2),
        '95%CI上限(%)': round(upper * 100, 2),
        '及格': '是' if passed else '否',
    }


def summarize_unit(model, unit_label, scores, seed, n_bootstrap, alpha):
    """统计一个单元的平均得分与 95%CI（每个单元用独立同种子的随机数发生器）。"""
    values = np.asarray(scores, dtype=float)
    # 每个单元用独立同种子的随机数发生器，结果不随单元的统计顺序变化
    lower, upper = bootstrap_ci(values, np.random.default_rng(seed), n_bootstrap, alpha)
    return make_summary_row(model, unit_label, values.size, float(values.mean()), lower, upper)


def summarize_overall(model, df, seed, n_bootstrap, alpha):
    """统计“四门平均”得分：每门先算平均得分，再对四门等权平均。

    bootstrap 时在每门内部重采样，再按等权重合成，保证 49 题的专业实践能力
    与各 100 题的另外三门权重相同。
    """
    units = sorted(df[UNIT_COLUMN].unique().tolist(), key=unit_sort_key)
    groups = [df.loc[df[UNIT_COLUMN] == unit, 'score'].to_numpy(dtype=float)
              for unit in units]
    groups = [group for group in groups if group.size]
    if not groups:
        return make_summary_row(model, ALL_UNITS_LABEL, 0, float('nan'),
                                float('nan'), float('nan'))

    mean_ratio = float(np.mean([group.mean() for group in groups]))
    # 考试要求四门都达到 60 分，因此四门平均行的“及格”= 四门是否均及格
    passed = bool(np.all([group.mean() * 100 >= PASS_SCORE for group in groups]))
    rng = np.random.default_rng(seed)
    replicates = np.zeros(n_bootstrap, dtype=float)
    for group in groups:
        indices = rng.integers(0, group.size, size=(n_bootstrap, group.size))
        replicates += group[indices].mean(axis=1) / len(groups)
    lower, upper = np.percentile(replicates, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    n = int(sum(group.size for group in groups))
    return make_summary_row(model, ALL_UNITS_LABEL, n, mean_ratio,
                            float(lower), float(upper), passed)


def compute_metrics(results_dir, n_bootstrap=N_BOOTSTRAP, seed=SEED, alpha=ALPHA,
                    excluded=(), name_filter='', exclude_filter=''):
    files = list_result_files(results_dir, excluded, name_filter, exclude_filter)
    if not files:
        raise FileNotFoundError(
            f'{results_dir} 下没有找到 <文件名>_<模型名>.xlsx 形式的结果文件'
            + (f'（筛选条件：{name_filter}）' if name_filter else ''))

    seen_models = {}
    for model, path in files:
        if model in seen_models:
            raise ValueError(
                f'结果文件中有两个文件对应同一个模型名 {model!r}：\n'
                f'  {seen_models[model]}\n  {path}\n'
                f'中英文数据请分开统计：中文数据加 --exclude-filter _en_，'
                f'英文数据加 --filter _en_。')
        seen_models[model] = path

    rows = []
    used_files = []
    for model, path in files:
        df = load_scores(path)
        display_model = display_model_name(model)
        used_files.append((display_model, path, len(df)))

        units = sorted(df[UNIT_COLUMN].unique().tolist(), key=unit_sort_key)
        for unit in units:
            values = df.loc[df[UNIT_COLUMN] == unit, 'score'].to_numpy()
            rows.append(summarize_unit(display_model, unit, values,
                                       seed, n_bootstrap, alpha))
        rows.append(summarize_overall(display_model, df, seed, n_bootstrap, alpha))

    return pd.DataFrame(rows), used_files


def display_width(text):
    """按终端显示宽度计算字符串宽度（中日韩字符按 2 个字符宽计）。"""
    return sum(2 if unicodedata.east_asian_width(ch) in ('W', 'F') else 1 for ch in str(text))


def pad(text, width, align='left'):
    """按显示宽度补空格对齐（left / right / center）。"""
    text = str(text)
    gap = max(width - display_width(text), 0)
    if align == 'left':
        return text + ' ' * gap
    if align == 'right':
        return ' ' * gap + text
    left = gap // 2
    return ' ' * left + text + ' ' * (gap - left)


def format_table(metrics):
    """把指标表格式化为等宽文本，便于终端阅读。"""
    widths = (16, 14, 6, 11, 22, 6)
    aligns = ('left', 'left', 'right', 'right', 'right', 'center')
    headers = ('模型', '单元', '题数', '平均得分', '95%CI', '及格')

    def render(cells):
        return '  '.join(pad(cell, width, align)
                         for cell, width, align in zip(cells, widths, aligns)).rstrip()

    lines = [render(headers), '-' * 85]
    previous_model = None
    for _, row in metrics.iterrows():
        model = row['模型'] if row['模型'] != previous_model else ''
        previous_model = row['模型']
        lines.append(render((
            model,
            row['单元'],
            int(row['题数']),
            '{:.2f}分'.format(row['平均得分(%)']),
            '[{:.2f}, {:.2f}]'.format(row['95%CI下限(%)'], row['95%CI上限(%)']),
            row['及格'],
        )))
    return '\n'.join(lines)


def plot_score_bars(metrics, output_file):
    """绘制分组柱状图（图中文字全部为英文）：x 轴为各单元（含四门平均），y 轴为百分制得分。"""
    try:
        import matplotlib
        matplotlib.use('Agg')  # 无界面环境也能保存图片
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(f'绘制柱状图需要 matplotlib，当前环境不可用：{exc}') from exc

    plt.rcParams['font.family'] = 'DejaVu Sans'

    model_order = list(dict.fromkeys(metrics['模型'].tolist()))
    unit_order = list(dict.fromkeys(metrics['单元'].tolist()))
    lookup = metrics.set_index(['模型', '单元'])

    colors = ['#4C72B0', '#DD8452', '#55A868', '#C44E52', '#8172B3', '#937860']
    group_count = len(unit_order)
    model_count = len(model_order)
    group_positions = np.arange(group_count)
    bar_width = 0.8 / model_count

    # 单元英文名较长，适当加宽画布，避免 x 轴标签重叠
    figure, axes = plt.subplots(figsize=(max(12.0, 2.0 * group_count + 3.0), 5.6))

    for j, model in enumerate(model_order):
        offset = (j - (model_count - 1) / 2) * bar_width
        values, lower_errors, upper_errors = [], [], []
        for unit in unit_order:
            row = lookup.loc[(model, unit)]
            score = float(row['平均得分(%)'])
            values.append(score)
            lower_errors.append(max(score - float(row['95%CI下限(%)']), 0.0))
            upper_errors.append(max(float(row['95%CI上限(%)']) - score, 0.0))

        positions = group_positions + offset
        bars = axes.bar(positions, values, width=bar_width * 0.92,
                        color=colors[j % len(colors)], label=model,
                        yerr=[lower_errors, upper_errors], capsize=3,
                        error_kw={'elinewidth': 1.0, 'ecolor': '#444444'})

        for bar, value, upper in zip(bars, values, upper_errors):
            axes.text(bar.get_x() + bar.get_width() / 2, value + upper + 0.8,
                      f'{value:.2f}', ha='center', va='bottom', fontsize=8, color='#222222')

    tick_labels = []
    for position, unit in enumerate(unit_order):
        if unit == ALL_UNITS_LABEL:
            tick_labels.append('Overall Average')
        else:
            tick_labels.append(display_unit_name(unit) or f'Unit {position + 1}')

    axes.set_xticks(group_positions)
    axes.set_xticklabels(tick_labels)
    axes.set_ylabel('Score (%)')
    axes.set_ylim(0, 105)
    axes.set_yticks(np.arange(0, 101, 10))
    axes.yaxis.grid(True, linestyle='--', linewidth=0.6, color='#CCCCCC')
    axes.set_axisbelow(True)
    axes.spines['top'].set_visible(False)
    axes.spines['right'].set_visible(False)
    # 60 分红线及格线（画在柱子上层，保证可见）
    axes.axhline(REFERENCE_LINE, color='red', linestyle=':', linewidth=1.6, zorder=4,
                 label=f'Passing line ({REFERENCE_LINE:.0f})')
    axes.text(group_count - 0.5, REFERENCE_LINE + 0.8, f'{REFERENCE_LINE:.0f}',
              ha='right', va='bottom', fontsize=8, color='red', zorder=5)
    axes.set_title('Exam score of each model per subject and overall\n'
                   '(error bars: 95% bootstrap confidence interval)',
                   fontsize=12, pad=12)
    axes.legend(loc='upper center', bbox_to_anchor=(0.5, -0.08),
                ncol=min(model_count + 1, 5), frameon=False)

    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_file, dpi=150, bbox_inches='tight')
    plt.close(figure)
    return output_file


def main():
    parser = argparse.ArgumentParser(description='按真实考试规则统计各模型四门考试的成绩与 95% 置信区间')
    parser.add_argument('--results-dir', default=RESULTS_DIR, help='结果文件目录')
    parser.add_argument('--output', default=OUTPUT_FILE, help='指标 CSV 输出路径')
    parser.add_argument('--n-bootstrap', type=int, default=N_BOOTSTRAP, help='bootstrap 重采样次数')
    parser.add_argument('--seed', type=int, default=SEED, help='bootstrap 随机种子')
    parser.add_argument('--alpha', type=float, default=ALPHA, help='显著性水平（0.05 对应 95%% 置信区间）')
    parser.add_argument('--plot', default=CHART_FILE, help='柱状图输出路径（PNG）')
    parser.add_argument('--no-plot', action='store_true', help='不绘制柱状图')
    parser.add_argument('--filter', default='', help='只统计文件名包含该子串的结果文件（如 _en_）')
    parser.add_argument('--exclude-filter', default='',
                        help='排除文件名包含该子串的结果文件（如 _en_，用于只看中文数据）')
    parser.add_argument('--exclude', action='append', default=[],
                        help='不参与统计的模型名，可重复指定；默认已排除 gpt-6.1-sol')
    parser.add_argument('--no-default-exclude', action='store_true',
                        help='不使用默认排除列表（即让 gpt-6.1-sol 也参与统计）')
    args = parser.parse_args()

    excluded = [] if args.no_default_exclude else list(DEFAULT_EXCLUDED_MODELS)
    excluded += args.exclude or []

    metrics, used_files = compute_metrics(args.results_dir, args.n_bootstrap, args.seed,
                                          args.alpha, excluded, args.filter,
                                          args.exclude_filter)

    print('使用的结果文件：')
    for model, path, n in used_files:
        print(f'  {model}: {path}（{n} 题）')
    if excluded:
        print(f'已排除模型（不参与统计）：{", ".join(sorted(set(excluded)))}')
    print(f'\n计分规则：每门 100 分、60 分及格；案例分析题按“选对得分、选错倒扣、'
          f'扣到本题 0 分为止”；四门平均为每门等权平均。')
    print(f'置信区间：bootstrap {args.n_bootstrap} 次，percentile 法，'
          f'置信水平 {100 * (1 - args.alpha):.0f}%，随机种子 {args.seed}\n')

    print(format_table(metrics))

    output_dir = os.path.dirname(args.output)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    build_english_csv_table(metrics).to_csv(args.output, index=False, encoding='utf-8-sig')
    print(f'\n成绩表已保存到 {args.output}（英文表头与英文考试名称）')

    if not args.no_plot:
        chart_file = plot_score_bars(metrics, args.plot)
        print(f'柱状图已保存到 {chart_file}')


if __name__ == '__main__':
    main()
