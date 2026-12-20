# -*- coding: utf-8 -*-
"""对多个模型的考试成绩做统计假设检验，判断模型之间是否存在统计学显著差异。

与旧版（单选题、只按“对/错”比较）的区别：
  本数据集四门考试中，基础知识 / 相关专业知识 / 专业知识 为单选题，每题得分是 0/1；
  专业实践能力（案例分析题）为多项选择，按“选对得分、选错倒扣、扣到本题 0 分为止”
  计算部分得分（0~1 的比例），每门内各题满分相同。因此这里以“每题得分比例”为
  分析变量，按题目逐题配对检验；当某个范围内的得分全为 0/1 时，会自动使用原脚本的
  二分类检验（Cochran's Q / McNemar），与旧版口径一致。

检验方法：
  1. 多模型整体差异（按范围：全部题目 + 四个单元）
     - 二分类范围（得分只有 0/1）：Cochran's Q 检验，Q ~ χ²(k-1)。
     - 含部分得分的范围：Friedman 检验（Cochran's Q 的连续/有序得分推广），
       带并列秩校正，Q ~ χ²(k-1)。
     - 两者的共同点：H0 为“各模型在同一批题目上的得分分布相同”，即每道题内各模型
       得分可交换。k = 2 时 Friedman 等价于配对符号检验（只看方向、不看差值大小），
       因此只有两个模型时，整体检验请以两两检验（McNemar/Wilcoxon）为准。
     - 置换检验：题目数有限、且“全对/全错”的题目较多时 χ² 近似可能偏乐观，
       因此补充 Monte Carlo 置换检验——在每道题内随机重排各模型的得分，
       重算统计量得到零分布，p(置换) = (1 + 未少于观测值的置换次数) / (B + 1)。
     - 多重比较：全部题目 + 各单元共（单元数 + 1）次检验视为同一检验族，
       对置换 p 值做 Holm-Bonferroni 校正，显著性以校正后 p 值为准。
     - 各考试单独检验：额外对每个考试（subject）单独做一次二分类 Cochran's Q
       （完全答对 = 1，否则 0），四个考试构成一个独立检验族并做 Holm 校正，
       便于按科目报告 Cochran's Q 结果（专业实践能力也包含在内）。
  2. 事后两两比较（同一批题目上的配对比较）
     - 二分类范围：McNemar 精确检验（b = 仅 A 正确，c = 仅 B 正确），
       p = binomtest(b, b+c, 0.5)；同时给出连续性校正的渐近 p 值。
     - 含部分得分的范围：Wilcoxon 符号秩检验（逐题得分差），
       正/负/零差值题数分别对应 A 更高 / B 更高 / 持平。
     - 效应量：平均得分差（百分点，pp），即两模型平均得分之差。
     - 多重比较：同一范围内所有模型对的 p 值用 Holm-Bonferroni 逐步校正；
       全部题目与各单元内部分别校正。最终结论以校正后 p 值为准。
  3. 重点模型对列表
     - 默认单独列出 Gemini-4-Carbon vs GPT-6.2 Astra、Gemini-4-Carbon vs Qwen4-Max
       在全部题目与各单元的配对检验结果（得分差、未校正/校正后 p 值、是否显著）；
       可用 --focus-model 改焦点模型，或 --no-focus 关闭。

数值格式：检验统计量（Q）、p 值与平均得分差在终端表格和 CSV 中统一保留
3 位有效数字（四舍五入，ROUND_HALF_UP）；极小 p 值用科学计数法。

计分口径：每题得分 = 得分比例 × 本题满分；统计时用得分比例（0~1），与 my_metrics.py
的单元得分（100 × 该单元各题得分比例平均）一致。注意“全部题目”范围为逐题等权，
考试的四门等权平均见 my_metrics.py。

数据来源：results 目录下 my_predict.py / my_predict.bat 生成的结果文件，
文件名形如 <原文件名>_<模型名>.xlsx，含 Unit、Question_no、Question Stem、
Option_A~K、predict_answer、Correct_Answer 等列。
gpt-6.1-sol 已被 gpt-6.2-astra 替代，默认不参与检验。

用法：
    python my_statistical_tests.py                 # 默认排除 gpt-6.1-sol
    python my_statistical_tests.py --alpha 0.01    # 改显著性水平
    python my_statistical_tests.py --results-dir other_dir
    python my_statistical_tests.py --filter _en_   # 只检验英文版结果
    python my_statistical_tests.py --exclude-filter _en_  # 只检验中文版结果
    python my_statistical_tests.py --no-default-exclude  # 让 gpt-6.1-sol 也参与检验
    python my_statistical_tests.py --focus-model qwen4-max  # 改重点模型对表格的焦点模型
    python my_statistical_tests.py --no-focus      # 不输出重点模型对表格
    python my_statistical_tests.py --no-plot       # 只出表，不画柱状图

结果以英文打印到终端（表格、注释与结论），并保存为 results/stat_tests_multimodel.csv、
results/stat_tests_pairwise.csv、results/stat_tests_cochran_subjects.csv、
results/stat_tests_focus_pairs.csv，以及 p 值柱状图
results/stat_tests_multimodel.png（图中文字全部为英文）。
"""

import argparse
import glob
import os
import sys
import unicodedata
from decimal import Decimal, ROUND_HALF_UP, localcontext

import numpy as np
import pandas as pd
from fractions import Fraction
from scipy.stats import binomtest, chi2, rankdata, wilcoxon

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from libs.my_helper_exam import (
    answer_score_ratio,
    answer_score_ratio_exact,
    get_option_letters,
    is_row_valid,
    normalize_answer,
)

RESULTS_DIR = os.path.join(BASE_DIR, 'results')
MULTIMODEL_CSV = 'stat_tests_multimodel.csv'
PAIRWISE_CSV = 'stat_tests_pairwise.csv'
COCHRAN_SUBJECTS_CSV = 'stat_tests_cochran_subjects.csv'
FOCUS_CSV = 'stat_tests_focus_pairs.csv'
CHART_FILE = 'stat_tests_multimodel.png'
# 默认重点展示 Gemini-4-Carbon 与另外两个模型在各单元的检验结果
FOCUS_MODEL = 'gemini-4-carbon'

UNIT_COLUMN = 'Unit'
QUESTION_NO_COLUMN = 'Question_no'
STEM_COLUMN = 'Question Stem'
PREDICT_COLUMN = 'predict_answer'
TRUTH_COLUMN = 'Correct_Answer'
ALL_SCOPE_LABEL = 'All questions'

ALPHA = 0.05
N_PERMUTATIONS = 10000   # 置换检验的置换次数
PERM_SEED = 42
# gpt-6.1-sol 已被 gpt-6.2-astra 替代，默认不参与统计检验
DEFAULT_EXCLUDED_MODELS = ('gpt-6.1-sol',)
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


# ---------------------------------------------------------------- 数据读取

def list_result_files(results_dir, excluded=(), name_filter='', exclude_filter=''):
    """返回 [(模型名, 文件路径)]，模型名取自文件名最后一个下划线之后的部分。

    excluded 中的模型不参与检验（默认排除 gpt-6.1-sol）。
    name_filter / exclude_filter 按文件名子串过滤，用于区分中英文数据。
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


def row_score(record):
    """返回该行的 (得分比例 0~1, 是否完全答对, 得分比例的 Fraction 精确值)。"""
    valid_letters = get_option_letters(record) or None
    truth = normalize_answer(record.get(TRUTH_COLUMN), valid_letters)
    if not truth:
        return None
    predicted = normalize_answer(record.get(PREDICT_COLUMN), valid_letters)
    ratio = answer_score_ratio(predicted, truth, valid_letters)
    ratio_exact = answer_score_ratio_exact(predicted, truth, valid_letters)
    return ratio, int(bool(predicted) and predicted == truth), ratio_exact


def load_scores(results_dir, excluded=(), name_filter='', exclude_filter=''):
    """读取所有模型的结果，返回 (units, question_nos, {模型: 得分矩阵/全对矩阵})。

    各模型结果文件必须逐行对齐（同一题在同一行），用 (Question_no, Question Stem)
    校验。返回：
        units:          长度 n 的单元列表
        question_nos:   长度 n 的题号列表
        raw_models:     模型原始名列表
        score_matrix:   n × k，每题得分比例（0~1）
        exact_matrix:   n × k，每题是否完全答对（0/1）
    """
    files = list_result_files(results_dir, excluded, name_filter, exclude_filter)
    if len(files) < 2:
        raise FileNotFoundError(
            f'{results_dir} 下少于两个 <文件名>_<模型名>.xlsx 结果文件，无法做模型间比较')

    reference_keys = None
    reference_name = None
    units = None
    question_nos = None
    valid_mask = None
    raw_models = []
    score_columns = []
    exact_columns = []
    fraction_columns = []

    for model, path in files:
        df = pd.read_excel(path)
        required = (UNIT_COLUMN, QUESTION_NO_COLUMN, STEM_COLUMN,
                    PREDICT_COLUMN, TRUTH_COLUMN)
        missing = [column for column in required if column not in df.columns]
        if missing:
            raise ValueError(f'{os.path.basename(path)} 缺少列：{", ".join(missing)}')

        keys = list(zip(df[QUESTION_NO_COLUMN].astype(str).tolist(),
                        df[STEM_COLUMN].astype(str).tolist()))
        file_units = [str(unit).strip() for unit in df[UNIT_COLUMN].tolist()]
        if reference_keys is None:
            reference_keys = keys
            reference_name = os.path.basename(path)
            units = file_units
            question_nos = df[QUESTION_NO_COLUMN].astype(str).tolist()
            valid_mask = np.array([is_row_valid(record) and row_score(record) is not None
                                   for record in df.to_dict('records')])
        elif keys != reference_keys:
            raise ValueError(
                f'{os.path.basename(path)} 的题目顺序与 {reference_name} 不一致，'
                f'无法按题配对比较')
        elif file_units != units:
            raise ValueError(
                f'{os.path.basename(path)} 的单元划分与 {reference_name} 不一致，'
                f'无法按题配对比较')

        scores = []
        exact = []
        fractions = []
        for record in df.to_dict('records'):
            result = row_score(record)
            if result is None:
                scores.append(0.0)
                exact.append(0)
                fractions.append(Fraction(0))
            else:
                scores.append(result[0])
                exact.append(result[1])
                fractions.append(result[2])

        raw_models.append(model)
        score_columns.append(np.asarray(scores, dtype=float))
        exact_columns.append(np.asarray(exact, dtype=int))
        fraction_columns.append(np.asarray(fractions, dtype=object))

    score_matrix = np.column_stack(score_columns)[valid_mask]
    exact_matrix = np.column_stack(exact_columns)[valid_mask]
    fraction_matrix = np.column_stack(fraction_columns)[valid_mask]
    units = [units[index] for index in np.flatnonzero(valid_mask)]
    question_nos = [question_nos[index] for index in np.flatnonzero(valid_mask)]
    return units, question_nos, raw_models, score_matrix, exact_matrix, fraction_matrix


# ---------------------------------------------------------------- 检验方法

def is_binary_scope(matrix):
    """该范围内的得分是否全为 0/1（即全部为单选题）。"""
    matrix = np.asarray(matrix, dtype=float)
    return bool(np.all((matrix == 0) | (matrix == 1)))


def cochran_q(matrix):
    """Cochran's Q 检验（二分类得分）。matrix：n 道题 × k 个模型的 0/1 矩阵。"""
    matrix = np.asarray(matrix, dtype=float)
    n, k = matrix.shape
    if n == 0 or k < 2:
        return float('nan'), max(k - 1, 0), float('nan')

    row_sums = matrix.sum(axis=1)
    col_sums = matrix.sum(axis=0)
    total = matrix.sum()

    denominator = k * total - np.sum(row_sums ** 2)
    if denominator <= 0:
        # 所有题目的模型间结果完全一致（或全对/全错），不存在差异
        return 0.0, k - 1, 1.0

    q = (k - 1) * (k * np.sum(col_sums ** 2) - total ** 2) / denominator
    return float(q), k - 1, float(chi2.sf(q, k - 1))


def friedman_q(matrix):
    """Friedman 检验（带并列秩校正），用于含部分得分的范围。

    Q = [12/(n·k·(k+1)) · ΣR_j² - 3n(k+1)] / [1 - Σ(t³-t)/(n(k³-k))]
    """
    matrix = np.asarray(matrix, dtype=float)
    n, k = matrix.shape
    if n == 0 or k < 2:
        return float('nan'), max(k - 1, 0), float('nan')

    ranks = rankdata(matrix, axis=1)
    rank_sums = ranks.sum(axis=0)
    q = 12.0 / (n * k * (k + 1)) * np.sum(rank_sums ** 2) - 3.0 * n * (k + 1)

    tie_sum = 0.0
    for row in matrix:
        counts = np.unique(row, return_counts=True)[1]
        tie_sum += float(np.sum(counts.astype(float) ** 3 - counts))
    correction = 1.0 - tie_sum / (n * (k ** 3 - k))
    if correction <= 0:
        return 0.0, k - 1, 1.0

    q /= correction
    return float(q), k - 1, float(chi2.sf(q, k - 1))


def permutation_cochran(matrix, n_permutations=N_PERMUTATIONS, seed=PERM_SEED):
    """Cochran's Q 的置换检验（Monte Carlo）。

    零假设下每道题内部各模型的结果可交换：对每行随机重排 0/1（等价于把该题答对的
    次数随机分配给 k 个模型），重算 Q，得到零分布，再用 (1+超出次数)/(B+1) 估计 p。
    """
    matrix = np.asarray(matrix, dtype=int)
    n, k = matrix.shape
    q_observed, _, _ = cochran_q(matrix)
    if n == 0 or k < 2 or not np.isfinite(q_observed):
        return q_observed, float('nan')

    row_sums = matrix.sum(axis=1).astype(int)
    denominator = k * matrix.sum() - np.sum(row_sums ** 2)
    if denominator <= 0:
        return q_observed, 1.0

    rng = np.random.default_rng(seed)
    row_index = np.arange(n)[:, None]
    rank_base = np.arange(k)[None, :]
    exceed = 0
    for _ in range(n_permutations):
        # 每行随机排列 k 个位置，取前 row_sums 个为“答对”，等价于行内重排
        order = np.argsort(rng.random((n, k)), axis=1)
        ranks = np.empty_like(order)
        ranks[row_index, order] = rank_base
        col_sums = (ranks < row_sums[:, None]).sum(axis=0)
        total = col_sums.sum()
        q = (k - 1) * (k * np.sum(col_sums ** 2) - total ** 2) / denominator
        if q >= q_observed - 1e-12:
            exceed += 1

    return q_observed, float((1 + exceed) / (n_permutations + 1))


def permutation_friedman(matrix, n_permutations=N_PERMUTATIONS, seed=PERM_SEED):
    """Friedman 检验的置换检验（Monte Carlo）。

    H0 下每道题内各模型的得分可交换：对每行随机重排秩，重算 Q 得到零分布。
    并列结构在行内重排下不变，因此并列校正系数为常数。
    """
    matrix = np.asarray(matrix, dtype=float)
    n, k = matrix.shape
    q_observed, _, _ = friedman_q(matrix)
    if n == 0 or k < 2 or not np.isfinite(q_observed):
        return q_observed, float('nan')

    ranks = rankdata(matrix, axis=1)
    tie_sum = 0.0
    for row in matrix:
        counts = np.unique(row, return_counts=True)[1]
        tie_sum += float(np.sum(counts.astype(float) ** 3 - counts))
    correction = 1.0 - tie_sum / (n * (k ** 3 - k))
    if correction <= 0:
        return q_observed, 1.0

    rng = np.random.default_rng(seed)
    exceed = 0
    for _ in range(n_permutations):
        order = np.argsort(rng.random((n, k)), axis=1)
        permuted = np.take_along_axis(ranks, order, axis=1)
        rank_sums = permuted.sum(axis=0)
        q = (12.0 / (n * k * (k + 1)) * np.sum(rank_sums ** 2)
             - 3.0 * n * (k + 1)) / correction
        if q >= q_observed - 1e-12:
            exceed += 1

    return q_observed, float((1 + exceed) / (n_permutations + 1))


def mcnemar_exact(correct_a, correct_b):
    """配对 McNemar 检验：返回 (b, c, 精确 p, 渐近 p)。

    b = 仅模型 A 答对的题数，c = 仅模型 B 答对的题数。
    精确 p 用二项检验（binomtest, p=0.5）；渐近 p 用带连续性校正的卡方。
    """
    a = np.asarray(correct_a, dtype=bool)
    b_array = np.asarray(correct_b, dtype=bool)

    only_a = int(np.sum(a & ~b_array))
    only_b = int(np.sum(~a & b_array))
    discordant = only_a + only_b

    if discordant == 0:
        return only_a, only_b, 1.0, 1.0

    p_exact = float(binomtest(only_a, discordant, 0.5).pvalue)
    chi2_stat = (abs(only_a - only_b) - 1) ** 2 / discordant
    p_asymptotic = float(chi2.sf(chi2_stat, 1))
    return only_a, only_b, p_exact, p_asymptotic


def wilcoxon_paired(score_a, score_b):
    """配对 Wilcoxon 符号秩检验：返回 (A 更高的题数, B 更高的题数, 持平题数, p)。

    score_a / score_b 必须是 Fraction 序列（由 load_scores 的 fraction_matrix 提供）。
    差值按有理数精确计算并判定并列，因此数学上相等的差值必然获得相同秩；若改用
    浮点差值，1/3 与 2/6 之类的相等差值会被判为不等，改变并列数量与秩次，进而使
    p 值偏离（见 README 与论文 Methods：差值按计分公式的精确分数排序）。
    """
    diff_exact = [Fraction(a) - Fraction(b) for a, b in zip(score_a, score_b)]

    higher_a = sum(1 for d in diff_exact if d > 0)
    higher_b = sum(1 for d in diff_exact if d < 0)
    ties = len(diff_exact) - higher_a - higher_b

    if higher_a == 0 and higher_b == 0:
        return higher_a, higher_b, ties, 1.0
    diff = np.asarray([float(d) for d in diff_exact], dtype=float)
    try:
        p_value = float(wilcoxon(diff, zero_method='wilcox',
                                 alternative='two-sided').pvalue)
    except ValueError:
        p_value = float('nan')
    return higher_a, higher_b, ties, p_value


def holm_adjust(p_values):
    """Holm-Bonferroni 多重比较校正，返回与输入同序的校正后 p 值。"""
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    order = np.argsort(p_values)
    adjusted = np.empty(m, dtype=float)
    running_max = 0.0
    for rank, idx in enumerate(order):
        value = min(1.0, (m - rank) * p_values[idx])
        running_max = max(running_max, value)
        adjusted[idx] = running_max
    return adjusted


def round_sig(value, digits=3):
    """四舍五入到指定有效数字（Decimal ROUND_HALF_UP），返回 Decimal/float。"""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return value
    if not np.isfinite(number) or number == 0:
        return number

    decimal_value = Decimal(str(number))
    exponent = decimal_value.adjusted()
    with localcontext() as ctx:
        ctx.prec = 50
        quantum = Decimal(1).scaleb(exponent - digits + 1)
        rounded = decimal_value.quantize(quantum, rounding=ROUND_HALF_UP)
        # 9.999 进位成 10.00 会改变数量级，需按新数量级再舍入一次
        if rounded.adjusted() != exponent:
            exponent = rounded.adjusted()
            quantum = Decimal(1).scaleb(exponent - digits + 1)
            rounded = decimal_value.quantize(quantum, rounding=ROUND_HALF_UP)
    return rounded


def format_sig(value, digits=3):
    """把数值显示为 digits 位有效数字；极小/极大值用科学计数法。"""
    rounded = round_sig(value, digits)
    if rounded is None:
        return 'nan'
    if isinstance(rounded, Decimal):
        if not rounded.is_finite():
            return 'nan'
        if rounded == 0:
            return '0'
        exponent = rounded.adjusted()
        if -4 <= exponent < digits:
            return f'{rounded:f}'
        return f'{rounded:e}'
    if isinstance(rounded, float) and not np.isfinite(rounded):
        return 'nan'
    if rounded == 0:
        return '0'
    return f'{rounded:g}'


def format_signed_sig(value, digits=3):
    """带正负号的 digits 位有效数字（用于得分差）。"""
    text = format_sig(value, digits)
    if text in ('nan', '0') or text.startswith('-'):
        return text
    return '+' + text


def unit_sort_key(unit):
    """单元按考试顺序排列，未知单元排在后面（数值型优先，其次按字符串）。"""
    text = str(unit).strip()
    if text in UNIT_ORDER:
        return (0, UNIT_ORDER[text])
    try:
        return (1, float(text))
    except (TypeError, ValueError):
        return (2, text)


# ---------------------------------------------------------------- 图形与表格

def plot_pvalues(rows, subtitle, alpha, output_file):
    """绘制多模型整体检验的 p 值柱状图（χ² 近似 vs 置换检验），保存为 PNG。"""
    try:
        import matplotlib
        matplotlib.use('Agg')  # 无界面环境也能保存图片
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise RuntimeError(f'绘制柱状图需要 matplotlib，当前环境不可用：{exc}') from exc

    plt.rcParams['font.family'] = 'DejaVu Sans'

    labels = ['All questions' if row['范围'] == ALL_SCOPE_LABEL
              else (display_unit_name(row['范围']) or f"Unit {index + 1}")
              for index, row in enumerate(rows)]
    chi_p = [row['p_chi'] for row in rows]
    perm_p = [row['p_perm'] for row in rows]

    positions = np.arange(len(labels))
    bar_width = 0.35
    figure, axes = plt.subplots(figsize=(max(12.5, 2.2 * len(labels) + 3.0), 7.0))

    chi_bars = axes.bar(positions - bar_width / 2, chi_p, width=bar_width,
                        color='#4C72B0', label='Chi-square approximation')
    perm_bars = axes.bar(positions + bar_width / 2, perm_p, width=bar_width,
                         color='#DD8452', label='Permutation test')

    for bars, values in ((chi_bars, chi_p), (perm_bars, perm_p)):
        for bar, value in zip(bars, values):
            value = min(value, 1.0)
            # 小 p 值的柱子很矮，文字抬到显著性水平线之上，避免与红色虚线重叠
            label_y = max(value, alpha) + 0.02
            text = format_sig(value)
            axes.text(bar.get_x() + bar.get_width() / 2, label_y, text,
                      ha='center', va='bottom', fontsize=11, color='#222222', zorder=6)

    axes.axhline(alpha, color='red', linestyle='--', linewidth=1.2, zorder=5,
                 label=f'α = {alpha:g}')
    axes.set_xticks(positions)
    axes.set_xticklabels(labels, fontsize=12)
    axes.set_ylabel('p-value', fontsize=12)
    axes.set_ylim(0, 1.08)
    axes.set_yticks(np.arange(0, 1.01, 0.2))
    axes.tick_params(axis='y', labelsize=11)
    axes.yaxis.grid(True, linewidth=0.6, color='#DDDDDD')
    axes.set_axisbelow(True)
    axes.set_title("Multi-model test p-values (all questions and per subject)\n" + subtitle,
                   fontsize=14, pad=10)
    axes.legend(loc='upper left', fontsize=11, framealpha=0.9)

    output_dir = os.path.dirname(output_file)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    figure.tight_layout()
    figure.savefig(output_file, dpi=100, bbox_inches='tight')
    plt.close(figure)
    return output_file


def display_width(text):
    return sum(2 if unicodedata.east_asian_width(ch) in ('W', 'F') else 1 for ch in str(text))


def print_table(headers, rows, aligns=None):
    """按显示宽度对齐打印表格（中文占两格）。"""
    if aligns is None:
        aligns = ['right'] * len(headers)
    widths = [max(display_width(headers[i]), *(display_width(r[i]) for r in rows)) if rows
              else display_width(headers[i]) for i in range(len(headers))]

    def render(cells):
        parts = []
        for cell, width, align in zip(cells, widths, aligns):
            cell = str(cell)
            gap = max(width - display_width(cell), 0)
            if align == 'left':
                parts.append(cell + ' ' * gap)
            elif align == 'center':
                left = gap // 2
                parts.append(' ' * left + cell + ' ' * (gap - left))
            else:
                parts.append(' ' * gap + cell)
        return '  '.join(parts).rstrip()

    print(render(headers))
    print('-' * max(display_width(render(headers)), 20))
    for row in rows:
        print(render(row))


# ---------------------------------------------------------------- 主流程

def main():
    parser = argparse.ArgumentParser(
        description="对各模型考试成绩做 Cochran Q / Friedman 与 McNemar / Wilcoxon 假设检验")
    parser.add_argument('--results-dir', default=RESULTS_DIR, help='结果文件目录')
    parser.add_argument('--output-dir', default=RESULTS_DIR, help='统计结果 CSV 输出目录')
    parser.add_argument('--alpha', type=float, default=ALPHA, help='显著性水平')
    parser.add_argument('--n-permutations', type=int, default=N_PERMUTATIONS,
                        help='整体检验置换检验的置换次数')
    parser.add_argument('--seed', type=int, default=PERM_SEED, help='置换检验随机种子')
    parser.add_argument('--filter', default='', help='只统计文件名包含该子串的结果文件（如 _en_）')
    parser.add_argument('--exclude-filter', default='',
                        help='排除文件名包含该子串的结果文件（如 _en_，用于只看中文数据）')
    parser.add_argument('--exclude', action='append', default=[],
                        help='不参与检验的模型名，可重复指定；默认已排除 gpt-6.1-sol')
    parser.add_argument('--no-default-exclude', action='store_true',
                        help='不使用默认排除列表（即让 gpt-6.1-sol 也参与检验）')
    parser.add_argument('--focus-model', default=FOCUS_MODEL,
                        help='重点模型对表格的焦点模型（默认 gemini-4-carbon）')
    parser.add_argument('--no-focus', action='store_true',
                        help='不输出重点模型对在各单元的检验表格')
    parser.add_argument('--plot', default=None,
                        help='p 值柱状图输出路径（PNG），默认 <output-dir>/stat_tests_multimodel.png')
    parser.add_argument('--no-plot', action='store_true', help='不绘制柱状图')
    args = parser.parse_args()

    excluded = [] if args.no_default_exclude else list(DEFAULT_EXCLUDED_MODELS)
    excluded += args.exclude or []

    units, question_nos, raw_models, score_matrix, exact_matrix, fraction_matrix = load_scores(
        args.results_dir, excluded, args.filter, args.exclude_filter)
    models = [display_model_name(model) for model in raw_models]
    n = len(question_nos)
    k = len(models)

    print(f'Models compared ({k}): {", ".join(models)}')
    if excluded:
        print(f'Excluded models: '
              f'{", ".join(sorted(display_model_name(m) for m in set(excluded)))}')
    print(f'Items: {n} (paired item by item across models; item order verified)')
    print(f'Significance level: {args.alpha}\n')

    # ---- 各模型得分概况
    print('1. Score summary (each subject is scored out of 100; case-analysis items use '
          'partial credit; "All questions" weights every item equally; see my_metrics.py '
          'for the four-subject average)')
    unit_names = sorted(set(units), key=unit_sort_key)
    unit_labels = {unit: (display_unit_name(unit) or str(unit)) for unit in unit_names}
    summary_rows = []
    for j, model in enumerate(models):
        summary_rows.append([model, ALL_SCOPE_LABEL, n,
                             f'{score_matrix[:, j].mean() * 100:.2f}',
                             f'{exact_matrix[:, j].mean() * 100:.2f}%'])
        for unit in unit_names:
            mask = np.array([value == unit for value in units])
            summary_rows.append([model, unit_labels[unit], int(mask.sum()),
                                 f'{score_matrix[mask, j].mean() * 100:.2f}',
                                 f'{exact_matrix[mask, j].mean() * 100:.2f}%'])
    print_table(['Model', 'Scope', 'N', 'Mean score', 'Exact-match rate'],
                summary_rows, ['left', 'left', 'right', 'right', 'right'])
    print()

    # ---- 范围：all questions + each subject
    scopes = [(ALL_SCOPE_LABEL, np.ones(n, dtype=bool))]
    for unit in unit_names:
        scopes.append((unit_labels[unit], np.array([value == unit for value in units])))

    # ---- 多模型整体差异
    multimodel_rows = []
    for scope_label, scope_mask in scopes:
        scope_scores = score_matrix[scope_mask]
        binary = is_binary_scope(scope_scores)
        if binary:
            q_value, df_value, p_chi = cochran_q(scope_scores)
            _, p_perm = permutation_cochran(scope_scores, args.n_permutations, args.seed)
            method = "Cochran's Q"
        else:
            q_value, df_value, p_chi = friedman_q(scope_scores)
            _, p_perm = permutation_friedman(scope_scores, args.n_permutations, args.seed)
            method = 'Friedman'
        multimodel_rows.append({
            '范围': scope_label,
            '题数': int(scope_mask.sum()),
            '检验': method,
            'Q': q_value,
            'df': df_value,
            'p_chi': p_chi,
            'p_perm': p_perm,
        })

    # 全部题目与各单元共 len(scopes) 次检验视为同一检验族，对置换 p 值做 Holm 校正
    adjusted = holm_adjust([row['p_perm'] for row in multimodel_rows])
    for row, p_holm in zip(multimodel_rows, adjusted):
        row['p_holm'] = float(p_holm)

    print(f"2. Multi-model overall tests (H0: all models have the same score distribution on "
          f"the same items; Cochran's Q for binary scopes, Friedman for scopes with partial "
          f"credit; {args.n_permutations} permutations; Holm-Bonferroni correction across "
          f"the {len(scopes)} scopes)")
    if k == 2:
        print('  Note: with two models Friedman reduces to the sign test; use the pairwise '
              'tests (McNemar/Wilcoxon) for two-model comparisons.')
    print_table(['Scope', 'N', 'Test', 'Q', 'df', 'p (chi-square)', 'p (permutation)',
                 'p (Holm)', 'Conclusion'],
                [[row['范围'], row['题数'], row['检验'], format_sig(row['Q']), row['df'],
                  format_sig(row['p_chi']), format_sig(row['p_perm']), format_sig(row['p_holm']),
                  'Significant' if row['p_holm'] < args.alpha else 'Not significant']
                 for row in multimodel_rows],
                ['left', 'right', 'left', 'right', 'right', 'right', 'right', 'right', 'left'])
    print()

    # ---- 每个考试单独做 Cochran's Q（二分类：完全答对 = 1）
    subject_cochran_rows = []
    for unit in unit_names:
        mask = np.array([value == unit for value in units])
        binary_matrix = exact_matrix[mask]
        q_value, df_value, p_chi = cochran_q(binary_matrix)
        _, p_perm = permutation_cochran(binary_matrix, args.n_permutations, args.seed)
        subject_cochran_rows.append({
            '考试': unit_labels[unit],
            '题数': int(mask.sum()),
            'Q': q_value,
            'df': df_value,
            'p_chi': p_chi,
            'p_perm': p_perm,
        })

    # 四个考试构成一个检验族，对置换 p 值做 Holm 校正
    adjusted = holm_adjust([row['p_perm'] for row in subject_cochran_rows])
    for row, p_holm in zip(subject_cochran_rows, adjusted):
        row['p_holm'] = float(p_holm)

    print("  Cochran's Q for each subject separately (binary: full credit = 1; the four "
          "subjects form a separate test family with Holm-Bonferroni correction, so p(Holm) "
          "differs slightly from the five-scope family above):")
    print_table(['Subject', 'N', 'Q', 'df', 'p (chi-square)', 'p (permutation)',
                 'p (Holm)', 'Conclusion'],
                [[row['考试'], row['题数'], format_sig(row['Q']), row['df'],
                  format_sig(row['p_chi']), format_sig(row['p_perm']), format_sig(row['p_holm']),
                  'Significant' if row['p_holm'] < args.alpha else 'Not significant']
                 for row in subject_cochran_rows],
                ['left', 'right', 'right', 'right', 'right', 'right', 'right', 'left'])
    print()

    # ---- 两两比较：二分类范围用 McNemar，含部分得分的范围用 Wilcoxon
    pair_rows = []
    for scope_label, scope_mask in scopes:
        scope_scores = score_matrix[scope_mask]
        scope_exact = exact_matrix[scope_mask]
        scope_fractions = fraction_matrix[scope_mask]
        scope_n = int(scope_mask.sum())
        binary = is_binary_scope(scope_scores)
        scope_rows = []
        for i in range(k):
            for j in range(i + 1, k):
                if binary:
                    only_i, only_j, p_exact, _ = mcnemar_exact(
                        scope_exact[:, i], scope_exact[:, j])
                    higher_a, higher_b = only_i, only_j
                    ties = scope_n - only_i - only_j
                    method = 'McNemar'
                    p_value = p_exact
                else:
                    higher_a, higher_b, ties, p_value = wilcoxon_paired(
                        scope_fractions[:, i], scope_fractions[:, j])
                    method = 'Wilcoxon'
                score_diff = (scope_scores[:, i].mean() - scope_scores[:, j].mean()) * 100
                scope_rows.append({
                    '范围': scope_label, '题数': scope_n,
                    '模型A': models[i], '模型B': models[j], '检验': method,
                    'A更高': higher_a, 'B更高': higher_b, '持平': ties,
                    '得分差(pp)': score_diff,
                    'p_raw': p_value,
                })
        adjusted = holm_adjust([row['p_raw'] for row in scope_rows])
        for row, p_holm in zip(scope_rows, adjusted):
            row['p_holm'] = float(p_holm)
        pair_rows.extend(scope_rows)

    def pair_table(rows, with_scope):
        headers = (['Scope'] if with_scope else []) + [
            'Model A', 'Model B', 'Test', 'A higher', 'B higher', 'Ties',
            'Mean diff (pp)', 'p value', 'p (Holm)', 'Conclusion']
        aligns = (['left'] if with_scope else []) + [
            'left', 'left', 'left', 'right', 'right', 'right',
            'right', 'right', 'right', 'left']
        return headers, [[
            *([row['范围']] if with_scope else []),
            row['模型A'], row['模型B'], row['检验'],
            row['A更高'], row['B更高'], row['持平'],
            format_signed_sig(row['得分差(pp)']), format_sig(row['p_raw']),
            format_sig(row['p_holm']),
            'Significant' if row['p_holm'] < args.alpha else 'Not significant',
        ] for row in rows], aligns

    all_scope_rows = [row for row in pair_rows if row['范围'] == ALL_SCOPE_LABEL]
    unit_scope_rows = [row for row in pair_rows if row['范围'] != ALL_SCOPE_LABEL]

    print('3. Pairwise comparisons (all questions; McNemar for binary scopes, Wilcoxon for '
          'scopes with partial credit; Holm-Bonferroni correction)')
    headers, rows, aligns = pair_table(all_scope_rows, with_scope=False)
    print_table(headers, rows, aligns)
    print()

    print('4. Pairwise comparisons by subject (Holm-Bonferroni correction within each subject)')
    headers, rows, aligns = pair_table(unit_scope_rows, with_scope=True)
    print_table(headers, rows, aligns)
    print()

    # ---- 重点模型对：默认 Gemini-4-Carbon 分别与另外两个模型在各单元的检验
    show_focus_section = not args.no_focus
    focus_display = display_model_name(args.focus_model)
    focus_rows = []
    if show_focus_section and focus_display in models:
        for row in pair_rows:
            if row['模型A'] == focus_display:
                other = row['模型B']
                diff_focus = row['得分差(pp)']
            elif row['模型B'] == focus_display:
                other = row['模型A']
                diff_focus = -row['得分差(pp)']
            else:
                continue
            focus_rows.append({
                '范围': row['范围'],
                '题数': row['题数'],
                '对比': f'{focus_display} vs {other}',
                '检验': row['检验'],
                '得分差(pp)': diff_focus,
                'p_raw': row['p_raw'],
                'p_holm': row['p_holm'],
            })

    if focus_rows:
        print(f'5. Focus-model comparisons ({focus_display} vs each model; all questions and '
              f'each subject; Holm-Bonferroni correction)')
        print_table(['Scope', 'N', 'Comparison', 'Test', 'Mean diff (pp)',
                     'p value', 'p (Holm)', 'Conclusion'],
                    [[row['范围'], row['题数'], row['对比'], row['检验'],
                      format_signed_sig(row['得分差(pp)']), format_sig(row['p_raw']),
                      format_sig(row['p_holm']),
                      'Significant' if row['p_holm'] < args.alpha else 'Not significant']
                     for row in focus_rows],
                    ['left', 'right', 'left', 'left', 'right', 'right', 'right', 'left'])
        print('  (Mean diff = focus model - comparison model; positive means the focus model '
              'scores higher.)')
        print()
    elif show_focus_section:
        print(f'5. Focus-model comparisons: focus model {focus_display} is not among the '
              f'compared models; skipped.\n')

    # ---- 结论
    overall = multimodel_rows[0]
    conclusion_no = '6' if show_focus_section else '5'
    print(f'{conclusion_no}. Conclusions')
    print(f"  Multi-model overall test (all questions): {overall['检验']} "
          f"Q = {format_sig(overall['Q'])}, df = {overall['df']}, "
          f"p (chi-square) = {format_sig(overall['p_chi'])}, "
          f"p (permutation) = {format_sig(overall['p_perm'])}, "
          f"p (Holm, {len(scopes)} scopes) = {format_sig(overall['p_holm'])}")
    if overall['p_holm'] < args.alpha:
        print(f'  -> p(Holm) < {args.alpha}: model scores are not all equal; the overall '
              f'difference is statistically significant.')
    else:
        print(f'  -> p(Holm) >= {args.alpha}: after Holm correction across scopes, no '
              f'statistically significant overall difference was found.')
    if k == 2:
        print('  Note: with two models, the overall test (Friedman) and the pairwise tests '
              '(McNemar/Wilcoxon) use different criteria; rely on the pairwise tests.')

    significant_pairs = [row for row in all_scope_rows if row['p_holm'] < args.alpha]
    if significant_pairs:
        print('  Post-hoc pairwise comparisons (all questions; significant after Holm correction):')
        for row in significant_pairs:
            better = row['模型A'] if row['得分差(pp)'] > 0 else row['模型B']
            print(f"    {row['模型A']} vs {row['模型B']} ({row['检验']}): "
                  f"p (Holm) = {format_sig(row['p_holm'])}, "
                  f"mean difference {format_signed_sig(row['得分差(pp)'])} pp "
                  f"({better} higher)")
    else:
        print('  Post-hoc pairwise comparisons (all questions): no model pair remained '
              'significant after Holm correction (uncorrected p values may indicate trends).')

    sig_unit_pairs = [row for row in unit_scope_rows if row['p_holm'] < args.alpha]
    if sig_unit_pairs:
        print('  Post-hoc pairwise comparisons by subject (significant after within-subject '
              'Holm correction):')
        for row in sig_unit_pairs:
            better = row['模型A'] if row['得分差(pp)'] > 0 else row['模型B']
            print(f"    {row['范围']}: {row['模型A']} vs {row['模型B']} ({row['检验']}): "
                  f"p (Holm) = {format_sig(row['p_holm'])}, "
                  f"mean difference {format_signed_sig(row['得分差(pp)'])} pp "
                  f"({better} higher)")
    else:
        print('  Post-hoc pairwise comparisons by subject: no model pair remained significant '
              'after within-subject Holm correction.')

    # ---- 保存 CSV
    os.makedirs(args.output_dir, exist_ok=True)
    multimodel_csv = os.path.join(args.output_dir, MULTIMODEL_CSV)
    pairwise_csv = os.path.join(args.output_dir, PAIRWISE_CSV)
    cochran_subjects_csv = os.path.join(args.output_dir, COCHRAN_SUBJECTS_CSV)
    focus_csv = os.path.join(args.output_dir, FOCUS_CSV)

    pd.DataFrame({
        'Scope': [row['范围'] for row in multimodel_rows],
        'N': [row['题数'] for row in multimodel_rows],
        'Test': [row['检验'] for row in multimodel_rows],
        'Q': [format_sig(row['Q']) for row in multimodel_rows],
        'df': [row['df'] for row in multimodel_rows],
        'p_chi_square': [format_sig(row['p_chi']) for row in multimodel_rows],
        'p_permutation': [format_sig(row['p_perm']) for row in multimodel_rows],
        'p_Holm': [format_sig(row['p_holm']) for row in multimodel_rows],
        'Significant': ['Yes' if row['p_holm'] < args.alpha else 'No' for row in multimodel_rows],
    }).to_csv(multimodel_csv, index=False, encoding='utf-8-sig')

    pd.DataFrame({
        'Subject': [row['考试'] for row in subject_cochran_rows],
        'N': [row['题数'] for row in subject_cochran_rows],
        'Q': [format_sig(row['Q']) for row in subject_cochran_rows],
        'df': [row['df'] for row in subject_cochran_rows],
        'p_chi_square': [format_sig(row['p_chi']) for row in subject_cochran_rows],
        'p_permutation': [format_sig(row['p_perm']) for row in subject_cochran_rows],
        'p_Holm': [format_sig(row['p_holm']) for row in subject_cochran_rows],
        'Significant': ['Yes' if row['p_holm'] < args.alpha else 'No'
                        for row in subject_cochran_rows],
    }).to_csv(cochran_subjects_csv, index=False, encoding='utf-8-sig')

    pd.DataFrame([{
        'Scope': row['范围'],
        'N': row['题数'],
        'ModelA': row['模型A'],
        'ModelB': row['模型B'],
        'Test': row['检验'],
        'A_higher': row['A更高'],
        'B_higher': row['B更高'],
        'Ties': row['持平'],
        'Mean_diff_pp': format_signed_sig(row['得分差(pp)']),
        'p_value': format_sig(row['p_raw']),
        'p_Holm': format_sig(row['p_holm']),
        'Significant': 'Yes' if row['p_holm'] < args.alpha else 'No',
    } for row in pair_rows]).to_csv(pairwise_csv, index=False, encoding='utf-8-sig')

    if focus_rows:
        pd.DataFrame([{
            'Scope': row['范围'],
            'N': row['题数'],
            'Comparison': row['对比'],
            'Test': row['检验'],
            'Mean_diff_pp': format_signed_sig(row['得分差(pp)']),
            'p_value': format_sig(row['p_raw']),
            'p_Holm': format_sig(row['p_holm']),
            'Significant': 'Yes' if row['p_holm'] < args.alpha else 'No',
        } for row in focus_rows]).to_csv(focus_csv, index=False, encoding='utf-8-sig')

    print(f'\nMulti-model test results saved to {multimodel_csv}')
    print(f'Per-subject Cochran Q results saved to {cochran_subjects_csv}')
    print(f'Pairwise comparison results saved to {pairwise_csv}')
    if focus_rows:
        print(f'Focus-model results saved to {focus_csv}')

    if not args.no_plot:
        subtitle = f'{k} models; n = {n}; score-based tests'
        chart_file = args.plot or os.path.join(args.output_dir, CHART_FILE)
        plot_pvalues(multimodel_rows, subtitle, args.alpha, chart_file)
        print(f'Chart saved to {chart_file}')


if __name__ == '__main__':
    main()
