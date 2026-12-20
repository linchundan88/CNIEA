# -*- coding: utf-8 -*-
"""配对 bootstrap：题目等权总分 + 配对均值差的 95% 置信区间（cluster-aware）。

背景
----
论文主结局「四门平均」= 四门得分的等权平均（科目等权）；
而 all-items 统计比较按 349 题等权。两者权重不同，数值也不同
（例如 GPT-6.2 Astra − Gemini-4-Carbon：科目等权 9.38 pp，题目等权 9.21 pp）。
审稿意见要求：并列给出两种口径的总分，并明确标注各自对应的差值，
同时为配对均值差补充 bootstrap 置信区间（Wilcoxon 检验的是配对差值的秩，
并不直接检验均值差）。

重抽样单位
----------
题库中存在共享题干（共用题干单选题、案例分析题）与共享选项集（共用备选答案单选题）
的题目组，这些组内题目可能不独立。因此 bootstrap 以「题目组（cluster）」为单位、
在每门科目内部有放回重采样，避免按题目独立重采样低估方差。

输出
----
results/item_weighted_overall.csv   各模型题目等权总分及 95% CI
results/paired_bootstrap_ci.csv     6 个模型对在两种加权口径下的配对均值差及 95% CI

用法
----
    python my_paired_bootstrap.py
    python my_paired_bootstrap.py --n-bootstrap 20000 --seed 42
"""

import argparse
import glob
import os
import sys
from difflib import SequenceMatcher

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
ITEM_WEIGHTED_FILE = os.path.join(RESULTS_DIR, 'item_weighted_overall.csv')
PAIRED_CI_FILE = os.path.join(RESULTS_DIR, 'paired_bootstrap_ci.csv')

UNIT_COLUMN = 'Unit'
PREDICT_COLUMN = 'predict_answer'
TRUTH_COLUMN = 'Correct_Answer'
TYPE_COLUMN = 'Question Type'
STEM_COLUMN = 'Question Stem'
NO_COLUMN = 'Question_no'

N_BOOTSTRAP = 10000
SEED = 42
ALPHA = 0.05
DEFAULT_EXCLUDED_MODELS = ('gpt-6.1-sol',)
# 共用题干单选题：与上一题题干相似度不低于该阈值即视为同一题干组
STEM_SIMILARITY_THRESHOLD = 0.5
# 共用题干单选题：题干公共前缀达到该长度即视为同一题干组
STEM_PREFIX_THRESHOLD = 10
UNIT_ORDER = {
    '基础知识': 0, '相关专业知识': 1, '专业知识': 2, '专业实践能力': 3,
}


def display_model_name(model):
    return {
        'gemini-4-carbon': 'Gemini-4-Carbon',
        'gpt-6.2-astra': 'GPT-6.2 Astra',
        'qwen4-max': 'Qwen4-Max',
        'claude-fable-5-2': 'Claude-Fable-5.2',
    }.get(model, model)


def list_result_files(results_dir, excluded=()):
    excluded = set(excluded)
    files = []
    for path in glob.glob(os.path.join(results_dir, '*.xlsx')):
        name = os.path.basename(path)
        if name.startswith('~$'):
            continue
        stem = os.path.splitext(name)[0]
        if '_' not in stem:
            continue
        model = stem.rsplit('_', 1)[1]
        if model in excluded:
            continue
        files.append((model, path))
    return sorted(files)


def _first_sentence(text):
    """题干第一句（到第一个句号为止），用于识别同一患者的连续案例题。"""
    head = text.split('。')[0].strip()
    return head if len(head) >= 6 else ''


def _same_case(previous, current):
    """判断相邻两道共用题干题是否属于同一案例（题干组）。

    题库中后续提问常省略部分病例描述，仅凭整体相似度会把同一案例拆开，
    因此同时采用三条判据，命中任一条即归为同组：
      a) 题干整体相似度 >= STEM_SIMILARITY_THRESHOLD；
      b) 题干公共前缀长度 >= STEM_PREFIX_THRESHOLD；
      c) 题干第一句完全相同（同一患者的年龄/性别描述）。
    """
    if SequenceMatcher(None, previous, current).ratio() >= STEM_SIMILARITY_THRESHOLD:
        return True
    prefix = 0
    for char_a, char_b in zip(previous, current):
        if char_a != char_b:
            break
        prefix += 1
    if prefix >= STEM_PREFIX_THRESHOLD:
        return True
    first_a, first_b = _first_sentence(previous), _first_sentence(current)
    return bool(first_a) and first_a == first_b


def build_clusters(df):
    """为每道题分配题目组（cluster）编号，返回 list[str]。

    - 单选题：每题独立成组。
    - 共用备选答案单选题：选项集完全相同的题归为一组。
    - 共用题干单选题：题干与上一题高度相似（difflib ratio >= 阈值）即归为同组。
    - 案例分析题：按 Question_no 的「案例X」前缀归组。
    """
    n = len(df)
    clusters = [''] * n
    option_cols = [c for c in df.columns if c.startswith('Option_')]

    # 共用题干单选题：按题库顺序做链式聚类
    shared_stem_idx = df.index[df[TYPE_COLUMN] == '共用题干单选题'].tolist()
    group_id = None
    previous = None
    shared_groups = {}
    for i in shared_stem_idx:
        stem = str(df.at[i, STEM_COLUMN]).strip()
        if previous is not None and _same_case(previous, stem):
            pass  # 归入当前组
        else:
            group_id = f'STEM{len(shared_groups) + 1:02d}'
            shared_groups[group_id] = 0
        shared_groups[group_id] += 1
        clusters[i] = group_id
        previous = stem

    option_sets = {}
    for i in range(n):
        qtype = str(df.at[i, TYPE_COLUMN]).strip()
        if qtype == '单选题':
            clusters[i] = f'ITEM{i:03d}'
        elif qtype == '共用备选答案单选题':
            key = '||'.join(str(df.at[i, c]) for c in option_cols)
            option_sets.setdefault(key, f'OPT{len(option_sets) + 1:02d}')
            clusters[i] = option_sets[key]
        elif qtype == '案例分析题':
            prefix = str(df.at[i, NO_COLUMN]).split('-')[0]
            clusters[i] = f'CASE_{prefix}'
        elif qtype != '共用题干单选题':
            raise ValueError(f'未知题型：{qtype!r}')
    return clusters


def load_item_scores(path):
    """读取结果文件，返回含 Unit / score / cluster 的数据框（只保留可评分题目）。"""
    df = pd.read_excel(path)
    clusters = build_clusters(df)

    units, scores, used_clusters = [], [], []
    for index in range(len(df)):
        record = df.iloc[index].to_dict()
        if not is_row_valid(record):
            continue
        valid_letters = get_option_letters(record) or None
        truth = normalize_answer(record.get(TRUTH_COLUMN), valid_letters)
        if not truth:
            continue
        predicted = normalize_answer(record.get(PREDICT_COLUMN), valid_letters)
        units.append(str(record.get(UNIT_COLUMN)).strip())
        scores.append(answer_score_ratio(predicted, truth, valid_letters))
        used_clusters.append(clusters[index])

    if not scores:
        raise ValueError(f'结果文件中没有可评分的题目：{path}')
    return pd.DataFrame({UNIT_COLUMN: units, 'score': scores, 'cluster': used_clusters})


def cluster_weights(df, n_bootstrap, rng):
    """生成 bootstrap 权重矩阵 W（n_bootstrap × n_items）。

    每门科目内部按 cluster 有放回重采样（重采样个数 = 该科目 cluster 数），
    被抽中的 cluster 内所有题目权重各 +1。同一组 W 同时用于所有模型，
    因此得到的差值是配对差值。
    """
    n = len(df)
    W = np.zeros((n_bootstrap, n), dtype=float)
    for unit in sorted(df[UNIT_COLUMN].unique(), key=lambda u: UNIT_ORDER.get(u, 9)):
        positions = np.flatnonzero((df[UNIT_COLUMN] == unit).to_numpy())
        cluster_labels = df.iloc[positions]['cluster'].to_numpy()
        unique_clusters, inverse = np.unique(cluster_labels, return_inverse=True)
        n_clusters = unique_clusters.size
        picks = rng.integers(0, n_clusters, size=(n_bootstrap, n_clusters))
        counts = np.zeros((n_bootstrap, n_clusters), dtype=float)
        np.add.at(counts, (np.arange(n_bootstrap)[:, None], picks), 1.0)
        W[:, positions] = counts[:, inverse]
    return W


def subject_scope_weights(df, unit, n_bootstrap, rng):
    """单一科目内的 cluster 重采样权重矩阵（n_bootstrap × 该科目题数）。"""
    positions = np.flatnonzero((df[UNIT_COLUMN] == unit).to_numpy())
    cluster_labels = df.iloc[positions]['cluster'].to_numpy()
    unique_clusters, inverse = np.unique(cluster_labels, return_inverse=True)
    n_clusters = unique_clusters.size
    picks = rng.integers(0, n_clusters, size=(n_bootstrap, n_clusters))
    counts = np.zeros((n_bootstrap, n_clusters), dtype=float)
    np.add.at(counts, (np.arange(n_bootstrap)[:, None], picks), 1.0)
    return positions, counts[:, inverse]


def weighted_means(W, values):
    """按权重矩阵计算每个 bootstrap 样本的加权均值（题目等权口径）。"""
    return (W @ values) / W.sum(axis=1)


def subject_weighted_means(W, df, values):
    """科目等权口径：每门先按题算均值，再对四门等权平均。"""
    replicates = np.zeros(W.shape[0], dtype=float)
    units = sorted(df[UNIT_COLUMN].unique(), key=lambda u: UNIT_ORDER.get(u, 9))
    for unit in units:
        mask = (df[UNIT_COLUMN] == unit).to_numpy()
        replicates += weighted_means(W[:, mask], values[mask]) / len(units)
    return replicates


def main():
    parser = argparse.ArgumentParser(description='配对 bootstrap：题目等权总分与配对均值差 CI')
    parser.add_argument('--results-dir', default=RESULTS_DIR)
    parser.add_argument('--n-bootstrap', type=int, default=N_BOOTSTRAP)
    parser.add_argument('--seed', type=int, default=SEED)
    parser.add_argument('--alpha', type=float, default=ALPHA)
    args = parser.parse_args()

    files = list_result_files(args.results_dir)
    if not files:
        raise FileNotFoundError(f'{args.results_dir} 下没有找到结果文件')

    frames = {}
    for model, path in files:
        frames[model] = load_item_scores(path)
        print(f'读取 {display_model_name(model)}：{len(frames[model])} 题')

    reference_model = files[0][0]
    reference = frames[reference_model]
    for model, frame in frames.items():
        if len(frame) != len(reference) or \
                not np.array_equal(frame['cluster'].to_numpy(), reference['cluster'].to_numpy()):
            raise ValueError(f'{model} 的题目顺序或分组与 {reference_model} 不一致')

    # cluster 概况
    print('\n=== 题目组（cluster）概况 ===')
    summary = reference.groupby(TYPE_COLUMN).size() if TYPE_COLUMN in reference else None
    for unit in sorted(reference[UNIT_COLUMN].unique(), key=lambda u: UNIT_ORDER.get(u, 9)):
        sub = reference[reference[UNIT_COLUMN] == unit]
        sizes = sub.groupby('cluster').size()
        print(f'{unit}: {len(sub)} 题 / {sizes.size} 组，组大小 {sorted(sizes.tolist(), reverse=True)}')

    rng = np.random.default_rng(args.seed)
    W = cluster_weights(reference, args.n_bootstrap, rng)

    models = [model for model, _ in files]
    item_replicates = {}
    subject_replicates = {}
    print('\n=== 各模型总分（百分制） ===')
    item_rows = []
    for model in models:
        values = frames[model]['score'].to_numpy(dtype=float)
        item_rep = weighted_means(W, values) * 100
        subject_rep = subject_weighted_means(W, reference, values) * 100
        item_replicates[model] = item_rep
        subject_replicates[model] = subject_rep
        lower, upper = np.percentile(item_rep, [100 * args.alpha / 2, 100 * (1 - args.alpha / 2)])
        item_rows.append({
            'Model': display_model_name(model),
            'Weighting': 'Item-weighted (349 items)',
            'Score': round(float(values.mean() * 100), 2),
            '95% CI lower': round(float(lower), 2),
            '95% CI upper': round(float(upper), 2),
        })
        print(f'{display_model_name(model):18s} 题目等权 {values.mean() * 100:6.2f} '
              f'[{lower:6.2f}, {upper:6.2f}]')

    item_table = pd.DataFrame(item_rows)
    item_table.to_csv(ITEM_WEIGHTED_FILE, index=False, encoding='utf-8-sig')
    print(f'\n已写出 {ITEM_WEIGHTED_FILE}')

    # 配对差值
    pairs = []
    for i in range(len(models)):
        for j in range(i + 1, len(models)):
            pairs.append((models[i], models[j]))

    units = sorted(reference[UNIT_COLUMN].unique(), key=lambda u: UNIT_ORDER.get(u, 9))

    def paired_rows_for(scope_label, replicates_by_model, point_by_model):
        rows = []
        for model_a, model_b in pairs:
            diff = replicates_by_model[model_a] - replicates_by_model[model_b]
            lower, upper = np.percentile(diff, [100 * args.alpha / 2, 100 * (1 - args.alpha / 2)])
            point = point_by_model[model_a] - point_by_model[model_b]
            rows.append({
                'Scope': scope_label,
                'Weighting': 'Item-weighted' if scope_label != 'Overall (subject-weighted)'
                             else 'Subject-weighted',
                'Model A': display_model_name(model_a),
                'Model B': display_model_name(model_b),
                'Mean diff (pp)': round(point, 2),
                '95% CI lower': round(float(lower), 2),
                '95% CI upper': round(float(upper), 2),
            })
            print(f'{scope_label:28s} {display_model_name(model_a):18s} − '
                  f'{display_model_name(model_b):18s} {point:+7.2f} pp  '
                  f'[{lower:+7.2f}, {upper:+7.2f}]')
        return rows

    paired_rows = []
    print('\n=== 配对均值差（A − B，pp）与 95% CI ===')

    # 全部题目（题目等权）
    point_item = {m: float(frames[m]['score'].mean() * 100) for m in models}
    paired_rows += paired_rows_for('All questions', item_replicates, point_item)

    # 四门平均（科目等权，即预设主要结局）
    point_subject = {
        m: float(np.mean([frames[m].loc[frames[m][UNIT_COLUMN] == unit, 'score'].mean()
                          for unit in units]) * 100)
        for m in models
    }
    paired_rows += paired_rows_for('Overall (subject-weighted)', subject_replicates, point_subject)

    # 各科目内部（科目内题目等权）
    for unit in units:
        positions, W_unit = subject_scope_weights(reference, unit, args.n_bootstrap, rng)
        replicates = {}
        point = {}
        for model in models:
            values = frames[model]['score'].to_numpy(dtype=float)[positions]
            replicates[model] = (W_unit @ values) / W_unit.sum(axis=1) * 100
            point[model] = float(values.mean() * 100)
        paired_rows += paired_rows_for(unit, replicates, point)

    pd.DataFrame(paired_rows).to_csv(PAIRED_CI_FILE, index=False, encoding='utf-8-sig')
    print(f'\n已写出 {PAIRED_CI_FILE}')


if __name__ == '__main__':
    main()
