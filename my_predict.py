# -*- coding: utf-8 -*-
"""对 anesthesiologist_middle_level.xlsx 中的每道题目调用大语言模型进行预测。

数据集：datafiles/middle_level/Chinese/anesthesiologist_middle_level.xlsx
（英文版：datafiles/middle_level/English/anesthesiologist_middle_level_en.xlsx）
题目列名为 Question Stem、Option_A~Option_K、Correct_Answer、Image_File；
不同题型选项数量不同，案例分析题可能有多个正确答案，部分题目带配图，
脚本会按题型调整提示词、按题目实际的选项数量解析答案，并把配图一并发给模型。

模型：claude-fable-5-2（temperature=0）
输出：results/<原文件名>_<模型名>.xlsx，
      即 results/anesthesiologist_middle_level_claude-fable-5-2.xlsx，
      在原始表格基础上新增一列 predict_answer（保留原表所有列与顺序）。

预测结束后按真实考试规则打印成绩：四门各 100 分、60 分及格；专业实践能力
（案例分析题）按“选对得分、选错倒扣、扣到本题 0 分为止”计算部分得分。

用法：
    python my_predict.py                # 全量预测（默认中文数据）
    python my_predict.py --limit 5      # 只预测前 5 题（调试用）
    python my_predict.py --input datafiles/middle_level/English/anesthesiologist_middle_level_en.xlsx
                                        # 预测英文版（提示词自动切换为英文）
    python my_predict.py --model gemini-4-carbon --retry-failed
                                        # 只重新预测该模型已有结果中失败/无有效答案的题目，
                                        # 新结果写回原结果文件，其余题目保持不变
                                        # （重跑英文结果时请同时指定对应的 --input）
"""

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
if BASE_DIR not in sys.path:
    sys.path.insert(0, BASE_DIR)

from libs.my_helper_exam import (
    CORRECT_ANSWER_FIELD,
    DEFAULT_OPTION_LETTERS,
    IMAGE_FIELD,
    QUESTION_STEM_FIELD,
    QUESTION_TYPE_FIELD,
    UNIT_FIELD,
    answer_score_ratio,
    build_question_text,
    build_system_instruction,
    clean_text,
    get_option_letters,
    is_multiple_answer,
    is_row_valid,
    normalize_answer,
    parse_result,
)
from libs.my_helper_llm import get_llm_client, process_llm_prediction

PREDICT_COLUMN = 'predict_answer'
# MODEL_NAME = 'gpt-6.2-sol'
MODEL_NAME = 'claude-fable-5-2'

TEMPERATURE = 0
INPUT_FILE = os.path.join(BASE_DIR, 'datafiles', 'middle_level', 'Chinese',
                          'anesthesiologist_middle_level.xlsx')
RESULTS_DIR = os.path.join(BASE_DIR, 'results')
MAX_WORKERS = 8
CHECKPOINT_EVERY = 25
REQUEST_TIMEOUT = 120


def detect_language(input_file):
    """根据路径判断数据语言：English 目录或 *_en.xlsx 视为英文，其余为中文。"""
    normalized = os.path.abspath(input_file).replace('\\', '/').lower()
    parts = normalized.split('/')
    stem = os.path.splitext(os.path.basename(normalized))[0]
    if 'english' in parts or stem.endswith('_en'):
        return 'en'
    return 'zh'


def resolve_image_path(record, data_dir):
    """把 Image_File 里的相对路径（可能是 Windows 反斜杠）解析成本地绝对路径。"""
    raw = clean_text(record.get(IMAGE_FIELD))
    if not raw:
        return None
    relative = raw.replace('\\', os.sep).replace('/', os.sep)
    if os.path.isabs(relative):
        return os.path.normpath(relative)
    return os.path.normpath(os.path.join(data_dir, relative))


def build_context(record, language, data_dir):
    """为一行题目准备好提示词、选项范围、答案格式与配图路径。"""
    valid_letters = get_option_letters(record)
    multiple = is_multiple_answer(record)
    image_path = resolve_image_path(record, data_dir)
    label = clean_text(record.get('Question_no')) or ''
    return {
        'label': label,
        'system_instruction': build_system_instruction(language, multiple),
        'user_text': build_question_text(record, language=language,
                                         valid_letters=valid_letters),
        'valid_letters': valid_letters,
        'multiple': multiple,
        'image_paths': [image_path] if image_path else None,
    }


def validate_dataset(df, data_dir):
    """预测前的数据自检：列、选项、答案、配图文件是否存在。"""
    required = (QUESTION_STEM_FIELD, QUESTION_TYPE_FIELD, CORRECT_ANSWER_FIELD)
    missing = [column for column in required if column not in df.columns]
    if missing:
        raise ValueError(f'输入文件缺少必要的列：{", ".join(missing)}')

    problems = []
    for index in range(len(df)):
        record = df.iloc[index].to_dict()
        if not is_row_valid(record):
            continue
        letters = get_option_letters(record)
        if len(letters) < 2:
            problems.append(f'第 {index + 1} 行没有读到有效选项')
            continue
        if not normalize_answer(record.get(CORRECT_ANSWER_FIELD), letters):
            problems.append(
                f'第 {index + 1} 行 Correct_Answer 异常：'
                f'{record.get(CORRECT_ANSWER_FIELD)!r}')
        else:
            raw_truth = clean_text(record.get(CORRECT_ANSWER_FIELD)).upper()
            outside = sorted({ch for ch in raw_truth if ch.isalpha()} - set(letters))
            if outside:
                problems.append(
                    f'第 {index + 1} 行答案字母 {", ".join(outside)} 不在选项中')
        image_path = resolve_image_path(record, data_dir)
        if image_path and not os.path.isfile(image_path):
            problems.append(f'第 {index + 1} 行配图不存在：{image_path}')

    if problems:
        shown = '\n  '.join(problems[:20])
        more = f'\n  ...（共 {len(problems)} 处问题）' if len(problems) > 20 else ''
        raise ValueError(f'输入数据校验失败：\n  {shown}{more}')


def predict_one(client, model_name, temperature, context, index):
    """预测一道题，返回 (题号索引, 预测答案, 模型原始输出)。"""
    _, prediction = process_llm_prediction(
        client, model_name, context['system_instruction'], context['user_text'],
        temperature=temperature, index=index, max_retries=3,
        image_paths=context['image_paths'],
    )

    if isinstance(prediction, str) and prediction.startswith('System Error'):
        # 调用失败时保留错误信息，便于后续排查
        predict_answer = prediction
    else:
        parsed = parse_result(prediction, context['valid_letters'], context['multiple'])
        if parsed is None:
            predict_answer = f'Error: cannot parse answer. {prediction}'
        else:
            predict_answer = parsed

    return index, predict_answer, prediction


def save_result(df, predict_answers, output_file):
    """按原表列顺序输出，并在末尾追加 predict_answer 列。"""
    df_out = df.copy()
    df_out[PREDICT_COLUMN] = [predict_answers.get(i, '') for i in range(len(df_out))]
    out_dir = os.path.dirname(output_file)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    df_out.to_excel(output_file, index=False)
    return df_out


def build_output_path(input_file, model_name):
    """结果文件名 = 原文件名 + '_' + 模型名，保存到 results 目录。"""
    stem, ext = os.path.splitext(os.path.basename(input_file))
    return os.path.join(RESULTS_DIR, f'{stem}_{model_name}{ext}')


def is_valid_answer(value, valid_letters=None):
    """预测值是否为该题选项范围内的合法答案字母组合，否则视为上次失败需要重跑。"""
    return bool(normalize_answer(value, valid_letters))


def row_valid_letters(record):
    """取该行实际存在的选项字母；读不到时退回 A~E。"""
    return get_option_letters(record) or DEFAULT_OPTION_LETTERS


def load_retry_targets(result_file, data_dir, language):
    """读取已有结果文件，返回 (数据框, 待重新预测的行号列表, 行上下文)。

    待重跑的行 = 有效题中 predict_answer 不是合法选项组合的行
    （包括空值、System Error、解析失败等）。
    """
    if not os.path.exists(result_file):
        raise FileNotFoundError(
            f'未找到已有结果文件：{result_file}\n'
            f'--retry-failed 需要先有一次预测结果；如需全量预测请去掉该参数。')

    df = pd.read_excel(result_file)
    if PREDICT_COLUMN not in df.columns:
        raise ValueError(f'结果文件缺少 {PREDICT_COLUMN} 列：{result_file}')

    contexts = {}
    pending = []
    for index in range(len(df)):
        record = df.iloc[index].to_dict()
        if not is_row_valid(record):
            continue
        valid_letters = row_valid_letters(record)
        if is_valid_answer(record.get(PREDICT_COLUMN), valid_letters):
            continue
        pending.append(index)
        contexts[index] = build_context(record, language, data_dir)

    missing_images = [f'第 {index + 1} 行：{image_path}'
                      for index, context in contexts.items()
                      for image_path in (context['image_paths'] or [])
                      if not os.path.isfile(image_path)]
    if missing_images:
        raise FileNotFoundError(
            '重跑题目引用的配图不存在：\n  ' + '\n  '.join(missing_images[:20]))

    return df, pending, contexts


def print_score(df_out, predict_answers):
    """按真实考试规则打印各单元得分。

    四门考试各 100 分、60 分及格；专业实践能力（案例分析题）按
    “选对得分、选错倒扣、扣到本题 0 分为止”计算部分得分。
    每门内各题满分相同，因此单元得分 = 100 × 该单元各题得分比例的平均值；
    总分为四门得分的等权平均。
    """
    per_unit = {}
    for index in range(len(df_out)):
        record = df_out.iloc[index].to_dict()
        if not is_row_valid(record):
            continue
        valid_letters = row_valid_letters(record)
        truth = normalize_answer(record.get(CORRECT_ANSWER_FIELD), valid_letters)
        if not truth:
            continue
        predicted = normalize_answer(predict_answers.get(index), valid_letters)
        ratio = answer_score_ratio(predicted, truth, valid_letters)

        unit = clean_text(record.get(UNIT_FIELD)) or '未标注单元'
        stats = per_unit.setdefault(
            unit, {'total': 0, 'score_sum': 0.0, 'exact': 0})
        stats['total'] += 1
        stats['score_sum'] += ratio
        stats['exact'] += 1 if predicted == truth else 0

    if not per_unit:
        print('没有可评分的题目（缺少正确答案或全部题目被标记为无效）。')
        return

    print('成绩（每门 100 分、60 分及格；案例分析题按“选对得分、选错倒扣、'
          '扣到本题 0 分为止”计分）：')
    unit_scores = []
    for unit, stats in per_unit.items():
        score = 100.0 * stats['score_sum'] / stats['total']
        unit_scores.append(score)
        verdict = '及格' if score >= 60.0 else '不及格'
        print(f'  {unit}：{score:.2f} 分（{stats["total"]} 题，全对 '
              f'{stats["exact"]}/{stats["total"]}，{verdict}）')
    print(f'  综合平均：{sum(unit_scores) / len(unit_scores):.2f} 分'
          f'（{len(unit_scores)} 门等权平均，'
          f'{"四门均及格" if all(score >= 60.0 for score in unit_scores) else "有不及格科目"}）')


def main():
    parser = argparse.ArgumentParser(description='用大语言模型逐题预测麻醉学中级考试答案')
    parser.add_argument('--input', default=INPUT_FILE, help='输入 Excel 文件')
    parser.add_argument('--output', default='', help='输出 Excel 文件（默认 results/原文件名_模型名.xlsx）')
    parser.add_argument('--model', default=MODEL_NAME, help='模型名称')
    parser.add_argument('--temperature', type=float, default=TEMPERATURE, help='采样温度')
    parser.add_argument('--workers', type=int, default=MAX_WORKERS, help='并发线程数')
    parser.add_argument('--limit', type=int, default=0, help='只预测前 N 题（0 表示全部）')
    parser.add_argument('--lang', default='auto', choices=('auto', 'zh', 'en'),
                        help='提示词语言；auto 表示按输入文件名自动判断')
    parser.add_argument('--retry-failed', action='store_true',
                        help='只重新预测已有结果文件中失败/无有效答案的题目，并把新结果写回该文件')
    args = parser.parse_args()

    input_file = os.path.abspath(args.input)
    data_dir = os.path.dirname(input_file)
    language = detect_language(input_file) if args.lang == 'auto' else args.lang
    output_file = args.output or build_output_path(input_file, args.model)
    start_time = time.time()

    if args.retry_failed:
        # 只重跑失败题：题目来自已有结果文件，其余行的预测结果原样保留
        df, pending_indices, contexts = load_retry_targets(output_file, data_dir, language)
        print(f'已有结果文件：{output_file}（共 {len(df)} 行）')
        print(f'上次失败/无有效答案、需要重新预测的题目：{len(pending_indices)} 题')
        if not pending_indices:
            print('没有需要重跑的题目，结果文件保持不变。')
            return 0
        predict_answers = {i: df[PREDICT_COLUMN].iloc[i] for i in range(len(df))}
        for idx in pending_indices:
            predict_answers[idx] = ''
    else:
        if not os.path.exists(input_file):
            raise FileNotFoundError(f'未找到输入文件：{input_file}')
        df = pd.read_excel(input_file)
        validate_dataset(df, data_dir)
        if args.limit and args.limit > 0:
            df = df.head(args.limit).copy()
        # 无效题（is_valid=0）不送模型，结果列留空
        pending_indices = [idx for idx in range(len(df))
                           if is_row_valid(df.iloc[idx].to_dict())]
        skipped = len(df) - len(pending_indices)
        if skipped:
            print(f'跳过 {skipped} 道标记为无效（is_valid=0）的题目')
        contexts = {idx: build_context(df.iloc[idx].to_dict(), language, data_dir)
                    for idx in pending_indices}
        predict_answers = {}

    total = len(pending_indices)
    print(f'输入文件：{input_file}')
    print(f'模型：{args.model}；temperature：{args.temperature}；并发：{args.workers}；'
          f'提示词语言：{language}')
    print(f'输出文件：{output_file}')

    client = get_llm_client(args.model, timeout=REQUEST_TIMEOUT)
    finished = 0
    failed = 0

    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(predict_one, client, args.model, args.temperature,
                        contexts[idx], idx): idx
            for idx in pending_indices
        }
        for future in as_completed(futures):
            idx = futures[future]
            try:
                _, answer, _raw = future.result()
            except Exception as exc:  # 兜底，避免单题异常中断整体任务
                answer = f'System Error: {exc}'
                failed += 1
            else:
                if answer.startswith('System Error') or answer.startswith('Error:'):
                    failed += 1

            predict_answers[idx] = answer
            finished += 1
            label = contexts[idx]['label'] or f'第 {idx + 1} 行'
            flag = '' if not (answer.startswith('System Error') or answer.startswith('Error:')) else '  <失败>'
            print(f'[{finished}/{total}] {label} -> {answer}{flag}', flush=True)

            if finished % CHECKPOINT_EVERY == 0:
                save_result(df, predict_answers, output_file)
                print(f'  ...检查点已写入 {output_file}', flush=True)

    df_out = save_result(df, predict_answers, output_file)
    elapsed = time.time() - start_time
    action = '重新预测' if args.retry_failed else '预测'
    print(f'完成：本次{action} {total} 题，其中失败 {failed} 题，耗时 {elapsed:.1f} 秒')
    print(f'结果已保存到 {output_file}')

    if CORRECT_ANSWER_FIELD in df_out.columns:
        print_score(df_out, predict_answers)


if __name__ == '__main__':
    main()
