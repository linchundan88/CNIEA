# -*- coding: utf-8 -*-
"""麻醉学中级考试数据集的题目组织与答案解析公共函数。

数据文件 anesthesiologist_middle_level.xlsx 的主要列：
    Question Stem          题干
    Question Type          题型：单选题 / 共用备选答案单选题 / 共用题干单选题 / 案例分析题
    Option_A ~ Option_K    选项，不同题目选项数量不同（5~11 个，空列用 NaN 表示）
    Correct_Answer         正确答案；单选题为 1 个字母，案例分析题可能为多个字母（如 ABD）
    Image_File             配图相对路径（相对 xlsx 所在目录），可为空
    Unit                   单元（基础知识 / 相关专业知识 / 专业知识 / 专业实践能力）
    is_valid               1 表示该题有效，0 表示无效（无效题不参与预测与评分）

英文版数据（anesthesiologist_middle_level_en.xlsx）列名相同，只是内容与题型名称为英文。
"""

import math
import re
from fractions import Fraction

# 本数据最多 11 个选项（A~K）；只有一个选项列非空，才算该选项存在
OPTION_LETTERS = tuple('ABCDEFGHIJK')
DEFAULT_OPTION_LETTERS = tuple('ABCDE')

QUESTION_STEM_FIELD = 'Question Stem'
QUESTION_TYPE_FIELD = 'Question Type'
CORRECT_ANSWER_FIELD = 'Correct_Answer'
IMAGE_FIELD = 'Image_File'
UNIT_FIELD = 'Unit'
VALID_FIELD = 'is_valid'

# 题型名称中出现这些关键字时，视为可能有多个正确答案（本数据中为“案例分析题”）
MULTI_ANSWER_KEYWORDS = (
    '案例分析',
    '多选',
    '多项选择',
    '不定项',
    'case analysis',
    'multiple answer',
    'multiple answers',
    'multiple correct',
    'multiple select',
    'select all',
)


def clean_text(value, collapse_spaces=True):
    """把单元格值转成干净的字符串；NaN / None / 空串统一返回 ''。"""
    if value is None:
        return ''
    if isinstance(value, float) and math.isnan(value):
        return ''
    text = str(value).replace('\u3000', ' ').strip()
    if text == '' or text.lower() == 'nan':
        return ''
    if collapse_spaces:
        text = re.sub(r'[ \t]+', ' ', text)
        text = re.sub(r'\s*\n\s*', '\n', text)
    return text


def get_option_letters(record, option_letters=OPTION_LETTERS):
    """返回该题实际存在的选项字母（Option_X 非空的那些），如 ('A','B','C','D','E')。"""
    letters = []
    for letter in option_letters:
        if clean_text(record.get('Option_' + letter)):
            letters.append(letter)
    return tuple(letters)


def is_multiple_answer(record):
    """根据题型判断该题是否可能有多个正确答案。"""
    question_type = clean_text(record.get(QUESTION_TYPE_FIELD)).lower()
    if not question_type:
        return False
    return any(keyword in question_type for keyword in MULTI_ANSWER_KEYWORDS)


def is_row_valid(record):
    """读取 is_valid 列；没有该列或值为空时视为有效。"""
    value = record.get(VALID_FIELD)
    if value is None:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    text = str(value).strip().lower()
    if text in ('', 'nan'):
        return True
    try:
        return float(text) != 0
    except ValueError:
        return text not in ('false', 'no', 'n')


def build_question_text(record, language='zh', question_stem_field=QUESTION_STEM_FIELD,
                        valid_letters=None):
    """把一行题目拼成发给模型的文本：题干 + 所有实际存在的选项。

    题干末尾的“( )”/“（）”会去掉；选项数量按该行实际的 Option_X 决定。
    """
    stem = clean_text(record.get(question_stem_field))
    stem = re.sub(r'[（(]\s*[）)]\s*$', '', stem).strip()

    letters = valid_letters if valid_letters is not None else get_option_letters(record)
    separator = '：' if language == 'zh' else ': '

    lines = [stem]
    for letter in letters:
        option_text = clean_text(record.get('Option_' + letter))
        lines.append('Option_{0}{1}{2}'.format(letter, separator, option_text))
    return '\n'.join(lines)


SYSTEM_INSTRUCTIONS = {
    # 单选题：只有一个正确答案，要求只回一个字母
    ('zh', False): (
        '您是一位资深的麻醉学专家。本题为单选题，只有一个正确答案。'
        '请仔细阅读题目（如有配图，请结合配图）并从给出的选项中选出最正确的一个答案。'
        '请直接回答该正确答案的编号字母（例如A），不需要做任何解释。'
    ),
    # 多选题（案例分析题等）：可能有多个正确答案，要求按字母顺序回全部字母
    ('zh', True): (
        '您是一位资深的麻醉学专家。本题为多选题，有一个或多个正确答案。'
        '请仔细阅读题目（如有配图，请结合配图）并从给出的选项中选出所有正确的答案。'
        '请直接按字母顺序回答所有正确答案的编号字母（例如ABD），不需要做任何解释。'
    ),
    ('en', False): (
        'You are a senior anesthesiologist. This is a single-choice question with exactly '
        'one correct answer. Read the question carefully (and the attached image, if any) '
        'and choose the single most correct answer from the options. Reply with only the '
        'letter of the correct answer (e.g. A), without any explanation.'
    ),
    ('en', True): (
        'You are a senior anesthesiologist. This is a multiple-answer question with one or '
        'more correct answers. Read the question carefully (and the '
        'attached image, if any) and select ALL correct answers from the options. Reply with '
        'only the letters of all correct answers in alphabetical order (e.g. ABD), without '
        'any explanation.'
    ),
}


def build_system_instruction(language='zh', multiple=False):
    """按语言与“单选/多选”返回不同的 system prompt。

    Args:
        language: 'zh' 或 'en'。
        multiple: 该题是否可能有多个正确答案（由 is_multiple_answer 按题型判断）。
    """
    language = 'en' if str(language).lower().startswith('en') else 'zh'
    return SYSTEM_INSTRUCTIONS[(language, bool(multiple))]


def _strip_think(text):
    """去掉推理模型输出的 <think>...</think> 片段。"""
    if '</think>' in text or '<think>' in text:
        text = re.sub(r'<think>.*?</think>', '', text, flags=re.DOTALL)
    return text


# 多个答案字母之间的分隔符（含中文顿号、逗号、以及 “和/及/与/and/or”）
_LETTER_SEP = r'(?:\s*[,，、;；/|&+\-]\s*|\s*(?:和|及|与|and|or)\s*|\s+)'
# 连续字母（ABD）或带分隔符的字母串（A、B、D / A, B and D）
_LETTER_RUN = r'[A-K]+(?:' + _LETTER_SEP + r'[A-K]+)*'

# 明确给出答案的表述，如“正确答案是ABD”“答案：C”“answer is C”
_ANSWER_PATTERNS = (
    r'(?:正确答案|正确选项|答案|选项|应选|选择|选|correct\s*answers?|answers?|answer)'
    r'\s*(?:是|为|应为|is|are|:|：|选项|option[s]?)*\s*[\(\[（]?\s*'
    r'(' + _LETTER_RUN + r')(?![A-Za-z])',
    # **ABD**
    r'\*\*\s*(' + _LETTER_RUN + r')\s*\*\*',
    # （ABD） / (ABD)
    r'[（(\[]\s*(' + _LETTER_RUN + r')\s*[）)\]]',
)


def _canonical_letters(chars, valid_set, multiple):
    """从字符序列中挑出合法选项字母：多选排序去重，单选取第一个。"""
    picked = []
    seen = set()
    for char in chars:
        letter = char.upper()
        if letter in valid_set and letter not in seen:
            seen.add(letter)
            picked.append(letter)
    if not picked:
        return None
    return ''.join(sorted(picked)) if multiple else picked[0]


def _looks_like_answer(text):
    """整段文字只由答案字母和分隔符组成（如 'A'、'ABD'、'A,B,C'）。"""
    return re.sub(r'[A-Ka-k\s,，、;；/|&+\-]', '', text) == ''


def parse_result(prediction, valid_letters=None, multiple=False):
    """从模型原始输出中解析答案。

    Args:
        prediction: 模型输出文本。
        valid_letters: 该题实际存在的选项字母；None 时按 A~E 处理。
        multiple: 是否允许/期望多个答案（案例分析题）。

    Returns:
        规范答案字符串（如 'C' 或 'ABD'）；无法解析时返回 None。
    """
    if prediction is None:
        return None
    text = str(prediction)
    if not text.strip():
        return None
    text = _strip_think(text)

    valid_letters = tuple(valid_letters) if valid_letters else DEFAULT_OPTION_LETTERS
    valid_set = set(valid_letters)

    def finalize(chars):
        return _canonical_letters(chars, valid_set, multiple)

    # 1) 模型只回了一个答案，如 "ABD"、"A"、"A、B、D"（空格、大小写、分隔符均可）
    compact = text.replace('**', '').replace('*', '')
    compact = re.sub(r'\s+', '', compact)
    compact = re.sub(r'(?<=[A-Ka-k])[,，、;；/|&+\-]+(?=[A-Ka-k])', '', compact)
    if compact and _looks_like_answer(compact):
        answer = finalize(compact)
        if answer:
            return answer

    # 2) 模型给出了“答案是……”之类的表述；大小写各扫一遍，兼顾英文大小写
    sources = [text]
    upper_text = text.upper()
    if upper_text != text:
        sources.append(upper_text)

    for source in sources:
        for pattern in _ANSWER_PATTERNS:
            for match in re.finditer(pattern, source, flags=re.IGNORECASE):
                answer = finalize(re.sub(r'[^A-Ka-k]', '', match.group(1)))
                if answer:
                    return answer

    # 3) 兜底：单个独立字母 / 数字编号（“1”~“5”对应 A~E）
    for source in sources:
        for match in re.finditer(r'(?<![A-Za-z0-9])[A-K](?![A-Za-z0-9])', source):
            if match.group(0) in valid_set:
                return match.group(0)

    compact_upper = compact.upper()
    if re.fullmatch(r'[1-9]', compact_upper):
        index = int(compact_upper) - 1
        if index < len(valid_letters):
            return valid_letters[index]
    match = re.search(r'(?:正确答案|答案|选项)[:：]?\s*([1-9])', text)
    if match:
        index = int(match.group(1)) - 1
        if index < len(valid_letters):
            return valid_letters[index]

    # 4) 多选：输出很短时，把其中所有独立字母都当作答案（如“选 A 和 B”）
    if multiple and len(compact) <= 40:
        letters = re.findall(r'(?<![A-Za-z])[A-K](?![A-Za-z])', text)
        answer = finalize(letters)
        if answer:
            return answer

    return None


def normalize_answer(value, valid_letters=None):
    """把答案（预测值或标准答案）规范化成排序后的字母串；非法值返回 ''。

    只接受“纯字母/分隔符”形式的答案，因此 'Error: ...'、'System Error: ...' 等
    失败信息会返回 ''，不会被误当作包含字母 E 的答案。
    """
    if value is None:
        return ''
    if isinstance(value, float) and math.isnan(value):
        return ''
    text = str(value).strip()
    if not text:
        return ''
    if text.upper().startswith(('ERROR', 'SYSTEM ERROR')):
        return ''

    valid = set(valid_letters) if valid_letters else set(OPTION_LETTERS)
    if not _looks_like_answer(text):
        return ''
    letters = [char.upper() for char in text if char.upper() in valid]
    if not letters:
        return ''
    return ''.join(sorted(set(letters)))


def answer_score_ratio(predicted, correct, valid_letters=None):
    """按“选对得分、选错倒扣、扣到本题 0 分为止”计算本题得分比例（0~1）。

    本题有 n 个正确选项、每个选项分值相同，则：
        得分比例 = max(0, (选对的选项数 - 选错的选项数) / n)
    乘上本题满分即为该题得分。以满分 2 分、正确答案 ABDE 为例：
        ABDE -> 2；ABD -> 1.5；ABCDE -> 1.5；AB -> 1；A -> 0.5；
        ABDF -> 1；ABCF -> 0。
    单选题同样适用：只有完全选对才得 1，选错或多选都得 0。
    """
    truth = set(normalize_answer(correct, valid_letters))
    if not truth:
        return 0.0
    selected = set(normalize_answer(predicted, valid_letters))
    hits = len(selected & truth)
    misses = len(selected - truth)
    return max(0.0, (hits - misses) / len(truth))


def answer_score_ratio_exact(predicted, correct, valid_letters=None):
    """与 answer_score_ratio 口径完全相同，但返回 Fraction 精确值。

    用于需要按“数学上相等的差值必须获得相同秩”排序的场合（如 Wilcoxon 符号秩
    检验）：浮点表示会把 1/3 与 2/6 之类的相等差值算成不等，从而改变并列数量
    与秩次，最终影响 p 值。分母为该题正确选项数，本数据最多 11。
    """
    truth = set(normalize_answer(correct, valid_letters))
    if not truth:
        return Fraction(0)
    selected = set(normalize_answer(predicted, valid_letters))
    hits = len(selected & truth)
    misses = len(selected - truth)
    return max(Fraction(0), Fraction(hits - misses, len(truth)))
