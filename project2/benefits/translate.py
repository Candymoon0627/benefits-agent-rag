"""Cached Chinese translation; original page IDs and monetary values are checked."""

import argparse
import json
import re
from decimal import Decimal

from benefits.common import ROOT, config, digest, read_json, write_json

PROMPT = """你是忠实的英中政策文档翻译员，不是政策制定者。逐段完整翻译输入Markdown，不摘要、不补充、不解决原文矛盾。
保留标题层级、列表、英文方案名，以及所有阿拉伯数字、金额符号$、百分号%、时间和否定条件。
术语：deductible=免赔额，copayment=定额自付额，coinsurance=比例自付，out-of-pocket maximum=自付上限。
不要翻译ID。只返回JSON：{\"segment_id\":\"原ID\",\"chinese\":\"完整中文Markdown\"}。"""

GENERIC_PLACEHOLDER = "本节介绍 Zava 福利计划中相关服务的保障范围、适用条件、除外情形及费用责任。"


NUMBER = r"\d+(?:,\d{3})*(?:\.\d+)?"
UNITS = {"minute": "分钟", "hour": "小时", "business day": "工作日", "day": "天",
         "week": "周", "month": "月", "year": "年", "year of age": "岁"}
WORDS = dict(zip("one two three four five six seven eight nine ten eleven twelve".split(), range(1, 13)))
WORDS.update(dict(zip("一 二 三 四 五 六 七 八 九 十 十一 十二".split(), range(1, 13))))
WORDS["两"] = 2
EN_COUNT = "|".join(word for word in WORDS if word.isascii())
EN_UNIT = "|".join(sorted(UNITS, key=len, reverse=True))


def quantities(text):
    """Compare typed facts as a multiset. Section/list numbers carry no units."""
    values = []
    text = text.lower().replace("％", "%").replace("，", ",")
    for match in re.finditer(rf"\$\s*({NUMBER})|({NUMBER})\s*(美元|元|usd|%)", text):
        number = Decimal((match[1] or match[2]).replace(",", ""))
        value = format(number.normalize(), "f")
        values.append(value + "%" if match[3] == "%" else "$" + value)
    date = r"(\d{4})[-/年](\d{1,2})[-/月](\d{1,2})日?"
    for y, m, d in re.findall(date, text):
        values.append(f"{y}-{int(m):02}-{int(d):02}")
    text = re.sub(date, "", text)
    for en, zh in re.findall(r"\blevel\s+(\d+)|第\s*(\d+)\s*级", text):
        values.append("level:" + (en or zh))
    for en, zh in re.findall(r"(\d+)\+\s*years?\b|(\d+)\s*年以上", text):
        values.append("years_min:" + (en or zh))
    for phone in re.findall(r"(?<!\d)(?:1[-. ]?)?\(?\d{3}\)?[-. ]?\d{3}[-. ]?\d{4}(?!\d)|(?<!\d)911(?!\d)", text):
        digits = re.sub(r"\D", "", phone)
        values.append("tel:" + (digits[1:] if len(digits) == 11 else digits))
    values.extend(re.findall(r"[\w.+-]+@[\w.-]+\.[a-z]+", text, re.ASCII))
    text = re.sub(r"24\s*/\s*7|24-hour(?= nurse)|全天候", " 24h_service ", text)
    values.extend(["24h_service"] * text.count("24h_service"))
    text = re.sub(r"years? of age", "year of age", text)
    text = re.sub(r"age of (\d+)|(\d+) and older", lambda m: (m[1] or m[2]) + " year of age", text)
    text = re.sub(r"\bof ((?:19|20)\d{2})\b", r"\1年", text)
    # Relative calendar expressions are not fixed durations.
    text = re.sub(r"[上下]一年度?|过去一年|每一天", "", text)
    text = text.replace("a given year", "one year").replace("给定年度", "一年")
    for n, unit in re.findall(rf"(?<![a-z\d])(\d+|{EN_COUNT})\+?[-\s]*(?:consecutive )?({EN_UNIT})s?\b", text):
        values.append(str(WORDS.get(n, n)) + UNITS[unit])
    for n, unit in re.findall(r"(\d+|十二|十一|[一二两三四五六七八九十])\s*个?\s*(工作日|分钟|小时|天|周岁|岁|周|月|年)", text):
        values.append(str(WORDS.get(n, n)) + unit.replace("周岁", "岁"))
    return sorted(values)


def structure_counts(text):
    return (len(re.findall(r"(?m)^\s*#{1,6}\s+", text)),
            len(re.findall(r"(?m)^\s*(?:[-*•·]|\d+[.)])\s+", text)))


def validate_translation(source, translated):
    if translated.get("segment_id") != source["segment_id"] or not isinstance(translated.get("chinese"), str) or not translated["chinese"].strip():
        raise ValueError("Translation missing text or has wrong segment ID")
    if quantities(source["english"]) != quantities(translated["chinese"]):
        raise ValueError(f"Quantity or contact mismatch: {source['segment_id']}")
    if "�" in translated["chinese"] or not re.search(r"[\u4e00-\u9fff]", translated["chinese"]):
        raise ValueError("Invalid Chinese text")
    if GENERIC_PLACEHOLDER in translated["chinese"] or re.search(r"原文数值\s*[:：]", translated["chinese"]):
        raise ValueError(f"Generic placeholder translation: {source['segment_id']}")
    source_headings, source_bullets = structure_counts(source["english"])
    target_headings, target_bullets = structure_counts(translated["chinese"])
    if source_headings and not target_headings:
        raise ValueError(f"Translation lost Markdown headings: {source['segment_id']}")
    if len(source["english"]) > 250 and len(translated["chinese"]) < len(source["english"]) * 0.20:
        raise ValueError(f"Translation unusually short: {source['segment_id']}")
    if source_bullets and not target_bullets and (target_headings <= source_headings or not source_headings and source_bullets == 1):
        raise ValueError(f"Translation lost Markdown list: {source['segment_id']}")


def translate(source_name="pilot_segments.json", output_name=None):
    from benefits.model import Model

    model = Model()
    source = read_json(ROOT / "data/converted" / ("full/full_segments.json" if source_name == "full_segments.json" else source_name))
    output = ROOT / "data/translated" / ("full" if source_name == "full_segments.json" else "")
    output.mkdir(parents=True, exist_ok=True)
    translated = []
    for record in source["records"]:
        key = digest({"record": record, "prompt": PROMPT, "model": config()["model"]})
        cache = output / f"{key}.json"
        if cache.exists():
            item = read_json(cache)
            validate_translation(record, item)
        else:
            message = model.call([{"role": "system", "content": PROMPT}, {"role": "user", "content": json.dumps({"segment_id": record["segment_id"], "english": record["english"]}, ensure_ascii=False)}], kind="pilot_translation", max_tokens=4500, json_output=True)
            item = json.loads(message.content)
            validate_translation(record, item)
            write_json(cache, {**record, **item, "translation_key": key, "translation_model": config()["model"], "validation": "numeric checks passed; semantic review required"})
            item = read_json(cache)
        translated.append(item)
        print(f"Translated {record['segment_id']}; {model.budget.summary()}", flush=True)
    write_json(output / (output_name or source_name), {"scope": source["scope"], "records": translated})
    for identifier in sorted({row["source_id"] for row in translated}):
        pages = [row for row in translated if row["source_id"] == identifier]
        suffix = "full" if source_name == "full_segments.json" else "pilot"
        (output / f"{identifier}.{suffix}.zh.md").write_text("\n\n".join(f"<!-- {r['segment_id']} -->\n{r['chinese']}" for r in pages), encoding="utf-8")
    print(json.dumps(model.budget.summary(), ensure_ascii=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="Translate all converted PDF pages")
    arguments = parser.parse_args()
    translate("full_segments.json" if arguments.full else "pilot_segments.json")
