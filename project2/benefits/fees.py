"""Turn-local fee inputs and source-backed cost statements."""

import re
from decimal import Decimal
from fractions import Fraction
from unicodedata import normalize

from benefits.calculator import checked_values
from benefits.common import digest
from benefits.translate import NUMBER


MONEY = re.compile(rf"\$\s*{NUMBER}|{NUMBER}\s*(?:美元|元|USD)", re.I)
RATE = re.compile(rf"({NUMBER})\s*[%％]")
PAIR_REQUIRED = "请逐组确认允许金额和对应比例，暂未演算。"
COPAY_SERVICES = re.compile("初级保健|专科|心理健康|急诊|医院|仿制药|品牌药")
ANNUAL = re.compile(r"全年|一年|年度|年内")
ANNUAL_RESULT = re.compile(r"赔付|能报多少|报销多少|理赔金额|保费加自付|总成本|最便宜")
ANNUAL_LIMIT = ("仅凭全年支出无法确定实际赔付、保费加自付总额或最便宜的方案。"
                "还需要服务明细、网络及承保情况、允许金额、适用的费用分担规则和全年个人保费。"
                "当前工具只支持有明确依据的示例演算，不能计算全年实际理赔。")


def percentages(text):
    text = re.sub(rf"百分之\s*({NUMBER})", r"\1%", text)
    return {Decimal(number.replace(",", "")) for number in RATE.findall(text)}


# Output only. Do not change input permissions, source offsets or amount identifiers.
_DIGITS = "零一二三四五六七八九"
_CN = r"[零〇一二两三四五六七八九十百千万亿壹贰叁肆伍陆柒捌玖拾佰仟]+"
_VALUE = rf"(?:{NUMBER}(?:[万亿])?|{_CN}(?:点{_CN})?)"
_CURRENCY = r"(?:美元|美金|人民币|欧元|英镑|元|圆|USD|CNY|RMB|EUR|GBP|dollars?|[$¥€£])"
_EXPLICIT = re.compile(rf"(?:{_CURRENCY})\s*[+-]?\s*{_VALUE}|{_VALUE}\s*{_CURRENCY}", re.I)
_COST = r"赔付|赔款|理赔|获赔|报销|自付|支付|给付|应付|实付|另付|补付|承担|负担|拿回|退回|返还|花费|金额|余额|费用|差额|合计|总计|定额|补贴|补助|免赔额|共付|限额|赔偿|收费|到账|报支|赔偿金|退款|补偿|价格|领到|可得|额度|可领|垫付|掏"
_BEFORE_COST = re.compile(rf"(?:{_COST})[^,。;!?、\n\d]{{0,10}}$")
_COST_PREDICATE = re.compile(rf"(?:{_COST})[^,。;!?、\n\d]*(?:,[^,。;!?、\n\d]*)?(?:为|是|约|达|[:=])\s*$")
_AFTER_COST = re.compile(rf"^\s*(?:的)?(?:{_COST})")
_COUNT = rf"(?:\d+|{_CN})"
_NUMBER_STRUCTURE = re.compile(
    rf"分[ \t]*{_COUNT}[ \t]*期"
    rf"|(?<![\d.])({_COUNT})[ \t]*[至到~–—-][ \t]*({_COUNT})[ \t]*(?:周岁|岁|个工作日|个月|小时|分钟|天|次)"
    r"|(?:附件|附录|附表|表单|文件)[ \t]*(?:[A-Za-z]+-?\d+|\d+[A-Za-z])(?![A-Za-z0-9_]|\.\d)"
    r"|(?<![A-Za-z0-9_])[vV]\d+(?:\.\d+)+(?![A-Za-z0-9_]|\.\d)")
_COST_PREFIX = re.compile(rf"(?:{_COST})[ \t]*(?:为|是|约|达|[:=])?[ \t]*$")
_PAYMENT = r"(?:缴纳|缴付|补缴|补交|转账|汇款|汇付|付款|收款|领款|收取)"
_CLAUSE_END = re.compile(r"[ \t]*(?:$|[,。;!?、\n])")
_PAYMENT_BEFORE = re.compile(rf"{_PAYMENT}[ \t]*$")
_PAYMENT_AFTER = re.compile(rf"[ \t]*{_PAYMENT}(?={_CLAUSE_END.pattern})")


def rate_text(text):
    """Use the same rate spelling for output screening and cited-rate checks."""
    text = normalize("NFKC", text).replace("百分之两", "百分之二")

    def convert(match):
        value = match[1]
        fraction = "".join(str(_DIGITS.index(c)) for c in match[2] or "")
        suffix = ("." + fraction if fraction else "") + "%"
        if value == "一百":
            return "100" + suffix
        if "十" in value:
            a, b = value.split("十")
            return f"{10 * _DIGITS.index(a or '一') + _DIGITS.index(b or '零')}" + suffix
        return str(_DIGITS.index(value)) + suffix

    text = re.sub(r"百分之\s*(一百|[一二三四五六七八九]?十[一二三四五六七八九]?|[零一二三四五六七八九])(?:点([零一二三四五六七八九]+))?(?![点零一二三四五六七八九十百])", convert, text)
    text = re.sub(r"([一二两三四五六七八九十])成(半|[一二三四五六七八九])?(?!为|本|立|功)", lambda m:
                  str((_DIGITS + '十').index(m[1].replace("两", "二")) * 10 +
                      _DIGITS.index((m[2] or "零").replace("半", "五"))) + "%", text)
    text = re.sub(r"(?<!\d)(10|[1-9])成(半|[1-9])?(?!为|本|立|功)", lambda m:
                  str(int(m[1]) * 10 + int((m[2] or "0").replace("半", "5"))) + "%", text)
    text = re.sub(rf"百分之\s*({NUMBER})", r"\1%", text)
    text = re.sub(rf"(?<![\d.])({NUMBER})\s*‰", lambda m: f"{Decimal(m[1].replace(',', '')) / 10:f}%", text)
    # A bare decimal needs an explicit rate label. Never infer it from its magnitude.
    text = re.sub(r"((?:比例|费率)\s*(?:为|是|[:=])?\s*)(0\.\d+|1\.0+)(?=\s*(?:$|[,。;!?、)]))",
                  lambda m: f"{m[1]}{Decimal(m[2]) * 100:f}%", text)

    def fraction(match):
        digits = _DIGITS + "十"
        denominator, numerator = (digits.index(c.replace("两", "二")) for c in match.groups())
        percent = Fraction(numerator * 100, denominator)
        value = Decimal(percent.numerator) / percent.denominator
        if numerator > denominator or value != percent:
            return match[0]
        return f"{value:f}%"

    return re.sub(r"(?<![零一二两三四五六七八九十百千万])([一二两三四五六七八九十])分之([零一二两三四五六七八九十])(?![零一二两三四五六七八九十百千万点])",
                  fraction, text)


def cost_issues(text, *, with_context=False):
    text = normalize("NFKC", text)
    issues = []

    def record(kind, match, action=None):
        token = match[0]
        if with_context:
            # Only echo a known adjacent cost expression, never arbitrary surrounding text.
            prefix = _COST_PREFIX.search(match.string[max(0, match.start() - 10):match.start()])
            issues.append((kind, token, action or (prefix[0] if prefix else "") + token))
        else:
            issues.append((kind, token))

    for m in _EXPLICIT.finditer(text):
        record("明确金额", m)

    def exclude_structure(match):
        # A descending pair can be a subtraction, not a shared-unit range.
        if match[1] and match[1].isdecimal() and match[2].isdecimal() and Decimal(match[1]) > Decimal(match[2]):
            return match[0]
        return " "

    # Explicit currency takes precedence. Exclude only the complete non-monetary span.
    text = _NUMBER_STRUCTURE.sub(exclude_structure, text)
    text = RATE.sub(" ", rate_text(_EXPLICIT.sub(" ", text)))
    text = re.sub(r"(?:拨打|致电|急救电话[:：]?)\s*911(?!\d)|(?m:^\s*\d+[.、]\s+(?=\D))", " ", text)
    text = re.sub(r"(?<![\d.])(?:[01]?\d|2[0-3]):[0-5]\d(?::[0-5]\d)?(?![\d.])"
                  r"|(?:凌晨|上午|中午|下午|晚上)(?:[零一二两三四五六七八九十]{1,3}|\d{1,2})点(?:半|[零一二三四五六七八九十\d]+分)?"
                  r"|(?<!\d)\d{4}[-/]\d{1,2}[-/]\d{1,2}"
                  r"|(?:编号|记录号|单号|序号|标识|ID)\s*[:#]?\s*[A-Za-z0-9_-]+"
                  r"|(?<![A-Za-z0-9])[a-fA-F0-9]{32}(?![A-Za-z0-9])"
                  r"|(?<![a-zA-Z0-9_])(?:[a-zA-Z_]+:)?[pP]\d+"
                  rf"|第\s*(?:\d+|{_CN})|(?:{_CN}|\d+)?个?百分点|百分(?:比|数)"
                  r"|\d+\s*(?:个工作日|个月|小时|分钟|周岁|天|次|年|月|日|岁|周|档|笔|项|份|种|人|名|页|级|条|张)"
                  r"|(?<=[(=×*])\s*1\s*[-−]", " ", text)
    for m in re.finditer(_VALUE, text):
        before, after = text[max(0, m.start() - 24):m.start()], text[m.end():m.end() + 4]
        if not m[0][0].isdigit() and re.match(r"种|次|笔|项|份|档|天|年|月|日|岁|周|人|名|个|级|条|张|步|类|组|家|处", after):
            continue
        # A word containing 一 must not exempt other numerals in the same context.
        if m[0] == "一" and (before.endswith(("同", "统", "唯", "任", "逐", "另", "每"))
                            or re.match(r"般|部分|旦|起|致|切|并|定|律|直|些", after)):
            continue
        # A transfer verb must touch the value. Do not extend the general cost keyword window.
        if (verb := _PAYMENT_BEFORE.search(before)) and _CLAUSE_END.match(text, m.end()):
            record("疑似金额", m, verb[0] + m[0])
        elif (verb := _PAYMENT_AFTER.match(text, m.end())) and re.search(r"[按以][ \t]*$", before):
            record("疑似金额", m, m[0] + verb[0])
        elif _BEFORE_COST.search(before) or _COST_PREDICATE.search(before) or _AFTER_COST.match(after):
            record("疑似金额", m)
    return issues


def unbound_cost(text):
    return bool(cost_issues(text))


def calculation_only(text):
    """Use a fixed reply only when every clause is part of the calculation."""
    text = re.sub(r"(?:已(?:经)?|未)(?:满足|达到|付清)(?:了)?免赔额|免赔额(?:已(?:经)?|未)(?:满足|达到|付清)", "演算前提", text)
    clauses = re.split(r"[，,。；;？?！!\n]|同时|顺便|并且|并(?!不)|以及", text)
    for clause in filter(None, clauses):
        if re.search(r"免赔额|保障|条款|规定|解释|说明|比较|对比|核对|另问", clause):
            return False
        if not (ANNUAL_RESULT.search(clause) or MONEY.search(clause) or RATE.search(clause)
                or re.search(r"示例|演算|计算|请算|演示|支出|花了|自付总额|更改输入", clause)
                or re.fullmatch(r"(?:请|再|保存|导出|生成|中文|报告|任务)+|(?:其他)?资料我?没有", clause)):
            return False
    return True


def example_inputs(text):
    # Never infer the example inputs from retrieved policy text or previous turns.
    if not MONEY.search(text) and not RATE.search(text):
        return None, None
    pairs, errors = [], []
    for group in re.split(r"[；;。\n]|(?<=[%％])[，,、]", text):
        amounts = list(MONEY.finditer(group))
        rates = list(RATE.finditer(group))
        if not amounts and not rates:
            continue
        if len(amounts) != 1 or len(rates) != 1:
            return None, PAIR_REQUIRED
        amount, rate = amounts[0], rates[0]
        value = re.search(NUMBER, amount[0])[0].replace(",", "")
        pairs.append((value, rate[1]))
        amount_sign = re.search(r"[-−负]\s*\$?\s*$", group[:amount.start()])
        rate_sign = re.search(r"[-−负]\s*$", group[:rate.start()])
        try:
            if amount_sign:
                raise ValueError("金额不能为负数")
            if rate_sign:
                raise ValueError("比例必须在 0–100% 之间")
            checked_values(value, rate[1])
        except ValueError as exc:
            raw_amount = (amount_sign[0] if amount_sign else "") + amount[0]
            raw_rate = (rate_sign[0] if rate_sign else "") + rate[0]
            errors.append(f"第{len(pairs)}组（{raw_amount}，{raw_rate}）{exc}")
    if errors:
        return None, "。".join(errors) + "。未修改输入，未执行演算。"
    if (not re.search(r"示例|举例|演示|仅作假设", text)
            or not re.search(r"已(?:经)?(?:满足|达到|付清)(?:了)?免赔额|免赔额已(?:经)?(?:满足|达到|付清)", text)
            or re.search(r"未满足|未达到|未确认|没确认|是否已|不(?:做|要|是|作)?(?:示例|演示|举例)|实际赔付|全年(?:就医)?支出", text)):
        return None, "请确认是否仅按免赔额已满足的假设做示例演算，并在本轮一并给出允许金额和比例。未计算实际费用。"
    return pairs, None


def arithmetic_inputs(text):
    """Identify operands by occurrence in the current, unquoted request, never by business role."""
    if (not re.search(r"核对|核算|验算|计算|演算|算出|算一下|请算|算得|演示|合计|相差|差额|累计", text)
            or re.search(r"(?:不必|不用|无需|不要|禁止|别|不)(?:再|做|帮我|进行|替我|使用|数值)*(?:计|演|核|验)?算|"
                         r"(?:只|仅)(?:问|要|看|需)(?:公式|算式)|实际赔付|全年实际|最便宜", text)
            or not re.search(r"美元|USD|\$", text, re.I)
            or re.search(r"(?<!美)元|人民币|[￥¥€£]|CNY|EUR|GBP|CAD|AUD|港币|日币|(?<!\d)[-−负](?:\$|USD)?\d", text, re.I)):
        return {}
    inputs = {}
    for match in re.finditer(NUMBER, text):
        before, after = text[:match.start()], text[match.end():]
        if re.search(r"\d[.,]$|第$|[a-zA-Z]$", before) and not before.upper().endswith("USD"):
            continue
        if re.match(r"[.,]\d", after):
            continue
        unit = "%" if after.startswith(("%", "％")) else "USD"
        if unit == "USD":
            explicit = before.upper().endswith(("$", "USD")) or after.upper().startswith(("美元", "USD"))
            # Accept omitted units in a USD list, but never treat ages, dates or counts as amounts.
            if not explicit and not (re.match(rf"(?:和|及|与|、){NUMBER}(?:美元|USD)", after)
                                     or (re.search(r"(?:付|费|额|款|支出|价格)$", before)
                                         and re.match(r"[,，。；;、和及与]", after))):
                continue
        inputs[f"u{len(inputs) + 1}"] = (match[0].replace(",", ""), unit)
    return inputs if any(unit == "USD" for _, unit in inputs.values()) else {}


def check_inputs(args, confirmed, completed):
    if not confirmed:
        raise ValueError("本轮未确认允许金额、比例、已满足免赔额及仅作示例。")
    pair = (args.allowed_amount, args.coinsurance_percent)
    if not all(re.fullmatch(r"\d+(?:\.\d+)?", v) for v in pair):
        raise ValueError("计算金额及比例须为非负数字。")
    available = [tuple(map(Decimal, expected)) for expected in confirmed]
    for row in completed:
        available.remove((Decimal(row["allowed_amount"]), Decimal(row["coinsurance_percent"])))
    if tuple(map(Decimal, pair)) not in available:
        raise ValueError("计算金额和比例须与本轮用户输入成对一致。")


def office_request(messages):
    """Resolve single-plan visit questions using user statements only."""
    turns = [m["content"] for m in messages if m["role"] == "user"]
    text = turns[-1]
    if re.search(r"两(?:个|种)?方案|两款|都查|对比两|比较两|总览|可(?:以)?未知|保留未知|没有其他资料|其他资料我没有|不知道|不清楚", text):
        return {}
    for previous in reversed(turns[:-1]):
        if not re.search(r"^(?:是|我用|我的方案|我选|plus|standard|初级保健|专科)", text, re.I):
            break
        if (re.search(r"plus|standard", text, re.I) and re.search(r"门诊|看病|看专科|看医生|就诊|就医", text)
                and re.search(r"付|费用|多少钱|收费", text)):
            break
        text = previous + "。" + text
    if not re.search(r"门诊|看病|看专科|看医生|就诊|就医", text):
        return {}
    compare = "摘要" in text and "细则" in text
    if not compare and not re.search(r"付|费用|多少钱|收费", text):
        return {}
    plans = set(re.findall(r"(?<!perks)plus|standard", text.lower()))
    services = set(re.findall(r"初级保健|专科|心理健康|急诊|紧急护理|住院|预防性护理", text))
    if len(plans) > 1 or len(services) > 1 or re.search(r"网(?:络)?外|分别|各类|不确定|(?<!是)不是|假如|如果", text):
        return {}
    if re.search(r"住院|药品|牙科|同时|另外|还要|保费|自付上限|办理|材料", text):
        return {}
    if not plans and not re.search(r"本人|我|这次|本次|这份", text):
        return {}
    if not plans:
        return {"clarify": "您使用的是 Plus 还是 Standard 方案？"}
    if not services and not re.search(r"本人|我|这次|本次", text):
        return {}
    if not services:
        return {"clarify": "这次是哪类就诊？例如初级保健门诊、专科门诊、急诊或其他服务。"}
    service = services.pop()
    if service not in ("初级保健", "专科"):
        return {}
    return {"office": {"plan": plans.pop(), "service": service, "compare": compare, "deductible": "免赔额" in text}}


def page_amounts(hit):
    """Identify individual occurrences, even when a sentence lists multiple prices."""
    text = hit.get("chinese", "")
    title = ""
    table_header = ""
    facts = {}
    version = digest([hit.get("source_sha256"), hit.get("index_id"), text])[:10]
    for sentence in re.finditer(r"[^。！？；\n]+", text):
        line = sentence[0].strip()
        if line.startswith("#"):
            title = line.strip("# ")
            continue
        if line.startswith("|") and not table_header:
            table_header = line
        elif not line.startswith("|"):
            table_header = ""
        for match in MONEY.finditer(sentence[0]):
            start = sentence.start() + match.start()
            key = f"{hit['segment_id']}@{version}:{start}"
            facts[key] = {"value": match[0], "sentence": line, "heading": table_header or title, "unit": "USD",
                          "offset": start, "citation_id": hit["segment_id"]}
    return facts


def _amount_excerpt(hit, key, offsets=(), title=""):
    """Keep the source wording, masking other occurrences even if their values match."""
    amount = hit["amounts"][key]
    prefix = re.split(r"[。！？；\n]", hit["chinese"][:amount["offset"]])[-1]
    start = amount["offset"] - len(prefix.lstrip())
    selected = {amount["offset"], *offsets}
    line = MONEY.sub(lambda m: m[0] if start + m.start() in selected else "〔金额略〕", amount["sentence"])
    if offsets:
        # Only label a single endpoint after rejoining the selected occurrences.
        value = amount["value"]
        line = line.replace(value + "至〔金额略〕", value + "（下限）").replace("〔金额略〕至" + value, value + "（上限）")
    return " · ".join(filter(None, [MONEY.sub("〔金额略〕", title), line]))


def amount_fact(hit, key):
    """Resolve one occurrence, keeping qualifiers tied to its own rule."""
    amount = hit["amounts"][key]
    line, title, value = amount["sentence"], amount["heading"], amount["value"]
    text, pos = hit["chinese"], amount["offset"]
    prefix = re.split(r"[。！？；\n]", text[:pos])[-1]
    clause = MONEY.split(prefix)[-1]
    people = re.findall(r"每人|个人|家庭", clause)
    population = ("家庭" if people[-1] == "家庭" else "个人") if people else ""
    network = re.findall(r"网络[内外]", title + prefix)
    network = network[-1] if network else ""
    conditions = []
    kind = "example" if re.search("例如|可能", line) else "other" if re.search("约为|通常", line) else "rule"
    # A worked example may state the remaining payment in the next sentence.
    previous = text[:pos].rpartition("\n")[2].rpartition("。")[0]
    if kind == "rule" and previous.startswith("例如") and "。" not in previous and MONEY.search(previous):
        kind = "example"
        title = "示例 · " + title if title else "示例"
    statement = _amount_excerpt(hit, key, title=title)
    service, period = "", ""
    # A deductible can be a timing condition for the next price.
    before, _, suffix = prefix.rpartition("免赔额")
    if ("免赔额" in line and "定额自付" not in line and "比例自付" not in line
            and not (before.endswith("达到") and suffix.startswith(("前", "后")))):
        service = "药品免赔额" if re.search("处方药|药品", line + title) else "免赔额"
        # A definition may intervene before an explicit reference to this deductible.
        after = text[pos + len(value):].partition("。")[2].lstrip()
        if service == "免赔额":
            match = re.match(r"(?:日历年度免赔额是[^。\n]+。\s*)?(该免赔额适用于[^。\n]*网络[内外][^。\n]*)", after)
            if match and not network and not MONEY.search(match[1]) and "处方药" not in match[1]:
                conditions.append(match[1])
                network = re.search(r"网络[内外]", match[1])[0]
            section = re.split(r"(?m)^## ", text[:pos])[-1]
            if section.startswith("日历年度免赔额"):
                reset = re.search(r"在计划续保日每年重置", section)
                if reset:
                    conditions.append(reset[0])
        if population and kind == "rule":
            period = "日历年度" if "日历年" in line else "年度" if re.search("年度|每年", line) else ""
            statement = f"{population}{period}{service}为 {value}"
            if network and not any(network in c for c in conditions):
                conditions.append(network + "服务")
    elif "定额自付" in line or "定额自付" in title:
        services = COPAY_SERVICES.findall(clause)
        service = services[-1] if services else ""
        # Parallel network clauses may name their shared service only once.
        parallel = "网络内" in line and "网络外" in line
        if parallel and not service and network in clause:
            shared = COPAY_SERVICES.findall(line)
            if len(shared) == 1 and shared[0] in prefix:
                service = shared[0]
        if not parallel and service in ("初级保健", "专科", "心理健康"):
            section = re.split(r"(?m)^#+ ", text[pos:])[0]
            if "分级" in title:
                conditions.extend(re.findall(r"分级定额自付额也?只适用于[^。\n]+", section))
                if any("网络内" in c for c in conditions):
                    network = "网络内"
            if network and not conditions:
                conditions.append(network + "服务")
            if "一旦您达到免赔额" in text[:pos].rpartition("\n")[2]:
                conditions.append("达到免赔额后适用")
            wording = {"example": "示例中可能为", "other": "通常约为", "rule": "为"}[kind]
            statement = f"{network}{service}就诊定额自付额{wording} {value}"
    return {"id": key, "plan": hit["plan_id"], "page": hit["segment_id"], "period": period,
            "value": Decimal(re.search(NUMBER, value)[0].replace(",", "")),
            "service": service, "population": population, "network": network, "kind": kind,
            "statement": statement, "conditions": conditions}


def _network_labels(labels):
    # A question about membership is not a restriction. A shared prefix can name both networks.
    networks = set()
    uncertain = False
    for label in labels:
        for part in re.split("[，。；]", label):
            # Negate a membership label, not a longer exclusion such as 不属于网内保障范围.
            part = re.sub(r"(?:不在|不属于)(?:保险)?网(?:络)?([内外])\s*$",
                          lambda m: "网外" if m[1] == "内" else "网内", part)
            sides = re.findall(r"网(?:络)?([内外]+)", part)
            if sides and re.search("是否|不确定|不知道|未知", part):
                uncertain = True
                continue
            networks.update("网络" + side for pair in sides for side in pair)
    return networks or ({"网络内", "网络外"} if uncertain else set())


def _narrow_scope(allowed, branch):
    if allowed and branch and allowed.isdisjoint(branch):
        raise ValueError("amount_ids 对应的范围冲突，请核对本条结论与任务条件，独立条款用非金额finding单列。")
    return allowed & branch if allowed and branch else allowed or branch


def requested_people(scope, topic):
    requested = " ".join(scope["conditions"]).replace("本人", "个人")
    people = set(re.findall("个人|家庭", requested))
    if "免赔额" not in topic:
        return people
    try:
        return _narrow_scope(people, set(re.findall("个人|家庭", topic)))
    except ValueError:
        raise ValueError(f"主题“{topic}”与参保人群范围冲突，请按最新需求更正主题和条件。") from None


def _condition_labels(conditions):
    labels = [c.strip().rstrip("。").removeprefix("仅").removeprefix("限") for c in conditions]
    # Only a whole branch label scopes a quote. A policy sentence can qualify just one branch.
    branches = [c for c in labels if re.fullmatch(
        r"(?:网(?:络)?[内外]+)?(?:初级保健|专科|心理健康)?(?:医生|服务|(?:服务)?提供者)?"
        r"(?:的?门诊)?(?:就诊)?(?:费用)?", c)]
    return labels, branches


def applicable_amounts(finding, scope, sources, *, complete_pair=True):
    """Return the selected facts and whether their requested scope is unconfirmed."""
    _, task_branches = _condition_labels(scope["conditions"])
    labels, branches = _condition_labels(finding.conditions)
    networks = _narrow_scope(_network_labels(task_branches), _network_labels(branches))
    inferred = set() if networks else _network_labels(scope["conditions"])
    networks = _narrow_scope(networks, _network_labels([finding.topic]))
    visits = {"初级保健", "专科", "心理健康"}
    named = set()
    claim_networks = set()
    claim_people = set()
    people = requested_people(scope, finding.topic)
    local_people = {c[:2].replace("本人", "个人") for c in labels
                    if re.fullmatch(r"(?:个人|家庭|本人)(?:参保|(?:药品|处方药)?免赔额)?|本人（个人(?:免赔额)?）", c)}
    people = _narrow_scope(people, local_people)
    deductible = "免赔额" in finding.topic
    if deductible:
        services = {"药品免赔额" if re.search("药品|处方药", finding.topic) else "免赔额"}
        if finding.claim.startswith(("仅个人", "仅家庭")):
            claim_people = {finding.claim[1:3]}
        elif finding.claim.startswith(("个人", "家庭")):
            claim_people = set(re.findall("个人|家庭", finding.claim))
    else:
        services = visits.intersection(COPAY_SERVICES.findall(finding.topic))
        local = {service for c in branches for service in COPAY_SERVICES.findall(c) if service in visits}
        services = _narrow_scope(services, local)
        # A standalone network restriction need not describe every quote in the finding.
        subject = re.split("[，。；]", finding.claim, maxsplit=1)[0]
        named = visits.intersection(COPAY_SERVICES.findall(subject))
        if named and (services or "门诊" in finding.topic) and _network_labels([subject]):
            claim_networks = _network_labels([finding.claim])
    core, extra, supplements = [], [], []
    seen = set()
    for ref in finding.evidence:
        if not ref.amount_ids:
            continue
        hit = sources[ref.citation_id]
        keys = list(ref.amount_ids)
        if deductible and complete_pair and len(people) == 2 and len(claim_people) != 1:
            # Only complete an explicitly paired individual/family sentence.
            for key in ref.amount_ids:
                row = hit["amounts"][key]
                start = hit["chinese"].find(row["sentence"], max(0, row["offset"] - len(row["sentence"]) + 1))
                if start >= 0 and "个人" in row["sentence"] and "家庭" in row["sentence"]:
                    keys.extend(k for k, v in hit["amounts"].items()
                                if start <= v["offset"] < start + len(row["sentence"]))
        facts = [amount_fact(hit, key) for key in dict.fromkeys(keys)]
        # A separate reference can supply a second deductible. Mixed candidate lists target the requested service.
        supplemental = services == {"免赔额"} and all(f["service"] == "药品免赔额" for f in facts)
        for fact in facts:
            key = fact["id"]
            if key in seen:
                continue
            if people and fact["population"] and fact["population"] not in people:
                continue
            if networks and fact["network"] and fact["network"] not in networks:
                continue
            if services and fact["service"] not in services:
                if supplemental and fact["kind"] == "rule" and fact["population"]:
                    supplements.append(fact)
                    seen.add(key)
                continue
            seen.add(key)
            # Prose can signal a conflict, but must not silently discard a selected amount.
            if inferred and fact["network"] and fact["network"] not in inferred:
                raise ValueError(f"amount_ids 中的 {key} 与任务描述的网络范围可能不符，请核对原文，"
                                 "将适用网络单列在本条 conditions 中，保留适用金额键。")
            if ((claim_networks and fact["network"] and fact["network"] not in claim_networks) or
                    (claim_people and fact["population"] and fact["population"] not in claim_people)):
                raise ValueError(f"amount_ids 中的 {key} 与结论范围不符，请核对结论或分列，保留其他已核实金额。")
            if deductible and (((people or claim_people) and not fact["population"]) or
                               ("免赔额" in services and (networks or inferred) and not fact["network"]) or fact["kind"] != "rule"):
                extra.append(fact)
            else:
                core.append(fact)
    quoted_visits = visits.intersection(f["service"] for f in core)
    if named and quoted_visits and named.isdisjoint(quoted_visits):
        raise ValueError("amount_ids 与本条结论的服务不符，请核对或分列。")
    # A separate deductible can supplement a matching rule but cannot satisfy it.
    covered = {f["population"] for f in core}
    selected = (core or extra) + [f for f in supplements if f["population"] in covered]
    # Rejoin selected parts of a source sentence only after scope filtering.
    excerpts = [f for f in selected if "〔金额略〕" in f["statement"]]
    for f in excerpts:
        hit = sources[f["page"]]
        offsets = [hit["amounts"][r["id"]]["offset"] for r in excerpts if r["page"] == f["page"]]
        f["statement"] = _amount_excerpt(hit, f["id"], offsets, hit["amounts"][f["id"]]["heading"])
    return selected, bool(extra and not core)
