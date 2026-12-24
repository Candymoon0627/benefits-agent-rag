"""Typed tools; identity, output paths and evidence come from the host."""

from collections import Counter
from copy import deepcopy
from decimal import Decimal
from typing import Annotated, Literal
import re
import uuid

from pydantic import BaseModel, ConfigDict, Field, StrictBool
from pydantic.json_schema import SkipJsonSchema

from benefits.calculator import calculate_scenario_cost, calculate_steps
from benefits.common import digest
from benefits.fees import (ANNUAL, ANNUAL_LIMIT, ANNUAL_RESULT, COPAY_SERVICES, MONEY, PAIR_REQUIRED, RATE, _network_labels,
                           applicable_amounts, arithmetic_inputs, calculation_only, check_inputs, example_inputs, page_amounts,
                           cost_issues, percentages, rate_text, requested_people, unbound_cost)
from benefits.translate import NUMBER


class Arguments(BaseModel):
    model_config = ConfigDict(extra="forbid")


Plan = Literal["plus", "standard", "shared", "perks"]
Text = Annotated[str, Field(pattern=r"\S")]


class TaskScope(Arguments):
    topics: list[Text] = Field(description="需要回答的条款主题。仅做已授权演算时填[]。")
    plans: list[Plan] = Field(min_length=1)
    conditions: list[Text]
    allowed_unknowns: list[Text]
    required_sections: list[Literal["findings", "unresolved", "preparation", "next_steps"]]
    detail_level: Literal["brief", "normal", "detailed"]


class Search(Arguments):
    query: str = Field(min_length=1, max_length=500, description="索引以中文为主。优先用中文表达所查事项和关键条件，可附英文术语、专名或缩写。用户要求英文原句时，引导查看中英文对照，不自行翻译充作原文。")
    plan_id: Plan
    scope: TaskScope | None = None
    k: int = Field(default=6, ge=1, le=6)

    def effective_k(self, retriever):
        return self.k if "k" in self.model_fields_set else getattr(retriever, "default_k", self.k)


class Calculate(Arguments):
    rule_id: Literal["coinsurance_example"]
    allowed_amount: str
    coinsurance_percent: str
    deductible_met: StrictBool
    illustrative_only: StrictBool


class Step(Arguments):
    op: Literal["add", "subtract", "percent", "min"]
    args: list[Text] = Field(min_length=2, max_length=16, description="按顺序引用本轮用户输入u1等、前一步结果s1等、原文金额键或页码#比例。禁止直接填数。")


class Arithmetic(Arguments):
    citation_ids: list[Text] = Field(min_length=1, description="本次演算适用的本轮条款页。")
    steps: list[Step] = Field(min_length=1, max_length=16)
    illustrative_only: StrictBool


class Evidence(Arguments):
    citation_id: Text
    evidence_type: Literal["rule", "example", "exception", "exclusion", "limitation", "other"]
    statement: Text | None = Field(default=None, description="纯报价可省略。其他依据摘录本页原句，可保留原文金额。")
    amount_ids: list[Text] | None = Field(default=None, description="按本页标题和原句选取与所问服务、网络及人群相符的金额键。同一费用的多个适用金额键可合并引用。不同费用即使同页也要分列为独立的 evidence 条目。非报价依据留空。")


class Finding(Arguments):
    topic: Text
    plan_id: Plan
    claim: Text = Field(description="不写金额，报价只填evidence.amount_ids。依据本条证据直接回答，保留原文限定、例外和所问非金额实例。演算由工具展示。")
    conditions: list[Text] = Field(description="补充必要前提，注明各项限定和例外分别适用于哪种情形。")
    status: Literal["supported", "conflict", "unknown"]
    evidence: list[Evidence]


class Preparation(Arguments):
    item: Text
    basis: Literal["source", "suggestion"]
    citation_ids: list[str]


class Answer(Arguments):
    requirements: list[Text] = Field(min_length=1)
    comparison: SkipJsonSchema[bool] = False
    findings: list[Finding]
    unresolved: list[Text] = Field(default_factory=list, description="只写待核实的事项及范围，不复述金额。")
    preparation: list[Preparation] = Field(default_factory=list)
    next_steps: list[Text] = Field(default_factory=list)
    status: Literal["needs_input", "needs_review", "ready"] = Field(description=(
        "需用户补充信息时选needs_input。否则，unresolved非空或有结论不是supported时选needs_review。"
        "仅全部结论有据且无待核事项时选ready。"))
    calculation_ids: SkipJsonSchema[list[Text] | None] = None


class AnswerRepair(Arguments):
    update: dict[str, object] = Field(default_factory=dict, description=(
        "字段路径到新值。不可整体替换 findings。findings[i].claim 用文本，conditions 用文本数组，evidence 用证据数组。"
        "findings[i].evidence[j] 用完整证据，findings[i].conditions[j]、unresolved[j] 用文本。"
        "这三种下标从0开始，已有项替换，从清单末尾连续追加，不与整组替换混用。"
        "已有证据可逐字段改，如 findings[i].evidence[j].amount_ids 用金额键数组。"
        "unresolved、next_steps、requirements 用文本数组，"
        "preparation 用准备事项数组，status 用 needs_input、needs_review 或 ready。"))
    add: list[Finding] = Field(default_factory=list, description="追加完整结论。")
    remove: list[Annotated[int, Field(strict=True, ge=0)]] = Field(default_factory=list, description="删除的结论下标，从0开始")


def merge_repair(draft, raw):
    repair = AnswerRepair.model_validate(raw)
    merged = deepcopy(draft)
    rows = merged["findings"]
    removed = set(repair.remove)
    if len(removed) != len(repair.remove) or any(i >= len(rows) for i in removed):
        raise ValueError("remove 须指定当前草稿中不重复的结论下标。")
    for path, value in repair.update.items():
        if path in Answer.model_fields and path != "findings":
            merged[path] = value
            continue
        item = re.fullmatch(r"(?:findings\[(0|[1-9][0-9]*)\]\.)?([a-z_]+)\[(0|[1-9][0-9]*)\]", path)
        if item and item[2] != "findings":
            target = merged
            if item[1] is not None:
                row = int(item[1])
                if row >= len(rows) or row in removed or item[2] not in ("conditions", "evidence"):
                    raise ValueError(f"无效或已删除的草稿字段：{path}")
                target = rows[row]
            items = target.get(item[2])
            if path.rsplit("[", 1)[0] in repair.update or not isinstance(items, list):
                raise ValueError(f"清单下标无效或与整体替换冲突：{path}")
            size = len(items)
            index = int(item[3])
            if index == size and item[2] in ("conditions", "evidence", "unresolved"):
                items.append(value)
            elif index < size:
                items[index] = value
            else:
                raise ValueError(f"{path} 越界，{item[2]} 仅有 {size} 项。")
            continue
        match = re.fullmatch(r"findings\[(0|[1-9][0-9]*)\]\.(?:evidence\[(0|[1-9][0-9]*)\]\.)?([a-z_]+)", path)
        if not match or int(match[1]) >= len(rows) or int(match[1]) in removed:
            raise ValueError(f"无效或已删除的草稿字段：{path}")
        target = rows[int(match[1])]
        if match[2] is not None:
            group = f"findings[{match[1]}].evidence"
            if group in repair.update or f"{group}[{match[2]}]" in repair.update:
                raise ValueError(f"{path} 与整条或整组证据替换冲突。")
            if int(match[2]) >= len(target["evidence"]):
                raise ValueError(f"{path} 对应的证据尚不存在。追加时用 {group}[{len(target['evidence'])}] 提交完整证据。")
            target = target["evidence"][int(match[2])]
        target[match[3]] = value
    merged["findings"] = [row for i, row in enumerate(rows) if i not in removed]
    merged["findings"].extend(f.model_dump(exclude_none=True) for f in repair.add)
    return merged


class Export(Arguments):
    case_id: str
    revision: int = Field(ge=1)


SCHEMAS = {"search_benefits": Search, "calculate_scenario_cost": Calculate,
           "submit_answer": Answer, "save_case": Answer, "export_report": Export}
DESCRIPTIONS = {
    "search_benefits": "plan_id选择检索来源，可与回答范围不同。plus和standard查各方案摘要、定义、金额、条件与除外条款，shared查跨方案总览、员工手册和岗位说明，perks查PerksPlus。后续仅补全比较对象时重填scope。未命中不代表资料未提供。",
    "calculate_scenario_cost": "先检索plus第13页。仅在用户给出允许金额和比例、确认已满足免赔额且仅作示例时调用，数值用字符串。",
    "submit_answer": "提交本轮中文答复，不保存、不导出。",
    "save_case": "保存本轮中文答复及来源，仅在已授权导出时自动生成报告。",
    "export_report": "按授权的case_id和revision导出已有报告，身份与路径由宿主提供。",
}
TOOLS = [{"type": "function", "function": {"name": name, "description": DESCRIPTIONS[name],
           "parameters": schema.model_json_schema()}} for name, schema in SCHEMAS.items()]


class FirstSearch(Search):
    scope: TaskScope


FIRST_SEARCH_TOOL = {"type": "function", "function": {"name": "search_benefits",
                     "description": DESCRIPTIONS["search_benefits"], "parameters": FirstSearch.model_json_schema()}}
ARITHMETIC_TOOL = {"type": "function", "function": {"name": "calculate_scenario_cost",
                   "description": "仅按已确认条件作美元演示，完整提交有序步骤。subtract依次扣减，percent按金额、比例排序。"
                                  "条款比例用本轮页号#原文百分比，如plan:pN#R%。每步舍入到分，s1起编号，结果自动展示。",
                   "parameters": Arithmetic.model_json_schema()}}


def resolve_permissions(text, current):
    # Only the new user message can grant actions. Ignore quoted examples and questions.
    text = re.sub(r"[^\S\n]+", "", text)
    unquoted = re.sub(r'“[^”]*”|「[^」]*」|"[^"]*"|‘[^’]*’|《[^》]*》|\x60[^\x60]*\x60', "", text)
    commands = []
    for clause in re.split(r"[，,。；;！!\n]|(?<=[？?])", unquoted):
        if re.search(r"[？?]|吗$|如何|怎么|怎样|能否|是否|什么|哪里|多久|有何|会不会|如果|假如|的话|等我|稍后|以后|保存过", clause):
            continue
        commands.append(clause)
    request = "，".join(commands)
    negative = r"(?:不(?:要|用|想|需要|允许|必|准|需)?|没让你|别|勿|禁止|无需)(?:再|自动|帮我|给我|重新|直接|先)*"
    prefix = r"(?:^|，|请|帮我|给我|并|然后|之后|后|再|同时|顺便|直接|仅需?|只需?|重新|先)"
    calculate = bool(re.search(r"计算|演算|算一下|算出|请算|帮我算|演示.*算式", request)
                     and not re.search(negative + r"(?:使用)?(?:计算|演算|算)", text))
    inputs, issue = example_inputs(unquoted) if calculate else (None, None)
    permissions = {"calculate": bool(inputs)}
    if ANNUAL.search(unquoted) and ANNUAL_RESULT.search(unquoted) and not re.search(r"不(?:推算|计算|要求).*赔付", unquoted):
        permissions = {"annual": True, "calculate": False} if calculation_only(unquoted) else {
            "calculate": False, "calculation_issue": ANNUAL_LIMIT}
    elif inputs:
        permissions["example_inputs"] = inputs
    elif (not issue or issue == PAIR_REQUIRED) and (operands := arithmetic_inputs(unquoted)):
        permissions["arithmetic"] = operands
    elif issue:
        if calculation_only(unquoted):
            return {"clarify": issue}
        permissions["calculation_issue"] = issue
    elif re.search("我应该适用|我适用|我应适用", unquoted) and "免赔额" in unquoted and not re.search("个人|本人|家庭|允许未知|保留未知", unquoted):
        return {"clarify": "请确认您按个人还是家庭参保？"}
    if re.search(r"(?:只|仅)(?:需)?(?:回答|咨询|比较)|等我确认|确认后再|(?:如果|假如).*[,，].*(?:保存|导出|更新|生成|另存|新建)", unquoted):
        return permissions

    update = re.search(prefix + r"(?:更新(?:原|当前|刚才的|之前的|已有|这个|该)?(?:任务|报告|BEN-)|把原任务更新)", request, re.I)
    generate = re.search(prefix + r"(?:根据[^，]+)?(?:生成|制作|整理|出具)(?:一份)?(?:中文|新的?|对比|比较|分析)*报告", request)
    save = re.search(prefix + r"(?:把[^，]*?)?保存(?!的|过|了|时|后会)", request)
    create = re.search(prefix + r"(?:另存|新建(?:一个)?任务|(?:保存为?|生成|制作|整理|出具)(?:一份|一个)?新的?(?:任务|(?:中文|对比|比较|分析)*报告))", request)
    export = re.search(prefix + r"导出|保存导出|更新(?:原|当前)?任务(?:和|及)报告", request)
    no_save = re.search(negative + r"(?:保存|更新|生成|另存|新建)", unquoted)
    no_export = re.search(negative + r"(?:保存(?:或|和|并)?)?导出|导出也?不", unquoted)
    write = bool((save or update or generate or create) and not no_save)
    deliver = bool((export or generate) and not no_export)
    if not write and not deliver:
        return permissions

    ids = re.findall(r"BEN-[0-9a-f]{12}(?![a-z0-9])", text, re.I)
    versions = re.findall(r"(?:版本|[vV]|第(?=\d+版))(\d+)", text)
    clarify = {"clarify": "请确认要操作的任务编号和版本，以及是更新还是仅导出已有任务。"}
    if len(ids) != text.upper().count("BEN-") or len(ids) > 1 or len(versions) > 1:
        return clarify
    if versions and (len(versions[0]) > 10 or int(versions[0]) < 1 or re.search(r"\d(?:或|、|\.)\d", text)):
        return clarify
    if (write and re.search(r"(?:仅|只)(?:需)?导出", request)) or (deliver and no_save and (save or generate)):
        return clarify
    identifier = "BEN-" + ids[0][4:].lower() if ids else None
    keep_original = re.search(r"保留原任务|原任务保持不变", request)
    if update and (create or keep_original):
        return clarify
    if update:
        if not current or (identifier and identifier != current["case_id"]) or versions:
            return {"clarify": "请在原任务会话中确认要更新的当前任务，未新建或修改任何任务。"}
        permissions["update"] = current
    elif write and (identifier or versions):
        return clarify
    elif write and (create or keep_original):
        permissions["create"] = True
    if deliver and not write:
        # Never substitute the current version for a requested historical version.
        if not identifier:
            # A malformed or unfamiliar ID must never fall back to the active task.
            implicit = r"(?:请|仅|只|需|帮我|直接|重新|再)*导出(?:刚才的|当前|这个|原|上次的)?(?:任务|报告)?(?:的?(?:版本\d+|第\d+版|[vV]\d+))?"
            if not current or not any(re.fullmatch(implicit, clause) for clause in commands):
                return clarify
            identifier = current["case_id"]
        if not versions and re.search(r"旧|历史|版本|上(?:一|个)?版|第.+版", text):
            return clarify
        if versions:
            revision = int(versions[0])
        elif current and identifier == current["case_id"]:
            revision = current["revision"]
        else:
            return clarify
        return {"target": {"case_id": identifier, "revision": revision}}
    return {**permissions, "save": write, "export": deliver}


def allowed_tools(state):
    permissions = state.get("permissions", {})
    if permissions.get("clarify"):
        return set()
    if permissions.get("target") or (permissions.get("export") and state.get("case")):
        return {"export_report"}
    names = set() if state.get("search_disabled") else {"search_benefits"}
    if permissions.get("calculate") and len(state.get("calculations", [])) < len(permissions.get("example_inputs", [])):
        names.add("calculate_scenario_cost")
    if permissions.get("arithmetic") and state.get("evidence") and not state.get("calculations"):
        names.add("calculate_scenario_cost")
    if permissions.get("save") and not state.get("case"):
        names.add("save_case")
    elif not permissions.get("save"):
        names.add("submit_answer")
    return names


def bind_amounts(finding, facts, sources):
    """Append verified prices without rewriting the agent's non-monetary conclusion."""
    pages = {f["page"] for f in facts}
    evidence = [r for r in finding.evidence if not r.amount_ids and
                (r.citation_id not in pages or finding.status == "conflict")]
    # Keep the selected source context in the evidence, never as an inferred conclusion.
    selected = {f["id"] for f in facts}
    for ref in finding.evidence:
        if not ref.statement or not ref.amount_ids:
            continue
        hit = sources[ref.citation_id]
        quote = ref.statement.strip()
        start = hit["chinese"].find(quote)
        if start < 0 or (start and hit["chinese"][start - 1] not in "。！？\n") or not quote.endswith(("。", "！", "？")):
            continue
        if any(start <= hit["amounts"][key]["offset"] < start + len(quote)
               and quote[:-1] != hit["amounts"][key]["sentence"]
               for key in ref.amount_ids if key in selected):
            context = MONEY.sub("〔金额略〕", quote)
            if not unbound_cost(context):
                evidence.append(Evidence(citation_id=ref.citation_id, evidence_type="other", statement=context))
    for cid, kind in dict.fromkeys((f["page"], f["kind"]) for f in facts):
        rows = [f for f in facts if f["page"] == cid and f["kind"] == kind]
        evidence.append(Evidence(citation_id=cid, amount_ids=[f["id"] for f in rows],
                                 evidence_type=kind,
                                 statement="。".join(dict.fromkeys(f["statement"] for f in rows))))
    finding.evidence = evidence
    # Conflicts already display each price beside its source in both views.
    if finding.status != "conflict":
        price = "。".join(dict.fromkeys(f["statement"] for f in facts)) + "。"
        finding.claim = f"{finding.claim}\n  - 费用 · {price}"
    finding.conditions = list(dict.fromkeys(finding.conditions + [c for f in facts for c in f["conditions"]]))


def amount_identity(token):
    """Compare numeric values only within the same currency, without rounding."""
    compact = re.sub(r"[\s,]", "", token).upper()
    value = re.search(r"[+-]?\d+(?:\.\d+)?", compact)
    if not value:
        return compact
    unit = compact[:value.start()] + compact[value.end():]
    if unit in ("$", "美元", "美金", "DOLLAR", "DOLLARS"):
        unit = "USD"
    number = format(Decimal(value[0]), "f")
    return unit + (number.rstrip("0").rstrip(".") if "." in number else number)


class InvalidNotes(ValueError):
    """Only independent source facts can be shown after a failed submission."""

    def __init__(self, message, facts, invalid, references, other=()):
        super().__init__(message)
        self.facts = facts
        # Retain only a fingerprint of all violations, including multiple values per field.
        values = {path: sorted((kind, re.sub(r"[\s,]", "", token)) for kind, token, _ in entries)
                  for path, entries in invalid.items()}
        self.failure = digest([values, references, other]) if invalid or references else None
        canonical = {path: sorted((kind, amount_identity(token)) for kind, token, _ in entries)
                     for path, entries in invalid.items()}
        self.equivalent = digest([canonical, references, other]) if invalid else None
        self.details = []
        for path, entries in list(invalid.items())[:3]:
            fragments = []
            for kind, token, fragment in entries[:2]:
                value = fragment if len(token) <= 10 and len(re.findall(r"\d", token)) <= 6 else "数值已遮蔽"
                hint = "移除手写数值" if kind == "明确金额" else "核对单位或写明非金额用途"
                fragments.append(f"{kind}「{value}」{hint}")
            self.details.append(f"{path} " + "；".join(fragments))


def output_rates(text):
    return percentages(rate_text(text))


def validate_answer(args, state):
    """Check the submitted answer against the original scope and this turn's evidence."""
    scope = state.get("task_scope")
    if args.comparison and not {"plus", "standard"} <= {row["plan_id"] for row in state["searches"]}:
        raise ValueError("A comparison requires separate plus and standard searches")
    if not state["searches"] and not state["calculations"]:
        raise ValueError("请先完成本轮检索，再提交或保存答复。")
    if not scope and (args.findings or state["searches"]):
        raise ValueError("请先在search_benefits提交本轮完整scope。")
    sources = state["evidence"]
    office = state["permissions"].get("office")
    if office and office["deductible"]:
        office = None
    selected, rules, verified = {}, {}, {}
    price_rows = Counter((f.plan_id, f.topic) for f in args.findings if any(r.amount_ids for r in f.evidence))
    populations = {}
    mixed_gaps = []
    references = {}
    note_error = ""
    user = next((m["content"] for m in reversed(state.get("messages", [])) if m["role"] == "user"), "")
    user_rates = output_rates(user)
    supported_rates = set()
    invalid = {f"{key}[{i}]": issue for key in ("unresolved", "next_steps", "preparation")
               for i, row in enumerate(getattr(args, key))
               if (issue := cost_issues(row.item if key == "preparation" else row, with_context=True))}
    if any(unbound_cost(t) for t in args.requirements):
        if not user:
            raise ValueError("需求中的金额缺少用户原话。")
        args.requirements = [user]
    # Validate plan facts before their summaries, retaining original indices for repairs.
    for index, finding in sorted(enumerate(args.findings), key=lambda item: item[1].plan_id == "shared"):
        path = f"findings[{index}]"
        fields = [("topic", finding.topic), ("claim", finding.claim)]
        fields.extend((f"conditions[{j}]", c) for j, c in enumerate(finding.conditions))
        invalid.update({f"{path}.{field}": issue for field, text in fields if (issue := cost_issues(text, with_context=True))})
        if re.search(r"第\s*\d+[^。；]*页", finding.claim):
            mixed_gaps.append(f"{path}.claim 不手写页码，由报告引用来源页。")
        label = f"{finding.plan_id} · {finding.topic}"
        sides = verified.get(finding.topic, {})
        comparison = (finding.plan_id == "shared" and finding.status == "supported"
                      and {"plus", "standard"} <= sides.keys())
        if finding.status != "unknown" and not finding.evidence and not comparison:
            mixed_gaps.append(f"{path}.evidence {label} 缺少证据。无法确认时标记unknown并说明原因。")
            continue
        errors = len(mixed_gaps)
        for j, ref in enumerate(finding.evidence):
            field = f"{path}.evidence[{j}]"
            hit = sources.get(ref.citation_id)
            if not hit:
                mixed_gaps.append(f"{field}.citation_id not retrieved in this turn: {ref.citation_id}（{label}）。请核对本轮证据，勿沿用上轮引用。")
                continue
            if hit["plan_id"] not in (finding.plan_id, "shared"):
                side = sides.get(hit["plan_id"], {})
                if not comparison or ref.citation_id not in side or not set(ref.amount_ids or []) <= side[ref.citation_id]:
                    mixed_gaps.append(f"{field}.citation_id 引用方案不符：{ref.citation_id}，请改用对应方案来源。")
                continue
            if ref.amount_ids:
                amounts = hit.get("amounts", {})
                for pos, key in enumerate(ref.amount_ids):
                    if key in amounts:
                        continue
                    page = next((cid for cid, h in sources.items() if key in h.get("amounts", {})), None)
                    references[f"{field}.amount_ids[{pos}]"] = (ref.citation_id, key, page)
                    error = f"{field}.amount_ids 第{pos + 1}项金额引用与当前 citation_id={ref.citation_id} 不符。"
                    if page:
                        error += (f"该键来自 {page}。错误已保留在当前草稿中，请先修正 {field} 的引用关系。"
                                  "若原有适用证据被覆盖，请恢复原证据。若两项金额均适用，再分别引用对应来源。"
                                  "仅追加新证据不能消除当前错误。")
                    else:
                        error += "本轮未找到该金额键，已过期或来源不符，请从该页本轮 amounts 中选取。"
                    mixed_gaps.append(error)
            elif not ref.statement:
                mixed_gaps.append(f"{field}.statement 非报价依据须摘录本页原文。")
            elif unbound_cost(ref.statement):
                # A source quotation is not an independently verified quote for the user.
                excerpt = MONEY.sub("〔金额略〕", ref.statement)
                if ref.statement.strip() not in hit.get("chinese", "") or unbound_cost(excerpt):
                    mixed_gaps.append(f"{field}.statement 请原样摘录本页原文，报价用amount_ids，勿手写。")
                else:
                    ref.statement = excerpt
        if len(mixed_gaps) != errors:
            continue
        # Validate declared rates against this finding's pages, not every retrieved page.
        cited_rates = None
        for field, text in fields:
            missing = set()
            for sentence in re.split(r"[。！？；\n]", text):
                if user_rates and "“" in sentence:
                    # Exempt only the rebutted quote, never a later assertion of the same rate.
                    sentence = re.sub(
                        r"“[^“”]+”(?=(?:的说法)?(?:与[^，、“”]+不符|不正确|有误|错误)(?:[，,]|$))",
                        lambda m: " " if output_rates(m[0]) <= user_rates else m[0], sentence)
                rates = output_rates(sentence)
                if not rates:
                    continue
                if cited_rates is None:
                    cited_rates = output_rates("\n".join(sources[r.citation_id].get("chinese", "") for r in finding.evidence))
                if re.search(r"假设|用户给出|用户输入", sentence):
                    rates -= user_rates
                missing.update(rates - cited_rates)
                if finding.status == "supported":
                    supported_rates.update(rates & cited_rates)
            if missing:
                rates = "、".join(f"{v}%" for v in sorted(missing))
                mixed_gaps.append(f"{path}.{field} 的比例 {rates} 缺少本条引用依据。补充原文或更正比例，纠错时只写有依据的正确比例，用户假设须注明，演算用工具。")
        if comparison and (not finding.evidence or any(sources[r.citation_id]["plan_id"] != "shared" for r in finding.evidence)):
            requested_people(scope, finding.topic)
            # Keep page links in the summary. Prices and excerpts belong to the individual findings.
            cited = dict.fromkeys(r.citation_id for r in finding.evidence)
            for plan in ("plus", "standard"):
                if cited.keys().isdisjoint(sides[plan]):
                    cited.update(dict.fromkeys(sides[plan]))
            finding.evidence = [Evidence(citation_id=cid, evidence_type="other") for cid in cited]
            continue
        has_prices = any(ref.amount_ids for ref in finding.evidence)
        if not has_prices:
            requested_people(scope, finding.topic)
        if has_prices:
            try:
                complete_pair = price_rows[finding.plan_id, finding.topic] == 1
                facts, incomplete = applicable_amounts(finding, scope, sources, complete_pair=complete_pair)
            except ValueError as exc:
                mixed_gaps.append(f"{path}.evidence {exc}")
                continue
            if office:
                facts = [f for f in facts if f["plan"] == office["plan"] and f["service"] == office["service"]
                         and f["network"] != "网络外"]
        policy = []
        for j, ref in enumerate(finding.evidence):
            if ref.amount_ids:
                continue
            policy.append(ref)
            hit = sources[ref.citation_id]
            # Never label a paraphrase as a quotation.
            quote = ref.statement.strip()
            chinese = MONEY.sub("〔金额略〕", hit.get("chinese", ""))
            if quote not in chinese:
                quote = re.sub(r"(?<=[A-Za-z]) +(?=[一-鿿])|(?<=[一-鿿]) +(?=[A-Za-z])", "", quote)
                if quote in chinese:
                    ref.statement = quote
                else:
                    ref.statement = "详见来源对照。"
                    if finding.status == "conflict":
                        mixed_gaps.append(f"{path}.evidence[{j}].statement 请原样摘录{ref.citation_id}的冲突依据。")
            if has_prices and len(facts) > 1 and ref.evidence_type == "limitation":
                networks = _network_labels([ref.statement])
                services = set(COPAY_SERVICES.findall(ref.statement))
                if (len(networks) == len(services) == 1 and networks <= {f["network"] for f in facts}
                        and services <= {f["service"] for f in facts}
                        and not any(f["network"] in networks and f["service"] in services for f in facts)):
                    ref.statement = "详见来源对照。"
        policy_pages = {sources[r.citation_id]["segment_id"] for r in policy if r.evidence_type != "example"}
        if finding.status == "conflict":
            pages = set(policy_pages)
            if has_prices and not incomplete:
                pages.update(f["page"] for f in facts if f["kind"] != "example")
            if len(pages) < 2:
                note_error += (f"{path}.evidence 冲突依据不足，需两个不同来源页的非示例依据。"
                               f"范围不明时将{path}.status改为unknown，保留适用金额键，缺口写入unresolved。")
                continue
        if has_prices:
            if not facts or incomplete:
                if policy_pages and (finding.status != "supported" or any(
                        r.statement == finding.claim and finding.claim in sources[r.citation_id]["chinese"]
                        for r in policy)):
                    finding.evidence = policy
                    continue
                fields = "、".join(f"{path}.evidence[{j}].amount_ids ({r.citation_id})"
                                  for j, r in enumerate(finding.evidence) if r.amount_ids)
                hint = "请核对适用范围或补查，复核依赖该金额的结论。"
                if incomplete and facts:
                    missing = "、".join(name for key, name in (("network", "网络范围"), ("population", "参保人群"))
                                       if all(not f[key] for f in facts))
                    if missing:
                        hint = (f"本条金额未能确认{missing}。保留已核实的主报价，核对本条是否重复。"
                                "仅作背景时改用非报价原文。若需本条报价，请补查并复核依赖该金额的结论。")
                mixed_gaps.append(f"{fields} 已引用金额，但缺少适用于{label}的报价依据。{hint}")
                continue
            bind_amounts(finding, facts, sources)
            selected.update((f["id"], f) for f in facts)
            if "免赔额" in finding.topic:
                populations.setdefault((finding.plan_id, finding.topic), set()).update(f["population"] for f in facts)
            for f in facts:
                if f["kind"] != "example" and f["service"]:
                    group = (f["plan"], f["service"], f["population"], f["network"], f["period"], tuple(f["conditions"]), f["kind"])
                    rules.setdefault(group, []).append((finding, f))
        if args.comparison and finding.plan_id in ("plus", "standard") and finding.status == "supported":
            for ref in finding.evidence:
                if sources[ref.citation_id]["plan_id"] == finding.plan_id:
                    side = verified.setdefault(finding.topic, {}).setdefault(finding.plan_id, {})
                    side.setdefault(ref.citation_id, set()).update(ref.amount_ids or [])
    # Individual and family amounts may be supported by separate findings.
    for (plan, topic), covered_people in populations.items():
        if requested_people(scope, topic) - covered_people:
            mixed_gaps.append(f"{plan} · {topic} 缺少所问人群的金额引用，请核对本轮同一条款。")
    for group, rows in rules.items():
        if (group[-1] == "rule" and len({row["value"] for _, row in rows}) > 1 and len({row["page"] for _, row in rows}) > 1
                and any(f.status == "supported" for f, _ in rows)):
            mixed_gaps.append(f"{group[0]} · {group[1]} 存在同口径不同金额，请核实。")
    if office:
        if not selected:
            mixed_gaps.append("缺少本次门诊的报价依据。")
        elif office["compare"]:
            summary, detail = set(), set()
            for fact in selected.values():
                hit = sources[fact["page"]]
                amount = hit["amounts"][fact["id"]]
                if re.search(r"(?m)^#+ .*摘要", hit["chinese"][:amount["offset"]]) and "重要计划信息" not in amount["heading"]:
                    summary.add(fact["page"])
                else:
                    detail.add(fact["page"])
            if not summary or not detail:
                present, missing = ("摘要", "细则") if summary else ("细则", "摘要")
                mixed_gaps.append(f"比较两侧报价，已有{present}金额引用，缺少{missing}金额引用。请核对已有原文并重新判断差异。")
            elif len(summary | detail) < 2:
                mixed_gaps.append("两侧报价来自同一页，缺少独立的摘要与细则依据。")
    if re.search("通常|概述", user) and re.search("分级|分项", user):
        visits = {}
        for f in selected.values():
            if f["service"] in ("初级保健", "专科", "心理健康") and f["network"] != "网络外":
                visits.setdefault((f["plan"], f["service"]), set()).add(f["kind"] == "rule")
        for (plan, service), kinds in visits.items():
            if len(kinds) < 2:
                present, missing = ("分项规定", "通常金额或示例") if True in kinds else ("通常金额或示例", "分项规定")
                mixed_gaps.append(f"{plan} · {service}门诊已引用{present}，缺少{missing}的依据。")
    if issue := state["permissions"].get("calculation_issue"):
        args.unresolved.append(issue)
        args.status = "needs_review" if issue == ANNUAL_LIMIT else "needs_input"
    args.unresolved = list(dict.fromkeys(args.unresolved))
    args.next_steps = list(dict.fromkeys(args.next_steps))
    for i, step in enumerate(args.next_steps):
        if output_rates(step) - supported_rates:
            mixed_gaps.append(f"next_steps[{i}] 的比例缺少已核实的结论依据。请在结论中引证，或仅说明核对事项。")
    for i, item in enumerate(args.preparation):
        if any(cid not in sources for cid in item.citation_ids) or item.basis == "source" and not item.citation_ids:
            mixed_gaps.append(f"preparation[{i}].citation_ids 只能引用本轮来源，basis=source 时不能为空。")
        elif output_rates(item.item) - (output_rates("\n".join(sources[cid].get("chinese", "") for cid in item.citation_ids))
                                       if item.citation_ids else supported_rates):
            mixed_gaps.append(f"preparation[{i}].item 的比例缺少本条引用依据。")

    required = set(scope["required_sections"]) if scope else set()
    if state["permissions"].get("export") and not (scope and not scope["topics"] and state["calculations"]):
        required.add("next_steps")
    gaps = []
    if scope:
        plans = set(scope["plans"])
        if plans != {"shared"} and {f.plan_id for f in args.findings} - plans - {"shared"}:
            mixed_gaps.append("结论超出scope.plans。比较时请在检索中补全方案，单方案只保留所问结论。")
        definition = plans == {"shared"} and "免赔额" in user and re.search("意思|含义|定义|概念", user)
        covered = {(f.topic.strip(), f.plan_id) for f in args.findings}
        for topic in dict.fromkeys(scope["topics"]):
            for plan in sorted(plans):
                if (topic.strip(), plan) in covered:
                    continue
                if definition and any(f.topic == topic and f.status == "supported" and f.plan_id in ("plus", "standard")
                                      and any(sources[r.citation_id]["plan_id"] == f.plan_id for r in f.evidence)
                                      for f in args.findings):
                    continue
                if topic in scope["allowed_unknowns"] or state.get("repair_search_done"):
                    args.findings.append(Finding(topic=topic, plan_id=plan, conditions=[], status="unknown",
                                                 claim="本轮尚未确认，需核实。", evidence=[]))
                    args.status = "needs_review"
                else:
                    gaps.append(f"{plan} · {topic}")
    issues = mixed_gaps
    gaps.extend(key for key in sorted(required) if not getattr(args, key))
    invalid_status = args.status == "ready" and (args.unresolved or any(f.status != "supported" for f in args.findings))
    other = [len(issues), sorted(gaps), bool(note_error), bool(invalid_status)]
    if invalid:
        kinds = "、".join(dict.fromkeys(kind for entries in invalid.values() for kind, _, _ in entries))
        note_error += (f"{'、'.join(invalid)} 不填写金额。{kinds}，去掉金额数字及单位，保留条件和核对结论。"
                       "条款报价只用本页 evidence.amount_ids。")
        if state["calculations"]:
            note_error += "已有演算将自动展示。正文只说明算法、结论与限制，不复写输入、结果或编号。"
        elif state["permissions"].get("arithmetic"):
            note_error += "如需核算，先用 calculate_scenario_cost 完成演算，再提交条款结论。"
    if gaps:
        issues.append(f"缺少 {'、'.join(gaps)}。按scope原主题名补齐，先用已有证据，必要时仅补查一次，仍无依据填unknown。")
    if invalid_status:
        reason = "unresolved 非空" if args.unresolved else "存在非 supported 的结论"
        status_error = f"status=ready 与当前草稿不符，{reason}。仍有待核事项时选 needs_review，需用户补充时选 needs_input。"
        if note_error:
            note_error += status_error
        else:
            issues.append(status_error)
    if issues:
        raise InvalidNotes("".join(dict.fromkeys(issues)) + note_error, [], invalid, references, other)
    if note_error:
        # Never expose model-authored text, unconfirmed ranges, or disputed amounts on this path.
        safe = []
        disputed = {(f.plan_id, f.topic) for f in args.findings if f.status == "conflict"}
        for group, rows in rules.items():
            if (any(f.status != "supported" or (f.plan_id, f.topic) in disputed for f, _ in rows)
                    or len({r["value"] for _, r in rows}) > 1):
                continue
            fact = rows[0][1]
            if (fact["service"] not in ("免赔额", "初级保健", "心理健康", "专科") or not fact["network"]
                    or (fact["service"] == "免赔额" and not fact["population"])):
                continue
            label = "条款" if fact["kind"] == "rule" else "概述"
            safe.append(f"{fact['plan']} · {label} · {fact['statement']}（{'、'.join(fact['conditions'])}）[{fact['page']}]")
        raise InvalidNotes(note_error, safe, invalid, references, other)
    if not (args.findings or args.unresolved or args.preparation or args.next_steps or state["calculations"]):
        raise ValueError("请填写结论、待核项、准备事项或下一步。")


def needs_fee_exceptions(state, plan, hits):
    if plan not in ("plus", "standard") or any(q["plan_id"] == plan and q.get("fee_query") for q in state["searches"]):
        return False
    user = next((m["content"] for m in reversed(state.get("messages", [])) if m["role"] == "user"), "")
    plans = set(re.findall("plus|standard", user.lower()))
    if (plans and plan not in plans) or (not plans and not re.search("比较|对比|两方案", user)):
        return False
    services = re.findall("初级保健|专科|心理健康|药品|急诊|住院|救护车", user)
    if "门诊" in user or "就诊" in user:
        services.append("就诊")
    for text in {h.get("chinese", "") for h in hits}:
        for section in re.split(r"(?m)^#+ ", text):
            if ("$" in section and "%" in section and re.search("定额自付|共付额", section)
                    and re.search("共同保险|比例自付", section) and any(s in section for s in services)):
                return True
    return False


def calculation_source(page):
    return digest([page.get("source_sha256"), page.get("index_id"), page["chinese"]])


def arithmetic_record(args, state):
    if not args.illustrative_only:
        raise ValueError("只支持示例演算。")
    pages = {}
    for cid in args.citation_ids:
        page = state["evidence"].get(cid)
        if not page or page["plan_id"] not in state["task_scope"]["plans"] + ["shared"]:
            raise ValueError("演算依据必须是本轮已检索且属于当前方案的页面。")
        pages[cid] = page
    inputs = dict(state["permissions"]["arithmetic"])
    steps = [step.model_dump() for step in args.steps]
    refs = {ref for step in args.steps for ref in step.args}
    if not any(ref in inputs and inputs[ref][1] == "USD" for ref in refs):
        raise ValueError("演算必须使用本轮用户提供的金额。")
    for ref in sorted(refs):
        if "#" in ref:
            cid, rate = ref.rsplit("#", 1)
            if cid not in pages or not RATE.fullmatch(rate) or not percentages(rate) <= percentages(pages[cid]["chinese"]):
                raise ValueError("比例引用缺少本轮所引页面依据，请核对所引页及对应比例。")
            inputs[ref] = (rate[:-1].replace(",", ""), "%")
        elif "@" in ref:
            fact = pages.get(ref.split("@", 1)[0], {}).get("amounts", {}).get(ref)
            if not fact:
                raise ValueError("金额键必须属于所引页面的当前版本。")
            inputs[ref] = (re.search(NUMBER, fact["value"])[0].replace(",", ""), fact["unit"])
    formulas = calculate_steps(steps, inputs)
    return {"rule_id": "arithmetic", "calculation_id": uuid.uuid4().hex, "illustrative_only": True,
            "steps": steps, "inputs": {k: v for k, v in inputs.items() if k in refs}, "formulas": formulas,
            "sources": {cid: calculation_source(page) for cid, page in pages.items()}}


def dispatch(name, raw, state, retriever, store, output_dir):
    if name not in SCHEMAS:
        raise ValueError("Unknown tool")
    if name not in allowed_tools(state):
        raise PermissionError("本轮未授权此操作或尚未完成前置步骤")
    if name == "calculate_scenario_cost" and state["permissions"].get("arithmetic"):
        result = arithmetic_record(Arithmetic.model_validate(raw), state)
        state["calculations"].append(result)
        return {"ok": True, **result}
    args = SCHEMAS[name].model_validate(raw)
    if name == "search_benefits":
        office = state.get("permissions", {}).get("office")
        if office and (args.plan_id != office["plan"] or
                       (args.scope and set(args.scope.plans) != {office["plan"]})):
            raise ValueError("本轮只核对用户指定的门诊方案。")
        current = state.get("task_scope")
        preview = {}
        if args.scope and not current:
            scope = args.scope.model_dump()
            # A shared source supplements named plans; it is not a third comparison column.
            scope["plans"] = [p for p in scope["plans"] if p != "shared"] or ["shared"]
            if not scope["topics"] and (not state["permissions"].get("calculate") or scope["plans"] != ["plus"]
                                        or scope["required_sections"] or scope["allowed_unknowns"]):
                raise ValueError("只有纯演算可用空主题，方案填plus，必需栏目和未知项均留空。其他需求请填写条款主题。")
            for topic in scope["topics"]:
                requested_people(scope, topic)
            state["task_scope"] = scope
        elif (args.scope and current["topics"]
              and set(current["plans"]) < {"plus", "standard"} <= set(args.scope.plans)):
            # Complete both plans without dropping topics or replacing the original constraints.
            try:
                if not set(current["topics"]).issubset(args.scope.topics):
                    raise ValueError("补全比较方案时须保留全部原主题。")
                for topic in args.scope.topics:
                    requested_people(current, topic)
            except ValueError as exc:
                preview["scope_feedback"] = (f"本轮范围未更新。{exc}当前方案为{'、'.join(current['plans'])}，"
                                             f"主题为{'、'.join(current['topics'])}。")
            else:
                state["task_scope"] = {**current, "plans": ["plus", "standard"], "topics": args.scope.topics}
        elif args.scope and current and not state.get("searches") and args.scope.model_dump() != current:
            scope = args.scope.model_dump()
            scope["plans"] = [p for p in scope["plans"] if p != "shared"] or ["shared"]
            for topic in scope["topics"]:
                requested_people(scope, topic)
            state["task_scope"] = scope
        hits = retriever.search(args.query, args.plan_id, args.effective_k(retriever))
        search = {"query": args.query, "plan_id": args.plan_id}
        if needs_fee_exceptions(state, args.plan_id, hits):
            search["fee_query"] = "共付额 共同保险 例外"
            try:
                extra = retriever.search(search["fee_query"], args.plan_id, 6)
            except (OSError, ValueError) as exc:
                search["fee_query_error"] = type(exc).__name__
                extra = []
            if extra:
                first = extra[0]["segment_id"]
                note = {"目的": "核对定额自付（共付额）与比例自付（共同保险）是否同时适用。", "来源": first}
                lines = [s.strip() for s in re.findall(r"[^。！？\n]+[。！？]", extra[0]["text"])
                         if "不适用" in s and re.search("共付额|定额自付", s) and re.search("共同保险|比例自付", s)]
                if len(lines) == 1 and lines[0] in extra[0]["chinese"]:
                    note["目的"] = "核对本页例外适用于哪些服务和费用。"
                    note["原文"] = lines[0]
                preview["补查"] = note
                if first not in state["evidence"] and all(h["segment_id"] != first for h in hits):
                    hits = hits + [h for h in extra if h["segment_id"] == first]
        # Parent pages provide conditions around the matching child; avoid duplicates.
        selected, pages = [], {}
        for hit in hits:
            page = hit["segment_id"]
            if page in pages:
                pages[page]["matched_chunk_ids"].append(hit["citation_id"])
                continue
            hit = {**hit, "matched_chunk_id": hit["citation_id"], "matched_chunk_ids": [hit["citation_id"]],
                   "citation_id": page}
            if amounts := page_amounts(hit):
                hit["amounts"] = amounts
            pages[page] = hit
            selected.append(hit)
            state["evidence"][hit["citation_id"]] = hit
        state["searches"].append({**search, "citation_ids": [hit["citation_id"] for hit in selected]})
        return {**preview, "ok": True, "scope": getattr(retriever, "scope", "index manifest scope"),
                "index_id": getattr(retriever, "index_id", None), "hits": selected}
    if name == "calculate_scenario_cost":
        check_inputs(args, state["permissions"].get("example_inputs"), state["calculations"])
        source = next((hit for hit in state["evidence"].values() if hit["segment_id"] == "plus:p13"), None)
        if source is None:
            raise ValueError("Retrieve the plus:p13 source example before calculating")
        result = calculate_scenario_cost(**args.model_dump())
        result["citation_id"] = source["citation_id"]
        result["calculation_id"] = uuid.uuid4().hex
        state["calculations"].append(result)
        return {"ok": True, **result}
    if name in ("submit_answer", "save_case"):
        permissions = state["permissions"]
        if scope := state.get("task_scope"):
            args.comparison = {"plus", "standard"} <= set(scope["plans"])
        ids = [row["calculation_id"] for row in state["calculations"]]
        if args.calculation_ids is not None and args.calculation_ids != ids:
            raise InvalidNotes("calculation_ids 与本轮计算记录不符，省略该字段，由程序按顺序关联。",
                               [], {}, {"calculation_ids": args.calculation_ids})
        if permissions.get("calculate") and len(ids) != len(permissions["example_inputs"]):
            raise ValueError("请先按本轮用户给出的每组输入完成示例演算。")
        if permissions.get("annual"):
            answer = {"requirements": ["核对全年实际费用"], "comparison": False, "findings": [],
                      "unresolved": [ANNUAL_LIMIT], "preparation": [], "next_steps": [], "status": "needs_review"}
        elif state["searches"] and not state["evidence"]:
            # An empty result permits a review draft, never model-authored policy or delivery claims.
            user = next((m["content"] for m in reversed(state.get("messages", [])) if m["role"] == "user"), "")
            answer = {"requirements": [user or "核对福利资料"], "comparison": args.comparison, "findings": [],
                      "unresolved": ["本轮检索未取得可核实的依据，相关条款仍待核实。"],
                      "preparation": [], "next_steps": [], "status": "needs_review"}
        else:
            try:
                validate_answer(args, state)
                if state["permissions"].get("arithmetic") and state["calculations"]:
                    record = state["calculations"][0]
                    cited = {ref.citation_id for f in args.findings for ref in f.evidence}
                    keys = {key for f in args.findings for ref in f.evidence for key in ref.amount_ids or []}
                    if not record["sources"].keys() <= cited or not {k for k in record["inputs"] if "@" in k} <= keys:
                        raise ValueError("请在对应条款结论中保留演算所引用的依据页与原文金额键。")
                    if any(calculation_source(state["evidence"][cid]) != version for cid, version in record["sources"].items()):
                        raise ValueError("演算依据已更新，不能交付旧结果。")
                    args.calculation_ids = ids
            except ValueError:
                # Binding changes args in place. Retain only the original, schema-valid input.
                state["answer_draft"] = {"unresolved": [], "preparation": [], "next_steps": [], **raw}
                raise
            answer = args.model_dump(exclude_none=True)
        if name == "submit_answer":
            state["answer"] = answer
            return {"ok": True}
        payload = dict(answer, task_scope=state.get("task_scope"), evidence=state["evidence"],
                       calculations=state["calculations"], searches=state["searches"],
                       index_id=getattr(retriever, "index_id", None), knowledge_scope=getattr(retriever, "scope", None))
        result = store.save(state["actor"], state["request_id"], payload, expected=permissions.get("update"),
                            create=permissions.get("create", False))
        state["answer"] = answer
        state["case"] = result
        state["report"] = None
        return {"ok": True, **result}
    target = state["permissions"].get("target") or state["case"]
    if args.case_id != target["case_id"] or args.revision != target["revision"]:
        raise PermissionError("导出任务编号或版本与本轮授权不符")
    case = store.load(state["actor"], args.case_id)
    result = store.export(state["actor"], args.case_id, args.revision, output_dir, case["payload"].get("evidence", {}))
    state["report"] = result
    return result
