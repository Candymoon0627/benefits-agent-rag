"""Deterministic arithmetic for illustrative costs."""

from decimal import Decimal, InvalidOperation, ROUND_HALF_UP


def checked_values(allowed_amount, coinsurance_percent):
    try:
        amount, percent = Decimal(str(allowed_amount)), Decimal(str(coinsurance_percent))
    except InvalidOperation:
        raise ValueError("Finite numeric amount and percentage required") from None
    if not amount.is_finite() or amount < 0:
        raise ValueError("金额必须是非负有限数")
    if not percent.is_finite() or not 0 <= percent <= 100:
        raise ValueError("比例必须在 0–100% 之间")
    if amount > Decimal("1000000000") or amount != amount.quantize(Decimal("0.01")):
        raise ValueError("金额最多保留两位小数，且不超过十亿美元")
    return amount, percent


def calculate_steps(steps, inputs):
    """References point to verified operands or earlier results in this batch."""
    values = dict(inputs)
    formulas = []
    for index, step in enumerate(steps, 1):
        op, refs = step["op"], step["args"]
        if len(refs) < 2 or (op == "percent" and len(refs) != 2):
            raise ValueError("每步至少两个参数，比例运算仅接受金额和比例。")
        if any(ref not in values for ref in refs):
            raise ValueError(f"第{index}步只能引用本轮输入或前面步骤的结果。")
        operands = [values[ref] for ref in refs]
        if [unit for _, unit in operands] != (["USD", "%"] if op == "percent" else ["USD"] * len(refs)):
            raise ValueError("比例运算第二项须为百分比，其他输入须为美元金额。")
        numbers = [checked_values(v, 0)[0] if unit == "USD" else checked_values(0, v)[1]
                   for v, unit in operands]
        labels = [str(n) for n in numbers]
        if op == "percent":
            result = numbers[0] * numbers[1] / 100
            expression = f"{labels[0]} × {labels[1]}%"
        elif op == "min":
            result = min(numbers)
            expression = "min(" + ", ".join(labels) + ")"
        elif op in ("add", "subtract"):
            result = numbers[0] + (1 if op == "add" else -1) * sum(numbers[1:])
            expression = (" + " if op == "add" else " − ").join(labels)
        else:
            raise ValueError("不支持该运算。")
        result = result.quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
        checked_values(result, 0)
        values[f"s{index}"] = (result, "USD")
        formulas.append(f"s{index} · {expression} = {result} USD")
    return formulas


def calculate_scenario_cost(rule_id, allowed_amount, coinsurance_percent, deductible_met, illustrative_only):
    if rule_id != "coinsurance_example":
        raise ValueError("Unsupported rule; annual claims and premiums are not calculated")
    if deductible_met is not True or illustrative_only is not True:
        raise ValueError("Explicit illustrative-only consent and deductible-met assumption required")
    amount, percent = checked_values(allowed_amount, coinsurance_percent)
    patient = (amount * percent / 100).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    return {"rule_id": rule_id, "illustrative_only": True, "currency": "USD",
            "allowed_amount": str(amount), "coinsurance_percent": str(percent),
            "deductible_met": True, "patient_cost": str(patient), "insurer_remainder": str(amount - patient),
            "formula": f"{amount} × {percent}% = {patient} USD", "rounding": "ROUND_HALF_UP, 2 decimals",
            "source_segment_id": "plus:p13", "pdf_pages": [13],
            "limitation": f"仅为用户假设演算，{percent}%不是普遍适用费率，不是实际理赔或参保结果"}
