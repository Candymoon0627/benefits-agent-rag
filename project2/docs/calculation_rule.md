# 首条计算规则：原文比例自付示例

登记日期：2026-12-10，先于计算函数编码。状态：已核对原文示例，仅支持假设演算。

- 规则 ID：`coinsurance_example`。
- 来源：固定提交 `6ea003962ea1bd3569eaf0c7d78bc5a111da9219` 的 `Northwind_Health_Plus_Benefits_Details.pdf`，PDF 物理第 13 页，Coinsurance 段，片段 `plus:p13`。
- 原文：For example, if the allowed amount for a service is $100 and your coinsurance is 20%, you are responsible for paying $20 (20% of $100). The insurance company will pay the remaining amount of $80.
- 输入：用户明确同意仅作示例；allowed_amount 为非负美元金额（最多两位小数，演示输入上限10亿美元）；coinsurance_percent 为 0–100 的有限数值；deductible_met 必须明确为 true。
- 公式：个人示例自付 = allowed_amount × coinsurance_percent / 100；保险方示例余额 = allowed_amount − 个人示例自付，美元保留两位小数，ROUND_HALF_UP。
- 人工算例：100 × 20 / 100 = 20.00 美元；余额 80.00 美元。
- 边界：0 美元、0% 和 100% 可计算；负金额、NaN/Infinity、比例超范围或缺少前提失败。
- 不适用：推断实际费率、免赔额未满足、实际理赔金额、年度总费用、保费比较、网络外和其他复杂保障规则。不得把示例 20% 推广为任何服务的实际费率。

结果同时保留输入、公式、舍入、来源页和“示例”标志；原文冲突不能用这个函数裁决。
