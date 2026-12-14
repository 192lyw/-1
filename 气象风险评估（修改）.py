"""基于确定性规则的无人机气象风险评估工具。"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timedelta
from typing import Any, Iterable

DRONE_MODELS = ("M350 RTK", "M4T", "M400")
METRIC_ORDER = ("平均风速", "能见度", "降雨量", "气温", "相对湿度")
UNITS = {"平均风速": "m/s", "气温": "℃", "相对湿度": "%", "能见度": "km", "降雨量": "mm/h"}
SEVERITIES = {"平均风速": 5, "能见度": 4, "降雨量": 3, "气温": 2, "相对湿度": 1}
MAX_VALUES = {"平均风速": 100, "能见度": 100, "降雨量": 500}
RISK_MAX = {"M350 RTK": 75, "M400": 75, "M4T": 60}
DISCLAIMER = "本结果仅依据设定的气象评估规则，不代表官方飞行许可。"
DECISIONS = {
    "低风险": "可以正常开展飞行作业，持续关注气象条件变化，做好常规安全监测。",
    "中风险": "谨慎开展飞行作业，加强气象监测与飞行过程管控，必要时调整飞行计划。",
    "高风险": "建议暂停飞行作业，暂缓任务执行，待气象条件改善并重新评估风险后再决定是否开展作业。",
}


class AssessmentError(ValueError):
    """输入数据或评估范围不符合规则。"""


def _number(value: Any, name: str, minimum: float = 0, maximum: float | None = None) -> float:
    if value is None or isinstance(value, bool):
        raise AssessmentError(f"{name}缺失或不是有效数值")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise AssessmentError(f"{name}不是有效数值") from None
    if not math.isfinite(number):
        raise AssessmentError(f"{name}必须是有限数值，不能为 NaN 或 Infinity")
    if number < minimum or (maximum is not None and number > maximum):
        bounds = f"{minimum:g} 至 {maximum:g}" if maximum is not None else f"不小于 {minimum:g}"
        raise AssessmentError(f"{name}超出有效范围（{bounds}）")
    return number


def _temperature(value: Any, name: str = "气温") -> float:
    return _number(value, name, -100, 100)


def _parse_hour(value: Any, label: str) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:00", value):
        raise AssessmentError(f"{label}须为 YYYY-MM-DDTHH:00 格式")
    try:
        parsed = datetime.fromisoformat(value)
    except ValueError:
        raise AssessmentError(f"{label}不是有效日期时间") from None
    if parsed.tzinfo is not None or parsed.minute or parsed.second or parsed.microsecond:
        raise AssessmentError(f"{label}须为无时区的整点 YYYY-MM-DDTHH:00")
    return parsed


def calculate_likelihood(metric_name: str, value: Any) -> int:
    """按矩阵返回 1 到 5 的可能性；硬阈值外仍封顶为 5。"""
    if metric_name == "平均风速":
        n = _number(value, metric_name, maximum=MAX_VALUES[metric_name])
        return 1 if n < 6 else 2 if n < 8 else 3 if n < 10 else 4 if n < 11 else 5
    if metric_name == "气温":
        n = _temperature(value)
        if -5 <= n <= 35:
            return 1
        if -10 <= n < -5 or 35 < n <= 40:
            return 2
        if -15 <= n < -10 or 40 < n <= 45:
            return 3
        if -18 <= n < -15 or 45 < n <= 48:
            return 4
        return 5
    if metric_name == "相对湿度":
        n = _number(value, metric_name, 0, 100)
        return 1 if n < 60 else 2 if n < 70 else 3 if n < 80 else 4 if n < 90 else 5
    if metric_name == "能见度":
        n = _number(value, metric_name, maximum=MAX_VALUES[metric_name])
        return 5 if n < 7 else 4 if n < 9 else 3 if n < 12 else 2 if n < 15 else 1
    if metric_name == "降雨量":
        n = _number(value, metric_name, maximum=MAX_VALUES[metric_name])
        return 1 if n < 4 else 2 if n < 8 else 3 if n < 12 else 4 if n < 14 else 5
    raise AssessmentError(f"不支持的气象指标：{metric_name}")


def calculate_severity(metric_name: str) -> int:
    try:
        return SEVERITIES[metric_name]
    except KeyError:
        raise AssessmentError(f"不支持的气象指标：{metric_name}") from None


def calculate_risk_score(likelihood: int, severity: int) -> int:
    if (isinstance(likelihood, bool) or isinstance(severity, bool)
            or not isinstance(likelihood, int) or not isinstance(severity, int)
            or likelihood not in range(1, 6) or severity not in range(1, 6)):
        raise AssessmentError("Likelihood 和 Severity 必须是 1 到 5 的整数")
    return likelihood * severity


def _risk_level(score: int) -> str:
    return "低风险" if score <= 6 else "中风险" if score <= 12 else "高风险"


def _overall_level(percent: float) -> str:
    return "低风险" if percent <= 33 else "中风险" if percent <= 66 else "高风险"


def calculate_comprehensive_risk(scores: Iterable[int], drone_model: str) -> dict[str, Any]:
    if drone_model not in RISK_MAX:
        raise AssessmentError(f"无人机型号须为：{'、'.join(DRONE_MODELS)}")
    values = list(scores)
    if not values or any(isinstance(x, bool) or not isinstance(x, int) or x < 0 for x in values):
        raise AssessmentError("综合风险分值必须为非负整数列表")
    maximum = RISK_MAX[drone_model]
    expected = 4 if drone_model == "M4T" else 5
    if len(values) != expected or sum(values) > maximum:
        raise AssessmentError(f"{drone_model} 综合评分必须包含 {expected} 项且总分不超过 {maximum}")
    total = sum(values)
    exact_percent = total / maximum * 100
    percent = round(exact_percent, 2)
    return {"risk_score_total": total, "risk_score_max": maximum,
            "comprehensive_risk_percent": percent,
            "comprehensive_risk_level": _overall_level(exact_percent)}


def check_hard_no_fly(metrics: dict[str, float], drone_model: str) -> list[dict[str, Any]]:
    """返回所有触发原因；缺任一必需指标时拒绝评估。"""
    if drone_model not in DRONE_MODELS:
        raise AssessmentError(f"无人机型号须为：{'、'.join(DRONE_MODELS)}")
    required = ("平均风速", "气温最低", "气温最高", "相对湿度", "能见度", "降雨量")
    missing = [key for key in required if key not in metrics]
    if missing:
        raise AssessmentError(f"天气数据缺少字段：{'、'.join(missing)}")
    wind = _number(metrics["平均风速"], "平均风速", maximum=MAX_VALUES["平均风速"])
    low = _temperature(metrics["气温最低"], "气温最低")
    high = _temperature(metrics["气温最高"], "气温最高")
    humidity = _number(metrics["相对湿度"], "相对湿度", 0, 100)
    visibility = _number(metrics["能见度"], "能见度", maximum=MAX_VALUES["能见度"])
    rain = _number(metrics["降雨量"], "降雨量", maximum=MAX_VALUES["降雨量"])
    if low > high:
        raise AssessmentError("气温最低值不能高于最高值")
    rain_trigger = rain > 0 if drone_model == "M4T" else rain > 16
    checks = [
        ("平均风速", wind >= 12, f"{wind:g} m/s ≥ 12 m/s"),
        ("气温", low < -20 or high > 50, f"最低 {low:g}℃、最高 {high:g}℃；限值为 -20℃ 至 50℃"),
        ("相对湿度", humidity >= 95, f"{humidity:g}% ≥ 95%"),
        ("能见度", visibility < 5, f"{visibility:g} km ＜ 5 km"),
        ("降雨量", rain_trigger, f"{rain:g} mm/h {'＞ 0' if drone_model == 'M4T' else '＞ 16'} mm/h"),
    ]
    return [{"metric": name, "triggered": triggered, "reason": reason if triggered else "未触发"}
            for name, triggered, reason in checks]


def filter_work_period_weather(hourly_data: list[dict[str, Any]], work_start: str,
                               work_end: str) -> list[dict[str, Any]]:
    """筛选作业区间 [开始, 结束)，并强制每小时恰好有一条整点记录。"""
    start, end = _parse_hour(work_start, "作业开始时间"), _parse_hour(work_end, "作业结束时间")
    if end <= start:
        raise AssessmentError("作业结束时间必须晚于开始时间")
    if not isinstance(hourly_data, list):
        raise AssessmentError("逐小时预报必须为列表")
    selected: dict[datetime, dict[str, Any]] = {}
    for index, row in enumerate(hourly_data):
        if not isinstance(row, dict):
            raise AssessmentError(f"第 {index + 1} 条逐小时预报格式无效")
        time_value = row.get("time")
        parsed = _parse_hour(time_value, f"第 {index + 1} 条预报时间")
        if start <= parsed < end:
            if parsed in selected:
                raise AssessmentError(f"{time_value} 存在重复逐小时预报")
            selected[parsed] = row
    cursor = start
    result = []
    while cursor < end:
        if cursor not in selected:
            raise AssessmentError(f"逐小时预报覆盖不完整，缺少 {cursor.isoformat(timespec='minutes')}")
        result.append(selected[cursor])
        cursor += timedelta(hours=1)
    return result


def aggregate_hourly_weather(hourly_data: list[dict[str, Any]]) -> dict[str, float]:
    if not hourly_data:
        raise AssessmentError("作业时段没有逐小时天气数据")
    winds, temps, humidity, visibility, rain = [], [], [], [], []
    for i, row in enumerate(hourly_data, 1):
        prefix = f"第 {i} 小时"
        winds.append(_number(row.get("wind_speed"), f"{prefix}风速", maximum=MAX_VALUES["平均风速"]))
        temps.append(_temperature(row.get("temperature"), f"{prefix}气温"))
        humidity.append(_number(row.get("humidity"), f"{prefix}湿度", 0, 100))
        visibility.append(_number(row.get("visibility"), f"{prefix}能见度", maximum=MAX_VALUES["能见度"]))
        rain.append(_number(row.get("precipitation"), f"{prefix}降雨量", maximum=MAX_VALUES["降雨量"]))
    return {"平均风速": sum(winds) / len(winds), "气温最低": min(temps), "气温最高": max(temps),
            "相对湿度": max(humidity), "能见度": min(visibility), "降雨量": max(rain)}


def _normalize_manual(weather_data: dict[str, Any]) -> dict[str, float]:
    required = ("平均风速", "气温", "相对湿度", "能见度", "降雨量")
    if not isinstance(weather_data, dict):
        raise AssessmentError("天气数据必须为字典")
    missing = [name for name in required if name not in weather_data]
    if missing:
        raise AssessmentError(f"天气数据缺少字段：{'、'.join(missing)}")
    temperature = _temperature(weather_data["气温"])
    return {"平均风速": _number(weather_data["平均风速"], "平均风速", maximum=MAX_VALUES["平均风速"]),
            "气温最低": temperature, "气温最高": temperature,
            "相对湿度": _number(weather_data["相对湿度"], "相对湿度", 0, 100),
            "能见度": _number(weather_data["能见度"], "能见度", maximum=MAX_VALUES["能见度"]),
            "降雨量": _number(weather_data["降雨量"], "降雨量", maximum=MAX_VALUES["降雨量"])}


def assess_weather_risk(weather_data: dict[str, Any], drone_model: str = "M350 RTK",
                        work_start: str | None = None, work_end: str | None = None) -> dict[str, Any]:
    if drone_model not in DRONE_MODELS:
        raise AssessmentError(f"无人机型号须为：{'、'.join(DRONE_MODELS)}")
    if not isinstance(weather_data, dict) or not weather_data:
        raise AssessmentError("天气数据不能为空，且必须为字典")
    if "hourly" in weather_data:
        if not work_start or not work_end:
            raise AssessmentError("逐小时数据必须提供作业开始和结束时间")
        selected = filter_work_period_weather(weather_data["hourly"], work_start, work_end)
        data = aggregate_hourly_weather(selected)
        period = {"start": work_start, "end": work_end, "semantics": "[start, end)"}
    else:
        if work_start is not None or work_end is not None:
            if not work_start or not work_end:
                raise AssessmentError("作业开始时间和结束时间必须同时提供")
            if _parse_hour(work_end, "作业结束时间") <= _parse_hour(work_start, "作业开始时间"):
                raise AssessmentError("作业结束时间必须晚于开始时间")
        data = _normalize_manual(weather_data)
        period = {"start": work_start, "end": work_end} if work_start else None

    checks = check_hard_no_fly(data, drone_model)
    reasons = [check for check in checks if check["triggered"]]
    result = {"status": "success", "drone_model": drone_model,
              "hard_no_fly_triggered": bool(reasons), "hard_no_fly_reasons": reasons,
              "hard_no_fly_checks": checks, "work_period": period, "data_complete": True,
              "disclaimer": DISCLAIMER}
    if reasons:
        return {**result, "assessment_performed": False, "metrics": [],
                "high_risk_metrics": [], "risk_score_total": None, "risk_score_max": RISK_MAX[drone_model],
                "comprehensive_risk_percent": None, "comprehensive_risk_level": None,
                "decision": "触发强制禁飞条件，建议暂停飞行作业。"}

    metrics = []
    names = ("平均风速", "能见度", "气温", "相对湿度") if drone_model == "M4T" else METRIC_ORDER
    metric_values = {"平均风速": data["平均风速"], "能见度": data["能见度"], "降雨量": data["降雨量"],
                     "气温": (data["气温最低"], data["气温最高"]), "相对湿度": data["相对湿度"]}
    for name in names:
        value = metric_values[name]
        likelihood = max(calculate_likelihood(name, v) for v in value) if isinstance(value, tuple) else calculate_likelihood(name, value)
        severity = calculate_severity(name)
        score = calculate_risk_score(likelihood, severity)
        metrics.append({"metric": name, "value": list(value) if isinstance(value, tuple) else value,
                        "unit": UNITS[name], "likelihood": likelihood, "severity": severity,
                        "risk_score": score, "risk_level": _risk_level(score), "hard_no_fly": False})
    aggregate = calculate_comprehensive_risk([m["risk_score"] for m in metrics], drone_model)
    return {**result, **aggregate, "assessment_performed": True, "metrics": metrics,
            "high_risk_metrics": [item for item in metrics if item["risk_level"] == "高风险"],
            "decision": DECISIONS[aggregate["comprehensive_risk_level"]]}


def generate_report(result: dict[str, Any]) -> str:
    lines = ["无人机气象风险评估报告", f"无人机型号：{result['drone_model']}", ""]
    if result["hard_no_fly_triggered"]:
        lines.append("触发强制禁飞的指标：")
        lines.extend(f"- {item['metric']}：{item['reason']}" for item in result["hard_no_fly_reasons"])
        lines.extend(["", f"建议：{result['decision']}", f"说明：{result['disclaimer']}"])
        return "\n".join(lines)
    lines.extend(["分项评估：",
             "| 指标 | 数值 | Likelihood | Severity | RiskScore | 风险等级 |",
             "|---|---:|---:|---:|---:|---|"])
    for item in result["metrics"]:
        value = item["value"]
        shown = f"{value[0]:g}～{value[1]:g}" if isinstance(value, list) else f"{value:g}"
        lines.append(f"| {item['metric']} | {shown} {item['unit']} | {item['likelihood']} | {item['severity']} | {item['risk_score']} | {item['risk_level']} |")
    lines.extend(["", "强制禁飞检查："])
    lines.extend(f"- {'触发' if item['triggered'] else '未触发'}：{item['metric']}；{item['reason']}" for item in result["hard_no_fly_checks"])
    lines.extend(["", f"综合风险：{result['risk_score_total']}/{result['risk_score_max']}，"
                  f"{result['comprehensive_risk_percent']:.2f}%（{result['comprehensive_risk_level']}）"])
    high_risks = "、".join(f"{item['metric']}（{item['risk_score']} 分）"
                          for item in result["high_risk_metrics"])
    lines.extend([f"高风险指标：{high_risks or '无'}", f"建议：{result['decision']}",
                  f"说明：{result['disclaimer']}"])
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="无人机气象风险评估（手动录入或读取 JSON）")
    parser.add_argument("--input", help="JSON 文件路径；终端中省略时可按提示录入")
    parser.add_argument("--model", choices=DRONE_MODELS)
    parser.add_argument("--start", help="作业开始时间 YYYY-MM-DDTHH:00")
    parser.add_argument("--end", help="作业结束时间 YYYY-MM-DDTHH:00")
    parser.add_argument("--format", choices=("json", "text"), default="text")
    args = parser.parse_args(argv)
    try:
        model = args.model or "M350 RTK"
        if args.input:
            with open(args.input, encoding="utf-8-sig") as input_file:
                data = json.load(input_file)
        elif sys.stdin.isatty():
            if args.model is None:
                model = input("无人机型号（M350 RTK / M4T / M400，默认 M350 RTK）：").strip().upper() or model
            data = {name: input(f"{name}（{UNITS[name]}）：").strip() for name in METRIC_ORDER}
        else:
            raw = sys.stdin.read().strip().lstrip("\ufeff")
            if not raw:
                raise AssessmentError("没有收到气象数据。请在终端按提示录入，或通过 --input 提供 JSON 文件。")
            data = json.loads(raw)
        result = assess_weather_risk(data, model, args.start, args.end)
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.format == "json" else generate_report(result))
        return 0
    except (AssessmentError, json.JSONDecodeError, UnicodeError, OSError, EOFError, KeyboardInterrupt) as exc:
        error = "输入已取消或未录入完整" if isinstance(exc, (EOFError, KeyboardInterrupt)) else str(exc)
        print(json.dumps({"status": "error", "error": error, "data_complete": False,
                          "decision": "数据不完整或无效，不能确认适宜飞行；请补充数据后重新评估。"}, ensure_ascii=False), file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
