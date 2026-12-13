"""独立无人机气象风险评估。支持手动录入及原项目 WeatherTool 逐小时预报。"""
from __future__ import annotations

import argparse
import json
import math
import re
import sys
from datetime import datetime, timedelta
from typing import Any

DRONE_MODELS = ("M350 RTK", "M4T", "M400")
METRICS = ("平均风速", "气温", "相对湿度", "能见度", "降雨量")
SEVERITIES = {"平均风速": 5, "能见度": 4, "降雨量": 3, "气温": 2, "相对湿度": 1}
UNITS = {"平均风速": "m/s", "气温": "℃", "相对湿度": "%", "能见度": "km", "降雨量": "mm/h"}
DECISIONS = {
    "低风险": "可以正常开展飞行作业，持续关注气象条件变化，做好常规安全监测。",
    "中风险": "谨慎开展飞行作业，加强气象监测与飞行过程管控，必要时调整飞行计划。",
    "高风险": "建议暂停飞行作业，暂缓任务执行，待气象条件改善并重新评估风险后再决定是否开展作业。",
}
DATA_WARNING = "气象数据不完整，无法完成可靠的气象风险评估，请补充有效数据后重新评估。"


class AssessmentError(ValueError):
    """输入、预报数据或作业时段不符合评估要求。"""


def _number(value: Any, name: str, minimum: float | None = None,
            maximum: float | None = None) -> float:
    if value is None or isinstance(value, bool):
        raise AssessmentError(f"{name}缺失或不是有效数值")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise AssessmentError(f"{name}缺失或不是有效数值") from None
    if not math.isfinite(number) or (minimum is not None and number < minimum) or (maximum is not None and number > maximum):
        raise AssessmentError(f"{name}超出有效范围")
    return number


def _parse_work_time(value: str, label: str) -> datetime:
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}T\d{2}:00", value):
        raise AssessmentError(f"{label}必须使用地点当地时间 YYYY-MM-DDTHH:00")
    try:
        return datetime.strptime(value, "%Y-%m-%dT%H:%M")
    except ValueError:
        raise AssessmentError(f"{label}不是有效日期时间") from None


def filter_work_period_weather(hourly_data: list[dict[str, Any]], work_start: str,
                               work_end: str) -> list[dict[str, Any]]:
    """按[开始,结束)筛选，并要求每个整点各有且只有一条预报。"""
    start, end = _parse_work_time(work_start, "作业开始时间"), _parse_work_time(work_end, "作业结束时间")
    if end <= start:
        raise AssessmentError("作业结束时间必须晚于开始时间")
    by_time: dict[datetime, dict[str, Any]] = {}
    for item in hourly_data:
        if not isinstance(item, dict):
            continue
        try:
            parsed = datetime.fromisoformat(str(item.get("time", "")).replace("Z", "+00:00"))
            # QWeather 返回时间含偏移时按该地点的墙上时间筛选。
            if parsed.tzinfo is not None:
                parsed = parsed.replace(tzinfo=None)
        except (TypeError, ValueError):
            continue
        if parsed.minute or parsed.second or parsed.microsecond:
            continue
        if start <= parsed < end:
            if parsed in by_time:
                raise AssessmentError(f"{parsed:%Y-%m-%dT%H:%M} 存在重复逐小时预报")
            by_time[parsed] = item
    result, cursor = [], start
    while cursor < end:
        if cursor not in by_time:
            raise AssessmentError(f"逐小时预报覆盖不完整，缺少 {cursor:%Y-%m-%dT%H:%M} 的数据")
        result.append(by_time[cursor])
        cursor += timedelta(hours=1)
    return result


def extract_weather_metrics(hourly_data: list[dict[str, Any]]) -> dict[str, float]:
    """读取原天气脚本的 time/temperature/humidity/windspeed/visibility/precip 字段。"""
    if not hourly_data:
        raise AssessmentError("作业时段没有逐小时天气数据")
    winds, temps, humidity, visibility, rain = [], [], [], [], []
    for i, row in enumerate(hourly_data, 1):
        if not isinstance(row, dict):
            raise AssessmentError(f"第{i}小时天气数据格式无效")
        # 原接口 windspeed 为 km/h；矩阵使用 m/s。降水以 mm/小时评估。
        winds.append(_number(row.get("windspeed"), f"第{i}小时风速", 0) / 3.6)
        temps.append(_number(row.get("temperature"), f"第{i}小时气温", -100, 100))
        humidity.append(_number(row.get("humidity"), f"第{i}小时湿度", 0, 100))
        visibility.append(_number(row.get("visibility"), f"第{i}小时能见度", 0))
        rain.append(_number(row.get("precip"), f"第{i}小时降雨量", 0))
    # 保守汇总约定：风速取时段均值；气温保留极值；湿度、雨量取最大；能见度取最小。
    return {"平均风速": sum(winds) / len(winds), "气温最低": min(temps), "气温最高": max(temps),
            "相对湿度": max(humidity), "能见度": min(visibility), "降雨量": max(rain)}


def calculate_likelihood(metric_name: str, value: Any) -> int:
    """五级 Likelihood。温度闭区间边界按用户矩阵的端点归属执行。"""
    if metric_name == "气温":
        n = _number(value, metric_name, -100, 100)
        if n < -20 or n > 50: return 5
        if -5 <= n <= 35: return 1
        if -10 <= n < -5 or 35 < n <= 40: return 2
        if -15 <= n < -10 or 40 < n <= 45: return 3
        if -18 <= n < -15 or 45 < n <= 48: return 4
        if -20 <= n < -18 or 48 < n <= 50: return 5
    elif metric_name == "平均风速":
        n = _number(value, metric_name, 0)
        if n < 6: return 1
        if n < 8: return 2
        if n < 10: return 3
        if n < 11: return 4
        if n < 12: return 5
        return 5  # 硬性禁飞仍保留量化结果，最终结论以禁飞检查为先。
    elif metric_name == "相对湿度":
        n = _number(value, metric_name, 0, 100)
        if n < 60: return 1
        if n < 70: return 2
        if n < 80: return 3
        if n < 90: return 4
        if n < 95: return 5
        return 5
    elif metric_name == "能见度":
        n = _number(value, metric_name, 0)
        if n < 5: return 5
        if n < 7: return 5
        if n < 9: return 4
        if n < 12: return 3
        if n < 15: return 2
        return 1
    elif metric_name == "降雨量":
        n = _number(value, metric_name, 0)
        if n == 0: return 1
        if n <= 0.1: return 2
        if n <= 0.5: return 3
        if n <= 1: return 4
        return 5
    else:
        raise AssessmentError(f"不支持的气象指标：{metric_name}")
    raise AssessmentError(f"{metric_name}超出风险矩阵范围")


def get_severity(metric_name: str) -> int:
    try:
        return SEVERITIES[metric_name]
    except KeyError:
        raise AssessmentError(f"不支持的气象指标：{metric_name}") from None


def calculate_risk_score(likelihood: int, severity: int) -> int:
    if likelihood not in range(1, 6) or severity not in range(1, 6):
        raise AssessmentError("Likelihood 和 Severity 必须是1到5的整数")
    return likelihood * severity


def get_risk_level(risk_score: int) -> str:
    if not isinstance(risk_score, int) or isinstance(risk_score, bool) or not 1 <= risk_score <= 25:
        raise AssessmentError("RiskScore 必须是1到25的整数")
    return "低风险" if risk_score <= 6 else "中风险" if risk_score <= 12 else "高风险"


def _hard_check(name: str, value: Any) -> dict[str, Any]:
    unit = UNITS[name]
    if name == "平均风速":
        n = _number(value, name, 0); triggered, threshold, reason = n >= 12, "≥ 12 m/s", f"{n:g} m/s ≥ 12 m/s"
    elif name == "气温":
        n = _number(value, name, -100, 100); triggered, threshold, reason = n < -20 or n > 50, "＜ -20℃ 或 ＞ 50℃", f"{n:g}℃ 超出[-20, 50]℃范围"
    elif name == "相对湿度":
        n = _number(value, name, 0, 100); triggered, threshold, reason = n >= 95, "≥ 95%", f"{n:g}% ≥ 95%"
    elif name == "能见度":
        n = _number(value, name, 0); triggered, threshold, reason = n < 5, "＜ 5 km", f"{n:g} km ＜ 5 km"
    else:
        n = _number(value, name, 0); triggered, threshold, reason = n > 0, "> 0 mm/h", f"{n:g} mm/h ＞ 0 mm/h"
    return {"triggered": triggered, "value": n, "unit": unit, "threshold": threshold,
            "reason": reason if triggered else f"{n:g} {unit}，未触发硬性禁飞条件"}


def check_hard_no_fly_conditions(metrics: dict[str, Any]) -> dict[str, dict[str, Any]]:
    checks = {}
    for name in METRICS:
        if name == "气温" and ("气温最低" in metrics or "气温最高" in metrics):
            low, high = _number(metrics.get("气温最低"), "气温最低", -100, 100), _number(metrics.get("气温最高"), "气温最高", -100, 100)
            if low > high: raise AssessmentError("气温最低值不能高于最高值")
            a, b = _hard_check(name, low), _hard_check(name, high)
            triggered = a["triggered"] or b["triggered"]
            checks[name] = {"triggered": triggered, "value": f"{low:g}～{high:g}", "unit": "℃", "threshold": a["threshold"],
                            "reason": "; ".join(x["reason"] for x in (a, b) if x["triggered"]) or f"{low:g}～{high:g}℃，未触发硬性禁飞条件"}
        else:
            checks[name] = _hard_check(name, metrics.get(name))
    return checks


def assess_weather_risk(weather_data: dict[str, Any], drone_model: str = "M350 RTK",
                        city: str = "手动输入", work_start: str | None = None,
                        work_end: str | None = None) -> dict[str, Any]:
    """逐项评分；输入逐小时格式时必须传入完整作业起止时间。"""
    if drone_model not in DRONE_MODELS: raise AssessmentError(f"无人机型号须为：{'、'.join(DRONE_MODELS)}")
    if not isinstance(weather_data, dict): raise AssessmentError("天气数据必须是字典")
    period = None
    if "hourly" in weather_data:
        if not work_start or not work_end: raise AssessmentError("使用逐小时数据必须提供作业开始和结束时间")
        selected = filter_work_period_weather(weather_data["hourly"], work_start, work_end)
        metrics = extract_weather_metrics(selected)
        period, source = {"start": work_start, "end": work_end}, weather_data.get("source", "和风天气")
    else:
        # 手动输入时必须输入五项；缺失值报错，不猜测安全值。
        metrics = {name: _number(weather_data.get(name), name, -100 if name == "气温" else 0,
                                 100 if name in ("气温", "相对湿度") else None) for name in METRICS}
        if work_start or work_end:
            if not work_start or not work_end: raise AssessmentError("作业开始时间和结束时间必须同时提供")
            _parse_work_time(work_start, "作业开始时间"); _parse_work_time(work_end, "作业结束时间")
            period = {"start": work_start, "end": work_end}
        source = weather_data.get("source", "用户手动输入")
    checks = check_hard_no_fly_conditions(metrics)
    score_values = {"平均风速": metrics["平均风速"], "相对湿度": metrics["相对湿度"], "能见度": metrics["能见度"], "降雨量": metrics["降雨量"]}
    temp_values = (metrics["气温最低"], metrics["气温最高"]) if "气温最低" in metrics else (metrics["气温"],)
    results = []
    for name in METRICS:
        likelihood = max(calculate_likelihood(name, v) for v in temp_values) if name == "气温" else calculate_likelihood(name, score_values[name])
        severity = get_severity(name); score = calculate_risk_score(likelihood, severity)
        value = (metrics["气温最低"], metrics["气温最高"]) if name == "气温" and "气温最低" in metrics else metrics[name]
        results.append({"metric": name, "value": value, "unit": UNITS[name], "likelihood": likelihood,
                        "severity": severity, "risk_score": score, "risk_level": get_risk_level(score),
                        "hard_no_fly": checks[name]["triggered"]})
    highest = max(results, key=lambda item: item["risk_score"])
    triggered = any(item["triggered"] for item in checks.values())
    decision = ("触发硬性禁飞条件，建议暂停飞行作业。" if triggered
                else DECISIONS[highest["risk_level"]])
    return {"drone_model": drone_model, "city": city, "work_period": period,
            "weather_source": source, "weather_data_time": datetime.now().astimezone().isoformat(timespec="seconds"),
            "metrics": results, "hard_no_fly_checks": checks, "hard_no_fly_triggered": triggered,
            "data_complete": True, "highest_single_metric_risk": highest["risk_level"], "decision": decision,
            "aggregation_note": "显示五项中的最高单项风险等级，不将 RiskScore 相加。",
            "disclaimer": "依据用户提供的风险矩阵和天气数据生成，不等于官方飞行许可，也不代表权威空域禁飞判定。"}


def fetch_weather_data(city: str, work_start: str, work_end: str) -> dict[str, Any]:
    """调用原项目 WeatherTool；本模块不直接请求天气 API。"""
    try:
        from src.tools.amap.weather import WeatherTool
        result = WeatherTool.get_weather_forecast(city, work_start, work_end)
    except Exception as exc:
        raise AssessmentError(f"天气数据获取失败：{exc}") from exc
    try:
        forecast = result["forecasts"][0]; hourly = forecast["hourly"]
    except (KeyError, IndexError, TypeError):
        raise AssessmentError("天气数据获取失败：返回数据格式无效或没有逐小时预报") from None
    if not isinstance(hourly, list) or not hourly:
        raise AssessmentError(f"天气数据获取失败：{forecast.get('hourly_error') or '没有逐小时预报'}")
    return {"hourly": hourly, "source": result.get("source", "和风天气"), "city": forecast.get("city", city)}


def generate_risk_report(result: dict[str, Any]) -> str:
    period = result.get("work_period")
    period_text = (f"{period['start']} 至 {period['end']}（地点当地时间，结束时刻不包含）" if period
                   else "未提供（人工输入的当前评估值，不代表未来时段预报）")
    lines = ["无人机气象风险评估报告", "基本信息：", f"- 无人机型号：{result['drone_model']}",
             f"- 查询地点：{result['city']}", f"- 作业时段：{period_text}",
             f"- 天气数据来源：{result['weather_source']}", f"- 评估时间：{result['weather_data_time']}", "",
             "气象指标风险评估表（RiskScore 分项列示，不相加）：",
             "| 气象指标 | 实际数值 | Likelihood | Severity | RiskScore | 风险等级 | 硬性禁飞 |",
             "|---|---:|---:|---:|---:|---|---|"]
    for item in result["metrics"]:
        v = item["value"]; shown = f"{v[0]:g}～{v[1]:g}" if isinstance(v, tuple) else f"{v:g}"
        lines.append(f"| {item['metric']} | {shown} {item['unit']} | {item['likelihood']} | {item['severity']} | {item['risk_score']} | {item['risk_level']} | {'是' if item['hard_no_fly'] else '否'} |")
    lines.append(""); lines.append("硬性禁飞检查：")
    for name, item in result["hard_no_fly_checks"].items():
        lines.append(f"- {'⛔' if item['triggered'] else '✅'} {name}：{item['value']} {item['unit']}；阈值 {item['threshold']}；{item['reason']}")
    lines.extend(["", f"最高单项风险：{result['highest_single_metric_risk']}（不是合并风险分数）",
                  f"决策建议：{result['decision']}", "", f"说明：{result['disclaimer']}"])
    return "\n".join(lines)


def _manual_input() -> dict[str, float]:
    print("请按提示输入作业时段汇总值；单位分别为 m/s、℃、%、km、mm/h。")
    prompts = {"平均风速": "作业时段平均风速（m/s）：", "气温": "气温（℃）：",
               "相对湿度": "相对湿度（%）：", "能见度": "能见度（km）：", "降雨量": "作业时段最高逐小时降雨量（mm/h）："}
    data = {}
    for name, prompt in prompts.items():
        data[name] = _number(input(prompt).strip(), name, -100 if name == "气温" else 0,
                             100 if name in ("气温", "相对湿度") else None)
    return data


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="无人机气象风险评估：手动录入或使用项目天气预报")
    parser.add_argument("--city", help="地点；提供此项将调用项目 WeatherTool")
    parser.add_argument("--drone-model", choices=DRONE_MODELS, default="M350 RTK")
    parser.add_argument("--work-start", help="地点当地时间 YYYY-MM-DDTHH:00")
    parser.add_argument("--work-end", help="地点当地时间 YYYY-MM-DDTHH:00")
    parser.add_argument("--format", choices=("text", "json"), default="text")
    args = parser.parse_args(argv)
    try:
        if args.city:
            if not args.work_start or not args.work_end: raise AssessmentError("天气预报模式需要同时提供作业起止时间")
            data = fetch_weather_data(args.city, args.work_start, args.work_end)
            result = assess_weather_risk(data, args.drone_model, data["city"], args.work_start, args.work_end)
        else:
            result = assess_weather_risk(_manual_input(), args.drone_model, "手动输入", args.work_start, args.work_end)
        print(json.dumps(result, ensure_ascii=False, indent=2) if args.format == "json" else generate_risk_report(result))
        return 0
    except (AssessmentError, EOFError, KeyboardInterrupt) as exc:
        error = "输入已取消" if isinstance(exc, KeyboardInterrupt) else str(exc)
        payload = {"error": error, "data_complete": False, "decision": DATA_WARNING}
        print(json.dumps(payload, ensure_ascii=False, indent=2) if args.format == "json" else f"错误：{error}\n{DATA_WARNING}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
