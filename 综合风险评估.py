"""Standalone drone comprehensive risk assessment (standard-library only).

Run ``python comprehensive_risk.py input.json`` or add ``--format json``.
The scoring rules are an internal reference model, not flight authorization.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
import unittest
from decimal import Decimal, ROUND_HALF_UP
from pathlib import Path
from typing import Any


DRONE_MODELS = ("M350 RTK", "M400", "M4T")
WEIGHTS = {"weather": 0.30, "energy": 0.30, "payload": 0.20, "task_adaptation": 0.20}
SEVERITY = {"wind_speed": 5, "visibility": 4, "rainfall": 3, "temperature": 2, "humidity": 1}
WEATHER_LABELS = {
    "wind_speed": "平均风速", "temperature": "气温", "humidity": "相对湿度",
    "visibility": "能见度", "rainfall": "降雨量",
}
WEATHER_UNITS = {
    "wind_speed": "m/s", "temperature": "℃", "humidity": "%",
    "visibility": "km", "rainfall": "mm/h",
}
REQUIRED_WEATHER = tuple(WEATHER_LABELS)
DISCLAIMER = "本结果依据本脚本内置标准计算，不是飞行许可、空域审批或实际作业安全认证。"


class InputError(ValueError):
    """Input is malformed, missing, or outside the physical input domain."""


class UndefinedRule(ValueError):
    """The supplied value is outside a range defined by the supplied rules."""


def _number(value: Any, name: str, *, minimum: float | None = None,
            maximum: float | None = None) -> float:
    if value is None or isinstance(value, bool):
        raise InputError(f"{name}缺失或不是有效数字")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InputError(f"{name}必须是有效数字") from None
    if not math.isfinite(number):
        raise InputError(f"{name}必须是有限数字")
    if minimum is not None and number < minimum:
        raise InputError(f"{name}不能小于 {minimum:g}")
    if maximum is not None and number > maximum:
        raise InputError(f"{name}不能大于 {maximum:g}")
    return number


def _round_half_up(value: float | Decimal) -> int:
    return int(Decimal(str(value)).quantize(Decimal("1"), rounding=ROUND_HALF_UP))


def _risk_level(score: int | float | None) -> str:
    if score is None:
        return "无法评估"
    if score <= 3:
        return "低风险"
    if score <= 6:
        return "中风险"
    return "高风险"


def _single_risk_level(score: int | None) -> str:
    if score is None:
        return "未评分（超出评分区间）"
    if score <= 6:
        return "低风险"
    if score <= 12:
        return "中风险"
    return "高风险"


def _weather_likelihood(metric: str, value: float, model: str) -> tuple[int | None, str]:
    """Return likelihood and its matched interval, or None when not specified."""
    if metric == "wind_speed":
        ranges = ((0, 6, 1, "0≤x＜6"), (6, 8, 2, "6≤x＜8"),
                  (8, 10, 3, "8≤x＜10"), (10, 11, 4, "10≤x＜11"),
                  (11, 12, 5, "11≤x＜12"))
        for low, high, score, label in ranges:
            if low <= value < high:
                return score, label
        return None, "x≥12，达到强制禁飞阈值且无评分区间"
    if metric == "temperature":
        # Ordered as disjoint bands to preserve every closed/open endpoint.
        bands = ((-5, 35, True, True, 1, "-5≤x≤35"),
                 (-10, -5, True, False, 2, "-10≤x＜-5"),
                 (35, 40, False, True, 2, "35＜x≤40"),
                 (-15, -10, True, False, 3, "-15≤x＜-10"),
                 (40, 45, False, True, 3, "40＜x≤45"),
                 (-18, -15, True, False, 4, "-18≤x＜-15"),
                 (45, 48, False, True, 4, "45＜x≤48"),
                 (-20, -18, True, False, 5, "-20≤x＜-18"),
                 (48, 50, False, True, 5, "48＜x≤50"))
        for low, high, include_low, include_high, score, label in bands:
            lower_ok = value >= low if include_low else value > low
            upper_ok = value <= high if include_high else value < high
            if lower_ok and upper_ok:
                return score, label
        return None, "x＜-20 或 x＞50，达到强制禁飞阈值且无评分区间"
    if metric == "humidity":
        ranges = ((0, 60, 1, "0≤x＜60"), (60, 70, 2, "60≤x＜70"),
                  (70, 80, 3, "70≤x＜80"), (80, 90, 4, "80≤x＜90"),
                  (90, 95, 5, "90≤x＜95"))
        for low, high, score, label in ranges:
            if low <= value < high:
                return score, label
        return None, "x≥95，达到强制禁飞阈值且无评分区间"
    if metric == "visibility":
        ranges = ((15, math.inf, 1, "x≥15"), (12, 15, 2, "12≤x＜15"),
                  (9, 12, 3, "9≤x＜12"), (7, 9, 4, "7≤x＜9"),
                  (5, 7, 5, "5≤x＜7"))
        for low, high, score, label in ranges:
            if low <= value < high:
                return score, label
        return None, "x＜5，达到强制禁飞阈值且无评分区间"
    if metric == "rainfall":
        if model == "M4T":
            if value == 0:
                return 1, "x=0（M4T降雨不计入综合值）"
            return None, "x＞0，M4T强制禁飞；降雨不参与综合风险值"
        ranges = ((0, 4, 1, "0≤x＜4"), (4, 8, 2, "4≤x＜8"),
                  (8, 12, 3, "8≤x＜12"), (12, 14, 4, "12≤x＜14"),
                  (14, 16, 5, "14≤x≤16"))
        for low, high, score, label in ranges:
            if low <= value < high or (high == 16 and value == 16):
                return score, label
        return None, "x＞16，超出评分区间且达到强制禁飞阈值"
    raise ValueError(f"不支持的气象指标：{metric}")


def _weather_no_fly(metric: str, value: float, model: str) -> str | None:
    label, unit = WEATHER_LABELS[metric], WEATHER_UNITS[metric]
    if metric == "wind_speed" and value >= 12:
        return f"{label} {value:g}{unit} ≥ 12{unit}"
    if metric == "temperature" and (value < -20 or value > 50):
        return f"{label} {value:g}{unit} 超出[-20, 50]℃"
    if metric == "humidity" and value >= 95:
        return f"{label} {value:g}{unit} ≥ 95%"
    if metric == "visibility" and value < 5:
        return f"{label} {value:g}{unit} ＜ 5{unit}"
    rain_limit = 0 if model == "M4T" else 16
    if metric == "rainfall" and value > rain_limit:
        limit_text = ">0" if model == "M4T" else ">16"
        return f"{label} {value:g}{unit} {limit_text}{unit}（{model}标准）"
    return None


def _partial_weather_no_fly(model: str, weather: dict[str, Any]) -> list[str]:
    """Keep confirmed no-fly triggers even if a different weather field is bad/missing."""
    bounds = {"wind_speed": (0, None), "temperature": (None, None),
              "humidity": (0, 100), "visibility": (0, None), "rainfall": (0, None)}
    reasons = []
    for key in REQUIRED_WEATHER:
        if key not in weather:
            continue
        low, high = bounds[key]
        try:
            value = _number(weather[key], f"weather.{key}", minimum=low, maximum=high)
        except InputError:
            continue
        reason = _weather_no_fly(key, value, model)
        if reason:
            reasons.append(reason)
    return reasons


def _normalize_weather(index: float) -> int:
    x = Decimal(str(index))
    if x < 0 or x > 100:
        raise UndefinedRule("气象综合风险指数必须在0%到100%之间")
    if x <= 33:
        raw = Decimal(1) + Decimal(2) * x / Decimal(33)
    elif x <= 66:
        raw = Decimal(4) + Decimal(2) * (x - Decimal(33)) / Decimal(33)
    else:
        raw = Decimal(7) + Decimal(3) * (x - Decimal(66)) / Decimal(34)
    return _round_half_up(raw)


def _weather_assessment(model: str, weather: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    bounds = {"wind_speed": (0, None), "temperature": (None, None),
              "humidity": (0, 100), "visibility": (0, None), "rainfall": (0, None)}
    values: dict[str, float] = {}
    for key in REQUIRED_WEATHER:
        low, high = bounds[key]
        values[key] = _number(weather.get(key), f"weather.{key}", minimum=low, maximum=high)

    reasons = [reason for key, value in values.items()
               if (reason := _weather_no_fly(key, value, model)) is not None]
    items, included_scores = [], []
    score_complete = True
    for key in REQUIRED_WEATHER:
        value = values[key]
        likelihood, interval = _weather_likelihood(key, value, model)
        severity = SEVERITY[key]
        score = likelihood * severity if likelihood is not None else None
        included = not (model == "M4T" and key == "rainfall")
        if included:
            if score is None:
                score_complete = False
            else:
                included_scores.append(score)
        items.append({
            "metric": key, "label": WEATHER_LABELS[key], "value": value,
            "unit": WEATHER_UNITS[key], "likelihood": likelihood,
            "severity": severity, "risk_score": score,
            "risk_level": _single_risk_level(score), "matched_interval": interval,
            "forced_no_fly": _weather_no_fly(key, value, model) is not None,
            "included_in_total": included,
        })
    max_total = 60 if model == "M4T" else 75
    score_sum = sum(included_scores) if score_complete else None
    index = score_sum / max_total * 100 if score_sum is not None else None
    level = ("低风险" if index is not None and index <= 33 else
             "中风险" if index is not None and index <= 66 else
             "高风险" if index is not None else "无法评估（存在未定义评分区间）")
    return ({
        "drone_model": model,
        "evaluation_standard": "标准二" if model == "M4T" else "标准一",
        "metrics": items, "risk_score_sum": score_sum,
        "maximum_risk_score": max_total, "risk_index_percent": index,
        "risk_level": level,
        "standardized_risk_score": _normalize_weather(index) if index is not None else None,
        "risk_index_complete": score_complete,
    }, reasons)


# 航线选择由独立的“航线选择.py”模块完成。
# 本综合风险脚本不导入能耗模块、不计算航线，也不自行选择 R1/R3；
# 它只接收 route_selection 模块的完整返回对象，并适配其原始能耗评估结果。

def _adapt_route_selection_result(route_selection: dict[str, Any]) -> dict[str, Any]:
    """适配独立航线选择模块结果，不重复执行能耗评估或航线选择。"""
    if not isinstance(route_selection, dict):
        raise InputError("缺少 route_selection 对象；请先运行独立航线选择模块")
    original = route_selection.get("original_energy_result")
    if not isinstance(original, dict):
        raise InputError("route_selection.original_energy_result 缺失或格式无效")
    inputs = original.get("inputs")
    if not isinstance(inputs, dict):
        raise InputError("航线选择结果缺少原始能耗输入信息")
    for key in ("scenario", "battery_percent", "drone_model"):
        if key not in inputs:
            raise InputError(f"航线选择结果缺少原始能耗字段：{key}")
    selected_route = route_selection.get("selected_route")
    if selected_route not in ("R1", "R3", "禁止航行"):
        raise InputError("route_selection.selected_route 必须为 R1、R3 或禁止航行")
    if not isinstance(route_selection.get("flight_allowed"), bool):
        raise InputError("route_selection.flight_allowed 必须为布尔值")
    if route_selection["flight_allowed"] and selected_route != original.get("recommended_route"):
        raise InputError("航线选择模块的 selected_route 与能耗原始结果的 recommended_route 不一致")
    if not route_selection["flight_allowed"] and selected_route != "禁止航行":
        raise InputError("航线选择模块判定不可执行时，selected_route 必须为禁止航行")

    # 选中路线的能耗占用率以能耗原始结果中的推荐路线为准。
    # “禁止航行”是执行结论，不会抹掉此前实际评估过的 R1/R3 数据。
    evaluated_route = original.get("recommended_route")
    assessment_key = {"R1": "r1_assessment", "R3": "r3_assessment"}.get(evaluated_route)
    selected_assessment = original.get(assessment_key) if assessment_key else None
    occupancy = selected_assessment.get("risk_percent") if isinstance(selected_assessment, dict) else None
    risk_level = selected_assessment.get("risk_level") if isinstance(selected_assessment, dict) else "无法评估"
    battery = _number(inputs.get("battery_percent"), "route_selection.original_energy_result.inputs.battery_percent",
                      minimum=0, maximum=100)

    result = dict(original)
    result.update({
        "selected_route": selected_route,
        "recommended_route": selected_route,
        "evaluated_route": evaluated_route,
        "route_selection_risk_level": route_selection.get("risk_level"),
        "flight_suitability": route_selection.get("flight_suitability"),
        "flight_allowed": route_selection["flight_allowed"],
        "route_occupancy_percent": occupancy,
        "risk_level": risk_level,
        "standardized_risk_score": None,
        "rule_notes": [
            "最终航线结论由独立航线选择模块提供。",
            "综合风险模块仅读取该模块携带的原始能耗评估结果，不重新计算航线或选择 R1/R3。",
        ],
    })
    if battery <= 20:
        result["forced_no_fly_reason"] = "当前电池电量小于或等于20%"
    if occupancy is not None:
        try:
            result["standardized_risk_score"] = _normalize_energy(occupancy)
        except UndefinedRule as exc:
            result["rule_note"] = str(exc)
    return result

def _normalize_energy(occupancy: float) -> int:
    x = Decimal(str(occupancy))
    if x < 0:
        raise InputError("energy.route_occupancy不能为负数")
    if x <= 50:
        raw = Decimal(1) + Decimal(2) * x / Decimal(50)
    elif x <= 80:
        raw = Decimal(4) + Decimal(2) * (x - Decimal(50)) / Decimal(30)
    elif x < 100:
        raw = Decimal(7) + Decimal(3) * (x - Decimal(80)) / Decimal(20)
    else:
        raise UndefinedRule(f"航程占用比例 K={occupancy:g}%：K≥100%的标准未定义")
    return _round_half_up(raw)


def _normalize_payload(utilization: float) -> int:
    x = Decimal(str(utilization))
    if x < 0:
        raise InputError("payload.load_utilization不能为负数")
    if x <= 50:
        raw = Decimal(1) + Decimal(2) * x / Decimal(50)
    elif x <= 70:
        raw = Decimal(4) + Decimal(2) * (x - Decimal(50)) / Decimal(20)
    elif x <= 100:
        raw = Decimal(7) + Decimal(3) * (x - Decimal(70)) / Decimal(30)
    else:
        raise UndefinedRule(f"载荷利用率={utilization:g}%：超过100%的标准未定义")
    return _round_half_up(raw)


def _normalize_task_adaptation(score: int | float) -> int:
    x = Decimal(str(score))
    if x < 40:
        raise UndefinedRule(f"任务适配度={score}：低于40分的风险标准未定义")
    if x > 100:
        raise UndefinedRule(f"任务适配度={score}：高于100分的风险标准未定义")
    if x <= 69:
        raw = Decimal(10) - Decimal(3) * (x - Decimal(40)) / Decimal(29)
    elif 70 <= x <= 84:
        raw = Decimal(6) - Decimal(2) * (x - Decimal(70)) / Decimal(14)
    elif x >= 85:
        raw = Decimal(3) - Decimal(2) * (x - Decimal(85)) / Decimal(15)
    else:
        raise UndefinedRule(f"任务适配度={score}：69至70或84至85之间的标准未定义")
    return _round_half_up(raw)


def _base_result(input_data: Any, model: Any, status: str,
                 reasons: list[str]) -> dict[str, Any]:
    return {
        "input_data": input_data, "drone_model": model,
        "weather_assessment": None, "micro_weather_assessment": input_data.get("micro_weather") if isinstance(input_data, dict) else None,
        "energy_assessment": None, "route_selection": input_data.get("route_selection") if isinstance(input_data, dict) else None,
        "module_results": {},
        "comprehensive_risk": {
            "risk_score": None, "risk_level": "无法评估",
            "final_status": "评估不完整", "risk_nature": "数据不足或规则未定义",
            "weighted_contributions": {},
        },
        "forced_no_fly": False, "forced_no_fly_reasons": [],
        "assessment_status": status,
        "evaluation_standard": {
            "weather": "标准二" if model == "M4T" else
                       "标准一" if model in DRONE_MODELS else None,
            "module_weights": WEIGHTS.copy(),
        },
        "reasons": reasons, "disclaimer": DISCLAIMER,
    }


def evaluate_risk(input_data: Any) -> dict[str, Any]:
    """Evaluate input and return a single object for both report and JSON output."""
    if not isinstance(input_data, dict):
        return _base_result(input_data, None, "评估不完整", ["输入根节点必须是 JSON 对象"])
    model = input_data.get("drone_model")
    if model not in DRONE_MODELS:
        return _base_result(input_data, model, "评估不完整", [
            "drone_model必须为 M350 RTK、M400 或 M4T",
        ])
    for section in ("weather", "payload", "task_adaptation"):
        if not isinstance(input_data.get(section), dict):
            return _base_result(input_data, model, "评估不完整", [f"缺少对象字段：{section}"])
    weather = input_data["weather"]
    missing = [f"weather.{key}" for key in REQUIRED_WEATHER if key not in weather]
    if not isinstance(input_data.get("route_selection"), dict):
        missing.append("route_selection（航线选择模块完整返回结果）")
    for section, field in (("payload", "load_utilization"), ("task_adaptation", "score")):
        if field not in input_data[section]:
            missing.append(f"{section}.{field}")
    if missing:
        partial_forced = _partial_weather_no_fly(model, weather)
        result = _base_result(input_data, model, "评估不完整", ["缺少必需数据：" + "、".join(missing)])
        result["forced_no_fly_reasons"] = partial_forced
        result["forced_no_fly"] = bool(partial_forced)
        if partial_forced:
            result["assessment_status"] = "强制禁飞（气象数据不完整）"
            result["comprehensive_risk"].update({
                "risk_level": "高风险", "final_status": "强制禁止飞行", "risk_nature": "强制禁飞",
            })
        return result

    weather_result = None
    energy_result = None
    no_fly_reasons: list[str] = []
    try:
        weather_result, no_fly_reasons = _weather_assessment(model, weather)
        energy_result = _adapt_route_selection_result(input_data["route_selection"])
        load_utilization = _number(input_data["payload"]["load_utilization"],
                                   "payload.load_utilization", minimum=0)
        raw_task_score = _number(input_data["task_adaptation"]["score"],
                                 "task_adaptation.score")
    except InputError as exc:
        result = _base_result(input_data, model, "评估不完整", [str(exc)])
        no_fly_reasons = no_fly_reasons or _partial_weather_no_fly(model, weather)
        result["weather_assessment"] = weather_result
        result["energy_assessment"] = energy_result
        result["forced_no_fly_reasons"] = no_fly_reasons
        result["forced_no_fly"] = bool(no_fly_reasons)
        if no_fly_reasons:
            result["assessment_status"] = "强制禁飞（其他数据不完整）"
            result["comprehensive_risk"].update({
                "risk_level": "高风险", "final_status": "强制禁止飞行", "risk_nature": "强制禁飞",
            })
        return result

    modules: dict[str, dict[str, Any]] = {}
    undefined: list[str] = []
    if energy_result.get("forced_no_fly_reason"):
        no_fly_reasons.append(energy_result["forced_no_fly_reason"])
    if energy_result["standardized_risk_score"] is None:
        undefined.append(energy_result.get("rule_note", energy_result["message"]))
        modules["energy"] = {
            "raw_value": energy_result["route_occupancy_percent"], "unit": "%",
            "standardized_risk_score": None, "risk_level": energy_result["risk_level"],
            "weight": WEIGHTS["energy"], "weighted_contribution": None,
            "rule_note": energy_result.get("rule_note", energy_result["message"]),
        }
    else:
        modules["energy"] = {
            "raw_value": energy_result["route_occupancy_percent"], "unit": "%",
            "standardized_risk_score": energy_result["standardized_risk_score"],
            "risk_level": _risk_level(energy_result["standardized_risk_score"]),
            "weight": WEIGHTS["energy"], "weighted_contribution": None,
        }
    for name, value, normalizer, unit in (
        ("payload", load_utilization, _normalize_payload, "%"),
        ("task_adaptation", raw_task_score, _normalize_task_adaptation, "分"),
    ):
        try:
            normalized = normalizer(value)
            modules[name] = {"raw_value": value, "unit": unit,
                             "standardized_risk_score": normalized,
                             "risk_level": _risk_level(normalized), "weight": WEIGHTS[name],
                             "weighted_contribution": None}
        except UndefinedRule as exc:
            undefined.append(str(exc))
            modules[name] = {"raw_value": value, "unit": unit,
                             "standardized_risk_score": None,
                             "risk_level": "规则未定义", "weight": WEIGHTS[name],
                             "weighted_contribution": None, "rule_note": str(exc)}
    weather_score = weather_result["standardized_risk_score"]
    if weather_score is None:
        undefined.append("气象评分区间未覆盖全部参与综合计算的指标")
    modules["weather"] = {
        "raw_value": weather_result["risk_index_percent"], "unit": "%",
        "standardized_risk_score": weather_score,
        "risk_level": _risk_level(weather_score), "weight": WEIGHTS["weather"],
        "weighted_contribution": None,
    }

    forced = bool(no_fly_reasons)
    scores_complete = not undefined and all(
        item["standardized_risk_score"] is not None for item in modules.values()
    )
    contributions: dict[str, float] = {}
    total: float | None = None
    if scores_complete:
        for name, item in modules.items():
            contribution = item["standardized_risk_score"] * item["weight"]
            item["weighted_contribution"] = contribution
            contributions[name] = contribution
        total = sum(contributions.values())

    result = _base_result(input_data, model, "评估完成", [])
    result["weather_assessment"] = weather_result
    result["energy_assessment"] = energy_result
    result["module_results"] = modules
    result["forced_no_fly"] = forced
    result["forced_no_fly_reasons"] = no_fly_reasons
    if forced:
        risk_level, final_status, risk_nature = "高风险", "强制禁止飞行", "强制禁飞"
        result["assessment_status"] = "强制禁飞"
    elif not scores_complete:
        risk_level, final_status, risk_nature = "无法评估", "评估不完整：存在未定义规则", "规则未定义"
        result["assessment_status"] = "规则未定义"
        result["reasons"] = undefined
    else:
        risk_level = _risk_level(total)
        if energy_result["prohibited"]:
            final_status = "不建议飞行"
            risk_nature = "能耗航程限制"
        else:
            final_status = "不建议飞行" if risk_level == "高风险" else "风险评估完成"
            risk_nature = "普通风险"
    result["comprehensive_risk"] = {
        "risk_score": total, "risk_level": risk_level,
        "final_status": final_status, "risk_nature": risk_nature,
        "weighted_contributions": contributions,
    }
    return result



def _prompt_number(prompt: str) -> float:
    """Prompt until a finite numeric value is entered; never invent a default."""
    while True:
        raw = input(prompt).strip()
        if not raw:
            print("输入不能为空，请重新输入。")
            continue
        try:
            value = float(raw)
        except ValueError:
            print("请输入有效数字。")
            continue
        if not math.isfinite(value):
            print("请输入有限数字，不能使用 NaN 或无穷大。")
            continue
        return value


def _prompt_choice(prompt: str, choices: tuple[str, ...]) -> str:
    while True:
        value = input(prompt).strip()
        if value in choices:
            return value
        print("输入无效，可选：" + "、".join(choices))


def collect_input_interactively() -> dict[str, Any]:
    """Collect one complete assessment input from the terminal."""
    print("无人机综合风险评估——交互式数据录入")
    print("支持机型：M350 RTK、M4T、M400")
    while True:
        model = input("1. 无人机型号：").strip()
        if model in DRONE_MODELS:
            break
        print("机型无效，请输入 M350 RTK、M4T 或 M400。")
    return {
        "drone_model": model,
        "weather": {
            "wind_speed": _prompt_number("2. 平均风速（m/s）："),
            "temperature": _prompt_number("3. 气温（℃）："),
            "humidity": _prompt_number("4. 相对湿度（%）："),
            "visibility": _prompt_number("5. 能见度（km）："),
            "rainfall": _prompt_number("6. 降雨量（mm/h）："),
        },
        "energy": {
            "scenario": _prompt_choice("7. 应用场景（测绘/农业植保/光伏巡检）：",
                                       ("测绘", "农业植保", "光伏巡检")),
            "battery_percent": _prompt_number("8. 当前电池电量（0-100%）："),
        },
        "payload": {"load_utilization": _prompt_number("9. 负载利用率（%）：")},
        "task_adaptation": {"score": _prompt_number("10. 任务适配度（分）：")},
    }


def _write_json(data: Any, path: Path) -> Path:
    """Write strict, readable UTF-8 JSON and return its absolute path."""
    path = path.resolve()
    path.write_text(
        json.dumps(data, ensure_ascii=False, indent=4, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return path


def save_input_json(input_data: dict[str, Any], path: str | Path = "input.json",
                    *, confirm_overwrite: bool = True) -> Path | None:
    """Save collected input, asking before replacing an existing file."""
    target = Path(path)
    if target.exists() and confirm_overwrite:
        print(f"输入文件已存在，即将覆盖：{target.resolve()}")
        answer = input("确认覆盖吗？[y/N]：").strip().lower()
        if answer not in ("y", "yes", "是"):
            print("已取消覆盖 input.json，评估未执行。")
            return None
    saved = _write_json(input_data, target)
    print(f"输入 JSON 保存成功：{saved}")
    return saved


def save_result_json(result: dict[str, Any], path: str | Path = "result.json") -> Path:
    """Save the complete machine-readable assessment result."""
    saved = _write_json(result, Path(path))
    print(f"结果 JSON 保存成功：{saved}", file=sys.stderr)
    return saved


def _print_outputs(result: dict[str, Any]) -> None:
    """只输出结构化 JSON；最终自然语言报告交给独立文字规范脚本。"""
    print(json.dumps(result, ensure_ascii=False, indent=4, allow_nan=False))


def _test_input(model: str = "M350 RTK", **overrides: Any) -> dict[str, Any]:
    data = {
        "drone_model": model,
        "weather": {"wind_speed": 5, "temperature": 20, "humidity": 50,
                    "visibility": 20, "rainfall": 0},
        "energy": {"scenario": "测绘", "battery_percent": 90},
        "payload": {"load_utilization": 30},
        "task_adaptation": {"score": 90},
    }
    for section, values in overrides.items():
        if section in data:
            data[section].update(values)
    # 测试夹具调用独立航线选择模块，模拟真实上游工作流传入的结果。
    import importlib.util
    base = Path(__file__).with_name("能耗风险评估(2).py")
    energy_spec = importlib.util.spec_from_file_location("能耗风险评估", base)
    energy_module = importlib.util.module_from_spec(energy_spec)
    sys.modules["能耗风险评估"] = energy_module
    energy_spec.loader.exec_module(energy_module)
    route_path = Path(__file__).with_name("航线选择.py")
    route_spec = importlib.util.spec_from_file_location("drone_route_selection", route_path)
    route_module = importlib.util.module_from_spec(route_spec)
    route_spec.loader.exec_module(route_module)
    data["route_selection"] = route_module.select_route(
        model, data["energy"]["scenario"], data["energy"]["battery_percent"]
    )
    return data


class RiskAssessmentTests(unittest.TestCase):
    def test_all_models_and_weather_standards(self) -> None:
        for model in DRONE_MODELS:
            with self.subTest(model=model):
                result = evaluate_risk(_test_input(model))
                self.assertEqual(result["assessment_status"], "评估完成")
                self.assertEqual(result["weather_assessment"]["evaluation_standard"],
                                 "标准二" if model == "M4T" else "标准一")

    def test_m4t_rain_is_recorded_but_excluded_from_sum(self) -> None:
        result = evaluate_risk(_test_input("M4T"))
        rain = result["weather_assessment"]["metrics"][-1]
        self.assertEqual(rain["likelihood"], 1)
        self.assertFalse(rain["included_in_total"])
        expected = sum(item["risk_score"] for item in result["weather_assessment"]["metrics"][:-1])
        self.assertEqual(result["weather_assessment"]["risk_score_sum"], expected)

    def test_m4t_rain_over_zero_forces_no_fly(self) -> None:
        result = evaluate_risk(_test_input("M4T", weather={"rainfall": 0.01}))
        self.assertTrue(result["forced_no_fly"])
        self.assertEqual(result["comprehensive_risk"]["final_status"], "强制禁止飞行")

    def test_standard_rain_limit(self) -> None:
        for model in ("M350 RTK", "M400"):
            self.assertFalse(evaluate_risk(_test_input(model, weather={"rainfall": 16}))[
                "forced_no_fly"])
            self.assertTrue(evaluate_risk(_test_input(model, weather={"rainfall": 16.01}))[
                "forced_no_fly"])

    def test_wind_12_forces_no_fly(self) -> None:
        self.assertTrue(evaluate_risk(_test_input(weather={"wind_speed": 12}))["forced_no_fly"])

    def test_humidity_95_forces_no_fly(self) -> None:
        self.assertTrue(evaluate_risk(_test_input(weather={"humidity": 95}))["forced_no_fly"])

    def test_visibility_5_not_forced(self) -> None:
        result = evaluate_risk(_test_input(weather={"visibility": 5}))
        self.assertFalse(result["forced_no_fly"])
        self.assertEqual(result["weather_assessment"]["metrics"][3]["likelihood"], 5)

    def test_temperature_boundaries(self) -> None:
        for value in (-20, 50):
            self.assertFalse(evaluate_risk(_test_input(weather={"temperature": value}))[
                "forced_no_fly"])
        for value in (-20.01, 50.01):
            self.assertTrue(evaluate_risk(_test_input(weather={"temperature": value}))[
                "forced_no_fly"])

    def test_regular_high_risk_is_not_forced(self) -> None:
        result = evaluate_risk(_test_input(
            weather={"wind_speed": 11.5, "humidity": 94, "visibility": 5},
            energy={"scenario": "测绘", "battery_percent": 23}, payload={"load_utilization": 99},
            task_adaptation={"score": 40}))
        self.assertFalse(result["forced_no_fly"])
        self.assertEqual(result["comprehensive_risk"]["risk_level"], "高风险")
        self.assertEqual(result["comprehensive_risk"]["final_status"], "不建议飞行")
        self.assertEqual(result["comprehensive_risk"]["risk_nature"], "普通风险")

    def test_forced_no_fly_cannot_be_offset(self) -> None:
        result = evaluate_risk(_test_input(
            weather={"wind_speed": 12}, energy={"scenario": "测绘", "battery_percent": 90},
            payload={"load_utilization": 1}, task_adaptation={"score": 100}))
        self.assertTrue(result["forced_no_fly"])
        self.assertEqual(result["comprehensive_risk"]["risk_level"], "高风险")
        self.assertEqual(result["comprehensive_risk"]["final_status"], "强制禁止飞行")

    def test_missing_weather_is_incomplete(self) -> None:
        data = _test_input()
        del data["weather"]["wind_speed"]
        result = evaluate_risk(data)
        self.assertEqual(result["assessment_status"], "评估不完整")
        self.assertEqual(result["comprehensive_risk"]["risk_level"], "无法评估")

    def test_detected_forced_limit_survives_other_missing_weather(self) -> None:
        data = _test_input(weather={"wind_speed": 12})
        del data["weather"]["temperature"]
        result = evaluate_risk(data)
        self.assertTrue(result["forced_no_fly"])
        self.assertIn("强制禁止飞行", result["comprehensive_risk"]["final_status"])

    def test_undefined_energy_payload_and_task_rules(self) -> None:
        cases = (("payload", {"load_utilization": 100.01}),
                 ("task_adaptation", {"score": 39}))
        for section, override in cases:
            with self.subTest(section=section):
                result = evaluate_risk(_test_input(**{section: override}))
                self.assertEqual(result["assessment_status"], "规则未定义")
                self.assertIsNone(result["comprehensive_risk"]["risk_score"])
                self.assertIsNone(result["module_results"][section]["standardized_risk_score"])

    def test_energy_route_data_and_r1_selected(self) -> None:
        result = evaluate_risk(_test_input(energy={"scenario": "测绘", "battery_percent": 90}))
        energy = result["energy_assessment"]
        self.assertEqual(energy["selected_route"], "R1")
        self.assertEqual(energy["inputs"]["battery_percent"], 90)
        self.assertIsNotNone(energy["route_occupancy_percent"])
        self.assertEqual(result["module_results"]["energy"]["raw_value"],
                         energy["route_occupancy_percent"])

    def test_energy_switches_to_r3_when_r1_over_80_percent(self) -> None:
        # Low battery causes R1 to exceed 80%; R3 is evaluated and retained in JSON.
        result = evaluate_risk(_test_input(energy={"scenario": "测绘", "battery_percent": 21}))
        energy = result["energy_assessment"]
        self.assertTrue(energy["r3_triggered"])
        self.assertEqual(energy["evaluated_route"], "R3")
        self.assertIsNotNone(energy["r1_assessment"])
        self.assertIsNotNone(energy["r3_assessment"])

    def test_energy_prohibited_route_overrides_low_overall_risk_status(self) -> None:
        result = evaluate_risk(_test_input(
            energy={"scenario": "测绘", "battery_percent": 21.4},
            weather={"wind_speed": 5, "temperature": 20, "humidity": 50,
                     "visibility": 20, "rainfall": 0},
            payload={"load_utilization": 10}, task_adaptation={"score": 95}))
        # With this battery, R1 triggers R3; R3 itself is >80% and is prohibited.
        self.assertTrue(result["energy_assessment"]["prohibited"])
        self.assertEqual(result["comprehensive_risk"]["final_status"], "不建议飞行")
        self.assertEqual(result["comprehensive_risk"]["risk_nature"], "能耗航程限制")

    def test_energy_battery_at_or_below_reserve_forces_no_fly(self) -> None:
        result = evaluate_risk(_test_input(energy={"scenario": "测绘", "battery_percent": 20}))
        self.assertTrue(result["forced_no_fly"])
        self.assertIn("电池电量", "；".join(result["forced_no_fly_reasons"]))
        self.assertIsNone(result["energy_assessment"]["route_occupancy_percent"])

    def test_missing_route_selection_is_incomplete(self) -> None:
        data = _test_input()
        data.pop("route_selection")
        result = evaluate_risk(data)
        self.assertEqual(result["assessment_status"], "评估不完整")
        self.assertIn("route_selection", "；".join(result["reasons"]))

    def test_weighted_contributions_equal_total(self) -> None:
        result = evaluate_risk(_test_input())
        contributions = result["comprehensive_risk"]["weighted_contributions"]
        self.assertEqual(sum(contributions.values()), result["comprehensive_risk"]["risk_score"])

    def test_round_half_up(self) -> None:
        self.assertEqual(_round_half_up(Decimal("2.5")), 3)

    def test_json_output_contains_structured_assessment(self) -> None:
        result = evaluate_risk(_test_input())
        encoded = json.dumps(result, ensure_ascii=False, allow_nan=False)
        self.assertIn('"weather_assessment"', encoded)
        self.assertIn('"route_selection"', encoded)
        self.assertIn('"energy_assessment"', encoded)

    def test_fractional_task_score_gap_is_undefined(self) -> None:
        result = evaluate_risk(_test_input(task_adaptation={"score": 69.5}))
        self.assertEqual(result["assessment_status"], "规则未定义")

    def test_json_save_round_trip_and_chinese(self) -> None:
        result = evaluate_risk(_test_input())
        with tempfile.TemporaryDirectory() as directory:
            path = save_result_json(result, Path(directory) / "result.json")
            content = path.read_text(encoding="utf-8")
            loaded = json.loads(content)
        self.assertEqual(loaded, result)
        self.assertIn("评估完成", content)
        self.assertNotIn("\\u8bc4", content)

    def test_input_json_save_round_trip(self) -> None:
        input_data = _test_input("M4T")
        with tempfile.TemporaryDirectory() as directory:
            path = save_input_json(input_data, Path(directory) / "input.json",
                                   confirm_overwrite=False)
            self.assertIsNotNone(path)
            loaded = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(loaded, input_data)


def run_self_tests(verbosity: int = 2) -> unittest.result.TestResult:
    """Run all embedded tests without network, model, or project dependencies."""
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(RiskAssessmentTests)
    return unittest.TextTestRunner(verbosity=verbosity).run(suite)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="无人机综合风险评估（接收独立航线选择模块结果）")
    parser.add_argument("input_file", nargs="?", help="输入 JSON 文件路径（必须包含 route_selection 模块的完整返回对象）")
    parser.add_argument("--output", help="结构化结果 JSON 保存路径；默认保存到输入文件同目录的 result.json")
    parser.add_argument("--self-test", action="store_true", help="运行内置 unittest")
    args = parser.parse_args(argv)
    if args.self_test:
        test_result = run_self_tests()
        return 0 if test_result.wasSuccessful() else 1

    def reject_json_constant(token: str) -> None:
        raise ValueError(f"无效 JSON 数值：{token}")

    try:
        if args.input_file:
            input_data = json.loads(
                Path(args.input_file).read_text(encoding="utf-8"),
                parse_constant=reject_json_constant,
            )
        else:
            parser.error("请提供输入 JSON 文件；其中必须包含独立航线选择模块的 route_selection 返回结果。")
    except (OSError, ValueError, EOFError) as exc:
        print(json.dumps({"assessment_status": "评估不完整", "error": str(exc)},
                         ensure_ascii=False, indent=2), file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n操作已取消。", file=sys.stderr)
        return 130
    result = evaluate_risk(input_data)
    _print_outputs(result)
    try:
        output_path = args.output or str(Path(args.input_file).with_name("result.json"))
        save_result_json(result, output_path)
    except (OSError, ValueError) as exc:
        print(f"结果 JSON 保存失败：{exc}", file=sys.stderr)
        return 2
    complete_statuses = ("评估完成", "强制禁飞", "强制禁飞（气象数据不完整）",
                         "强制禁飞（其他数据不完整）")
    return 0 if result["assessment_status"] in complete_statuses else 2


if __name__ == "__main__":
    raise SystemExit(main())
