"""将各风险模块的结构化结果组织为一段中文综合风险分析。
只负责解释，不计算综合风险分数、不改变风险等级、不重新选择航线。
"""
from __future__ import annotations
from typing import Any


def _s(value: Any) -> str:
    return str(value).strip() if value is not None else ""


def _n(value: Any, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return _s(value)


def _module(name: str, result: dict[str, Any]) -> str:
    if name == "任务适配" and result.get("suitability_level"):
        suitability = result.get("suitability")
        detail = f"任务适配{_s(result.get('suitability_level'))}"
        if suitability is not None:
            detail += f"（适配度{_s(suitability)}%）"
        description = _s(result.get("description"))
        return detail + (f"，{description.rstrip('。；; ')}" if description else "")
    level, score = _s(result.get("risk_level")), result.get("risk_score")
    reasons = result.get("reasons") or []
    if isinstance(reasons, str):
        reasons = [reasons]
    text = f"{name}{level}" if level else f"{name}评估结果已返回"
    if score is not None:
        text += f"（风险分值 {_s(score)}）"
    details = "、".join(_s(x) for x in reasons if _s(x))
    return text + (f"，主要表现为{details}" if details else "")


def _energy(energy: dict[str, Any]) -> str:
    if not isinstance(energy, dict) or not energy:
        return "能耗评估结果缺失，无法确认可用航线及航程风险"
    fragments = []
    battery = (energy.get("inputs") or {}).get("battery_percent")
    safe = energy.get("safe_distance_km")
    route = energy.get("recommended_route")
    if battery is not None:
        fragments.append(f"当前电量为{_n(battery)}%")
    if safe is not None:
        fragments.append(f"按能耗安全系数1.1计算的安全可用航程为{_n(safe, 3)} km")
    names = {"R1": "常规航线R1", "R3": "备用航线R3"}
    fragments.append(f"能耗模块最终推荐{names.get(route, route)}" if route else "能耗模块未给出最终推荐航线")
    for key in ("r1_assessment", "r3_assessment"):
        item = energy.get(key)
        if not isinstance(item, dict):
            continue
        rid = _s(item.get("route")) or ("R1" if key == "r1_assessment" else "R3")
        detail = f"{rid}航线"
        if item.get("distance_km") is not None:
            detail += f"距离{_n(item['distance_km'], 3)} km"
        risk = item.get("risk_percent_display", item.get("risk_percent"))
        if risk is not None:
            detail += f"，航程占用率{_n(risk)}%"
        if item.get("risk_level"):
            detail += f"，判定为{item['risk_level']}"
        fragments.append(detail)
    if energy.get("r3_triggered"):
        reasons = energy.get("r3_trigger_reasons") or []
        fragments.append("R1触发备用航线复评" + (f"（{'、'.join(map(str, reasons))}）" if reasons else ""))
    if energy.get("prohibited") is True or _s(energy.get("status")) in {"禁止起飞", "禁止执行"}:
        fragments.append("能耗模块判定禁止起飞或执行")
    elif energy.get("prohibited") is False:
        fragments.append("能耗模块未触发航程禁止条件")
    if energy.get("message"):
        fragments.append(_s(energy["message"]).rstrip("。；; "))
    return "；".join(fragments)


def _hard_weather(weather: dict[str, Any]) -> list[str]:
    checks = weather.get("hard_no_fly_checks") or {}
    found = []
    if isinstance(checks, dict):
        for metric, item in checks.items():
            if isinstance(item, dict) and item.get("triggered") is True:
                found.append(f"{metric}实测值{_s(item.get('value'))}{_s(item.get('unit'))}，触发阈值为{_s(item.get('threshold'))}")
    return found


def _energy_summary(energy: dict[str, Any]) -> str:
    """只提取能耗结论和最终航线，不在结果段展开原因。"""
    if not isinstance(energy, dict) or not energy:
        return "能耗评估结果缺失，航线选择待确认"
    route = energy.get("recommended_route")
    names = {"R1": "常规航线R1", "R3": "备用航线R3"}
    parts = [f"最终选择{names.get(route, route)}" if route else "尚未确定最终航线"]
    status = _s(energy.get("execution_status"))
    if not status and _s(energy.get("status")) not in {"", "success", "completed"}:
        status = _s(energy.get("status"))
    if status:
        parts.append(f"能耗执行状态为{status}")
    if energy.get("prohibited") is True:
        parts.append("能耗模块判定禁止起飞或执行")
    return "，".join(parts)


def generate_risk_analysis(comprehensive_risk: dict[str, Any],
                           weather_risk: dict[str, Any] | None = None,
                           micro_weather_risk: dict[str, Any] | None = None,
                           payload_risk: dict[str, Any] | None = None,
                           energy_result: dict[str, Any] | None = None,
                           task_risk: dict[str, Any] | None = None) -> dict[str, Any]:
    modules = {"气象": weather_risk or {}, "微气象": micro_weather_risk or {},
               "载荷": payload_risk or {}, "任务适配": task_risk or {}}
    missing = [name for name, value in modules.items()
               if not isinstance(value, dict) or value.get("status") != "success"]
    if not isinstance(comprehensive_risk, dict) or comprehensive_risk.get("status") != "success":
        missing.append("综合风险")
    if not isinstance(energy_result, dict) or not energy_result:
        missing.append("能耗")
    if missing:
        missing = list(dict.fromkeys(missing))
        return {"status": "incomplete",
                "risk_analysis": "当前评估数据不完整，尚不能形成可靠的综合风险结论；未完成或缺失的部分包括"
                                + "、".join(missing)
                                + "。缺失数据不能视为低风险，请补齐评估后重新生成结论。",
                "missing_assessments": missing}

    level, score = _s(comprehensive_risk.get("risk_level")), comprehensive_risk.get("risk_score")
    if not level:
        return {"status": "incomplete",
                "risk_analysis": "综合风险模块未返回明确风险等级，当前无法确认总体风险水平；请检查综合评估结果及其规则配置。",
                "missing_assessments": ["综合风险等级"]}

    hard = _hard_weather(weather_risk or {})
    if (weather_risk or {}).get("hard_no_fly_triggered") is True and not hard:
        hard = ["气象模块已标记触发硬性禁飞条件，但未提供具体指标明细"]
    energy = energy_result or {}
    forbidden = (energy.get("prohibited") is True or
                 _s(energy.get("status")) in {"禁止起飞", "禁止执行"})
    module_text = [_module(name, value) for name, value in modules.items()]
    energy_detail = _energy(energy)
    score_text = f"，综合风险值为{_s(score)}" if score is not None else "，综合风险值未返回"
    route_summary = _energy_summary(energy)

    if hard:
        result_paragraph = (f"评估结论：强制禁飞。综合风险等级为{level}{score_text}；"
                            f"航线选择结果为{route_summary}。当前硬性禁飞条件优先于普通风险分级，任务不得执行。")
        reason_paragraph = ("禁飞原因：" + "；".join(hard) + "。"
                            + "各模块评估情况为：" + "；".join(module_text) + "。"
                            + "能耗与航线评估详情为：" + energy_detail + "。"
                            + "该硬性条件不能由其他模块较低的风险分值抵消，也不能仅通过切换航线解除；"
                            "应暂停飞行，待触发条件消除并重新评估。")
    elif forbidden:
        result_paragraph = (f"评估结论：禁止起飞或执行。综合风险等级为{level}{score_text}；"
                            f"航线选择结果为{route_summary}。当前不满足能耗执行约束。")
        reason_paragraph = ("限制原因：能耗模块给出了禁止起飞或执行的结论。"
                            + "各模块评估情况为：" + "；".join(module_text) + "。"
                            + "能耗与航线评估详情为：" + energy_detail + "。"
                            "该限制不能被综合风险分值或其他模块的低风险结果抵消；应排除限制因素后重新评估。")
    elif level in {"高风险", "高"}:
        result_paragraph = (f"评估结论：综合风险为{level}{score_text}；"
                            f"航线选择结果为{route_summary}。当前不建议执行本次飞行任务。")
        reason_paragraph = ("原因分析：" + "；".join(module_text) + "。"
                            + "能耗与航线评估详情为：" + energy_detail + "。"
                            "总体风险偏高，建议暂缓执行，针对主要风险因素调整任务条件后重新评估。")
    elif level in {"中风险", "中"}:
        result_paragraph = (f"评估结论：综合风险为{level}{score_text}；"
                            f"航线选择结果为{route_summary}。当前任务需落实风险控制措施后再进行飞前复核。")
        reason_paragraph = ("原因分析：" + "；".join(module_text) + "。"
                            + "能耗与航线评估详情为：" + energy_detail + "。"
                            "当前存在需要关注的风险因素，建议落实相应控制措施并在起飞前复核。")
    elif level in {"低风险", "低"}:
        result_paragraph = (f"评估结论：综合风险为{level}{score_text}；"
                            f"航线选择结果为{route_summary}。各项评估未显示需要立即阻止任务的风险。")
        reason_paragraph = ("原因分析：" + "；".join(module_text) + "。"
                            + "能耗与航线评估详情为：" + energy_detail + "。"
                            "在输入数据准确、现场条件未发生变化且其他飞前检查合格的前提下，可继续按既定流程核验；本结论不等同于飞行许可。")
    else:
        return {"status": "unclassified",
                "risk_analysis": f"综合风险模块返回的等级为“{level}”{score_text}，但当前解释模块没有该等级对应的已定义表述规则。为避免擅自解释或改变规则，暂不生成高、中、低风险结论。"}

    return {"status": "success", "risk_analysis": result_paragraph + "\n\n" + reason_paragraph,
            "result_paragraph": result_paragraph, "reason_paragraph": reason_paragraph}


def run(data: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(data, dict):
        return {"status": "error", "risk_analysis": "风险分析输入必须为字典。"}
    return generate_risk_analysis(
        comprehensive_risk=data.get("comprehensive_risk") or {},
        weather_risk=data.get("weather_risk") or {},
        micro_weather_risk=data.get("micro_weather_risk") or {},
        payload_risk=data.get("payload_risk") or {},
        energy_result=data.get("energy_result") or {},
        task_risk=data.get("task_risk") or {})
