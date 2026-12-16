"""将综合风险评估 JSON 规范化为模板要求的两个自然语言段落。

用法：python 风险评估文字规范.py result.json
本脚本只负责文字组织，不重新计算风险、不选择航线。
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping


def _fmt(value: Any, digits: int = 2) -> str:
    if value is None:
        return "无法计算"
    if isinstance(value, bool):
        return "是" if value else "否"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}".rstrip("0").rstrip(".")
    return str(value)


def _module_level(result: Mapping[str, Any], name: str) -> str:
    item = (result.get("module_results") or {}).get(name) or {}
    return str(item.get("risk_level") or "未评估")


def _weather_summary(result: Mapping[str, Any]) -> str:
    weather = result.get("weather_assessment")
    if not isinstance(weather, Mapping):
        return "气象评估数据不完整，暂无法给出气象风险结论"
    level = weather.get("risk_level", "未评估")
    score = weather.get("standardized_risk_score")
    metrics = weather.get("metrics") or []
    abnormal = []
    for item in metrics:
        if not isinstance(item, Mapping):
            continue
        item_level = item.get("risk_level")
        if item_level not in (None, "低风险"):
            abnormal.append(f"{item.get('label', item.get('metric', '指标'))}{item_level}")
    detail = "、".join(abnormal) if abnormal else "各项指标未见明显异常"
    score_text = f"，标准化风险分值{_fmt(score)}" if score is not None else ""
    return f"气象{level}{score_text}，主要表现为{detail}"


def _micro_weather_summary(result: Mapping[str, Any]) -> str:
    micro = result.get("micro_weather_assessment")
    if micro is None:
        return "微气象数据未提供，暂无法评估"
    if isinstance(micro, Mapping):
        level = micro.get("risk_level") or micro.get("overall_risk_level")
        score = micro.get("risk_score")
        if level:
            suffix = f"（风险分值{_fmt(score)}）" if score is not None else ""
            return f"微气象{level}{suffix}"
        return "微气象评估结果已接收，但缺少风险等级字段"
    return f"微气象评估结果：{str(micro)}"


def _payload_summary(result: Mapping[str, Any]) -> str:
    item = (result.get("module_results") or {}).get("payload") or {}
    level = item.get("risk_level", "未评估")
    raw = item.get("raw_value")
    if raw is None:
        return f"载荷{level}"
    return f"载荷{level}（载荷利用率{_fmt(raw)}%）"


def _task_summary(result: Mapping[str, Any]) -> str:
    task = (result.get("input_data") or {}).get("task_adaptation") or {}
    score = task.get("score")
    if score is None:
        return "任务适配度数据未提供"
    return f"任务适配度为{_fmt(score)}%"


def _route_and_energy(result: Mapping[str, Any]) -> tuple[str, str]:
    route_selection = result.get("route_selection") or {}
    energy = result.get("energy_assessment") or {}
    selected = route_selection.get("selected_route") or energy.get("selected_route") or "未确定"
    route_text = "禁止航行" if selected == "禁止航行" else f"最终选择{selected}"

    inputs = energy.get("inputs") or {}
    battery = inputs.get("battery_percent")
    safe_distance = energy.get("safe_distance_km")
    details = []
    if battery is not None:
        details.append(f"当前电量为{_fmt(battery)}%")
    if safe_distance is not None:
        details.append(f"安全可用航程为{_fmt(safe_distance, 3)} km")
    elif battery is not None and float(battery) <= 20:
        details.append("当前电量不高于20%，未进行航程计算")

    for key in ("r1_assessment", "r3_assessment"):
        assessment = energy.get(key)
        if isinstance(assessment, Mapping):
            route = assessment.get("route") or ("R1" if key.startswith("r1") else "R3")
            occupancy = assessment.get("risk_percent")
            level = assessment.get("risk_level", "未评估")
            if occupancy is not None:
                details.append(f"{route}航线占用率{_fmt(occupancy)}%，判定为{level}")
            else:
                details.append(f"{route}航线风险等级为{level}")

    triggered = bool(energy.get("r3_triggered"))
    details.append("R1触发备用航线复评" if triggered else "未触发R3备用航线复评")
    reasons = energy.get("r3_trigger_reasons") or []
    if reasons:
        details.append("R3复评原因：" + "、".join(str(x) for x in reasons))
    if not details:
        details.append("能耗评估详情不完整")
    return route_text, "；".join(details)


def format_two_paragraphs(result: Mapping[str, Any]) -> str:
    """按模板严格生成两个段落，所有数值均来自上游结构化结果。"""
    comp = result.get("comprehensive_risk") or {}
    level = comp.get("risk_level", "无法评估")
    score = comp.get("risk_score")
    score_text = _fmt(score)
    final_status = comp.get("final_status", "评估不完整")
    forced = bool(result.get("forced_no_fly")) or final_status == "强制禁止飞行"
    route_text, energy_text = _route_and_energy(result)

    if forced:
        paragraph1 = (
            f"评估结论：强制禁飞。综合风险等级为{level}，综合风险值为{score_text}；"
            f"航线选择结果为{route_text}。当前硬性禁飞条件优先于普通风险分级，任务不得执行。"
        )
    else:
        paragraph1 = (
            f"评估结论：综合风险为{level}，综合风险值为{score_text}；"
            f"航线选择结果为{route_text}。"
        )
        if final_status == "不建议飞行" or level == "高风险":
            paragraph1 += "当前不建议执行本次飞行任务。"
        elif level == "中风险":
            paragraph1 += "当前任务需落实风险控制措施后再进行飞前复核。"
        elif level == "低风险":
            paragraph1 += "各项已提供的评估未显示需要立即阻止任务的风险。"
        else:
            paragraph1 += "当前评估数据或规则不完整，暂不能形成执行建议。"

    reasons = result.get("forced_no_fly_reasons") or []
    if forced:
        reason_text = "；".join(str(x) for x in reasons) if reasons else "触发硬性禁飞条件"
        paragraph2 = f"原因分析：{reason_text}。"
        extra = "；".join((
            _weather_summary(result), _micro_weather_summary(result),
            _payload_summary(result), _task_summary(result), energy_text,
        ))
        paragraph2 += f"相关评估信息为：{extra}。"
    else:
        paragraph2 = "原因分析：" + "；".join((
            _weather_summary(result), _micro_weather_summary(result),
            _payload_summary(result), _task_summary(result),
            "能耗与航线评估详情为：" + energy_text,
        )) + "。"
        if level == "低风险":
            paragraph2 += "在输入数据准确、现场条件未发生变化且其他飞前检查合格的前提下，可继续按既定流程核验；本结论不等同于飞行许可。"
        elif level == "中风险":
            paragraph2 += "当前存在需要关注的风险因素，建议落实相应控制措施并在起飞前复核。"
        elif level == "高风险":
            paragraph2 += "总体风险偏高，建议暂缓执行，调整任务条件后重新评估。"

    return paragraph1 + "\n\n" + paragraph2


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="无人机风险评估双段落文字规范化")
    parser.add_argument("result_json", help="综合风险评估脚本输出的 result.json")
    parser.add_argument("-o", "--output", help="可选：将两个段落写入文本文件")
    args = parser.parse_args(argv)
    try:
        result = json.loads(Path(args.result_json).read_text(encoding="utf-8"))
        if not isinstance(result, Mapping):
            raise ValueError("输入 JSON 根节点必须是对象")
        text = format_two_paragraphs(result)
        if args.output:
            Path(args.output).write_text(text + "\n", encoding="utf-8")
        print(text)
        return 0
    except (OSError, ValueError, TypeError, KeyError) as exc:
        print(f"文字规范化失败：{exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
