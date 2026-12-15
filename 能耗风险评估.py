"""无人机能耗风险评估；确定性计算，不依赖大语言模型或外部服务。"""
from __future__ import annotations

import argparse
import math
from typing import Any, Dict


MAX_FLIGHT_DISTANCE_KM = {
    "M4T": 35.0,
    "M350 RTK": 26.0,
    "M400": 49.0,
}

# 按场景分别保留映射，源数据中的米数已统一换算为 km。
ROUTE_DISTANCES_KM = {
    "测绘": {"excel_scene": "测绘", "R1": 0.730, "R3": 0.295},
    "农业植保": {"excel_scene": "植保", "R1": 0.797, "R3": 0.299},
    "光伏巡检": {"excel_scene": "巡检", "R1": 0.540, "R3": 0.215},
}

RESERVE_BATTERY_PERCENT = 20.0
SAFETY_FORMULA_DENOMINATOR = 110.0


def _validate_inputs(drone_model: Any, scenario: Any, battery_percent: Any) -> float:
    """校验三个用户输入；错误时抛出带有明确原因的 ValueError。"""
    if not isinstance(drone_model, str) or not drone_model.strip():
        raise ValueError("无人机型号不能为空。")
    if drone_model not in MAX_FLIGHT_DISTANCE_KM:
        raise ValueError("不支持的无人机型号；可选：M4T、M350 RTK、M400。")

    if not isinstance(scenario, str) or not scenario.strip():
        raise ValueError("应用场景不能为空。")
    if scenario not in ROUTE_DISTANCES_KM:
        raise ValueError("不支持的应用场景；可选：测绘、农业植保、光伏巡检。")

    if battery_percent is None or isinstance(battery_percent, bool):
        raise ValueError("当前电池电量必须是 0% 至 100% 之间的数字。")
    try:
        battery = float(battery_percent)
    except (TypeError, ValueError):
        raise ValueError("当前电池电量必须是 0% 至 100% 之间的数字。") from None
    if not math.isfinite(battery):
        raise ValueError("当前电池电量必须是有限数字。")
    if battery < 0 or battery > 100:
        raise ValueError("当前电池电量超出范围；必须在 0% 至 100% 之间。")
    return battery


def calculate_safe_distance(max_distance_km: float, battery_percent: float) -> float:
    """按方案公式计算总任务可用航程，不重复扣除返航储备。"""
    # 按用户确认的能耗安全系数 1.1 使用分母 110。
    return max_distance_km * (battery_percent - RESERVE_BATTERY_PERCENT) / SAFETY_FORMULA_DENOMINATOR


def calculate_risk_percent(route_distance_km: float, safe_distance_km: float) -> float:
    """返回航程占用比例（百分数）。"""
    if safe_distance_km <= 0:
        raise ValueError("安全可用航程必须大于 0 才能计算风险比例。")
    return route_distance_km / safe_distance_km * 100.0


def classify_risk(risk_percent: float) -> str:
    """集中定义风险阈值；K >= 100% 归类为航程超限。"""
    if risk_percent < 0:
        raise ValueError("风险百分比不能小于 0。")
    if risk_percent <= 50.0:
        return "低风险"
    if risk_percent <= 80.0:
        return "中风险"
    # K >= 100% 时归类为航程超限。
    if risk_percent < 100.0:
        return "高风险"
    return "航程超限"


def assess_route(route_name: str, route_distance_km: float, safe_distance_km: float) -> Dict[str, Any]:
    """计算单条航线的风险与是否满足硬性安全航程要求。"""
    risk_percent = calculate_risk_percent(route_distance_km, safe_distance_km)
    return {
        "route": route_name,
        "distance_km": route_distance_km,
        "risk_percent": risk_percent,
        "risk_percent_display": round(risk_percent, 2),
        "risk_level": classify_risk(risk_percent),
        "meets_safe_range": risk_percent < 100.0,
        # 高风险航线（K > 80%）不作为可执行航线；K >= 100% 同时属于航程超限。
        "prohibited": risk_percent > 80.0,
    }


def evaluate_energy_risk(drone_model: Any, scenario: Any, battery_percent: Any) -> Dict[str, Any]:
    """评估 R1，并按 OR 触发条件决定是否重新评估 R3。"""
    battery = _validate_inputs(drone_model, scenario, battery_percent)
    original_battery: Any = battery_percent
    try:
        original_battery = float(battery_percent)
    except (TypeError, ValueError):
        pass

    result: Dict[str, Any] = {
        "inputs": {
            "drone_model": drone_model,
            "scenario": scenario,
            "battery_percent": original_battery,
        },
        "max_flight_distance_km": MAX_FLIGHT_DISTANCE_KM[drone_model],
        "scenario_mapping": dict(ROUTE_DISTANCES_KM[scenario]),
        "reserve_battery_percent": RESERVE_BATTERY_PERCENT,
        "safety_formula_denominator": SAFETY_FORMULA_DENOMINATOR,
        "safe_distance_km": None,
        "r1_assessment": None,
        "r3_assessment": None,
        "r3_triggered": False,
        "r3_trigger_reasons": [],
        "recommended_route": None,
        "meets_safe_range": False,
        "prohibited": True,
        "status": "禁止起飞",
        "message": "",
        "rule_notes": [
            "安全航程公式分母为 110，对应能耗安全系数 1.1。",
            "K >= 100% 时判定航程超限、不满足安全航程要求并禁止执行。",
            "高风险（K > 80%）航线也禁止执行；R1 高风险会触发 R3，R3 仍高风险时任务禁止执行。",
        ],
    }

    if battery <= RESERVE_BATTERY_PERCENT:
        result["message"] = "当前电量小于或等于 20%，禁止起飞；未进行航线风险计算。"
        return result

    safe_distance = calculate_safe_distance(MAX_FLIGHT_DISTANCE_KM[drone_model], battery)
    result["safe_distance_km"] = safe_distance
    r1_distance = ROUTE_DISTANCES_KM[scenario]["R1"]
    r1 = assess_route("R1", r1_distance, safe_distance)
    result["r1_assessment"] = r1

    trigger_reasons = []
    if r1["risk_percent"] > 80.0:
        trigger_reasons.append("R1 风险值大于 80%")
    if r1_distance >= safe_distance:
        trigger_reasons.append("R1 航线距离达到或超过安全可用航程")

    if trigger_reasons:
        r3 = assess_route("R3", ROUTE_DISTANCES_KM[scenario]["R3"], safe_distance)
        result.update({
            "r3_assessment": r3,
            "r3_triggered": True,
            "r3_trigger_reasons": trigger_reasons,
            "recommended_route": "R3",
            "meets_safe_range": r3["meets_safe_range"],
            "prohibited": r3["prohibited"],
            "status": (
                "禁止执行" if r3["prohibited"] else
                "可按风险提示评估执行"
            ),
            "message": (
                "R1 触发备用航线条件，但 R3 超过安全可用航程，任务不满足安全航程要求，禁止执行。"
                if r3["risk_percent"] >= 100.0 else
                "R1 触发备用航线条件，但 R3 仍为高风险（K > 80%），禁止执行。"
                if r3["risk_percent"] > 80.0 else
                "R1 触发备用航线条件，已重新评估 R3；请结合 R3 风险等级及电量提示判断。"
            ),
        })
    else:
        result.update({
            "recommended_route": "R1",
            "meets_safe_range": r1["meets_safe_range"],
            "prohibited": r1["prohibited"],
            "status": "禁止执行" if r1["prohibited"] else "可按风险提示评估执行",
            "message": (
                "R1 超过安全可用航程，禁止执行。"
                if r1["prohibited"] else
                "R1 为中风险，请注意电量。"
                if r1["risk_level"] == "中风险" else
                "R1 为低风险；本结果是航程风险计算，不等同于飞行许可。"
            ),
        })
    return result


def format_result(result: Dict[str, Any]) -> str:
    """将结构化评估结果格式化为易读的中文控制台摘要。"""
    inputs = result["inputs"]
    lines = [
        "=" * 36,
        "        无人机能耗风险评估结果",
        "=" * 36,
        f"无人机型号：{inputs['drone_model']}",
        f"应用场景：{inputs['scenario']}",
        f"当前电池电量：{inputs['battery_percent']:g}%",
        f"机型最大飞行距离：{result['max_flight_distance_km']:.2f} km",
    ]

    safe_distance = result["safe_distance_km"]
    if safe_distance is None:
        lines.append("当前电量下安全可用最大航程：无（电量不足，禁止起飞）")
    else:
        lines.append(f"当前电量下安全可用最大航程：{safe_distance:.2f} km")

    lines.extend(["", "航线评估："])
    for key in ("r1_assessment", "r3_assessment"):
        assessment = result[key]
        if assessment is None:
            continue
        suffix = "（常规航线）" if assessment["route"] == "R1" else "（备用航线）"
        lines.append(
            f"  {assessment['route']}{suffix}：{assessment['distance_km']:.4f} km"
        )
        lines.append(
            f"    风险：{assessment['risk_level']}，航程占用 {assessment['risk_percent_display']:.2f}%"
        )
        lines.append(
            "    航程要求：" + ("满足" if assessment["meets_safe_range"] else "不满足")
        )
        lines.append(
            "    执行判断：" + ("禁止执行" if assessment["prohibited"] else "未触发禁止条件")
        )

    lines.extend([
        "",
        f"是否切换备用路线：{'是' if result['r3_triggered'] else '否'}",
    ])
    if result["r3_trigger_reasons"]:
        lines.append("切换原因：" + "；".join(result["r3_trigger_reasons"]))
    lines.append(f"最终推荐路线：{result['recommended_route'] or '无'}")
    lines.append(f"风险评估结论：{result['status']}")
    lines.append(f"执行限制：{'禁止执行' if result['prohibited'] else '未触发航程禁止条件'}")
    lines.append(f"说明：{result['message']}")
    lines.append("=" * 36)
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="无人机能耗风险评估")
    parser.add_argument("drone_model", nargs="?", help="无人机型号：M4T、M350 RTK 或 M400")
    parser.add_argument("scenario", nargs="?", help="应用场景：测绘、农业植保或光伏巡检")
    parser.add_argument("battery_percent", nargs="?", help="当前电池电量百分比，0 至 100")
    args = parser.parse_args()

    supplied = (args.drone_model, args.scenario, args.battery_percent)
    if all(value is None for value in supplied):
        print("无人机能耗风险评估")
        print("支持型号：M4T、M350 RTK、M400；场景：测绘、农业植保、光伏巡检。")
        try:
            drone_model = input("请输入无人机型号：").strip()
            scenario = input("请输入应用场景：").strip()
            battery_percent = input("请输入当前电池电量（0-100）：").strip()
        except EOFError:
            parser.error("未收到完整输入。请直接运行脚本后按提示输入，或提供三个命令行参数。")
    elif any(value is None for value in supplied):
        parser.error("命令行方式必须同时提供无人机型号、应用场景和电池电量。")
    else:
        drone_model, scenario, battery_percent = supplied

    try:
        result = evaluate_energy_risk(drone_model, scenario, battery_percent)
    except ValueError as exc:
        parser.error(str(exc))
    print(format_result(result))


if __name__ == "__main__":
    main()
