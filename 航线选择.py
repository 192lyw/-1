"""展示能耗风险评估模块已作出的航线选择结论。"""

from __future__ import annotations

import argparse
from collections.abc import Mapping
import sys
from typing import Any

__all__ = ["select_route", "format_route_result", "main"]

_SUITABILITY_BY_RISK = {
    "低风险": "能满足当前航行要求",
    "中风险": "能满足当前航行要求",
    "高风险": "可能不满足当前航行要求",
}
_ASSESSMENT_BY_ROUTE = {"R1": "r1_assessment", "R3": "r3_assessment"}


def select_route(
    drone_model: str, scenario: str, battery_percent: float | str
) -> dict[str, Any]:
    """调用一次能耗评估并整理其结论，保留原始返回结果。"""
    try:
        from 能耗风险评估 import evaluate_energy_risk
    except ImportError as exc:
        raise ImportError(f"无法导入能耗风险评估.evaluate_energy_risk：{exc}") from exc

    original = evaluate_energy_risk(drone_model, scenario, battery_percent)
    if not isinstance(original, Mapping):
        raise RuntimeError("能耗风险评估返回异常：结果应为映射。")
    for field in ("recommended_route", "prohibited"):
        if field not in original:
            raise RuntimeError(f"能耗风险评估返回缺少字段：{field}。")

    route = original["recommended_route"]
    prohibited = original["prohibited"]
    if route is not None and route not in ("R1", "R3"):
        raise RuntimeError("能耗风险评估返回无效的推荐航线。")
    if not isinstance(prohibited, bool):
        raise RuntimeError("能耗风险评估返回无效的 prohibited 字段。")

    flight_allowed = not prohibited and route is not None
    if flight_allowed:
        assessment_key = _ASSESSMENT_BY_ROUTE[route]
        assessment = original.get(assessment_key)
        if not isinstance(assessment, Mapping):
            raise RuntimeError(f"能耗风险评估缺少有效的 {route} 航线评估。")
        risk_level = assessment.get("risk_level")
        if not isinstance(risk_level, str) or risk_level not in _SUITABILITY_BY_RISK:
            raise RuntimeError(f"能耗风险评估返回无效的 {assessment_key}.risk_level。")
        selected_route = route
        suitability = _SUITABILITY_BY_RISK[risk_level]
    else:
        selected_route = "禁止航行"
        risk_level = "达到强制禁飞条件"
        suitability = "不能满足当前航行要求（强制禁飞）"

    return {
        "selected_route": selected_route,
        "risk_level": risk_level,
        "flight_suitability": suitability,
        "flight_allowed": flight_allowed,
        "original_energy_result": original,
    }


def format_route_result(result: Mapping[str, Any]) -> str:
    """按固定格式展示本次评估的三项结论。"""
    return "\n".join([
        "========== 航线选择结果 ==========",
        "",
        f"当前选择航线为：{result['selected_route']}",
        "",
        f"当前风险程度为：{result['risk_level']}",
        "",
        "当前航线是否满足航行要求：",
        result["flight_suitability"],
        "",
        "==================================",
    ])


def _prompt(label: str) -> str:
    print(label, file=sys.stderr, end="", flush=True)
    return input().strip()


def main() -> None:
    """支持三个位置参数，或者在未提供参数时交互输入。"""
    parser = argparse.ArgumentParser(description="无人机航线选择")
    parser.add_argument("drone_model", nargs="?", help="无人机型号：M4T、M350 RTK 或 M400")
    parser.add_argument("scenario", nargs="?", help="应用场景：测绘、农业植保或光伏巡检")
    parser.add_argument("battery_percent", nargs="?", help="当前电池电量百分比，0 至 100")
    args = parser.parse_args()
    values = (args.drone_model, args.scenario, args.battery_percent)

    if all(value is None for value in values):
        try:
            values = (
                _prompt("请输入无人机型号："),
                _prompt("请输入应用场景："),
                _prompt("请输入当前电池电量（0-100）："),
            )
        except EOFError:
            parser.error("未收到完整输入，请提供无人机型号、应用场景和电池电量。")
    elif any(value is None for value in values):
        parser.error("命令行方式必须同时提供无人机型号、应用场景和电池电量。")

    try:
        result = select_route(*values)
    except (ValueError, ImportError, RuntimeError) as exc:
        parser.error(str(exc))
    print(format_route_result(result))


if __name__ == "__main__":
    main()
