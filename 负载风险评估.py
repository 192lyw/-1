"""无人机负载风险评估工具。

本模块只评估载荷重量利用率，不代表飞行许可或整体飞行安全结论。
可独立运行，也可通过 :func:`run` 供项目调用。
"""

from __future__ import annotations

import json
import math
import sys
from typing import Any


MAX_PAYLOADS_G = {
    "DJI M4T": 200.0,
    "DJI M350 RTK": 2700.0,
    "DJI M400": 6000.0,
}

DISCLAIMER = "本结果仅依据载荷重量利用率进行内部风险评估，不代表飞行许可或整体飞行安全结论。"


def get_max_payload(drone_model: str) -> float:
    """返回无人机最大载荷（克）；型号不存在时抛出 ValueError。"""
    if not isinstance(drone_model, str) or not drone_model.strip():
        raise ValueError("无人机型号不能为空。")
    model = drone_model.strip()
    try:
        return MAX_PAYLOADS_G[model]
    except KeyError as exc:
        raise ValueError(f"不支持的无人机型号：{model}。") from exc


def _validate_weight(actual_weight_g: Any) -> float:
    if isinstance(actual_weight_g, bool):
        raise ValueError("载荷重量不能是布尔值。")
    if actual_weight_g is None:
        raise ValueError("载荷重量不能为空。")
    try:
        weight = float(actual_weight_g)
    except (TypeError, ValueError) as exc:
        raise ValueError("载荷重量必须是有效数字（单位：g）。") from exc
    if not math.isfinite(weight):
        raise ValueError("载荷重量不能是 NaN 或无穷大。")
    if weight < 0:
        raise ValueError("载荷重量不能为负数。")
    return weight


def _risk_for_utilization(utilization_percent: float) -> tuple[str, str, str]:
    if utilization_percent <= 50.0:
        return "低风险", "推荐", "载荷利用率不超过 50%，处于低风险范围。"
    if utilization_percent <= 70.0:
        return "中风险", "有条件推荐", "载荷利用率大于 50% 且不超过 70%，执行前应确认任务条件。"
    if utilization_percent <= 100.0:
        return "高风险", "不推荐直接执行，需复核", "载荷利用率大于 70% 且不超过最大载荷，执行前必须复核。"
    return "硬性不满足", "禁止推荐", "实际载荷超过无人机最大载荷，绝对禁止推荐。"


def calculate_payload_risk(drone_model: str, actual_weight_g: Any) -> dict[str, Any]:
    """计算载荷利用率和风险等级。输入无效时抛出 ValueError。"""
    max_payload_g = get_max_payload(drone_model)
    weight = _validate_weight(actual_weight_g)
    utilization = weight / max_payload_g * 100.0
    risk_level, recommendation, description = _risk_for_utilization(utilization)
    return {
        "actual_weight_g": weight,
        "max_payload_g": max_payload_g,
        "utilization_percent": round(utilization, 2),
        "risk_level": risk_level,
        "recommendation": recommendation,
        "description": description,
    }


def evaluate_payload(
    drone_model: str, actual_weight_g: Any, scenario: str | None = None
) -> dict[str, Any]:
    """生成完整的载荷风险评估结果。"""
    result = calculate_payload_risk(drone_model, actual_weight_g)
    result.update(
        {
            "status": "success",
            "drone_model": drone_model.strip(),
            "scenario": scenario,
            "disclaimer": DISCLAIMER,
        }
    )
    return result


def _nested_value(data: dict[str, Any], section: str, key: str) -> Any:
    value = data.get(section)
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f"{section} 必须是字典。")
    return value.get(key)


def run(data: Any) -> dict[str, Any]:
    """项目统一入口，解析嵌套参数并始终返回标准字典。"""
    if not isinstance(data, dict):
        return {"status": "error", "reasons": ["输入数据必须是字典。"], "disclaimer": DISCLAIMER}
    try:
        model = _nested_value(data, "uav_params", "model")
        if model is None:
            model = _nested_value(data, "task_params", "drone_model")
        scenario = _nested_value(data, "task_params", "scenario")
        if scenario is None:
            scenario = _nested_value(data, "task_params", "application_scenario")
        weight = _nested_value(data, "payload_params", "weight_g")
        if weight is None:
            weight = data.get("payload_weight_g")
        if weight is None:
            weight = _nested_value(data, "task_params", "payload_weight_g")
        if model is None or (isinstance(model, str) and not model.strip()):
            raise ValueError("缺少无人机型号（uav_params.model 或 task_params.drone_model）。")
        if weight is None:
            raise ValueError("缺少载荷重量（payload_params.weight_g、payload_weight_g 或 task_params.payload_weight_g）。")
        return evaluate_payload(model, weight, scenario)
    except ValueError as exc:
        return {"status": "error", "reasons": [str(exc)], "disclaimer": DISCLAIMER}


def main() -> int:
    """命令行入口：从参数或标准输入读取 JSON。"""
    raw = " ".join(sys.argv[1:]) if len(sys.argv) > 1 else sys.stdin.read()
    if not raw.strip():
        print(json.dumps({"status": "error", "reasons": ["请提供 JSON 输入。"], "disclaimer": DISCLAIMER}, ensure_ascii=False))
        return 1
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        print(json.dumps({"status": "error", "reasons": [f"JSON 格式错误：{exc.msg}。"], "disclaimer": DISCLAIMER}, ensure_ascii=False))
        return 1
    result = run(data)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") == "success" else 1


if __name__ == "__main__":
    raise SystemExit(main())
