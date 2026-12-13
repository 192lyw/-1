"""无人机任务适配度固定值评估模块（独立脚本版）。

根据用户输入的无人机型号和应用场景查询固定适配度。
不根据载荷、航程、飞行时间等参数动态计算。
"""
from __future__ import annotations

import argparse
import json
import sys
from typing import Any


SUITABILITY_TABLE: dict[str, dict[str, int]] = {
    "场区测绘": {"DJI M4T": 60, "DJI M350 RTK": 92, "DJI M400": 78},
    "光伏场维护": {"DJI M4T": 0, "DJI M350 RTK": 90, "DJI M400": 91},
    "农业植保": {"DJI M4T": 0, "DJI M350 RTK": 55, "DJI M400": 55},
    "光伏组件、设备与施工材料吊运": {
        "DJI M4T": 0,
        "DJI M350 RTK": 0,
        "DJI M400": 90,
    },
    "光伏组件与阵列运行巡检": {
        "DJI M4T": 92,
        "DJI M350 RTK": 93,
        "DJI M400": 92,
    },
}

SUPPORTED_DRONES = ("DJI M4T", "DJI M350 RTK", "DJI M400")
SUPPORTED_SCENARIOS = tuple(SUITABILITY_TABLE)

DESCRIPTIONS = {
    "高适配": "该无人机对当前应用场景具有较高适配度。",
    "中适配": "该无人机对当前应用场景具有一定适配度。",
    "低适配": "该无人机对当前应用场景的适配度较低。",
    "硬性约束": "根据当前项目设定，该无人机不推荐用于此应用场景。",
}

HIGH_SUITABILITY_NOTE = "该适配度为固定参考值，实际任务仍需核实设备配置、载荷和作业条件。"
DISCLAIMER = "适配度评估不代表飞行许可、空域审批或实际作业安全认证。"

if hasattr(sys.stdin, "reconfigure"):
    sys.stdin.reconfigure(encoding="utf-8")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")


class SuitabilityError(ValueError):
    """输入的无人机型号或应用场景不合法。"""


def _validate_text(value: Any, field_name: str) -> str:
    if not isinstance(value, str):
        raise SuitabilityError(f"{field_name}必须是字符串")
    value = value.strip()
    if not value:
        raise SuitabilityError(f"{field_name}不能为空")
    return value


def get_suitability(drone_model: str, scenario: str) -> int:
    """查询固定适配度百分比。"""
    drone_model = _validate_text(drone_model, "无人机型号")
    scenario = _validate_text(scenario, "应用场景")

    if drone_model not in SUPPORTED_DRONES:
        raise SuitabilityError(
            f"不支持的无人机型号：{drone_model}。可选：{'、'.join(SUPPORTED_DRONES)}"
        )
    if scenario not in SUITABILITY_TABLE:
        raise SuitabilityError(
            f"不支持的应用场景：{scenario}。可选：{'、'.join(SUPPORTED_SCENARIOS)}"
        )

    return SUITABILITY_TABLE[scenario][drone_model]


def get_suitability_level(suitability: int) -> str:
    """根据固定适配度返回适配等级。"""
    if isinstance(suitability, bool) or not isinstance(suitability, int):
        raise SuitabilityError("适配度必须是整数")
    if not 0 <= suitability <= 100:
        raise SuitabilityError("适配度必须在0到100之间")

    if suitability == 0:
        return "硬性约束"
    if suitability >= 85:
        return "高适配"
    if suitability >= 70:
        return "中适配"
    if suitability >= 40:
        return "低适配"

    raise SuitabilityError("固定适配度表中不应出现1%到39%的数值")


def evaluate_task(drone_model: str, scenario: str) -> dict[str, Any]:
    """评估总入口，可由其他 Python 模块直接 import 调用。"""
    drone_model = _validate_text(drone_model, "无人机型号")
    scenario = _validate_text(scenario, "应用场景")

    suitability = get_suitability(drone_model, scenario)
    level = get_suitability_level(suitability)
    description = DESCRIPTIONS[level]

    if level == "高适配":
        description += HIGH_SUITABILITY_NOTE

    return {
        "drone_model": drone_model,
        "scenario": scenario,
        "suitability": suitability,
        "suitability_level": level,
        "description": description,
        "disclaimer": DISCLAIMER,
    }


def format_text(result: dict[str, Any]) -> str:
    """生成控制台中文报告。"""
    return "\n".join(
        [
            "",
            "无人机任务适配度评估结果",
            f"无人机型号：{result['drone_model']}",
            f"应用场景：{result['scenario']}",
            f"固定适配度：{result['suitability']}%",
            f"适配等级：{result['suitability_level']}",
            f"适配说明：{result['description']}",
            f"安全说明：{result['disclaimer']}",
        ]
    )


def _interactive_input() -> tuple[str, str]:
    """交互模式只要求输入无人机型号和应用场景。"""
    print("无人机任务适配度评估")
    print(f"支持的无人机型号：{'、'.join(SUPPORTED_DRONES)}")
    drone_model = input("请输入无人机型号：").strip()

    print(f"支持的应用场景：{'、'.join(SUPPORTED_SCENARIOS)}")
    scenario = input("请输入应用场景：").strip()
    return drone_model, scenario


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="无人机任务适配度固定值评估")
    parser.add_argument("--drone", help="无人机型号，例如：DJI M350 RTK")
    parser.add_argument("--scenario", help="应用场景，例如：光伏场维护")
    parser.add_argument(
        "--format",
        choices=("text", "json"),
        default="text",
        help="输出格式，默认 text",
    )
    args = parser.parse_args(argv)

    try:
        if args.drone is None and args.scenario is None:
            drone_model, scenario = _interactive_input()
        elif args.drone is None or args.scenario is None:
            raise SuitabilityError("--drone 和 --scenario 必须同时提供")
        else:
            drone_model, scenario = args.drone, args.scenario

        result = evaluate_task(drone_model, scenario)
        if args.format == "json":
            print(json.dumps(result, ensure_ascii=False, indent=2))
        else:
            print(format_text(result))
        return 0
    except SuitabilityError as exc:
        print(f"评估失败：{exc}", file=sys.stderr)
        return 2
    except EOFError:
        print("评估失败：输入被提前结束", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        print("\n评估已取消。", file=sys.stderr)
        return 130


if __name__ == "__main__":
    raise SystemExit(main())

