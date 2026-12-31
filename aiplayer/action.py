"""兼容已有脚本的动作入口。解析和执行分别由 motion.plan 和 motion.controller 负责。"""

from .motion.controller import DispatchReceipt, Dispatcher
from .motion.plan import ActionPlan, Guard, parse_body_decision, parse_control_line

__all__ = [
    "ActionPlan",
    "DispatchReceipt",
    "parse_body_decision",
    "parse_control_line",
    "Guard",
    "Dispatcher",
]
