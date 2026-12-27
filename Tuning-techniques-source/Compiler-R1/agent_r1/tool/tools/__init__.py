from agent_r1.tool.tools.comiler_autotuning.find_best_pass_sequence_tool import FindBestPassSequenceTool
from agent_r1.tool.tools.comiler_autotuning.instrcount_tool import InstrCountTool

__all__ = [
    'AutophaseAnalyzerTool',
    'FindBestPassSequenceTool',
    'InstrCountTool',
]


def _default_tools(env, metric_type: str = "size"):
    if env == 'optimizer':
        return [
            FindBestPassSequenceTool(metric_type=metric_type),
            InstrCountTool(metric_type=metric_type),
        ]
    else:
        raise NotImplementedError
