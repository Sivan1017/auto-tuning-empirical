import json
import os
from typing import Dict

from agent_r1.tool.tool_base import Tool
from agent_r1.tool.tools.comiler_autotuning.raw_tool.find_best_pass_sequence import find_best_pass_sequence

_PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")),
)
_DEFAULT_LLVM_IR_DIR = os.environ.get(
    "LLVM_IR_DIR",
    os.path.join(_PROJECT_ROOT, "examples/data_preprocess/llvmir_datasets/"),
)


class FindBestPassSequenceTool(Tool):

    def __init__(self,
                 llvm_tools_path=os.path.join(os.path.dirname(__file__), 'raw_tool'),
                 llvm_ir_dir=_DEFAULT_LLVM_IR_DIR,
                 metric_type: str = "size"):
        name = "find_best_pass_sequence"

        if metric_type == "size":
            description = (
                "Find the best LLVM optimization pass sequence that minimizes instruction count "
                "for a given LLVM IR file. Returns improvement_percentage over -Oz baseline."
            )
        else:
            description = (
                "Find the best LLVM optimization pass sequence that minimizes execution time "
                "for a given LLVM IR file. Returns improvement_percentage over -O3 baseline."
            )

        parameters = {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Filename of the LLVM IR code"
                }
            },
            "required": ["filename"]
        }

        self.llvm_tools_path = llvm_tools_path
        self.llvm_ir_dir = llvm_ir_dir
        self.metric_type = metric_type
        super().__init__(name, description, parameters)

    def execute(self, args: Dict) -> str:
        filename = args.get("filename", "")
        default_population_size = int(os.environ.get("TIME_GA_POPULATION_SIZE", "100"))
        default_generations = int(os.environ.get("TIME_GA_GENERATIONS", "10"))
        default_max_length = int(os.environ.get("TIME_GA_MAX_LENGTH", "30"))
        default_min_length = int(os.environ.get("TIME_GA_MIN_LENGTH", "10"))
        default_max_workers = int(os.environ.get("TIME_GA_MAX_WORKERS", "4"))

        population_size = args.get("population_size", default_population_size)
        max_length = args.get("max_length", default_max_length)
        min_length = args.get("min_length", default_min_length)
        generations = args.get("generations", default_generations)
        max_workers = args.get("max_workers", default_max_workers)
        llvm_tools_path = args.get("llvm_tools_path", self.llvm_tools_path)

        filename = os.path.join(self.llvm_ir_dir, filename.replace(" ", ""))

        if not filename:
            return json.dumps({"error": "Filename not provided"})

        if not os.path.exists(filename):
            return json.dumps({"error": f"File not found: {filename}"})

        if os.path.isdir(filename):
            return json.dumps({
                "status": "error",
                "error": f"Provided path is a directory, not a file: {filename}"
            })

        if not filename.endswith('.ll'):
            return json.dumps({
                "status": "error",
                "error": f"File must be a LLVM IR file with .ll extension: {filename}"
            })

        try:
            result = find_best_pass_sequence(
                file_path=filename,
                llvm_tools_path=llvm_tools_path,
                population_size=population_size,
                max_length=max_length,
                min_length=min_length,
                metric_type=self.metric_type,
                generations=generations,
                max_workers=max_workers,
            )

            return json.dumps({
                "status": "success",
                "best_pass_sequence": result["best_pass_sequence"],
                "improvement_percentage": result["improvement_percentage"],
            }, indent=2)

        except Exception as e:
            return json.dumps({
                "error": f"Error finding best pass sequence: {str(e)}",
                "status": "error"
            })

    def calculate_reward(self, args: Dict, result: str) -> float:
        try:
            result_dict = json.loads(result)

            if "error" in result_dict:
                return 0.03

            reward = 0.3

            if "improvement_percentage" in result_dict:
                improvement = result_dict["improvement_percentage"]
                normalized_improvement = min(1.0, improvement / 30.0)
                reward += 0.2 * normalized_improvement

            return reward

        except Exception:
            return 0.0
