import json
import os
from typing import Dict

from agent_r1.tool.tool_base import Tool
from agent_r1.tool.tools.comiler_autotuning.raw_tool.metric import get_improvement_over_baseline

_PROJECT_ROOT = os.environ.get(
    "PROJECT_ROOT",
    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..")),
)

_DEFAULT_LLVM_IR_DIR = os.environ.get(
    "LLVM_IR_DIR",
    os.path.join(_PROJECT_ROOT, "examples/data_preprocess/llvmir_datasets/"),
)


class InstrCountTool(Tool):

    def __init__(self,
                 llvm_tools_path=os.path.join(os.path.dirname(__file__), 'raw_tool'),
                 llvm_ir_dir=_DEFAULT_LLVM_IR_DIR,
                 metric_type: str = "size"):
        name = "instrcount"

        if metric_type == "size":
            description = (
                "Evaluate an LLVM IR file with specified optimization flags and return the "
                "instruction count improvement over the -Oz baseline "
                "(improvement_over_baseline > 0 means better than -Oz)."
            )
        else:
            description = (
                "Evaluate an LLVM IR file with specified optimization flags and return the "
                "execution time improvement over the -O3 baseline "
                "(improvement_over_baseline > 0 means faster than -O3)."
            )

        parameters = {
            "type": "object",
            "properties": {
                "filename": {
                    "type": "string",
                    "description": "Name of the LLVM IR file (will be loaded from the llvm_ir_dir)"
                },
                "optimization_flags": {
                    "type": "array",
                    "description": "LLVM optimization flags to apply (e.g., ['--sroa', '--early-cse'])"
                },
            },
            "required": ["filename", "optimization_flags"]
        }

        self.llvm_tools_path = llvm_tools_path
        self.llvm_ir_dir = llvm_ir_dir
        self.metric_type = metric_type

        super().__init__(name, description, parameters)

    def execute(self, args: Dict) -> str:
        filename = args.get("filename", "")
        optimization_flags = args.get("optimization_flags", [])
        llvm_tools_path = args.get("llvm_tools_path", self.llvm_tools_path)
        llvm_ir_dir = args.get("llvm_ir_dir", self.llvm_ir_dir)

        if not filename:
            return json.dumps({"error": "Filename not provided", "status": "error"})

        if not optimization_flags:
            return json.dumps({"error": "Optimization flags not provided", "status": "error"})

        full_path = os.path.join(llvm_ir_dir, filename.replace(" ", ""))

        try:
            with open(full_path, 'r') as f:
                input_code = f.read()

            improvement = get_improvement_over_baseline(
                input_code,
                optimization_flags,
                self.metric_type,
                llvm_tools_path,
            )

            return json.dumps({
                "filename": filename,
                "status": "success",
                "improvement_over_baseline": improvement,
            })

        except FileNotFoundError:
            return json.dumps({
                "error": f"File not found: {full_path}",
                "status": "error"
            })
        except Exception as e:
            return json.dumps({
                "error": f"Error during evaluation: {str(e)}",
                "status": "error"
            })

    def calculate_reward(self, args: Dict, result: str) -> float:
        try:
            result_dict = json.loads(result)

            if "error" in result_dict:
                return 0.03

            if "improvement_over_baseline" in result_dict:
                return 0.5

            return 0.3

        except Exception:
            return 0.0
