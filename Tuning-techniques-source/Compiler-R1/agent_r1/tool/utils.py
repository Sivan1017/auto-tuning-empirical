import inspect
from typing import Callable, Dict, Any, Type, Optional
from functools import wraps

try:
    from transformers.utils import get_json_schema
except ImportError:
    raise ImportError(
        "The transformers library is required for this functionality. "
        "Please install it with: pip install transformers>=4.35.0"
    )

from agent_r1.tool.tool_base import Tool

def function_to_tool(func: Callable) -> Tool:
    schema = get_json_schema(func)
    
    function_data = schema.get("function", {})
    name = function_data.get("name", func.__name__)
    description = function_data.get("description", "")
    parameters = function_data.get("parameters", {})
    
    class FunctionTool(Tool):
        def __init__(self):
            super().__init__(name=name, description=description, parameters=parameters)
            self.func = func
        
        def execute(self, args: Dict[str, Any]) -> str:
            sig = inspect.signature(self.func)
            valid_args = {k: v for k, v in args.items() if k in sig.parameters}
            
            try:
                result = self.func(**valid_args)
                if not isinstance(result, str):
                    result = str(result)
                return result
            except Exception as e:
                return f"Error executing {self.name}: {str(e)}"
    
    return FunctionTool()


def tool_decorator(name: Optional[str] = None, description: Optional[str] = None):
    def decorator(func: Callable) -> Tool:
        tool = function_to_tool(func)
        
        if name is not None:
            tool.name = name
        if description is not None:
            tool.description = description
            
        return tool
    
    return decorator
