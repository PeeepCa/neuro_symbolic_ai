"""
Symbolic tools for exact mathematical calculation and logic.
Discovered automatically by server.py via *_tools.py pattern.
"""
import math
import re
from mcp_server.server import mcp_tool
from utils.logging import get_logger

logger = get_logger(__name__)

@mcp_tool(name="calculate_expression")
def calculate_expression(expression: str) -> str:
    """
    Evaluates a mathematical expression safely using Python.
    Used for exact calculations (calculator) to avoid LLM hallucination.
    
    Args:
        expression: The math string (e.g. "24 * 5 + sqrt(100)")
    """
    # Clean the expression (remove non-math characters for safety)
    # We allow: digits, . + - * / ( ) space, and specific math words
    allowed_chars = r"^[0-9\.\+\-\*\/\(\)\s\.a-z]+$"
    if not re.match(allowed_chars, expression.lower()):
        return "Error: Expression contains invalid characters."

    # Whitelist of allowed math functions
    allowed_names = {
        k: v for k, v in math.__dict__.items() 
        if not k.startswith("__")
    }
    allowed_names.update({
        "abs": abs, "round": round, "min": min, "max": max, "pow": pow
    })
    
    try:
        # Evaluate safely
        # We compile first to check syntax errors
        code = compile(expression, "<string>", "eval")
        
        # Check for potentially dangerous names in the code object
        for name in code.co_names:
            if name not in allowed_names:
                return f"Error: Function '{name}' is not allowed."
                
        result = eval(code, {"__builtins__": {}}, allowed_names)
        return f"{result}"
        
    except SyntaxError:
        return f"Error: Invalid syntax in expression '{expression}'"
    except ZeroDivisionError:
        return "Error: Division by zero"
    except Exception as e:
        return f"Error: {str(e)}"