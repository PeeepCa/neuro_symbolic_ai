"""MCP Server implementation with plugin system."""

from typing import Dict, List, Any, Callable, Optional, Union
import yaml
import importlib
import inspect
from pathlib import Path
from utils.logging import get_logger

logger = get_logger(__name__)


class MCPServer:
    """Model Context Protocol Server for tool integration."""
    
    def __init__(self, config_path: Union[str, Dict] = "config.yaml"):
        """
        Initialize the MCP server.
        
        Args:
            config_path: Path to configuration file OR configuration dictionary
        """
        if isinstance(config_path, dict):
            self.config = config_path
        else:
            self.config = self._load_config(config_path)
        self.mcp_config = self.config['mcp_server']
        self.tools = {}
        self.tool_schemas = {}
        self.resource_handlers = {}
        
        # Load tools
        self._load_tools()
        
        logger.info(f"MCPServer initialized with {len(self.tools)} tools")
    
    def _load_config(self, config_path: str) -> dict:
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def _load_tools(self) -> None:
        """Load all tools from the tools directory."""
        tools_path = Path(self.mcp_config['tools_path'])
        enabled_tools = self.mcp_config.get('enabled_tools', [])
        
        if not tools_path.exists():
            logger.warning(f"Tools path does not exist: {tools_path}")
            return
        
        # Determine which modules to load
        modules_to_load = []
        
        if enabled_tools:
            # Load explicitly enabled tools
            modules_to_load = enabled_tools
        else:
            # Auto-discover tools
            logger.info(f"Auto-discovering tools in {tools_path}")
            for file_path in tools_path.glob("*_tools.py"):
                modules_to_load.append(file_path.stem)
        
        # Load each tool module
        for tool_module in modules_to_load:
            try:
                module_path = f"mcp_server.tools.{tool_module}"
                module = importlib.import_module(module_path)
                
                # Find all tool functions in the module
                for name, obj in inspect.getmembers(module):
                    if inspect.isfunction(obj):
                        if hasattr(obj, '__mcp_tool__'):
                            tool_name = getattr(obj, '__tool_name__', name)
                            self.register_tool(tool_name, obj)
                        elif hasattr(obj, '__mcp_resource__'):
                            scheme = getattr(obj, '__resource_scheme__')
                            self.register_resource_handler(scheme, obj)
                
                logger.info(f"Loaded plugins from {tool_module}")
            
            except Exception as e:
                logger.error(f"Failed to load tool module {tool_module}: {e}")
    
    def register_tool(
        self,
        name: str,
        function: Callable,
        schema: Optional[Dict] = None
    ) -> None:
        """
        Register a tool function.
        
        Args:
            name: Tool name
            function: Tool function
            schema: Optional JSON schema for the tool
        """
        self.tools[name] = function
        
        # Extract schema from function docstring if not provided
        if schema is None:
            schema = self._extract_schema_from_function(function)
        
        self.tool_schemas[name] = schema
        logger.info(f"Registered tool: {name}")
    
    def _extract_schema_from_function(self, function: Callable) -> Dict:
        """Extract schema from function signature and docstring."""
        sig = inspect.signature(function)
        doc = inspect.getdoc(function) or ""
        
        parameters = {}
        for param_name, param in sig.parameters.items():
            param_type = "string"  # Default type
            
            if param.annotation != inspect.Parameter.empty:
                if param.annotation == int:
                    param_type = "integer"
                elif param.annotation == float:
                    param_type = "number"
                elif param.annotation == bool:
                    param_type = "boolean"
                elif param.annotation == list:
                    param_type = "array"
                elif param.annotation == dict:
                    param_type = "object"
            
            parameters[param_name] = {
                "type": param_type,
                "required": param.default == inspect.Parameter.empty
            }
        
        return {
            "name": function.__name__,
            "description": doc.split('\n')[0] if doc else "",
            "parameters": parameters
        }
    
    def call_tool(self, tool_name: str, **kwargs) -> Any:
        """
        Call a registered tool.
        
        Args:
            tool_name: Name of the tool to call
            **kwargs: Tool parameters
        
        Returns:
            Tool execution result
        """
        if tool_name not in self.tools:
            raise ValueError(f"Unknown tool: {tool_name}")
        
        try:
            logger.info(f"Calling tool: {tool_name}")
            result = self.tools[tool_name](**kwargs)
            return result
        
        except Exception as e:
            logger.error(f"Error calling tool {tool_name}: {e}")
            raise
    
    def list_tools(self) -> List[Dict]:
        """
        List all available tools with their schemas.
        
        Returns:
            List of tool information dictionaries
        """
        return [
            {
                "name": name,
                "schema": schema
            }
            for name, schema in self.tool_schemas.items()
        ]
    
    def get_tool_schema(self, tool_name: str) -> Optional[Dict]:
        """Get schema for a specific tool."""
        return self.tool_schemas.get(tool_name)

    def register_resource_handler(self, scheme: str, handler: Callable) -> None:
        """Register a handler for a resource scheme."""
        self.resource_handlers[scheme] = handler
        logger.info(f"Registered resource handler for scheme: {scheme}")

    def read_resource(self, uri: str) -> tuple[bytes, str]:
        """
        Read a resource by URI.
        
        Args:
            uri: Resource URI (e.g. optician://path/to/img.jpg)
            
        Returns:
            Tuple of (content_bytes, mime_type)
        """
        if "://" not in uri:
            raise ValueError(f"Invalid URI format: {uri}")
            
        scheme = uri.split("://")[0]
        
        if scheme not in self.resource_handlers:
            raise ValueError(f"No handler registered for scheme: {scheme}")
            
        return self.resource_handlers[scheme](uri)


# Decorator for marking functions as MCP tools
def mcp_tool(name: Optional[str] = None):
    """
    Decorator to mark a function as an MCP tool.
    
    Args:
        name: Optional custom name for the tool
    """
    def decorator(func):
        func.__mcp_tool__ = True
        func.__tool_name__ = name or func.__name__
        return func
    return decorator


# Decorator for marking functions as MCP resource handlers
def mcp_resource(scheme: str):
    """
    Decorator to mark a function as an MCP resource handler.
    
    Args:
        scheme: URI scheme to handle (e.g. 'optician')
    """
    def decorator(func):
        func.__mcp_resource__ = True
        func.__resource_scheme__ = scheme
        return func
    return decorator
