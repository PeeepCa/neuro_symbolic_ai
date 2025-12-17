"""Time and date tools for MCP server."""

from datetime import datetime, timedelta
import time
from typing import Dict, Optional, Union
import pytz
from mcp_server.server import mcp_tool
from utils.logging import get_logger

logger = get_logger(__name__)


def _get_local_timezone() -> str:
    """Get the local system timezone name."""
    try:
        import tzlocal
        return str(tzlocal.get_localzone())
    except ImportError:
        # Fallback: use system offset to find timezone
        offset = time.timezone if time.daylight == 0 else time.altzone
        hours = -offset // 3600
        if hours >= 0:
            return f"Etc/GMT-{hours}" if hours > 0 else "UTC"
        else:
            return f"Etc/GMT+{-hours}"


@mcp_tool(name="get_current_time")
def get_current_time(timezone: str = "local", fmt: str = "%H:%M:%S") -> str:
    """
    Get current time in specified timezone.
    
    Args:
        timezone: Timezone string (default: local system timezone)
        fmt: Output format (default: %H:%M:%S)
    
    Returns:
        Formatted time string
    """
    try:
        if timezone == "local":
            timezone = _get_local_timezone()
        tz = pytz.timezone(timezone)
        now = datetime.now(tz)
        return now.strftime(fmt)
    except Exception as e:
        logger.error(f"Error getting time: {e}")
        return str(e)


@mcp_tool(name="get_current_date")
def get_current_date(timezone: str = "local", fmt: str = "%Y-%m-%d") -> str:
    """
    Get current date in specified timezone.
    
    Args:
        timezone: Timezone string (default: local system timezone)
        fmt: Output format (default: %Y-%m-%d)
    
    Returns:
        Formatted date string
    """
    try:
        if timezone == "local":
            timezone = _get_local_timezone()
        tz = pytz.timezone(timezone)
        now = datetime.now(tz)
        return now.strftime(fmt)
    except Exception as e:
        logger.error(f"Error getting date: {e}")
        return str(e)


@mcp_tool(name="get_datetime")
def get_datetime(timezone: str = "local") -> Dict[str, Union[str, int, float]]:
    """
    Get detailed date and time info.
    
    Args:
        timezone: Timezone string (default: local system timezone)
    
    Returns:
        Dictionary with ISO formatted string, timestamp, etc.
    """
    try:
        if timezone == "local":
            timezone = _get_local_timezone()
        tz = pytz.timezone(timezone)
        now = datetime.now(tz)
        
        return {
            "iso": now.isoformat(),
            "timestamp": now.timestamp(),
            "timezone": timezone,
            "year": now.year,
            "month": now.month,
            "day": now.day,
            "hour": now.hour,
            "minute": now.minute,
            "second": now.second,
            "weekday": now.strftime("%A")
        }
    except Exception as e:
        logger.error(f"Error getting datetime info: {e}")
        raise


@mcp_tool(name="convert_time")
def convert_time(
    dt_str: str, 
    from_tz: str = "UTC", 
    to_tz: str = "UTC", 
    fmt: str = "%Y-%m-%d %H:%M:%S"
) -> str:
    """
    Convert time between timezones.
    
    Args:
        dt_str: Date time string to convert (must match format or try auto-parse)
        from_tz: Source timezone
        to_tz: Target timezone
        fmt: Input/Output format
        
    Returns:
        Converted time string
    """
    try:
        # Simple parsing using format
        source_tz = pytz.timezone(from_tz)
        target_tz = pytz.timezone(to_tz)
        
        # Try to parse
        try:
            dt = datetime.strptime(dt_str, fmt)
        except ValueError:
             # Fallback to ISO format if custom format fails
             dt = datetime.fromisoformat(dt_str)

        # Localize
        if dt.tzinfo is None:
            dt = source_tz.localize(dt)
        
        # Convert
        converted = dt.astimezone(target_tz)
        
        return converted.strftime(fmt)
    except Exception as e:
        logger.error(f"Error converting time: {e}")
        return str(e)
