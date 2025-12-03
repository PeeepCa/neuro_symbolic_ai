"""Database tools for MCP server."""

import sqlite3
from typing import List, Dict, Any, Optional
from pathlib import Path
from mcp_server.server import mcp_tool
from utils.logging import get_logger

logger = get_logger(__name__)


@mcp_tool(name="query_sqlite")
def query_sqlite(database_path: str, query: str, parameters: Optional[tuple] = None) -> List[Dict[str, Any]]:
    """
    Execute a SQLite query.
    
    Args:
        database_path: Path to SQLite database file
        query: SQL query to execute
        parameters: Optional query parameters
    
    Returns:
        Query results as list of dictionaries
    """
    try:
        db_path = Path(database_path)
        
        if not db_path.exists():
            raise FileNotFoundError(f"Database not found: {database_path}")
        
        logger.info(f"Executing SQLite query on: {database_path}")
        
        conn = sqlite3.connect(db_path)
        conn.row_factory = sqlite3.Row  # Return rows as dictionaries
        cursor = conn.cursor()
        
        if parameters:
            cursor.execute(query, parameters)
        else:
            cursor.execute(query)
        
        # Fetch results
        rows = cursor.fetchall()
        results = [dict(row) for row in rows]
        
        conn.commit()
        conn.close()
        
        logger.info(f"Query returned {len(results)} rows")
        return results
    
    except Exception as e:
        logger.error(f"Error executing SQLite query: {e}")
        raise


@mcp_tool(name="create_sqlite_table")
def create_sqlite_table(database_path: str, table_name: str, schema: Dict[str, str]) -> Dict[str, Any]:
    """
    Create a table in SQLite database.
    
    Args:
        database_path: Path to SQLite database file
        table_name: Name of the table to create
        schema: Dictionary mapping column names to types
    
    Returns:
        Operation result
    """
    try:
        db_path = Path(database_path)
        db_path.parent.mkdir(parents=True, exist_ok=True)
        
        logger.info(f"Creating table {table_name} in: {database_path}")
        
        # Build CREATE TABLE statement
        columns = ", ".join([f"{col} {dtype}" for col, dtype in schema.items()])
        query = f"CREATE TABLE IF NOT EXISTS {table_name} ({columns})"
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        cursor.execute(query)
        conn.commit()
        conn.close()
        
        logger.info(f"Table {table_name} created successfully")
        
        return {
            "success": True,
            "database": str(db_path),
            "table": table_name
        }
    
    except Exception as e:
        logger.error(f"Error creating table: {e}")
        raise


@mcp_tool(name="insert_sqlite_data")
def insert_sqlite_data(database_path: str, table_name: str, data: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Insert data into SQLite table.
    
    Args:
        database_path: Path to SQLite database file
        table_name: Name of the table
        data: List of dictionaries containing row data
    
    Returns:
        Operation result
    """
    try:
        db_path = Path(database_path)
        
        if not db_path.exists():
            raise FileNotFoundError(f"Database not found: {database_path}")
        
        if not data:
            return {"success": True, "rows_inserted": 0}
        
        logger.info(f"Inserting {len(data)} rows into {table_name}")
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Get column names from first row
        columns = list(data[0].keys())
        placeholders = ", ".join(["?" for _ in columns])
        column_names = ", ".join(columns)
        
        query = f"INSERT INTO {table_name} ({column_names}) VALUES ({placeholders})"
        
        # Insert each row
        for row in data:
            values = [row[col] for col in columns]
            cursor.execute(query, values)
        
        conn.commit()
        conn.close()
        
        logger.info(f"Inserted {len(data)} rows successfully")
        
        return {
            "success": True,
            "rows_inserted": len(data),
            "table": table_name
        }
    
    except Exception as e:
        logger.error(f"Error inserting data: {e}")
        raise


@mcp_tool(name="get_sqlite_schema")
def get_sqlite_schema(database_path: str) -> Dict[str, List[Dict[str, str]]]:
    """
    Get schema information for all tables in a SQLite database.
    
    Args:
        database_path: Path to SQLite database file
    
    Returns:
        Dictionary mapping table names to their schemas
    """
    try:
        db_path = Path(database_path)
        
        if not db_path.exists():
            raise FileNotFoundError(f"Database not found: {database_path}")
        
        logger.info(f"Getting schema for: {database_path}")
        
        conn = sqlite3.connect(db_path)
        cursor = conn.cursor()
        
        # Get all table names
        cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
        tables = [row[0] for row in cursor.fetchall()]
        
        schema = {}
        
        for table in tables:
            cursor.execute(f"PRAGMA table_info({table})")
            columns = cursor.fetchall()
            
            schema[table] = [
                {
                    "name": col[1],
                    "type": col[2],
                    "not_null": bool(col[3]),
                    "default": col[4],
                    "primary_key": bool(col[5])
                }
                for col in columns
            ]
        
        conn.close()
        
        logger.info(f"Retrieved schema for {len(tables)} tables")
        return schema
    
    except Exception as e:
        logger.error(f"Error getting schema: {e}")
        raise
