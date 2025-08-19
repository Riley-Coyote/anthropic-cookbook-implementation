"""
Database schema management for text-to-SQL systems.

This module provides utilities for extracting and managing database schema
information for use in text-to-SQL conversion.
"""

import sqlite3
import pandas as pd
import logging
from typing import List, Dict, Any, Optional
from pathlib import Path

logger = logging.getLogger(__name__)


class SchemaManager:
    """
    Manages database schema information for text-to-SQL systems.
    """
    
    def __init__(self, db_path: str):
        """
        Initialize schema manager.
        
        Args:
            db_path: Path to SQLite database file.
        """
        self.db_path = Path(db_path)
        if not self.db_path.exists():
            raise FileNotFoundError(f"Database file not found: {db_path}")
        
        self._schema_cache = None
        self._table_cache = {}
    
    def get_schema_info(self) -> str:
        """
        Get formatted schema information.
        
        Returns:
            Formatted string with table and column information.
        """
        if self._schema_cache is None:
            self._build_schema_cache()
        
        return self._schema_cache
    
    def _build_schema_cache(self) -> None:
        """Build and cache schema information."""
        schema_info = []
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Get all tables
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = cursor.fetchall()
            
            for (table_name,) in tables:
                # Get columns for this table
                cursor.execute(f"PRAGMA table_info({table_name})")
                columns = cursor.fetchall()
                
                table_info = f"Table: {table_name}\n"
                for col in columns:
                    col_name, col_type = col[1], col[2]
                    primary_key = " (PRIMARY KEY)" if col[5] else ""
                    not_null = " NOT NULL" if col[3] else ""
                    table_info += f"  - {col_name} ({col_type}){primary_key}{not_null}\n"
                
                # Get foreign keys
                cursor.execute(f"PRAGMA foreign_key_list({table_name})")
                foreign_keys = cursor.fetchall()
                
                if foreign_keys:
                    table_info += "  Foreign Keys:\n"
                    for fk in foreign_keys:
                        table_info += f"    - {fk[3]} -> {fk[2]}.{fk[4]}\n"
                
                schema_info.append(table_info)
        
        self._schema_cache = "\n".join(schema_info)
    
    def get_schema_elements(self) -> List[Dict[str, Any]]:
        """
        Get schema elements for vector database indexing.
        
        Returns:
            List of schema elements with metadata.
        """
        elements = []
        
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Get all tables
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            tables = cursor.fetchall()
            
            for (table_name,) in tables:
                # Add table element
                elements.append({
                    "text": f"Table: {table_name}",
                    "metadata": {
                        "type": "table",
                        "table": table_name,
                        "column": None
                    }
                })
                
                # Get columns for this table
                cursor.execute(f"PRAGMA table_info({table_name})")
                columns = cursor.fetchall()
                
                for col in columns:
                    col_name, col_type = col[1], col[2]
                    elements.append({
                        "text": f"Table: {table_name}, Column: {col_name}, Type: {col_type}",
                        "metadata": {
                            "type": "column",
                            "table": table_name,
                            "column": col_name,
                            "data_type": col_type
                        }
                    })
        
        return elements
    
    def get_table_sample(self, table_name: str, limit: int = 5) -> Optional[pd.DataFrame]:
        """
        Get sample data from a table.
        
        Args:
            table_name: Name of the table.
            limit: Number of rows to sample.
            
        Returns:
            DataFrame with sample data or None if error.
        """
        if table_name in self._table_cache:
            return self._table_cache[table_name]
        
        try:
            with sqlite3.connect(self.db_path) as conn:
                query = f"SELECT * FROM {table_name} LIMIT {limit}"
                df = pd.read_sql_query(query, conn)
                self._table_cache[table_name] = df
                return df
        except Exception as e:
            logger.error(f"Error getting table sample for {table_name}: {e}")
            return None
    
    def get_table_info(self, table_name: str) -> Dict[str, Any]:
        """
        Get detailed information about a specific table.
        
        Args:
            table_name: Name of the table.
            
        Returns:
            Dictionary with table information.
        """
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Get column information
            cursor.execute(f"PRAGMA table_info({table_name})")
            columns = cursor.fetchall()
            
            # Get foreign keys
            cursor.execute(f"PRAGMA foreign_key_list({table_name})")
            foreign_keys = cursor.fetchall()
            
            # Get row count
            cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
            row_count = cursor.fetchone()[0]
            
            return {
                "name": table_name,
                "columns": [
                    {
                        "name": col[1],
                        "type": col[2],
                        "not_null": bool(col[3]),
                        "default_value": col[4],
                        "primary_key": bool(col[5])
                    }
                    for col in columns
                ],
                "foreign_keys": [
                    {
                        "column": fk[3],
                        "references_table": fk[2],
                        "references_column": fk[4]
                    }
                    for fk in foreign_keys
                ],
                "row_count": row_count
            }
    
    def execute_query(self, sql: str) -> pd.DataFrame:
        """
        Execute a SQL query and return results.
        
        Args:
            sql: SQL query to execute.
            
        Returns:
            DataFrame with query results.
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                return pd.read_sql_query(sql, conn)
        except Exception as e:
            logger.error(f"Error executing query: {e}")
            raise
    
    def validate_sql(self, sql: str) -> Tuple[bool, Optional[str]]:
        """
        Validate SQL syntax without executing.
        
        Args:
            sql: SQL query to validate.
            
        Returns:
            Tuple of (is_valid, error_message).
        """
        try:
            with sqlite3.connect(self.db_path) as conn:
                cursor = conn.cursor()
                # Use EXPLAIN to validate syntax without executing
                cursor.execute(f"EXPLAIN {sql}")
                return True, None
        except Exception as e:
            return False, str(e)
    
    def get_database_stats(self) -> Dict[str, Any]:
        """Get overall database statistics."""
        with sqlite3.connect(self.db_path) as conn:
            cursor = conn.cursor()
            
            # Get table count
            cursor.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'")
            table_count = cursor.fetchone()[0]
            
            # Get total row count across all tables
            cursor.execute("SELECT name FROM sqlite_master WHERE type='table'")
            tables = cursor.fetchall()
            
            total_rows = 0
            for (table_name,) in tables:
                cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
                total_rows += cursor.fetchone()[0]
            
            return {
                "database_path": str(self.db_path),
                "table_count": table_count,
                "total_rows": total_rows,
                "database_size_mb": self.db_path.stat().st_size / (1024 * 1024)
            }