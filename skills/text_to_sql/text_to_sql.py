"""
Text-to-SQL implementations with different levels of sophistication.

This module provides various approaches to natural language to SQL conversion,
from basic prompting to advanced RAG-enhanced systems with self-improvement.
"""

import logging
import sqlite3
import pandas as pd
from typing import List, Dict, Any, Tuple, Optional, Union
import anthropic
import os
import re

from .schema_manager import SchemaManager

logger = logging.getLogger(__name__)


class BaseTextToSQL:
    """Base class for text-to-SQL systems."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022"):
        """
        Initialize text-to-SQL system.
        
        Args:
            api_key: Anthropic API key. If None, uses ANTHROPIC_API_KEY env var.
            model: Claude model to use.
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key is required")
            
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.model = model
        self.schema_manager = None
    
    def connect_database(self, db_path: str) -> None:
        """Connect to a database and initialize schema manager."""
        self.schema_manager = SchemaManager(db_path)
        logger.info(f"Connected to database: {db_path}")
    
    def generate_sql(self, query: str) -> str:
        """Generate SQL from natural language query."""
        raise NotImplementedError
    
    def execute_sql(self, sql: str) -> Union[pd.DataFrame, str]:
        """Execute SQL query and return results."""
        if not self.schema_manager:
            raise ValueError("Database not connected. Call connect_database() first.")
        
        try:
            return self.schema_manager.execute_query(sql)
        except Exception as e:
            logger.error(f"Error executing SQL: {e}")
            return f"Error: {str(e)}"
    
    def query(self, natural_language_query: str) -> Tuple[str, Union[pd.DataFrame, str]]:
        """
        Convert natural language to SQL and execute.
        
        Args:
            natural_language_query: Natural language query.
            
        Returns:
            Tuple of (generated_sql, query_results).
        """
        sql = self.generate_sql(natural_language_query)
        results = self.execute_sql(sql)
        return sql, results


class BasicTextToSQL(BaseTextToSQL):
    """Basic text-to-SQL implementation using simple prompting."""
    
    def generate_sql(self, query: str) -> str:
        """Generate SQL using basic prompting."""
        if not self.schema_manager:
            raise ValueError("Database not connected. Call connect_database() first.")
        
        schema = self.schema_manager.get_schema_info()
        
        prompt = f"""
        You are an AI assistant that converts natural language queries into SQL.
        Given the following SQL database schema:

        <schema>
        {schema}
        </schema>

        Convert the following natural language query into SQL:
        <query>
        {query}
        </query>

        Provide only the SQL query in your response, enclosed within <sql> tags.
        """
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1000,
                temperature=0,
                messages=[{"role": "user", "content": prompt}]
            )
            
            content = response.content[0].text.strip()
            
            # Extract SQL from response
            if '<sql>' in content and '</sql>' in content:
                sql = content.split('<sql>')[1].split('</sql>')[0].strip()
            else:
                sql = content
                
            return sql
            
        except Exception as e:
            logger.error(f"Error generating SQL: {e}")
            raise


class EnhancedTextToSQL(BaseTextToSQL):
    """Enhanced text-to-SQL with examples and chain-of-thought."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022"):
        super().__init__(api_key, model)
        self.examples = self._get_default_examples()
    
    def _get_default_examples(self) -> str:
        """Get default examples for few-shot learning."""
        return """
        <example>
        <query>List all employees in the HR department.</query>
        <thought_process>
        1. We need to join the employees and departments tables.
        2. We'll match employees.department_id with departments.id.
        3. We'll filter for the HR department.
        4. We only need to return the employee names.
        </thought_process>
        <sql>SELECT e.name FROM employees e JOIN departments d ON e.department_id = d.id WHERE d.name = 'HR';</sql>
        </example>

        <example>
        <query>What is the average salary of employees hired in 2022?</query>
        <thought_process>
        1. We need to work with the employees table.
        2. We need to filter for employees hired in 2022.
        3. We'll extract the year from the hire_date.
        4. We'll calculate the average of the salary column for the filtered rows.
        </thought_process>
        <sql>SELECT AVG(salary) FROM employees WHERE strftime('%Y', hire_date) = '2022';</sql>
        </example>
        """
    
    def add_example(self, query: str, sql: str, thought_process: Optional[str] = None) -> None:
        """Add a custom example for few-shot learning."""
        if thought_process is None:
            thought_process = "Example provided by user"
        
        example = f"""
        <example>
        <query>{query}</query>
        <thought_process>{thought_process}</thought_process>
        <sql>{sql}</sql>
        </example>
        """
        
        self.examples += example
    
    def generate_sql(self, query: str) -> str:
        """Generate SQL using enhanced prompting with examples and chain-of-thought."""
        if not self.schema_manager:
            raise ValueError("Database not connected. Call connect_database() first.")
        
        schema = self.schema_manager.get_schema_info()
        
        prompt = f"""You are an AI assistant that converts natural language queries into SQL.
        Given the following SQL database schema:

        <schema>
        {schema}
        </schema>

        Here are some examples of natural language queries, thought processes, and their corresponding SQL:

        <examples>
        {self.examples}
        </examples>

        Now, convert the following natural language query into SQL:
        <query>
        {query}
        </query>

        Within <thought_process> tags, explain your thought process for creating the SQL query.
        Then, within <sql> tags, provide your output SQL query.
        """
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                temperature=0,
                messages=[{"role": "user", "content": prompt}]
            )
            
            content = response.content[0].text.strip()
            
            # Extract SQL from response
            if '<sql>' in content and '</sql>' in content:
                sql = content.split('<sql>')[1].split('</sql>')[0].strip()
            else:
                # Fallback: try to find SQL-like content
                lines = content.split('\n')
                sql_lines = [line for line in lines if any(keyword in line.upper() for keyword in ['SELECT', 'INSERT', 'UPDATE', 'DELETE'])]
                sql = '\n'.join(sql_lines) if sql_lines else content
                
            return sql
            
        except Exception as e:
            logger.error(f"Error generating SQL: {e}")
            raise


class RAGTextToSQL(EnhancedTextToSQL):
    """RAG-enhanced text-to-SQL system for complex schemas."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022"):
        super().__init__(api_key, model)
        self.vector_db = None
    
    def _initialize_vector_db(self) -> None:
        """Initialize vector database with schema information."""
        if not self.schema_manager:
            raise ValueError("Database not connected")
        
        # This is a simplified implementation - in practice you'd use a proper vector DB
        schema_elements = self.schema_manager.get_schema_elements()
        logger.info(f"Initialized vector DB with {len(schema_elements)} schema elements")
    
    def _get_relevant_schema(self, query: str, k: int = 10) -> str:
        """Get relevant schema information based on query."""
        if not self.schema_manager:
            raise ValueError("Database not connected")
        
        # Simplified implementation - returns full schema for now
        # In production, this would use semantic search over schema elements
        return self.schema_manager.get_schema_info()
    
    def generate_sql(self, query: str) -> str:
        """Generate SQL using RAG to find relevant schema information."""
        if not self.schema_manager:
            raise ValueError("Database not connected. Call connect_database() first.")
        
        # Get relevant schema (simplified - in practice would use vector search)
        relevant_schema = self._get_relevant_schema(query)
        
        prompt = f"""You are an AI assistant that converts natural language queries into SQL.
        Given the following relevant SQL database schema information:

        <schema>
        {relevant_schema}
        </schema>

        Here are some examples of natural language queries, thought processes, and their corresponding SQL:

        <examples>
        {self.examples}
        </examples>

        Now, convert the following natural language query into SQL:
        <query>
        {query}
        </query>

        Within <thought_process> tags, explain your thought process for creating the SQL query.
        Then, within <sql> tags, provide your output SQL query.
        """
        
        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1500,
                temperature=0,
                messages=[{"role": "user", "content": prompt}]
            )
            
            content = response.content[0].text.strip()
            
            # Extract SQL from response
            if '<sql>' in content and '</sql>' in content:
                sql = content.split('<sql>')[1].split('</sql>')[0].strip()
            else:
                # Fallback parsing
                lines = content.split('\n')
                sql_lines = [line for line in lines if any(keyword in line.upper() for keyword in ['SELECT', 'INSERT', 'UPDATE', 'DELETE'])]
                sql = '\n'.join(sql_lines) if sql_lines else content
                
            return sql
            
        except Exception as e:
            logger.error(f"Error generating SQL: {e}")
            raise


class SelfImprovingTextToSQL(RAGTextToSQL):
    """Self-improving text-to-SQL system with error correction."""
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-5-sonnet-20241022",
                 max_attempts: int = 3):
        super().__init__(api_key, model)
        self.max_attempts = max_attempts
    
    def _execute_with_feedback(self, sql: str) -> Tuple[bool, Union[pd.DataFrame, str], str]:
        """Execute SQL and provide feedback."""
        try:
            result = self.execute_sql(sql)
            if isinstance(result, str) and "Error:" in result:
                return False, None, result
            return True, result, "Query executed successfully."
        except Exception as e:
            return False, None, str(e)
    
    def generate_sql(self, query: str) -> str:
        """Generate SQL with self-improvement loop."""
        feedback = None
        sql = None
        
        for attempt in range(self.max_attempts):
            if attempt == 0:
                # First attempt: use standard RAG approach
                sql = super().generate_sql(query)
            else:
                # Subsequent attempts: incorporate feedback
                prompt = f"""
                The previous SQL query resulted in this error: {feedback}
                
                Original query: {sql}
                Natural language request: {query}
                
                Analyze the error and provide an improved SQL query.
                Within <thought_process> tags, explain what went wrong and how you're fixing it.
                Then provide the corrected SQL within <sql> tags.
                
                Database schema:
                {self.schema_manager.get_schema_info() if self.schema_manager else ""}
                """
                
                try:
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=1500,
                        temperature=0,
                        messages=[{"role": "user", "content": prompt}]
                    )
                    
                    content = response.content[0].text.strip()
                    if '<sql>' in content and '</sql>' in content:
                        sql = content.split('<sql>')[1].split('</sql>')[0].strip()
                    else:
                        # If no SQL tags, try to extract SQL
                        sql = content
                        
                except Exception as e:
                    logger.error(f"Error generating improved SQL: {e}")
                    break
            
            logger.debug(f"Attempt {attempt + 1}: {sql}")
            
            # Test the SQL
            success, result, feedback = self._execute_with_feedback(sql)
            if success:
                logger.info(f"SQL generated successfully on attempt {attempt + 1}")
                return sql
            else:
                logger.warning(f"Attempt {attempt + 1} failed: {feedback}")
        
        logger.error("Maximum attempts reached. Could not generate valid SQL.")
        return sql  # Return the last attempt even if it failed
    
    def query_with_improvement(self, natural_language_query: str) -> Tuple[str, Union[pd.DataFrame, str], List[str]]:
        """
        Query with self-improvement and return attempt history.
        
        Returns:
            Tuple of (final_sql, results, attempt_history).
        """
        attempt_history = []
        
        # Override the generate_sql method to capture attempts
        original_method = self.generate_sql
        
        def capture_attempts(query):
            feedback = None
            sql = None
            
            for attempt in range(self.max_attempts):
                if attempt == 0:
                    sql = super(SelfImprovingTextToSQL, self).generate_sql(query)
                else:
                    # ... (same improvement logic as above)
                    pass
                
                attempt_history.append(f"Attempt {attempt + 1}: {sql}")
                
                success, result, feedback = self._execute_with_feedback(sql)
                if success:
                    return sql
                else:
                    attempt_history.append(f"Error: {feedback}")
            
            return sql
        
        # Generate SQL with improvement
        sql = self.generate_sql(natural_language_query)
        results = self.execute_sql(sql)
        
        return sql, results, attempt_history