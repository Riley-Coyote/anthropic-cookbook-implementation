"""
SQL Query Generator
==================

A production-ready system for generating SQL queries from natural language questions.
Supports schema validation, query safety checking, and multiple database types.
"""

import re
import logging
import time
import sqlite3
from dataclasses import dataclass
from typing import Dict, List, Optional, Any, Union, Tuple
from anthropic import Anthropic
from enum import Enum


class DatabaseType(Enum):
    """Supported database types"""
    SQLITE = "sqlite"
    POSTGRESQL = "postgresql"
    MYSQL = "mysql"
    SQLSERVER = "sqlserver"


@dataclass
class TableSchema:
    """Database table schema information"""
    name: str
    columns: List[Dict[str, str]]  # [{"name": "id", "type": "INTEGER", "nullable": False}]
    primary_keys: List[str] = None
    foreign_keys: List[Dict[str, str]] = None  # [{"column": "user_id", "references": "users.id"}]
    description: Optional[str] = None


@dataclass
class DatabaseSchema:
    """Complete database schema"""
    tables: Dict[str, TableSchema]
    database_type: DatabaseType = DatabaseType.SQLITE
    description: Optional[str] = None


@dataclass
class QueryResult:
    """Result of SQL query generation"""
    query: str
    explanation: Optional[str] = None
    confidence: float = 0.0
    safety_warnings: List[str] = None
    execution_result: Optional[List[Tuple]] = None
    generation_time: Optional[float] = None
    metadata: Optional[Dict[str, Any]] = None


class SQLQueryGenerator:
    """
    Production-ready SQL query generator from natural language.
    
    Features:
    - Natural language to SQL conversion
    - Schema-aware query generation
    - Query safety validation
    - Multiple database dialect support
    - Query execution and validation
    - Comprehensive error handling
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-opus-20240229",
        database_type: DatabaseType = DatabaseType.SQLITE,
        max_retries: int = 3
    ):
        """
        Initialize the SQL query generator.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use
            database_type: Target database type
            max_retries: Maximum retry attempts for API calls
        """
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.database_type = database_type
        self.max_retries = max_retries
        
        # Setup logging
        self.logger = logging.getLogger(__name__)
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter(
                '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
            )
            handler.setFormatter(formatter)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)
    
    def _format_schema_for_prompt(self, schema: DatabaseSchema) -> str:
        """Format database schema for inclusion in prompts"""
        schema_text = ""
        
        for table_name, table in schema.tables.items():
            schema_text += f"\nCREATE TABLE {table_name} (\n"
            
            column_definitions = []
            for col in table.columns:
                col_def = f"  {col['name']} {col['type']}"
                if col.get('nullable', True) is False:
                    col_def += " NOT NULL"
                if col.get('primary_key', False):
                    col_def += " PRIMARY KEY"
                column_definitions.append(col_def)
            
            schema_text += ",\n".join(column_definitions)
            
            # Add foreign key constraints
            if table.foreign_keys:
                for fk in table.foreign_keys:
                    schema_text += f",\n  FOREIGN KEY ({fk['column']}) REFERENCES {fk['references']}"
            
            schema_text += "\n);\n"
            
            # Add table description as comment
            if table.description:
                schema_text += f"-- {table.description}\n"
        
        return schema_text.strip()
    
    def _build_query_prompt(self, question: str, schema: DatabaseSchema) -> str:
        """Build the prompt for SQL query generation"""
        schema_text = self._format_schema_for_prompt(schema)
        
        database_specific_notes = {
            DatabaseType.SQLITE: "Use SQLite syntax. Note that SQLite is case-insensitive for keywords.",
            DatabaseType.POSTGRESQL: "Use PostgreSQL syntax. Use double quotes for case-sensitive identifiers.",
            DatabaseType.MYSQL: "Use MySQL syntax. Use backticks for identifiers if needed.",
            DatabaseType.SQLSERVER: "Use SQL Server syntax. Use square brackets for identifiers if needed."
        }
        
        prompt = f"""Here is the schema for a {self.database_type.value} database:

{schema_text}

{database_specific_notes.get(self.database_type, "")}

Given this schema, generate a SQL query to answer the following question. 

Guidelines:
- Only output the SQL query, nothing else
- Use proper SQL syntax for {self.database_type.value}
- Be precise with column names and table names
- Use appropriate JOINs when needed
- Include WHERE clauses for filtering when appropriate
- Use aggregate functions (COUNT, SUM, AVG, etc.) when the question implies aggregation
- Order results when it makes sense

Question: {question}

SQL Query:"""
        
        return prompt
    
    def _build_explanation_prompt(self, question: str, query: str, schema: DatabaseSchema) -> str:
        """Build prompt for generating query explanation"""
        schema_text = self._format_schema_for_prompt(schema)
        
        prompt = f"""Here is a SQL query and the database schema it operates on:

Schema:
{schema_text}

Query:
{query}

Original Question: {question}

Please provide a clear, concise explanation of what this SQL query does and how it answers the original question. Focus on:
1. Which tables are being queried
2. What data is being selected
3. Any filtering, joining, or aggregation being performed
4. How the results relate to the original question

Explanation:"""
        
        return prompt
    
    def _extract_sql_query(self, response_text: str) -> str:
        """Extract SQL query from Claude's response"""
        # Remove common prefixes and suffixes
        response_text = response_text.strip()
        
        # Remove markdown code blocks
        if "```sql" in response_text:
            match = re.search(r'```sql\s*(.*?)\s*```', response_text, re.DOTALL)
            if match:
                return match.group(1).strip()
        elif "```" in response_text:
            match = re.search(r'```\s*(.*?)\s*```', response_text, re.DOTALL)
            if match:
                return match.group(1).strip()
        
        # Remove common prefixes
        prefixes_to_remove = [
            "SQL Query:",
            "Query:",
            "Here's the SQL query:",
            "The SQL query is:",
        ]
        
        for prefix in prefixes_to_remove:
            if response_text.startswith(prefix):
                response_text = response_text[len(prefix):].strip()
                break
        
        # Clean up the query
        lines = [line.strip() for line in response_text.split('\n') if line.strip()]
        
        # Filter out non-SQL lines
        sql_lines = []
        for line in lines:
            # Skip lines that look like explanations
            if any(line.startswith(phrase) for phrase in ["This query", "The query", "It ", "We "]):
                break
            sql_lines.append(line)
        
        return ' '.join(sql_lines).strip()
    
    def _validate_query_safety(self, query: str) -> List[str]:
        """Validate query for potential safety issues"""
        warnings = []
        query_upper = query.upper()
        
        # Check for potentially dangerous operations
        dangerous_keywords = ['DROP', 'DELETE', 'TRUNCATE', 'ALTER', 'CREATE', 'INSERT', 'UPDATE']
        for keyword in dangerous_keywords:
            if keyword in query_upper:
                warnings.append(f"Query contains potentially dangerous keyword: {keyword}")
        
        # Check for SQL injection patterns
        injection_patterns = [
            r"';",  # SQL injection attempt
            r"--",  # Comment injection
            r"/\*.*\*/",  # Block comment injection
        ]
        
        for pattern in injection_patterns:
            if re.search(pattern, query, re.IGNORECASE):
                warnings.append("Query contains potential SQL injection pattern")
        
        return warnings
    
    def _calculate_confidence(self, query: str, question: str, schema: DatabaseSchema) -> float:
        """Calculate confidence score for the generated query"""
        confidence = 0.7  # Base confidence
        
        # Check if query references actual tables from schema
        query_upper = query.upper()
        table_references = 0
        for table_name in schema.tables.keys():
            if table_name.upper() in query_upper:
                table_references += 1
        
        if table_references > 0:
            confidence += 0.2
        
        # Check for basic SQL structure
        if any(keyword in query_upper for keyword in ['SELECT', 'FROM']):
            confidence += 0.1
        
        # Penalize if query looks incomplete
        if len(query.strip()) < 10:
            confidence -= 0.3
        
        return max(0.0, min(1.0, confidence))
    
    def generate_query(
        self,
        question: str,
        schema: DatabaseSchema,
        include_explanation: bool = True,
        validate_safety: bool = True
    ) -> QueryResult:
        """
        Generate SQL query from natural language question.
        
        Args:
            question: Natural language question
            schema: Database schema
            include_explanation: Whether to generate explanation
            validate_safety: Whether to validate query safety
            
        Returns:
            QueryResult with generated query and metadata
        """
        start_time = time.time()
        
        try:
            self.logger.info(f"Generating SQL query for question: {question[:100]}...")
            
            # Generate query
            query_prompt = self._build_query_prompt(question, schema)
            
            for attempt in range(self.max_retries):
                try:
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=2048,
                        messages=[{"role": "user", "content": query_prompt}]
                    )
                    query_response = response.content[0].text
                    break
                except Exception as e:
                    self.logger.warning(f"Query generation attempt {attempt + 1} failed: {e}")
                    if attempt == self.max_retries - 1:
                        raise
                    time.sleep(2 ** attempt)
            
            # Extract SQL query
            query = self._extract_sql_query(query_response)
            
            # Generate explanation if requested
            explanation = None
            if include_explanation and query:
                try:
                    explanation_prompt = self._build_explanation_prompt(question, query, schema)
                    explanation_response = self.client.messages.create(
                        model=self.model,
                        max_tokens=1024,
                        messages=[{"role": "user", "content": explanation_prompt}]
                    )
                    explanation = explanation_response.content[0].text.strip()
                except Exception as e:
                    self.logger.warning(f"Failed to generate explanation: {e}")
            
            # Validate safety
            safety_warnings = []
            if validate_safety and query:
                safety_warnings = self._validate_query_safety(query)
            
            # Calculate confidence
            confidence = self._calculate_confidence(query, question, schema)
            
            generation_time = time.time() - start_time
            
            result = QueryResult(
                query=query,
                explanation=explanation,
                confidence=confidence,
                safety_warnings=safety_warnings,
                generation_time=generation_time,
                metadata={
                    "model_used": self.model,
                    "database_type": self.database_type.value,
                    "question_length": len(question),
                    "schema_tables": list(schema.tables.keys()),
                    "generation_time": generation_time
                }
            )
            
            self.logger.info(f"Query generated successfully in {generation_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error generating query: {e}")
            return QueryResult(
                query="",
                explanation=f"Error generating query: {str(e)}",
                confidence=0.0,
                safety_warnings=["Generation failed"],
                generation_time=time.time() - start_time
            )
    
    def execute_query(
        self,
        query: str,
        connection_string: Optional[str] = None,
        db_connection=None
    ) -> List[Tuple]:
        """
        Execute SQL query (currently supports SQLite).
        
        Args:
            query: SQL query to execute
            connection_string: Database connection string
            db_connection: Existing database connection
            
        Returns:
            List of result tuples
        """
        if self.database_type != DatabaseType.SQLITE:
            raise NotImplementedError(f"Query execution not implemented for {self.database_type.value}")
        
        try:
            if db_connection:
                cursor = db_connection.cursor()
            elif connection_string:
                conn = sqlite3.connect(connection_string)
                cursor = conn.cursor()
            else:
                raise ValueError("Either connection_string or db_connection must be provided")
            
            cursor.execute(query)
            results = cursor.fetchall()
            
            if not db_connection and connection_string:
                conn.close()
            
            return results
            
        except Exception as e:
            self.logger.error(f"Error executing query: {e}")
            raise
    
    def test_query(
        self,
        query_result: QueryResult,
        connection_string: Optional[str] = None,
        db_connection=None
    ) -> QueryResult:
        """
        Test the generated query by executing it.
        
        Args:
            query_result: QueryResult to test
            connection_string: Database connection string
            db_connection: Existing database connection
            
        Returns:
            Updated QueryResult with execution results
        """
        try:
            if not query_result.query.strip():
                query_result.safety_warnings.append("Empty query cannot be executed")
                return query_result
            
            # Check safety warnings
            if query_result.safety_warnings:
                dangerous_warnings = [w for w in query_result.safety_warnings 
                                    if "dangerous" in w.lower()]
                if dangerous_warnings:
                    query_result.safety_warnings.append("Query not executed due to safety concerns")
                    return query_result
            
            # Execute query
            results = self.execute_query(query_result.query, connection_string, db_connection)
            query_result.execution_result = results
            
            # Update confidence based on successful execution
            if results is not None:
                query_result.confidence = min(1.0, query_result.confidence + 0.2)
            
            self.logger.info(f"Query executed successfully, returned {len(results)} rows")
            
        except Exception as e:
            query_result.safety_warnings.append(f"Execution failed: {str(e)}")
            query_result.confidence = max(0.0, query_result.confidence - 0.3)
            self.logger.error(f"Query execution failed: {e}")
        
        return query_result


def create_sample_schema() -> DatabaseSchema:
    """Create a sample database schema for testing"""
    employees_table = TableSchema(
        name="employees",
        columns=[
            {"name": "id", "type": "INTEGER", "nullable": False, "primary_key": True},
            {"name": "name", "type": "TEXT", "nullable": False},
            {"name": "department", "type": "TEXT", "nullable": True},
            {"name": "salary", "type": "INTEGER", "nullable": True},
            {"name": "hire_date", "type": "DATE", "nullable": True}
        ],
        description="Employee information including salary and department"
    )
    
    departments_table = TableSchema(
        name="departments",
        columns=[
            {"name": "id", "type": "INTEGER", "nullable": False, "primary_key": True},
            {"name": "name", "type": "TEXT", "nullable": False},
            {"name": "budget", "type": "INTEGER", "nullable": True},
            {"name": "manager_id", "type": "INTEGER", "nullable": True}
        ],
        foreign_keys=[
            {"column": "manager_id", "references": "employees.id"}
        ],
        description="Department information and budgets"
    )
    
    return DatabaseSchema(
        tables={
            "employees": employees_table,
            "departments": departments_table
        },
        database_type=DatabaseType.SQLITE,
        description="Employee management system database"
    )


def setup_test_database(db_path: str = ":memory:") -> sqlite3.Connection:
    """Set up a test database with sample data"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create tables
    cursor.execute("""
        CREATE TABLE employees (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            department TEXT,
            salary INTEGER,
            hire_date DATE
        )
    """)
    
    cursor.execute("""
        CREATE TABLE departments (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            budget INTEGER,
            manager_id INTEGER,
            FOREIGN KEY (manager_id) REFERENCES employees(id)
        )
    """)
    
    # Insert sample data
    employees_data = [
        (1, "John Doe", "Engineering", 75000, "2020-01-15"),
        (2, "Jane Smith", "Engineering", 80000, "2019-03-22"),
        (3, "Mike Johnson", "Sales", 60000, "2021-07-10"),
        (4, "Emily Brown", "Marketing", 55000, "2020-11-05"),
        (5, "David Lee", "Engineering", 70000, "2022-02-18")
    ]
    
    cursor.executemany(
        "INSERT INTO employees (id, name, department, salary, hire_date) VALUES (?, ?, ?, ?, ?)",
        employees_data
    )
    
    departments_data = [
        (1, "Engineering", 500000, 2),
        (2, "Sales", 300000, 3),
        (3, "Marketing", 200000, 4)
    ]
    
    cursor.executemany(
        "INSERT INTO departments (id, name, budget, manager_id) VALUES (?, ?, ?, ?)",
        departments_data
    )
    
    conn.commit()
    return conn


# Example usage and testing
if __name__ == "__main__":
    # Example usage
    generator = SQLQueryGenerator()
    schema = create_sample_schema()
    
    # Set up test database
    db_conn = setup_test_database()
    
    test_questions = [
        "What are the names and salaries of employees in the Engineering department?",
        "How many employees are in each department?",
        "What is the average salary by department?",
        "Who is the highest paid employee?",
        "Show me all departments with their budgets and manager names"
    ]
    
    print("SQL Query Generation Examples:")
    print("=" * 60)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\nQuestion {i}: {question}")
        print("-" * 40)
        
        # Generate query
        result = generator.generate_query(question, schema)
        
        print(f"Generated Query:")
        print(result.query)
        print(f"Confidence: {result.confidence:.2f}")
        
        if result.explanation:
            print(f"Explanation: {result.explanation[:200]}...")
        
        if result.safety_warnings:
            print(f"Safety Warnings: {result.safety_warnings}")
        
        # Test execution
        result = generator.test_query(result, db_connection=db_conn)
        
        if result.execution_result is not None:
            print(f"Results ({len(result.execution_result)} rows):")
            for row in result.execution_result[:3]:  # Show first 3 rows
                print(f"  {row}")
            if len(result.execution_result) > 3:
                print(f"  ... and {len(result.execution_result) - 3} more rows")
        
        print(f"Generation time: {result.generation_time:.2f}s")
    
    # Close database connection
    db_conn.close()