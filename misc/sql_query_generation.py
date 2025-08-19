"""
Advanced SQL Query Generation System
===================================

A production-ready system for generating SQL queries from natural language questions
with comprehensive features including schema introspection, query optimization,
multiple dialect support, caching, and security validation.

Features:
- Natural language to SQL conversion
- Schema introspection and validation
- Query optimization suggestions
- Multiple SQL dialect support (PostgreSQL, MySQL, SQLite, SQL Server)
- Complex query generation (joins, subqueries, CTEs)
- Query explanation and visualization
- SQL injection prevention
- Query result caching
- Index recommendations
- Migration generation
- Performance analysis
"""

import re
import logging
import time
import sqlite3
import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Union, Tuple, Set
from enum import Enum
from datetime import datetime, timedelta
import threading
from contextlib import contextmanager
from anthropic import Anthropic


class DatabaseDialect(Enum):
    """Supported database dialects"""
    SQLITE = "sqlite"
    POSTGRESQL = "postgresql"
    MYSQL = "mysql"
    SQLSERVER = "sqlserver"
    ORACLE = "oracle"


class QueryType(Enum):
    """Types of SQL queries"""
    SELECT = "select"
    INSERT = "insert"
    UPDATE = "update"
    DELETE = "delete"
    CREATE = "create"
    ALTER = "alter"
    DROP = "drop"


class IndexType(Enum):
    """Types of database indexes"""
    BTREE = "btree"
    HASH = "hash"
    BITMAP = "bitmap"
    PARTIAL = "partial"
    UNIQUE = "unique"
    COMPOSITE = "composite"


@dataclass
class ColumnInfo:
    """Detailed column information"""
    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False
    foreign_key: Optional[str] = None
    default_value: Optional[str] = None
    max_length: Optional[int] = None
    precision: Optional[int] = None
    scale: Optional[int] = None
    description: Optional[str] = None
    constraints: List[str] = field(default_factory=list)


@dataclass
class IndexInfo:
    """Database index information"""
    name: str
    table: str
    columns: List[str]
    index_type: IndexType
    unique: bool = False
    partial: bool = False
    condition: Optional[str] = None
    description: Optional[str] = None


@dataclass
class TableInfo:
    """Comprehensive table information"""
    name: str
    columns: List[ColumnInfo]
    primary_keys: List[str] = field(default_factory=list)
    foreign_keys: List[Dict[str, str]] = field(default_factory=list)
    indexes: List[IndexInfo] = field(default_factory=list)
    row_count: Optional[int] = None
    description: Optional[str] = None
    sample_data: Optional[List[Tuple]] = None


@dataclass
class DatabaseSchema:
    """Complete database schema with metadata"""
    tables: Dict[str, TableInfo]
    views: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    procedures: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    functions: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    dialect: DatabaseDialect = DatabaseDialect.SQLITE
    version: Optional[str] = None
    description: Optional[str] = None
    last_updated: datetime = field(default_factory=datetime.now)


@dataclass
class QueryOptimization:
    """Query optimization suggestions"""
    original_query: str
    optimized_query: Optional[str] = None
    suggestions: List[str] = field(default_factory=list)
    index_recommendations: List[str] = field(default_factory=list)
    performance_warnings: List[str] = field(default_factory=list)
    estimated_cost: Optional[float] = None


@dataclass
class QueryExecution:
    """Query execution information"""
    result_set: Optional[List[Tuple]] = None
    affected_rows: int = 0
    execution_time: float = 0.0
    execution_plan: Optional[str] = None
    error: Optional[str] = None
    warnings: List[str] = field(default_factory=list)


@dataclass
class QueryResult:
    """Comprehensive query result with metadata"""
    query: str
    explanation: Optional[str] = None
    confidence: float = 0.0
    query_type: Optional[QueryType] = None
    safety_warnings: List[str] = field(default_factory=list)
    optimization: Optional[QueryOptimization] = None
    execution: Optional[QueryExecution] = None
    generation_time: float = 0.0
    cached: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class QueryCache:
    """Thread-safe query result cache"""
    
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.cache = {}
        self.access_times = {}
        self.lock = threading.Lock()
    
    def _generate_key(self, question: str, schema_hash: str, dialect: str) -> str:
        """Generate cache key from question and schema"""
        content = f"{question}:{schema_hash}:{dialect}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, question: str, schema_hash: str, dialect: str) -> Optional[QueryResult]:
        """Get cached query result"""
        key = self._generate_key(question, schema_hash, dialect)
        
        with self.lock:
            if key not in self.cache:
                return None
            
            cached_time, result = self.cache[key]
            
            # Check if cache entry is expired
            if datetime.now() - cached_time > timedelta(seconds=self.ttl_seconds):
                del self.cache[key]
                if key in self.access_times:
                    del self.access_times[key]
                return None
            
            # Update access time
            self.access_times[key] = datetime.now()
            result.cached = True
            return result
    
    def put(self, question: str, schema_hash: str, dialect: str, result: QueryResult):
        """Cache query result"""
        key = self._generate_key(question, schema_hash, dialect)
        
        with self.lock:
            # Evict least recently used items if cache is full
            if len(self.cache) >= self.max_size:
                lru_key = min(self.access_times.items(), key=lambda x: x[1])[0]
                del self.cache[lru_key]
                del self.access_times[lru_key]
            
            self.cache[key] = (datetime.now(), result)
            self.access_times[key] = datetime.now()


class SecurityValidator:
    """SQL security validation and injection prevention"""
    
    # Dangerous SQL keywords that should trigger warnings
    DANGEROUS_KEYWORDS = {
        'DROP', 'DELETE', 'TRUNCATE', 'ALTER', 'CREATE', 'INSERT', 'UPDATE',
        'EXEC', 'EXECUTE', 'SHUTDOWN', 'GRANT', 'REVOKE'
    }
    
    # SQL injection patterns
    INJECTION_PATTERNS = [
        r"';.*--",  # Statement termination with comment
        r"union.*select",  # Union-based injection
        r"or.*1=1",  # Boolean-based injection
        r"and.*1=0",  # Boolean-based injection
        r"sleep\(.*\)",  # Time-based injection
        r"benchmark\(.*\)",  # Time-based injection
        r"load_file\(.*\)",  # File system access
        r"into.*outfile",  # File system write
        r"xp_cmdshell",  # Command execution
    ]
    
    @classmethod
    def validate_query(cls, query: str) -> List[str]:
        """Validate query for security issues"""
        warnings = []
        query_upper = query.upper()
        
        # Check for dangerous keywords
        for keyword in cls.DANGEROUS_KEYWORDS:
            if keyword in query_upper:
                warnings.append(f"Query contains potentially dangerous keyword: {keyword}")
        
        # Check for SQL injection patterns
        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, query, re.IGNORECASE):
                warnings.append(f"Query contains potential SQL injection pattern: {pattern}")
        
        # Check for suspicious patterns
        if query.count(';') > 1:
            warnings.append("Query contains multiple statements")
        
        if re.search(r'--.*\w', query):
            warnings.append("Query contains suspicious comments")
        
        return warnings
    
    @classmethod
    def sanitize_query(cls, query: str) -> str:
        """Basic query sanitization"""
        # Remove dangerous patterns
        sanitized = re.sub(r'--.*$', '', query, flags=re.MULTILINE)
        sanitized = re.sub(r'/\*.*?\*/', '', sanitized, flags=re.DOTALL)
        
        return sanitized.strip()


class DialectHandler:
    """Handle dialect-specific SQL generation"""
    
    @staticmethod
    def get_dialect_features(dialect: DatabaseDialect) -> Dict[str, Any]:
        """Get dialect-specific features and syntax"""
        features = {
            DatabaseDialect.SQLITE: {
                "supports_cte": True,
                "supports_window_functions": True,
                "identifier_quote": '"',
                "limit_syntax": "LIMIT",
                "pagination": "LIMIT {limit} OFFSET {offset}",
                "date_functions": ["date", "datetime", "strftime"],
                "string_functions": ["substr", "length", "upper", "lower"],
            },
            DatabaseDialect.POSTGRESQL: {
                "supports_cte": True,
                "supports_window_functions": True,
                "identifier_quote": '"',
                "limit_syntax": "LIMIT",
                "pagination": "LIMIT {limit} OFFSET {offset}",
                "date_functions": ["now", "current_date", "extract"],
                "string_functions": ["substring", "length", "upper", "lower"],
            },
            DatabaseDialect.MYSQL: {
                "supports_cte": True,  # MySQL 8.0+
                "supports_window_functions": True,  # MySQL 8.0+
                "identifier_quote": "`",
                "limit_syntax": "LIMIT",
                "pagination": "LIMIT {offset}, {limit}",
                "date_functions": ["now", "curdate", "date_format"],
                "string_functions": ["substring", "length", "upper", "lower"],
            },
            DatabaseDialect.SQLSERVER: {
                "supports_cte": True,
                "supports_window_functions": True,
                "identifier_quote": "[",
                "identifier_quote_end": "]",
                "limit_syntax": "TOP",
                "pagination": "OFFSET {offset} ROWS FETCH NEXT {limit} ROWS ONLY",
                "date_functions": ["getdate", "datepart", "format"],
                "string_functions": ["substring", "len", "upper", "lower"],
            },
        }
        
        return features.get(dialect, features[DatabaseDialect.SQLITE])
    
    @staticmethod
    def quote_identifier(identifier: str, dialect: DatabaseDialect) -> str:
        """Quote identifier according to dialect"""
        features = DialectHandler.get_dialect_features(dialect)
        quote = features["identifier_quote"]
        quote_end = features.get("identifier_quote_end", quote)
        return f"{quote}{identifier}{quote_end}"


class SchemaIntrospector:
    """Database schema introspection utilities"""
    
    @staticmethod
    def introspect_sqlite(connection) -> DatabaseSchema:
        """Introspect SQLite database schema"""
        cursor = connection.cursor()
        
        # Get all tables
        cursor.execute("""
            SELECT name FROM sqlite_master 
            WHERE type='table' AND name NOT LIKE 'sqlite_%'
        """)
        table_names = [row[0] for row in cursor.fetchall()]
        
        tables = {}
        for table_name in table_names:
            # Get column information
            cursor.execute(f"PRAGMA table_info({table_name})")
            column_info = cursor.fetchall()
            
            columns = []
            primary_keys = []
            
            for col in column_info:
                col_name, col_type, not_null, default_val, pk = col[:5]
                
                column = ColumnInfo(
                    name=col_name,
                    data_type=col_type,
                    nullable=not not_null,
                    primary_key=bool(pk),
                    default_value=default_val
                )
                columns.append(column)
                
                if pk:
                    primary_keys.append(col_name)
            
            # Get foreign keys
            cursor.execute(f"PRAGMA foreign_key_list({table_name})")
            fk_info = cursor.fetchall()
            
            foreign_keys = []
            for fk in fk_info:
                foreign_keys.append({
                    "column": fk[3],
                    "references": f"{fk[2]}.{fk[4]}"
                })
            
            # Get indexes
            cursor.execute(f"PRAGMA index_list({table_name})")
            index_info = cursor.fetchall()
            
            indexes = []
            for idx in index_info:
                idx_name, unique, origin, partial = idx[:4]
                if origin != 'pk':  # Skip primary key indexes
                    # Get index columns
                    cursor.execute(f"PRAGMA index_info({idx_name})")
                    idx_columns = [col[2] for col in cursor.fetchall()]
                    
                    index = IndexInfo(
                        name=idx_name,
                        table=table_name,
                        columns=idx_columns,
                        index_type=IndexType.BTREE,
                        unique=bool(unique),
                        partial=bool(partial)
                    )
                    indexes.append(index)
            
            # Get row count
            try:
                cursor.execute(f"SELECT COUNT(*) FROM {table_name}")
                row_count = cursor.fetchone()[0]
            except:
                row_count = None
            
            # Get sample data
            try:
                cursor.execute(f"SELECT * FROM {table_name} LIMIT 5")
                sample_data = cursor.fetchall()
            except:
                sample_data = []
            
            table_info = TableInfo(
                name=table_name,
                columns=columns,
                primary_keys=primary_keys,
                foreign_keys=foreign_keys,
                indexes=indexes,
                row_count=row_count,
                sample_data=sample_data
            )
            tables[table_name] = table_info
        
        return DatabaseSchema(
            tables=tables,
            dialect=DatabaseDialect.SQLITE
        )


class QueryOptimizer:
    """SQL query optimization and analysis"""
    
    @staticmethod
    def analyze_query(query: str, schema: DatabaseSchema) -> QueryOptimization:
        """Analyze query and provide optimization suggestions"""
        suggestions = []
        index_recommendations = []
        warnings = []
        
        query_upper = query.upper()
        
        # Check for missing indexes on WHERE clauses
        where_match = re.search(r'WHERE\s+(.+?)(?:\s+GROUP BY|\s+ORDER BY|\s+LIMIT|$)', 
                               query_upper, re.IGNORECASE)
        if where_match:
            where_clause = where_match.group(1)
            # Extract column references
            column_refs = re.findall(r'(\w+\.\w+|\w+)', where_clause)
            for col_ref in column_refs:
                if '.' in col_ref:
                    table, column = col_ref.split('.', 1)
                    if table.lower() in [t.lower() for t in schema.tables.keys()]:
                        index_recommendations.append(
                            f"Consider adding index on {table}.{column} for WHERE clause performance"
                        )
        
        # Check for SELECT *
        if 'SELECT *' in query_upper:
            suggestions.append("Avoid SELECT * - specify only needed columns")
        
        # Check for missing JOINs
        table_count = len(re.findall(r'FROM\s+(\w+)|JOIN\s+(\w+)', query_upper))
        if table_count > 1:
            if 'JOIN' not in query_upper:
                warnings.append("Multiple tables without explicit JOIN - consider using explicit JOINs")
        
        # Check for ORDER BY without LIMIT
        if 'ORDER BY' in query_upper and 'LIMIT' not in query_upper:
            warnings.append("ORDER BY without LIMIT may impact performance on large datasets")
        
        # Check for subqueries that could be CTEs
        subquery_count = query.count('(SELECT')
        if subquery_count > 1:
            suggestions.append("Consider using Common Table Expressions (CTEs) for better readability")
        
        return QueryOptimization(
            original_query=query,
            suggestions=suggestions,
            index_recommendations=index_recommendations,
            performance_warnings=warnings
        )


class SQLQueryGenerator:
    """
    Advanced SQL Query Generator with comprehensive features
    
    Features:
    - Natural language to SQL conversion
    - Schema-aware query generation
    - Multi-dialect support
    - Query optimization suggestions
    - Security validation
    - Result caching
    - Performance analysis
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        dialect: DatabaseDialect = DatabaseDialect.SQLITE,
        cache_size: int = 1000,
        cache_ttl: int = 3600,
        enable_caching: bool = True,
        max_retries: int = 3
    ):
        """Initialize the SQL query generator"""
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.dialect = dialect
        self.max_retries = max_retries
        
        # Initialize cache
        self.cache = QueryCache(cache_size, cache_ttl) if enable_caching else None
        
        # Initialize components
        self.security = SecurityValidator()
        self.optimizer = QueryOptimizer()
        self.introspector = SchemaIntrospector()
        self.dialect_handler = DialectHandler()
        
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
    
    def _get_schema_hash(self, schema: DatabaseSchema) -> str:
        """Generate hash for schema to use in caching"""
        schema_dict = asdict(schema)
        schema_str = json.dumps(schema_dict, sort_keys=True, default=str)
        return hashlib.md5(schema_str.encode()).hexdigest()
    
    def _format_schema_for_prompt(self, schema: DatabaseSchema, include_samples: bool = True) -> str:
        """Format database schema for Claude prompt"""
        dialect_features = self.dialect_handler.get_dialect_features(schema.dialect)
        
        schema_text = f"-- Database Schema ({schema.dialect.value})\n"
        if schema.description:
            schema_text += f"-- Description: {schema.description}\n"
        schema_text += "\n"
        
        for table_name, table in schema.tables.items():
            schema_text += f"CREATE TABLE {table_name} (\n"
            
            column_definitions = []
            for col in table.columns:
                col_def = f"  {col.name} {col.data_type}"
                
                if not col.nullable:
                    col_def += " NOT NULL"
                
                if col.primary_key:
                    col_def += " PRIMARY KEY"
                
                if col.default_value:
                    col_def += f" DEFAULT {col.default_value}"
                
                if col.description:
                    col_def += f" -- {col.description}"
                
                column_definitions.append(col_def)
            
            schema_text += ",\n".join(column_definitions)
            
            # Add foreign key constraints
            if table.foreign_keys:
                for fk in table.foreign_keys:
                    schema_text += f",\n  FOREIGN KEY ({fk['column']}) REFERENCES {fk['references']}"
            
            schema_text += "\n);\n"
            
            # Add table description
            if table.description:
                schema_text += f"-- {table.description}\n"
            
            # Add row count info
            if table.row_count is not None:
                schema_text += f"-- Rows: ~{table.row_count}\n"
            
            # Add sample data if requested and available
            if include_samples and table.sample_data:
                schema_text += f"-- Sample data:\n"
                for i, row in enumerate(table.sample_data[:3]):
                    schema_text += f"-- Row {i+1}: {row}\n"
            
            # Add index information
            if table.indexes:
                schema_text += f"-- Indexes: {', '.join([idx.name for idx in table.indexes])}\n"
            
            schema_text += "\n"
        
        return schema_text.strip()
    
    def _build_query_prompt(
        self, 
        question: str, 
        schema: DatabaseSchema, 
        query_type_hint: Optional[QueryType] = None,
        include_optimization: bool = True
    ) -> str:
        """Build comprehensive prompt for SQL query generation"""
        schema_text = self._format_schema_for_prompt(schema)
        dialect_features = self.dialect_handler.get_dialect_features(schema.dialect)
        
        prompt = f"""You are an expert SQL developer. Generate a SQL query for the following question using the provided database schema.

Database Schema:
{schema_text}

Database Dialect: {schema.dialect.value}
Dialect Features:
- Identifier quoting: {dialect_features['identifier_quote']}
- Supports CTEs: {dialect_features['supports_cte']}
- Supports Window Functions: {dialect_features['supports_window_functions']}
- Limit syntax: {dialect_features['limit_syntax']}

Question: {question}

Requirements:
1. Generate ONLY the SQL query, no explanations or markdown
2. Use proper {schema.dialect.value} syntax
3. Be precise with table and column names from the schema
4. Use appropriate JOINs when querying multiple tables
5. Include WHERE clauses for filtering when appropriate
6. Use aggregate functions (COUNT, SUM, AVG, etc.) when needed
7. Order results logically when it makes sense
8. Consider using indexes mentioned in the schema
"""

        if query_type_hint:
            prompt += f"9. The expected query type is: {query_type_hint.value}\n"
        
        if include_optimization:
            prompt += """10. Optimize for performance - avoid SELECT *, use appropriate indexes
11. Use CTEs for complex subqueries if supported
12. Consider using window functions for analytical queries if supported

"""
        
        prompt += "SQL Query:"
        
        return prompt
    
    def _build_explanation_prompt(self, question: str, query: str, schema: DatabaseSchema) -> str:
        """Build prompt for query explanation"""
        schema_text = self._format_schema_for_prompt(schema, include_samples=False)
        
        prompt = f"""Explain the following SQL query in clear, non-technical terms.

Database Schema:
{schema_text}

Original Question: {question}

SQL Query:
{query}

Please provide a clear explanation that covers:
1. What data is being retrieved
2. Which tables are involved and how they're connected
3. Any filtering or conditions applied
4. Any calculations or aggregations performed
5. How the results are organized or sorted
6. How this answers the original question

Keep the explanation concise but comprehensive, suitable for someone learning SQL.

Explanation:"""
        
        return prompt
    
    def _extract_sql_query(self, response_text: str) -> str:
        """Extract SQL query from Claude's response"""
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
        
        # Filter out explanation lines
        sql_lines = []
        for line in lines:
            # Skip lines that look like explanations
            if any(line.lower().startswith(phrase) for phrase in [
                "this query", "the query", "it ", "we ", "note:", "explanation:"
            ]):
                break
            sql_lines.append(line)
        
        return ' '.join(sql_lines).strip()
    
    def _determine_query_type(self, query: str) -> Optional[QueryType]:
        """Determine the type of SQL query"""
        query_upper = query.upper().strip()
        
        if query_upper.startswith('SELECT'):
            return QueryType.SELECT
        elif query_upper.startswith('INSERT'):
            return QueryType.INSERT
        elif query_upper.startswith('UPDATE'):
            return QueryType.UPDATE
        elif query_upper.startswith('DELETE'):
            return QueryType.DELETE
        elif query_upper.startswith('CREATE'):
            return QueryType.CREATE
        elif query_upper.startswith('ALTER'):
            return QueryType.ALTER
        elif query_upper.startswith('DROP'):
            return QueryType.DROP
        
        return None
    
    def _calculate_confidence(self, query: str, question: str, schema: DatabaseSchema) -> float:
        """Calculate confidence score for generated query"""
        confidence = 0.5  # Base confidence
        
        if not query.strip():
            return 0.0
        
        query_upper = query.upper()
        
        # Check for proper SQL structure
        if any(keyword in query_upper for keyword in ['SELECT', 'FROM']):
            confidence += 0.2
        
        # Check if query references actual tables from schema
        table_references = 0
        for table_name in schema.tables.keys():
            if table_name.upper() in query_upper or table_name.lower() in query.lower():
                table_references += 1
        
        if table_references > 0:
            confidence += 0.2
        
        # Check for appropriate column references
        column_references = 0
        for table in schema.tables.values():
            for column in table.columns:
                if column.name.upper() in query_upper or column.name.lower() in query.lower():
                    column_references += 1
        
        if column_references > 0:
            confidence += 0.1
        
        # Penalty for very short queries
        if len(query.strip()) < 20:
            confidence -= 0.2
        
        # Bonus for complex queries that might be correct
        if any(keyword in query_upper for keyword in ['JOIN', 'GROUP BY', 'ORDER BY', 'WHERE']):
            confidence += 0.1
        
        return max(0.0, min(1.0, confidence))
    
    def generate_query(
        self,
        question: str,
        schema: DatabaseSchema,
        include_explanation: bool = True,
        include_optimization: bool = True,
        validate_safety: bool = True,
        query_type_hint: Optional[QueryType] = None
    ) -> QueryResult:
        """Generate SQL query from natural language question"""
        start_time = time.time()
        
        try:
            # Check cache first
            schema_hash = self._get_schema_hash(schema)
            if self.cache:
                cached_result = self.cache.get(question, schema_hash, self.dialect.value)
                if cached_result:
                    self.logger.info(f"Returning cached result for question: {question[:50]}...")
                    return cached_result
            
            self.logger.info(f"Generating SQL query for: {question[:100]}...")
            
            # Generate query
            query_prompt = self._build_query_prompt(
                question, schema, query_type_hint, include_optimization
            )
            
            for attempt in range(self.max_retries):
                try:
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=4096,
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
            
            # Determine query type
            query_type = self._determine_query_type(query)
            
            # Generate explanation if requested
            explanation = None
            if include_explanation and query:
                try:
                    explanation_prompt = self._build_explanation_prompt(question, query, schema)
                    explanation_response = self.client.messages.create(
                        model=self.model,
                        max_tokens=2048,
                        messages=[{"role": "user", "content": explanation_prompt}]
                    )
                    explanation = explanation_response.content[0].text.strip()
                except Exception as e:
                    self.logger.warning(f"Failed to generate explanation: {e}")
            
            # Validate safety
            safety_warnings = []
            if validate_safety and query:
                safety_warnings = self.security.validate_query(query)
            
            # Analyze optimization if requested
            optimization = None
            if include_optimization and query:
                try:
                    optimization = self.optimizer.analyze_query(query, schema)
                except Exception as e:
                    self.logger.warning(f"Failed to analyze optimization: {e}")
            
            # Calculate confidence
            confidence = self._calculate_confidence(query, question, schema)
            
            generation_time = time.time() - start_time
            
            # Create result
            result = QueryResult(
                query=query,
                explanation=explanation,
                confidence=confidence,
                query_type=query_type,
                safety_warnings=safety_warnings,
                optimization=optimization,
                generation_time=generation_time,
                metadata={
                    "model_used": self.model,
                    "dialect": self.dialect.value,
                    "question_length": len(question),
                    "schema_tables": list(schema.tables.keys()),
                    "schema_hash": schema_hash,
                    "generation_time": generation_time,
                    "timestamp": datetime.now().isoformat()
                }
            )
            
            # Cache result
            if self.cache:
                self.cache.put(question, schema_hash, self.dialect.value, result)
            
            self.logger.info(f"Query generated successfully in {generation_time:.2f}s")
            return result
            
        except Exception as e:
            self.logger.error(f"Error generating query: {e}")
            return QueryResult(
                query="",
                explanation=f"Error generating query: {str(e)}",
                confidence=0.0,
                safety_warnings=["Generation failed"],
                generation_time=time.time() - start_time,
                metadata={"error": str(e)}
            )
    
    def introspect_database(self, connection) -> DatabaseSchema:
        """Introspect database schema from connection"""
        if self.dialect == DatabaseDialect.SQLITE:
            return self.introspector.introspect_sqlite(connection)
        else:
            raise NotImplementedError(f"Schema introspection not implemented for {self.dialect.value}")
    
    def execute_query(
        self,
        query: str,
        connection,
        explain: bool = False
    ) -> QueryExecution:
        """Execute SQL query and return execution information"""
        start_time = time.time()
        execution = QueryExecution()
        
        try:
            cursor = connection.cursor()
            
            # Get execution plan if requested
            if explain and self.dialect == DatabaseDialect.SQLITE:
                try:
                    cursor.execute(f"EXPLAIN QUERY PLAN {query}")
                    plan_rows = cursor.fetchall()
                    execution.execution_plan = '\n'.join([str(row) for row in plan_rows])
                except Exception as e:
                    execution.warnings.append(f"Could not get execution plan: {e}")
            
            # Execute main query
            cursor.execute(query)
            
            query_type = self._determine_query_type(query)
            
            if query_type == QueryType.SELECT:
                execution.result_set = cursor.fetchall()
            else:
                execution.affected_rows = cursor.rowcount
                connection.commit()
            
            execution.execution_time = time.time() - start_time
            
        except Exception as e:
            execution.error = str(e)
            execution.execution_time = time.time() - start_time
        
        return execution
    
    def generate_migration(
        self,
        from_schema: DatabaseSchema,
        to_schema: DatabaseSchema
    ) -> List[str]:
        """Generate migration SQL between two schemas"""
        migrations = []
        
        # Find new tables
        for table_name, table_info in to_schema.tables.items():
            if table_name not in from_schema.tables:
                # Generate CREATE TABLE statement
                create_sql = self._generate_create_table_sql(table_info)
                migrations.append(create_sql)
        
        # Find dropped tables
        for table_name in from_schema.tables:
            if table_name not in to_schema.tables:
                migrations.append(f"DROP TABLE {table_name};")
        
        # Find modified tables
        for table_name, new_table in to_schema.tables.items():
            if table_name in from_schema.tables:
                old_table = from_schema.tables[table_name]
                table_migrations = self._generate_table_migrations(old_table, new_table)
                migrations.extend(table_migrations)
        
        return migrations
    
    def _generate_create_table_sql(self, table: TableInfo) -> str:
        """Generate CREATE TABLE SQL for a table"""
        lines = [f"CREATE TABLE {table.name} ("]
        
        column_definitions = []
        for col in table.columns:
            col_def = f"  {col.name} {col.data_type}"
            
            if not col.nullable:
                col_def += " NOT NULL"
            
            if col.primary_key:
                col_def += " PRIMARY KEY"
            
            if col.default_value:
                col_def += f" DEFAULT {col.default_value}"
            
            column_definitions.append(col_def)
        
        lines.append(",\n".join(column_definitions))
        
        # Add foreign key constraints
        if table.foreign_keys:
            for fk in table.foreign_keys:
                lines.append(f",\n  FOREIGN KEY ({fk['column']}) REFERENCES {fk['references']}")
        
        lines.append(");")
        
        return "\n".join(lines)
    
    def _generate_table_migrations(self, old_table: TableInfo, new_table: TableInfo) -> List[str]:
        """Generate migration SQL for table changes"""
        migrations = []
        
        # Find new columns
        old_columns = {col.name: col for col in old_table.columns}
        new_columns = {col.name: col for col in new_table.columns}
        
        for col_name, col_info in new_columns.items():
            if col_name not in old_columns:
                alter_sql = f"ALTER TABLE {new_table.name} ADD COLUMN {col_name} {col_info.data_type}"
                if not col_info.nullable:
                    alter_sql += " NOT NULL"
                if col_info.default_value:
                    alter_sql += f" DEFAULT {col_info.default_value}"
                alter_sql += ";"
                migrations.append(alter_sql)
        
        # Note: Column drops and modifications would need more complex logic
        # depending on the database dialect capabilities
        
        return migrations
    
    def recommend_indexes(self, queries: List[str], schema: DatabaseSchema) -> List[str]:
        """Recommend indexes based on query patterns"""
        recommendations = []
        column_usage = {}
        
        for query in queries:
            # Extract WHERE clause columns
            where_match = re.search(r'WHERE\s+(.+?)(?:\s+GROUP BY|\s+ORDER BY|\s+LIMIT|$)', 
                                   query, re.IGNORECASE)
            if where_match:
                where_clause = where_match.group(1)
                columns = re.findall(r'(\w+\.\w+|\w+)', where_clause)
                
                for col in columns:
                    if '.' in col:
                        table, column = col.split('.', 1)
                        key = f"{table}.{column}"
                    else:
                        # Try to infer table from schema
                        key = col
                    
                    column_usage[key] = column_usage.get(key, 0) + 1
            
            # Extract ORDER BY columns
            order_match = re.search(r'ORDER BY\s+(.+?)(?:\s+LIMIT|$)', query, re.IGNORECASE)
            if order_match:
                order_clause = order_match.group(1)
                columns = re.findall(r'(\w+\.\w+|\w+)', order_clause)
                
                for col in columns:
                    if '.' in col:
                        table, column = col.split('.', 1)
                        key = f"{table}.{column}"
                    else:
                        key = col
                    
                    column_usage[key] = column_usage.get(key, 0) + 1
        
        # Generate recommendations for frequently used columns
        for column, usage_count in sorted(column_usage.items(), key=lambda x: x[1], reverse=True):
            if usage_count >= 2:  # Recommend if used in multiple queries
                if '.' in column:
                    table, col = column.split('.', 1)
                    recommendations.append(f"CREATE INDEX idx_{table}_{col} ON {table} ({col});")
                else:
                    # Find which table this column belongs to
                    for table_name, table_info in schema.tables.items():
                        if any(col.name == column for col in table_info.columns):
                            recommendations.append(f"CREATE INDEX idx_{table_name}_{column} ON {table_name} ({column});")
                            break
        
        return recommendations


# Utility functions for testing and examples

def create_sample_ecommerce_schema() -> DatabaseSchema:
    """Create a comprehensive e-commerce database schema for testing"""
    
    # Users table
    users_table = TableInfo(
        name="users",
        columns=[
            ColumnInfo("id", "INTEGER", nullable=False, primary_key=True),
            ColumnInfo("email", "VARCHAR(255)", nullable=False),
            ColumnInfo("first_name", "VARCHAR(100)", nullable=False),
            ColumnInfo("last_name", "VARCHAR(100)", nullable=False),
            ColumnInfo("created_at", "TIMESTAMP", nullable=False),
            ColumnInfo("last_login", "TIMESTAMP", nullable=True),
        ],
        description="Customer user accounts"
    )
    
    # Products table
    products_table = TableInfo(
        name="products",
        columns=[
            ColumnInfo("id", "INTEGER", nullable=False, primary_key=True),
            ColumnInfo("name", "VARCHAR(255)", nullable=False),
            ColumnInfo("description", "TEXT", nullable=True),
            ColumnInfo("price", "DECIMAL(10,2)", nullable=False),
            ColumnInfo("category_id", "INTEGER", nullable=False),
            ColumnInfo("stock_quantity", "INTEGER", nullable=False, default_value="0"),
            ColumnInfo("created_at", "TIMESTAMP", nullable=False),
        ],
        foreign_keys=[
            {"column": "category_id", "references": "categories.id"}
        ],
        description="Product catalog"
    )
    
    # Categories table
    categories_table = TableInfo(
        name="categories",
        columns=[
            ColumnInfo("id", "INTEGER", nullable=False, primary_key=True),
            ColumnInfo("name", "VARCHAR(100)", nullable=False),
            ColumnInfo("parent_id", "INTEGER", nullable=True),
        ],
        foreign_keys=[
            {"column": "parent_id", "references": "categories.id"}
        ],
        description="Product categories hierarchy"
    )
    
    # Orders table
    orders_table = TableInfo(
        name="orders",
        columns=[
            ColumnInfo("id", "INTEGER", nullable=False, primary_key=True),
            ColumnInfo("user_id", "INTEGER", nullable=False),
            ColumnInfo("total_amount", "DECIMAL(10,2)", nullable=False),
            ColumnInfo("status", "VARCHAR(50)", nullable=False, default_value="'pending'"),
            ColumnInfo("created_at", "TIMESTAMP", nullable=False),
            ColumnInfo("shipped_at", "TIMESTAMP", nullable=True),
        ],
        foreign_keys=[
            {"column": "user_id", "references": "users.id"}
        ],
        description="Customer orders"
    )
    
    # Order items table
    order_items_table = TableInfo(
        name="order_items",
        columns=[
            ColumnInfo("id", "INTEGER", nullable=False, primary_key=True),
            ColumnInfo("order_id", "INTEGER", nullable=False),
            ColumnInfo("product_id", "INTEGER", nullable=False),
            ColumnInfo("quantity", "INTEGER", nullable=False),
            ColumnInfo("price", "DECIMAL(10,2)", nullable=False),
        ],
        foreign_keys=[
            {"column": "order_id", "references": "orders.id"},
            {"column": "product_id", "references": "products.id"}
        ],
        description="Items within each order"
    )
    
    return DatabaseSchema(
        tables={
            "users": users_table,
            "products": products_table,
            "categories": categories_table,
            "orders": orders_table,
            "order_items": order_items_table,
        },
        dialect=DatabaseDialect.SQLITE,
        description="E-commerce platform database"
    )


def setup_test_database(db_path: str = ":memory:") -> sqlite3.Connection:
    """Set up a comprehensive test database with sample data"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create tables
    cursor.execute("""
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            email VARCHAR(255) NOT NULL,
            first_name VARCHAR(100) NOT NULL,
            last_name VARCHAR(100) NOT NULL,
            created_at TIMESTAMP NOT NULL,
            last_login TIMESTAMP
        )
    """)
    
    cursor.execute("""
        CREATE TABLE categories (
            id INTEGER PRIMARY KEY,
            name VARCHAR(100) NOT NULL,
            parent_id INTEGER,
            FOREIGN KEY (parent_id) REFERENCES categories(id)
        )
    """)
    
    cursor.execute("""
        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            name VARCHAR(255) NOT NULL,
            description TEXT,
            price DECIMAL(10,2) NOT NULL,
            category_id INTEGER NOT NULL,
            stock_quantity INTEGER NOT NULL DEFAULT 0,
            created_at TIMESTAMP NOT NULL,
            FOREIGN KEY (category_id) REFERENCES categories(id)
        )
    """)
    
    cursor.execute("""
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            total_amount DECIMAL(10,2) NOT NULL,
            status VARCHAR(50) NOT NULL DEFAULT 'pending',
            created_at TIMESTAMP NOT NULL,
            shipped_at TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users(id)
        )
    """)
    
    cursor.execute("""
        CREATE TABLE order_items (
            id INTEGER PRIMARY KEY,
            order_id INTEGER NOT NULL,
            product_id INTEGER NOT NULL,
            quantity INTEGER NOT NULL,
            price DECIMAL(10,2) NOT NULL,
            FOREIGN KEY (order_id) REFERENCES orders(id),
            FOREIGN KEY (product_id) REFERENCES products(id)
        )
    """)
    
    # Insert sample data
    users_data = [
        (1, "john@example.com", "John", "Doe", "2023-01-15 10:00:00", "2024-01-15 14:30:00"),
        (2, "jane@example.com", "Jane", "Smith", "2023-02-20 11:00:00", "2024-01-16 09:15:00"),
        (3, "bob@example.com", "Bob", "Johnson", "2023-03-10 12:00:00", "2024-01-14 16:45:00"),
    ]
    
    categories_data = [
        (1, "Electronics", None),
        (2, "Laptops", 1),
        (3, "Phones", 1),
        (4, "Clothing", None),
        (5, "Men's Clothing", 4),
        (6, "Women's Clothing", 4),
    ]
    
    products_data = [
        (1, "MacBook Pro", "High-performance laptop", 1999.99, 2, 10, "2023-01-01 00:00:00"),
        (2, "iPhone 15", "Latest smartphone", 899.99, 3, 25, "2023-01-01 00:00:00"),
        (3, "Dell XPS 13", "Ultrabook laptop", 1299.99, 2, 8, "2023-01-01 00:00:00"),
        (4, "Men's T-Shirt", "Cotton t-shirt", 29.99, 5, 100, "2023-01-01 00:00:00"),
        (5, "Women's Dress", "Summer dress", 79.99, 6, 50, "2023-01-01 00:00:00"),
    ]
    
    orders_data = [
        (1, 1, 1999.99, "completed", "2024-01-10 10:00:00", "2024-01-12 15:00:00"),
        (2, 2, 929.98, "shipped", "2024-01-11 14:00:00", "2024-01-13 10:00:00"),
        (3, 3, 1379.98, "pending", "2024-01-12 16:00:00", None),
    ]
    
    order_items_data = [
        (1, 1, 1, 1, 1999.99),  # Order 1: MacBook Pro
        (2, 2, 2, 1, 899.99),   # Order 2: iPhone 15
        (3, 2, 4, 1, 29.99),    # Order 2: Men's T-Shirt
        (4, 3, 3, 1, 1299.99),  # Order 3: Dell XPS 13
        (5, 3, 5, 1, 79.99),    # Order 3: Women's Dress
    ]
    
    # Insert all data
    cursor.executemany("INSERT INTO users VALUES (?, ?, ?, ?, ?, ?)", users_data)
    cursor.executemany("INSERT INTO categories VALUES (?, ?, ?)", categories_data)
    cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", products_data)
    cursor.executemany("INSERT INTO orders VALUES (?, ?, ?, ?, ?, ?)", orders_data)
    cursor.executemany("INSERT INTO order_items VALUES (?, ?, ?, ?, ?)", order_items_data)
    
    # Create some indexes for performance testing
    cursor.execute("CREATE INDEX idx_products_category ON products(category_id)")
    cursor.execute("CREATE INDEX idx_orders_user ON orders(user_id)")
    cursor.execute("CREATE INDEX idx_order_items_order ON order_items(order_id)")
    
    conn.commit()
    return conn


# Example usage and demonstration
if __name__ == "__main__":
    import os
    
    # Initialize generator (you would need to set your API key)
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("Warning: ANTHROPIC_API_KEY not set. Using dummy generator for demonstration.")
        # For demonstration purposes, create a mock generator
        class MockGenerator:
            def __init__(self):
                self.dialect = DatabaseDialect.SQLITE
                self.logger = logging.getLogger(__name__)
                
            def generate_query(self, question, schema, **kwargs):
                # Mock responses for demonstration
                mock_queries = {
                    "show me all users": "SELECT * FROM users;",
                    "what are the top 5 most expensive products": "SELECT name, price FROM products ORDER BY price DESC LIMIT 5;",
                    "how many orders has each user made": "SELECT u.first_name, u.last_name, COUNT(o.id) as order_count FROM users u LEFT JOIN orders o ON u.id = o.user_id GROUP BY u.id, u.first_name, u.last_name;",
                }
                
                query = mock_queries.get(question.lower(), "SELECT 'Mock query for: " + question + "';")
                
                return QueryResult(
                    query=query,
                    explanation=f"This query addresses: {question}",
                    confidence=0.85,
                    query_type=QueryType.SELECT,
                    safety_warnings=[],
                    generation_time=0.5,
                    metadata={"mock": True}
                )
        
        generator = MockGenerator()
    else:
        generator = SQLQueryGenerator(api_key=api_key)
    
    # Create sample schema and database
    schema = create_sample_ecommerce_schema()
    db_conn = setup_test_database()
    
    # Demonstrate schema introspection
    print("Schema Introspection Demo:")
    print("=" * 50)
    if hasattr(generator, 'introspect_database'):
        introspected_schema = generator.introspect_database(db_conn)
        print(f"Detected {len(introspected_schema.tables)} tables:")
        for table_name, table_info in introspected_schema.tables.items():
            print(f"  - {table_name}: {len(table_info.columns)} columns, ~{table_info.row_count} rows")
    
    # Test queries
    test_questions = [
        "Show me all users",
        "What are the top 5 most expensive products?",
        "How many orders has each user made?",
        "What is the total revenue by product category?",
        "Which users haven't placed any orders yet?",
        "Show me the order details for orders placed in the last 30 days",
        "What is the average order value by month?",
        "Which products are running low on stock (less than 10 items)?",
    ]
    
    print("\nSQL Query Generation Examples:")
    print("=" * 50)
    
    for i, question in enumerate(test_questions, 1):
        print(f"\nQuestion {i}: {question}")
        print("-" * 60)
        
        # Generate query
        result = generator.generate_query(question, schema, include_optimization=True)
        
        print(f"Generated Query:")
        print(result.query)
        print(f"Confidence: {result.confidence:.2f}")
        print(f"Query Type: {result.query_type.value if result.query_type else 'Unknown'}")
        
        if result.explanation:
            print(f"Explanation: {result.explanation[:150]}...")
        
        if result.safety_warnings:
            print(f"Safety Warnings: {result.safety_warnings}")
        
        if result.optimization:
            opt = result.optimization
            if opt.suggestions:
                print(f"Optimization Suggestions: {opt.suggestions}")
            if opt.index_recommendations:
                print(f"Index Recommendations: {opt.index_recommendations}")
        
        print(f"Generation Time: {result.generation_time:.2f}s")
        print(f"Cached: {result.cached}")
        
        # Test execution with real database (for demonstration)
        try:
            if hasattr(generator, 'execute_query') and result.query and not result.safety_warnings:
                execution = generator.execute_query(result.query, db_conn, explain=True)
                if execution.result_set:
                    print(f"Results ({len(execution.result_set)} rows):")
                    for row in execution.result_set[:3]:
                        print(f"  {row}")
                    if len(execution.result_set) > 3:
                        print(f"  ... and {len(execution.result_set) - 3} more rows")
                print(f"Execution Time: {execution.execution_time:.3f}s")
                
                if execution.execution_plan:
                    print(f"Execution Plan: {execution.execution_plan}")
        except Exception as e:
            print(f"Execution failed: {e}")
    
    # Demonstrate index recommendations
    if hasattr(generator, 'recommend_indexes'):
        print("\nIndex Recommendations:")
        print("=" * 30)
        sample_queries = [result.query for result in [
            generator.generate_query(q, schema) for q in test_questions[:4]
        ] if result.query]
        
        recommendations = generator.recommend_indexes(sample_queries, schema)
        for rec in recommendations:
            print(f"  {rec}")
    
    # Close database
    db_conn.close()
    
    print(f"\nDemo completed successfully!")