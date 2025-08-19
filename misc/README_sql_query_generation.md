# Advanced SQL Query Generation System

A comprehensive production-ready system for generating SQL queries from natural language questions, built using the Anthropic Claude API. This implementation provides advanced features including schema introspection, multi-dialect support, query optimization, security validation, and performance analysis.

## Features

### Core Functionality
- **Natural Language to SQL Conversion**: Transform human questions into SQL queries
- **Schema-Aware Generation**: Leverages database schema for accurate query generation
- **Multi-Dialect Support**: PostgreSQL, MySQL, SQLite, SQL Server, Oracle
- **Query Type Detection**: Automatically identifies SELECT, INSERT, UPDATE, DELETE, etc.
- **Confidence Scoring**: Provides reliability estimates for generated queries

### Advanced Features
- **Schema Introspection**: Automatically discover database structure
- **Query Optimization**: Performance suggestions and index recommendations
- **Security Validation**: SQL injection prevention and safety checks
- **Result Caching**: Intelligent caching with TTL and LRU eviction
- **Query Explanation**: Human-readable explanations of generated SQL
- **Migration Generation**: Automatic schema migration scripts
- **Performance Analysis**: Query execution plans and performance metrics

### Security Features
- **SQL Injection Prevention**: Pattern detection and validation
- **Dangerous Operation Detection**: Warnings for DROP, DELETE, etc.
- **Query Sanitization**: Basic cleanup of potentially malicious content
- **Safety Scoring**: Risk assessment for generated queries

## Installation

```bash
pip install anthropic sqlite3
# Optional: pip install pytest for running tests
```

## Quick Start

```python
from sql_query_generation import SQLQueryGenerator, create_sample_ecommerce_schema

# Initialize with your Anthropic API key
generator = SQLQueryGenerator(api_key="your-anthropic-api-key")

# Create or load your database schema
schema = create_sample_ecommerce_schema()

# Generate a query
result = generator.generate_query(
    "What are the top 5 most expensive products?",
    schema
)

print(f"Query: {result.query}")
print(f"Confidence: {result.confidence:.2f}")
print(f"Explanation: {result.explanation}")
```

## Detailed Usage

### 1. Schema Definition

#### Manual Schema Creation
```python
from sql_query_generation import DatabaseSchema, TableInfo, ColumnInfo, DatabaseDialect

# Define columns
user_columns = [
    ColumnInfo("id", "INTEGER", nullable=False, primary_key=True),
    ColumnInfo("email", "VARCHAR(255)", nullable=False),
    ColumnInfo("created_at", "TIMESTAMP", nullable=False)
]

# Define table
users_table = TableInfo(
    name="users",
    columns=user_columns,
    description="User accounts table"
)

# Create schema
schema = DatabaseSchema(
    tables={"users": users_table},
    dialect=DatabaseDialect.POSTGRESQL,
    description="User management system"
)
```

#### Automatic Schema Introspection
```python
import sqlite3
from sql_query_generation import SQLQueryGenerator

# Connect to existing database
conn = sqlite3.connect("your_database.db")

# Introspect schema automatically
generator = SQLQueryGenerator()
schema = generator.introspect_database(conn)

print(f"Discovered {len(schema.tables)} tables")
```

### 2. Query Generation Options

#### Basic Query Generation
```python
result = generator.generate_query("Show all active users", schema)
```

#### Advanced Options
```python
result = generator.generate_query(
    question="Find users who haven't logged in recently",
    schema=schema,
    include_explanation=True,      # Generate human-readable explanation
    include_optimization=True,     # Provide optimization suggestions
    validate_safety=True,          # Check for security issues
    query_type_hint=QueryType.SELECT  # Hint at expected query type
)

# Access optimization suggestions
if result.optimization:
    print("Suggestions:", result.optimization.suggestions)
    print("Index recommendations:", result.optimization.index_recommendations)
```

### 3. Multi-Dialect Support

```python
# PostgreSQL
pg_generator = SQLQueryGenerator(dialect=DatabaseDialect.POSTGRESQL)
pg_result = pg_generator.generate_query("Get first 10 users", schema)

# MySQL
mysql_generator = SQLQueryGenerator(dialect=DatabaseDialect.MYSQL)
mysql_result = mysql_generator.generate_query("Get first 10 users", schema)

# SQL Server
sqlserver_generator = SQLQueryGenerator(dialect=DatabaseDialect.SQLSERVER)
sqlserver_result = sqlserver_generator.generate_query("Get first 10 users", schema)
```

### 4. Query Execution and Testing

```python
# Execute query (SQLite example)
import sqlite3

conn = sqlite3.connect("database.db")
execution = generator.execute_query(result.query, conn, explain=True)

if execution.result_set:
    print(f"Found {len(execution.result_set)} results")
    for row in execution.result_set[:5]:  # Show first 5 rows
        print(row)

if execution.execution_plan:
    print("Execution plan:", execution.execution_plan)
```

### 5. Caching Configuration

```python
# Configure caching
generator = SQLQueryGenerator(
    api_key="your-key",
    cache_size=1000,      # Maximum cache entries
    cache_ttl=3600,       # Cache TTL in seconds
    enable_caching=True   # Enable/disable caching
)

# First call - generates new query
result1 = generator.generate_query("Count users", schema)
print(f"Cached: {result1.cached}")  # False

# Second call - returns cached result
result2 = generator.generate_query("Count users", schema)
print(f"Cached: {result2.cached}")  # True
```

### 6. Security Validation

```python
from sql_query_generation import SecurityValidator

# Validate a query for security issues
query = "SELECT * FROM users WHERE id = 1 OR 1=1"
warnings = SecurityValidator.validate_query(query)

for warning in warnings:
    print(f"Security warning: {warning}")

# Sanitize potentially dangerous content
sanitized = SecurityValidator.sanitize_query(query)
```

### 7. Query Optimization Analysis

```python
from sql_query_generation import QueryOptimizer

# Analyze query performance
optimization = QueryOptimizer.analyze_query(
    "SELECT * FROM products WHERE category_id = 1 ORDER BY price",
    schema
)

print("Optimization suggestions:")
for suggestion in optimization.suggestions:
    print(f"  - {suggestion}")

print("Index recommendations:")
for recommendation in optimization.index_recommendations:
    print(f"  - {recommendation}")
```

### 8. Migration Generation

```python
# Create modified schema
new_schema = create_sample_ecommerce_schema()
# ... modify schema (add/remove tables or columns)

# Generate migration scripts
migrations = generator.generate_migration(old_schema, new_schema)

for migration in migrations:
    print(migration)
```

### 9. Index Recommendations

```python
# Analyze multiple queries to recommend indexes
queries = [
    "SELECT * FROM products WHERE category_id = 1",
    "SELECT * FROM orders WHERE user_id = 123",
    "SELECT * FROM products ORDER BY price DESC"
]

recommendations = generator.recommend_indexes(queries, schema)

for recommendation in recommendations:
    print(recommendation)
```

## Configuration Options

### Generator Configuration
```python
generator = SQLQueryGenerator(
    api_key="your-key",                    # Anthropic API key
    model="claude-3-5-sonnet-20241022",    # Claude model to use
    dialect=DatabaseDialect.SQLITE,        # Target database dialect
    cache_size=1000,                       # Cache size (entries)
    cache_ttl=3600,                        # Cache TTL (seconds)
    enable_caching=True,                   # Enable result caching
    max_retries=3                          # API retry attempts
)
```

### Supported Dialects
- `DatabaseDialect.SQLITE`
- `DatabaseDialect.POSTGRESQL` 
- `DatabaseDialect.MYSQL`
- `DatabaseDialect.SQLSERVER`
- `DatabaseDialect.ORACLE`

## API Reference

### Main Classes

#### SQLQueryGenerator
The main class for generating SQL queries.

**Methods:**
- `generate_query(question, schema, **options) -> QueryResult`
- `introspect_database(connection) -> DatabaseSchema`
- `execute_query(query, connection, explain=False) -> QueryExecution`
- `generate_migration(from_schema, to_schema) -> List[str]`
- `recommend_indexes(queries, schema) -> List[str]`

#### QueryResult
Contains the generated query and metadata.

**Attributes:**
- `query: str` - Generated SQL query
- `explanation: Optional[str]` - Human-readable explanation
- `confidence: float` - Confidence score (0.0 to 1.0)
- `query_type: Optional[QueryType]` - Detected query type
- `safety_warnings: List[str]` - Security warnings
- `optimization: Optional[QueryOptimization]` - Optimization analysis
- `execution: Optional[QueryExecution]` - Execution results
- `generation_time: float` - Time taken to generate
- `cached: bool` - Whether result was cached

#### DatabaseSchema
Represents database structure.

**Attributes:**
- `tables: Dict[str, TableInfo]` - Database tables
- `dialect: DatabaseDialect` - SQL dialect
- `description: Optional[str]` - Schema description

#### TableInfo
Represents a database table.

**Attributes:**
- `name: str` - Table name
- `columns: List[ColumnInfo]` - Table columns
- `indexes: List[IndexInfo]` - Table indexes
- `row_count: Optional[int]` - Approximate row count
- `sample_data: Optional[List[Tuple]]` - Sample rows

## Example Use Cases

### 1. Business Intelligence Dashboard
```python
# Generate queries for dashboard metrics
questions = [
    "What is the total revenue for this month?",
    "How many new customers signed up this week?", 
    "Which products have the highest profit margins?",
    "What is the customer churn rate by region?"
]

for question in questions:
    result = generator.generate_query(question, schema)
    print(f"Question: {question}")
    print(f"Query: {result.query}")
    print(f"Confidence: {result.confidence:.2f}\n")
```

### 2. Data Analysis Workflow
```python
# Analyze e-commerce data
analysis_queries = [
    "Show the top 10 customers by total purchase amount",
    "Find products that haven't sold in the last 30 days",
    "Calculate average order value by customer segment",
    "Identify seasonal sales patterns by month"
]

for question in analysis_queries:
    result = generator.generate_query(
        question, 
        schema, 
        include_optimization=True
    )
    
    # Execute and analyze
    execution = generator.execute_query(result.query, conn)
    
    if execution.result_set:
        print(f"Query: {question}")
        print(f"Results: {len(execution.result_set)} rows")
        print(f"Execution time: {execution.execution_time:.3f}s")
        
        # Show optimization suggestions
        if result.optimization.index_recommendations:
            print("Recommended indexes:")
            for rec in result.optimization.index_recommendations:
                print(f"  {rec}")
        print()
```

### 3. Schema Migration
```python
# Evolve database schema
def upgrade_schema_v2(old_schema):
    new_schema = old_schema.copy()
    
    # Add new columns to existing tables
    new_column = ColumnInfo("created_by", "INTEGER", nullable=True)
    new_schema.tables["products"].columns.append(new_column)
    
    # Add new table
    audit_table = TableInfo(
        name="audit_log",
        columns=[
            ColumnInfo("id", "INTEGER", primary_key=True),
            ColumnInfo("table_name", "VARCHAR(100)", nullable=False),
            ColumnInfo("action", "VARCHAR(50)", nullable=False),
            ColumnInfo("timestamp", "TIMESTAMP", nullable=False)
        ]
    )
    new_schema.tables["audit_log"] = audit_table
    
    return new_schema

# Generate migration
old_schema = create_sample_ecommerce_schema()
new_schema = upgrade_schema_v2(old_schema)
migrations = generator.generate_migration(old_schema, new_schema)

for migration in migrations:
    print(migration)
```

## Error Handling

The system provides comprehensive error handling:

```python
try:
    result = generator.generate_query("Invalid question", schema)
    
    if result.safety_warnings:
        print("Security warnings found:")
        for warning in result.safety_warnings:
            print(f"  - {warning}")
    
    if result.confidence < 0.5:
        print(f"Low confidence ({result.confidence:.2f}) - manual review recommended")
    
    if not result.query:
        print("Query generation failed:", result.explanation)
        
except Exception as e:
    print(f"Unexpected error: {e}")
```

## Performance Considerations

### Caching Strategy
- Results are cached by question + schema hash + dialect
- LRU eviction when cache reaches maximum size
- Configurable TTL for cache expiration
- Thread-safe implementation for concurrent access

### Optimization Tips
1. **Use specific questions**: Detailed questions generate better queries
2. **Provide sample data**: Include sample rows in schema for better context
3. **Enable caching**: Reuse results for similar questions
4. **Set appropriate confidence thresholds**: Filter low-confidence results
5. **Use query hints**: Provide query type hints when known

## Testing

Run the comprehensive test suite:

```bash
# With pytest (recommended)
pytest test_sql_query_generation.py -v

# Or run directly
python test_sql_query_generation.py
```

The test suite covers:
- Query generation accuracy
- Caching functionality  
- Security validation
- Multi-dialect support
- Schema introspection
- Optimization analysis
- Error handling
- Performance testing

## Security Best Practices

1. **Always validate generated queries** before execution
2. **Use parameterized queries** for user input
3. **Implement query allowlists** for production systems  
4. **Monitor for suspicious patterns** in generated queries
5. **Use read-only database connections** when possible
6. **Log all query generation attempts** for audit trails

## Limitations

- **API Dependency**: Requires Anthropic API access
- **Context Limits**: Complex schemas may exceed token limits
- **Language Support**: Optimized for English questions
- **Database Support**: Full introspection only available for SQLite
- **Performance**: Real-time generation may have latency

## Contributing

To extend this system:

1. **Add new dialects**: Implement dialect-specific features in `DialectHandler`
2. **Enhance introspection**: Add support for other database types in `SchemaIntrospector`
3. **Improve optimization**: Extend `QueryOptimizer` with more analysis patterns
4. **Add security rules**: Enhance `SecurityValidator` with additional patterns

## License

This implementation is based on examples from the Anthropic Cookbook and is provided for educational and development purposes.