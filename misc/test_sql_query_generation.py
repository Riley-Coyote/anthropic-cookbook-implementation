"""
Comprehensive Test Suite for SQL Query Generation System
=======================================================

Tests covering all features:
- Query generation from natural language
- Schema introspection and validation
- Multi-dialect support
- Query optimization
- Security validation
- Caching functionality
- Performance analysis
- Index recommendations
- Migration generation
"""

import pytest
import sqlite3
import tempfile
import os
from datetime import datetime, timedelta
from unittest.mock import Mock, patch, MagicMock

from sql_query_generation import (
    SQLQueryGenerator,
    DatabaseSchema,
    TableInfo,
    ColumnInfo,
    IndexInfo,
    QueryResult,
    QueryType,
    DatabaseDialect,
    IndexType,
    QueryCache,
    SecurityValidator,
    QueryOptimizer,
    SchemaIntrospector,
    DialectHandler,
    create_sample_ecommerce_schema,
    setup_test_database
)


class TestSQLQueryGenerator:
    """Test the main SQLQueryGenerator class"""
    
    @pytest.fixture
    def mock_anthropic_client(self):
        """Mock Anthropic client for testing"""
        client = Mock()
        response_mock = Mock()
        response_mock.content = [Mock(text="SELECT * FROM users;")]
        client.messages.create.return_value = response_mock
        return client
    
    @pytest.fixture
    def generator(self, mock_anthropic_client):
        """Create generator with mocked client"""
        with patch('sql_query_generation.Anthropic', return_value=mock_anthropic_client):
            return SQLQueryGenerator(api_key="test-key")
    
    @pytest.fixture
    def sample_schema(self):
        """Sample database schema for testing"""
        return create_sample_ecommerce_schema()
    
    @pytest.fixture
    def test_db(self):
        """Create test database connection"""
        conn = setup_test_database()
        yield conn
        conn.close()
    
    def test_initialization(self):
        """Test SQLQueryGenerator initialization"""
        with patch('sql_query_generation.Anthropic'):
            generator = SQLQueryGenerator(
                api_key="test-key",
                model="claude-3-5-sonnet-20241022",
                dialect=DatabaseDialect.POSTGRESQL,
                cache_size=500,
                cache_ttl=1800
            )
            
            assert generator.model == "claude-3-5-sonnet-20241022"
            assert generator.dialect == DatabaseDialect.POSTGRESQL
            assert generator.cache.max_size == 500
            assert generator.cache.ttl_seconds == 1800
    
    def test_generate_simple_query(self, generator, sample_schema, mock_anthropic_client):
        """Test basic query generation"""
        mock_anthropic_client.messages.create.return_value.content = [
            Mock(text="SELECT * FROM users WHERE email = 'john@example.com';")
        ]
        
        question = "Find user with email john@example.com"
        result = generator.generate_query(question, sample_schema)
        
        assert isinstance(result, QueryResult)
        assert result.query.strip() != ""
        assert result.confidence > 0
        assert result.query_type == QueryType.SELECT
        assert result.generation_time > 0
        assert not result.cached  # First time, should not be cached
    
    def test_query_caching(self, generator, sample_schema, mock_anthropic_client):
        """Test query result caching"""
        mock_anthropic_client.messages.create.return_value.content = [
            Mock(text="SELECT COUNT(*) FROM users;")
        ]
        
        question = "How many users are there?"
        
        # First call - should generate new query
        result1 = generator.generate_query(question, sample_schema)
        assert not result1.cached
        
        # Second call - should return cached result
        result2 = generator.generate_query(question, sample_schema)
        assert result2.cached
        assert result1.query == result2.query
    
    def test_safety_validation(self, generator, sample_schema, mock_anthropic_client):
        """Test SQL injection and safety validation"""
        # Test dangerous query
        mock_anthropic_client.messages.create.return_value.content = [
            Mock(text="DROP TABLE users; --")
        ]
        
        question = "Delete all users"
        result = generator.generate_query(question, sample_schema)
        
        assert len(result.safety_warnings) > 0
        assert any("DROP" in warning for warning in result.safety_warnings)
    
    def test_query_explanation(self, generator, sample_schema, mock_anthropic_client):
        """Test query explanation generation"""
        # Mock both query and explanation responses
        query_response = Mock(text="SELECT name, price FROM products ORDER BY price DESC LIMIT 5;")
        explanation_response = Mock(text="This query retrieves the top 5 most expensive products...")
        
        mock_anthropic_client.messages.create.side_effect = [
            Mock(content=[query_response]),
            Mock(content=[explanation_response])
        ]
        
        question = "What are the 5 most expensive products?"
        result = generator.generate_query(question, sample_schema, include_explanation=True)
        
        assert result.explanation is not None
        assert len(result.explanation) > 0
        assert "expensive products" in result.explanation.lower()
    
    def test_query_optimization(self, generator, sample_schema, mock_anthropic_client):
        """Test query optimization suggestions"""
        mock_anthropic_client.messages.create.return_value.content = [
            Mock(text="SELECT * FROM products WHERE category_id = 1 ORDER BY price;")
        ]
        
        question = "Show products in category 1 ordered by price"
        result = generator.generate_query(question, sample_schema, include_optimization=True)
        
        assert result.optimization is not None
        assert isinstance(result.optimization.suggestions, list)
        # Should suggest avoiding SELECT *
        assert any("SELECT *" in suggestion for suggestion in result.optimization.suggestions)
    
    def test_multiple_dialects(self, mock_anthropic_client):
        """Test different SQL dialect support"""
        mock_anthropic_client.messages.create.return_value.content = [
            Mock(text="SELECT TOP 10 * FROM users;")
        ]
        
        schema = create_sample_ecommerce_schema()
        schema.dialect = DatabaseDialect.SQLSERVER
        
        with patch('sql_query_generation.Anthropic', return_value=mock_anthropic_client):
            generator = SQLQueryGenerator(dialect=DatabaseDialect.SQLSERVER)
            result = generator.generate_query("Show first 10 users", schema)
            
            # Should generate SQL Server specific syntax
            assert "TOP" in result.query or "LIMIT" in result.query
    
    def test_query_execution(self, generator, sample_schema, test_db):
        """Test query execution functionality"""
        query = "SELECT COUNT(*) FROM users;"
        
        execution = generator.execute_query(query, test_db)
        
        assert execution.result_set is not None
        assert len(execution.result_set) > 0
        assert execution.execution_time > 0
        assert execution.error is None
    
    def test_schema_introspection(self, generator, test_db):
        """Test database schema introspection"""
        schema = generator.introspect_database(test_db)
        
        assert isinstance(schema, DatabaseSchema)
        assert len(schema.tables) > 0
        assert "users" in schema.tables
        assert "products" in schema.tables
        
        users_table = schema.tables["users"]
        assert len(users_table.columns) > 0
        assert any(col.name == "email" for col in users_table.columns)
    
    def test_confidence_calculation(self, generator, sample_schema, mock_anthropic_client):
        """Test confidence score calculation"""
        # Test high confidence query (uses actual table and column names)
        mock_anthropic_client.messages.create.return_value.content = [
            Mock(text="SELECT first_name, last_name FROM users WHERE email = ?;")
        ]
        
        result = generator.generate_query("Find user by email", sample_schema)
        assert result.confidence >= 0.7  # Should be high confidence
        
        # Test low confidence query (empty or malformed)
        mock_anthropic_client.messages.create.return_value.content = [
            Mock(text="")
        ]
        
        result = generator.generate_query("Invalid query", sample_schema)
        assert result.confidence <= 0.3  # Should be low confidence
    
    def test_query_type_detection(self, generator, sample_schema, mock_anthropic_client):
        """Test automatic query type detection"""
        test_cases = [
            ("SELECT * FROM users;", QueryType.SELECT),
            ("INSERT INTO users (name) VALUES ('John');", QueryType.INSERT),
            ("UPDATE users SET name = 'Jane';", QueryType.UPDATE),
            ("DELETE FROM users WHERE id = 1;", QueryType.DELETE),
            ("CREATE TABLE test (id INT);", QueryType.CREATE),
        ]
        
        for query, expected_type in test_cases:
            mock_anthropic_client.messages.create.return_value.content = [Mock(text=query)]
            result = generator.generate_query("Test query", sample_schema)
            assert result.query_type == expected_type
    
    def test_error_handling(self, generator, sample_schema, mock_anthropic_client):
        """Test error handling in query generation"""
        # Simulate API failure
        mock_anthropic_client.messages.create.side_effect = Exception("API Error")
        
        result = generator.generate_query("Test question", sample_schema)
        
        assert result.query == ""
        assert "Error generating query" in result.explanation
        assert result.confidence == 0.0
        assert "Generation failed" in result.safety_warnings
    
    def test_migration_generation(self, generator):
        """Test database migration generation"""
        # Create two similar schemas with differences
        old_schema = create_sample_ecommerce_schema()
        new_schema = create_sample_ecommerce_schema()
        
        # Add a new column to products table in new schema
        new_column = ColumnInfo("featured", "BOOLEAN", nullable=True, default_value="FALSE")
        new_schema.tables["products"].columns.append(new_column)
        
        migrations = generator.generate_migration(old_schema, new_schema)
        
        assert len(migrations) > 0
        assert any("ALTER TABLE products ADD COLUMN featured" in migration for migration in migrations)
    
    def test_index_recommendations(self, generator, sample_schema):
        """Test index recommendation system"""
        # Sample queries that would benefit from indexes
        test_queries = [
            "SELECT * FROM products WHERE category_id = 1;",
            "SELECT * FROM orders WHERE user_id = 123;",
            "SELECT * FROM products WHERE price > 100 ORDER BY price;",
            "SELECT * FROM orders WHERE created_at > '2024-01-01';",
        ]
        
        recommendations = generator.recommend_indexes(test_queries, sample_schema)
        
        assert len(recommendations) > 0
        # Should recommend indexes on frequently queried columns
        assert any("category_id" in rec for rec in recommendations)
        assert any("user_id" in rec for rec in recommendations)


class TestQueryCache:
    """Test the query caching functionality"""
    
    def test_cache_initialization(self):
        """Test cache initialization with parameters"""
        cache = QueryCache(max_size=100, ttl_seconds=600)
        assert cache.max_size == 100
        assert cache.ttl_seconds == 600
        assert len(cache.cache) == 0
    
    def test_cache_get_put(self):
        """Test basic cache get/put operations"""
        cache = QueryCache(max_size=10, ttl_seconds=3600)
        
        question = "test question"
        schema_hash = "abc123"
        dialect = "sqlite"
        result = QueryResult(query="SELECT 1;", confidence=0.8)
        
        # Put item in cache
        cache.put(question, schema_hash, dialect, result)
        
        # Retrieve from cache
        cached_result = cache.get(question, schema_hash, dialect)
        
        assert cached_result is not None
        assert cached_result.query == result.query
        assert cached_result.cached is True
    
    def test_cache_expiration(self):
        """Test cache TTL expiration"""
        cache = QueryCache(max_size=10, ttl_seconds=1)  # 1 second TTL
        
        question = "test question"
        schema_hash = "abc123"
        dialect = "sqlite"
        result = QueryResult(query="SELECT 1;", confidence=0.8)
        
        # Put item in cache
        cache.put(question, schema_hash, dialect, result)
        
        # Should be available immediately
        cached_result = cache.get(question, schema_hash, dialect)
        assert cached_result is not None
        
        # Wait for expiration
        import time
        time.sleep(1.1)
        
        # Should be expired now
        cached_result = cache.get(question, schema_hash, dialect)
        assert cached_result is None
    
    def test_cache_eviction(self):
        """Test cache LRU eviction"""
        cache = QueryCache(max_size=2, ttl_seconds=3600)
        
        # Fill cache to capacity
        for i in range(2):
            cache.put(f"question{i}", "hash", "sqlite", 
                     QueryResult(query=f"SELECT {i};", confidence=0.8))
        
        # Access first item to make it recently used
        cache.get("question0", "hash", "sqlite")
        
        # Add third item - should evict question1 (least recently used)
        cache.put("question2", "hash", "sqlite", 
                 QueryResult(query="SELECT 2;", confidence=0.8))
        
        # question0 should still be there (recently used)
        assert cache.get("question0", "hash", "sqlite") is not None
        
        # question1 should be evicted
        assert cache.get("question1", "hash", "sqlite") is None
        
        # question2 should be there (just added)
        assert cache.get("question2", "hash", "sqlite") is not None


class TestSecurityValidator:
    """Test SQL security validation"""
    
    def test_dangerous_keywords_detection(self):
        """Test detection of dangerous SQL keywords"""
        dangerous_queries = [
            "DROP TABLE users;",
            "DELETE FROM products;",
            "TRUNCATE TABLE orders;",
            "ALTER TABLE users ADD COLUMN password TEXT;",
            "CREATE TABLE malicious (id INT);",
        ]
        
        for query in dangerous_queries:
            warnings = SecurityValidator.validate_query(query)
            assert len(warnings) > 0
            assert any("dangerous" in warning.lower() for warning in warnings)
    
    def test_injection_patterns_detection(self):
        """Test SQL injection pattern detection"""
        injection_queries = [
            "SELECT * FROM users WHERE id = 1 OR 1=1;",
            "SELECT * FROM users WHERE name = 'admin' AND 1=0 UNION SELECT * FROM passwords;",
            "SELECT * FROM users; DROP TABLE users; --",
        ]
        
        for query in injection_queries:
            warnings = SecurityValidator.validate_query(query)
            assert len(warnings) > 0
    
    def test_safe_queries(self):
        """Test that safe queries pass validation"""
        safe_queries = [
            "SELECT name, email FROM users WHERE active = 1;",
            "SELECT p.name, c.name FROM products p JOIN categories c ON p.category_id = c.id;",
            "SELECT COUNT(*) FROM orders WHERE created_at > '2024-01-01';",
        ]
        
        for query in safe_queries:
            warnings = SecurityValidator.validate_query(query)
            # Should have minimal or no warnings for safe queries
            dangerous_warnings = [w for w in warnings if "dangerous" in w.lower()]
            assert len(dangerous_warnings) == 0
    
    def test_query_sanitization(self):
        """Test basic query sanitization"""
        malicious_query = "SELECT * FROM users; -- DROP TABLE users;"
        sanitized = SecurityValidator.sanitize_query(malicious_query)
        
        assert "DROP" not in sanitized
        assert "--" not in sanitized
        assert sanitized.strip() == "SELECT * FROM users;"


class TestDialectHandler:
    """Test SQL dialect handling functionality"""
    
    def test_dialect_features(self):
        """Test dialect-specific feature detection"""
        sqlite_features = DialectHandler.get_dialect_features(DatabaseDialect.SQLITE)
        postgresql_features = DialectHandler.get_dialect_features(DatabaseDialect.POSTGRESQL)
        
        assert sqlite_features["identifier_quote"] == '"'
        assert postgresql_features["identifier_quote"] == '"'
        
        mysql_features = DialectHandler.get_dialect_features(DatabaseDialect.MYSQL)
        assert mysql_features["identifier_quote"] == '`'
    
    def test_identifier_quoting(self):
        """Test identifier quoting for different dialects"""
        identifier = "user_name"
        
        sqlite_quoted = DialectHandler.quote_identifier(identifier, DatabaseDialect.SQLITE)
        assert sqlite_quoted == '"user_name"'
        
        mysql_quoted = DialectHandler.quote_identifier(identifier, DatabaseDialect.MYSQL)
        assert mysql_quoted == '`user_name`'
        
        sqlserver_quoted = DialectHandler.quote_identifier(identifier, DatabaseDialect.SQLSERVER)
        assert sqlserver_quoted == '[user_name]'


class TestSchemaIntrospector:
    """Test database schema introspection"""
    
    def test_sqlite_introspection(self):
        """Test SQLite schema introspection"""
        # Create test database
        conn = setup_test_database()
        
        try:
            schema = SchemaIntrospector.introspect_sqlite(conn)
            
            # Verify schema structure
            assert isinstance(schema, DatabaseSchema)
            assert schema.dialect == DatabaseDialect.SQLITE
            assert len(schema.tables) > 0
            
            # Check that users table was detected
            assert "users" in schema.tables
            users_table = schema.tables["users"]
            
            # Verify column information
            assert len(users_table.columns) > 0
            column_names = [col.name for col in users_table.columns]
            assert "id" in column_names
            assert "email" in column_names
            
            # Verify primary key detection
            pk_columns = [col for col in users_table.columns if col.primary_key]
            assert len(pk_columns) > 0
            assert pk_columns[0].name == "id"
            
        finally:
            conn.close()


class TestQueryOptimizer:
    """Test query optimization analysis"""
    
    def test_optimization_analysis(self):
        """Test query optimization suggestion generation"""
        schema = create_sample_ecommerce_schema()
        
        # Query that should trigger optimization suggestions
        query = "SELECT * FROM products WHERE category_id = 1 ORDER BY price;"
        
        optimization = QueryOptimizer.analyze_query(query, schema)
        
        assert isinstance(optimization.suggestions, list)
        assert isinstance(optimization.index_recommendations, list)
        assert isinstance(optimization.performance_warnings, list)
        
        # Should suggest avoiding SELECT *
        assert any("SELECT *" in suggestion for suggestion in optimization.suggestions)
        
        # Should recommend index on category_id
        assert any("category_id" in rec for rec in optimization.index_recommendations)
    
    def test_join_analysis(self):
        """Test analysis of JOIN queries"""
        schema = create_sample_ecommerce_schema()
        
        # Query with implicit join (should trigger warning)
        query = "SELECT * FROM products, categories WHERE products.category_id = categories.id;"
        
        optimization = QueryOptimizer.analyze_query(query, schema)
        
        # Should warn about missing explicit JOIN
        assert any("JOIN" in warning for warning in optimization.performance_warnings)
    
    def test_subquery_analysis(self):
        """Test analysis of complex subqueries"""
        schema = create_sample_ecommerce_schema()
        
        # Query with multiple subqueries
        query = """
        SELECT * FROM products 
        WHERE category_id IN (SELECT id FROM categories WHERE name = 'Electronics')
        AND price > (SELECT AVG(price) FROM products WHERE stock_quantity > 0);
        """
        
        optimization = QueryOptimizer.analyze_query(query, schema)
        
        # Should suggest using CTEs for better readability
        assert any("CTE" in suggestion for suggestion in optimization.suggestions)


class TestDataStructures:
    """Test data structure classes"""
    
    def test_column_info_creation(self):
        """Test ColumnInfo data structure"""
        column = ColumnInfo(
            name="email",
            data_type="VARCHAR(255)",
            nullable=False,
            primary_key=False,
            description="User email address"
        )
        
        assert column.name == "email"
        assert column.data_type == "VARCHAR(255)"
        assert not column.nullable
        assert column.description == "User email address"
    
    def test_table_info_creation(self):
        """Test TableInfo data structure"""
        columns = [
            ColumnInfo("id", "INTEGER", nullable=False, primary_key=True),
            ColumnInfo("name", "TEXT", nullable=False)
        ]
        
        table = TableInfo(
            name="test_table",
            columns=columns,
            description="Test table"
        )
        
        assert table.name == "test_table"
        assert len(table.columns) == 2
        assert table.description == "Test table"
    
    def test_query_result_structure(self):
        """Test QueryResult data structure"""
        result = QueryResult(
            query="SELECT * FROM users;",
            explanation="Retrieves all users",
            confidence=0.85,
            query_type=QueryType.SELECT,
            safety_warnings=[],
            generation_time=1.5
        )
        
        assert result.query == "SELECT * FROM users;"
        assert result.confidence == 0.85
        assert result.query_type == QueryType.SELECT
        assert result.generation_time == 1.5


class TestIntegration:
    """Integration tests combining multiple components"""
    
    def test_end_to_end_workflow(self):
        """Test complete workflow from question to execution"""
        # This would require actual API key for full test
        # Here we test the workflow with mocked responses
        
        with patch('sql_query_generation.Anthropic') as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client
            
            # Mock query generation
            mock_client.messages.create.return_value.content = [
                Mock(text="SELECT COUNT(*) FROM users WHERE created_at > '2024-01-01';")
            ]
            
            # Create generator and schema
            generator = SQLQueryGenerator(api_key="test-key")
            schema = create_sample_ecommerce_schema()
            
            # Generate query
            result = generator.generate_query(
                "How many users signed up this year?",
                schema,
                include_explanation=False,
                include_optimization=True,
                validate_safety=True
            )
            
            # Verify result structure
            assert result.query != ""
            assert result.confidence > 0
            assert result.query_type == QueryType.SELECT
            assert isinstance(result.safety_warnings, list)
            assert result.optimization is not None
            assert result.generation_time > 0
    
    def test_performance_with_large_schema(self):
        """Test performance with larger schemas"""
        # Create a larger schema for performance testing
        large_schema = create_sample_ecommerce_schema()
        
        # Add more tables
        for i in range(10):
            table = TableInfo(
                name=f"table_{i}",
                columns=[
                    ColumnInfo("id", "INTEGER", primary_key=True),
                    ColumnInfo("name", "TEXT"),
                    ColumnInfo("value", "DECIMAL(10,2)")
                ]
            )
            large_schema.tables[f"table_{i}"] = table
        
        with patch('sql_query_generation.Anthropic') as mock_anthropic:
            mock_client = Mock()
            mock_anthropic.return_value = mock_client
            mock_client.messages.create.return_value.content = [
                Mock(text="SELECT * FROM table_1;")
            ]
            
            generator = SQLQueryGenerator(api_key="test-key")
            
            start_time = datetime.now()
            result = generator.generate_query("Show data from table 1", large_schema)
            end_time = datetime.now()
            
            # Should complete within reasonable time
            assert (end_time - start_time).total_seconds() < 5.0
            assert result.query != ""


# Run tests if executed directly
if __name__ == "__main__":
    import sys
    
    # Check if pytest is available
    try:
        pytest.main([__file__, "-v"])
    except ImportError:
        print("pytest not available. Running basic tests...")
        
        # Run a few basic tests without pytest
        print("Testing cache functionality...")
        cache = QueryCache(max_size=5, ttl_seconds=3600)
        result = QueryResult(query="SELECT 1;", confidence=0.8)
        cache.put("test", "hash", "sqlite", result)
        cached = cache.get("test", "hash", "sqlite")
        assert cached is not None
        assert cached.cached is True
        print("✓ Cache test passed")
        
        print("Testing security validation...")
        warnings = SecurityValidator.validate_query("DROP TABLE users;")
        assert len(warnings) > 0
        print("✓ Security validation test passed")
        
        print("Testing dialect handler...")
        quoted = DialectHandler.quote_identifier("test", DatabaseDialect.MYSQL)
        assert quoted == "`test`"
        print("✓ Dialect handler test passed")
        
        print("Testing schema creation...")
        schema = create_sample_ecommerce_schema()
        assert len(schema.tables) > 0
        assert "users" in schema.tables
        print("✓ Schema creation test passed")
        
        print("\nAll basic tests passed successfully!")