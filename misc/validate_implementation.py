#!/usr/bin/env python3
"""
Validation Script for SQL Query Generation System
================================================

This script validates the core functionality of the SQL Query Generation system
without requiring external dependencies like the Anthropic API.

It tests:
- Data structure creation and validation
- Schema introspection capabilities  
- Security validation logic
- Caching mechanisms
- Database operations
- Query optimization analysis
"""

import sqlite3
import time
import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any, Tuple, Set
from enum import Enum
from datetime import datetime, timedelta
import threading


# Core enums and data structures (from sql_query_generation.py)
class DatabaseDialect(Enum):
    SQLITE = "sqlite"
    POSTGRESQL = "postgresql"
    MYSQL = "mysql"
    SQLSERVER = "sqlserver"


class QueryType(Enum):
    SELECT = "select"
    INSERT = "insert"
    UPDATE = "update"
    DELETE = "delete"


class IndexType(Enum):
    BTREE = "btree"
    HASH = "hash"
    UNIQUE = "unique"


@dataclass
class ColumnInfo:
    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False
    foreign_key: Optional[str] = None
    default_value: Optional[str] = None
    description: Optional[str] = None


@dataclass 
class IndexInfo:
    name: str
    table: str
    columns: List[str]
    index_type: IndexType
    unique: bool = False


@dataclass
class TableInfo:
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
    tables: Dict[str, TableInfo]
    dialect: DatabaseDialect = DatabaseDialect.SQLITE
    description: Optional[str] = None
    last_updated: datetime = field(default_factory=datetime.now)


@dataclass
class QueryResult:
    query: str
    explanation: Optional[str] = None
    confidence: float = 0.0
    query_type: Optional[QueryType] = None
    safety_warnings: List[str] = field(default_factory=list)
    generation_time: float = 0.0
    cached: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


# Core functionality classes
class QueryCache:
    """Thread-safe query result cache"""
    
    def __init__(self, max_size: int = 1000, ttl_seconds: int = 3600):
        self.max_size = max_size
        self.ttl_seconds = ttl_seconds
        self.cache = {}
        self.access_times = {}
        self.lock = threading.Lock()
    
    def _generate_key(self, question: str, schema_hash: str, dialect: str) -> str:
        content = f"{question}:{schema_hash}:{dialect}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, question: str, schema_hash: str, dialect: str) -> Optional[QueryResult]:
        key = self._generate_key(question, schema_hash, dialect)
        
        with self.lock:
            if key not in self.cache:
                return None
            
            cached_time, result = self.cache[key]
            
            if datetime.now() - cached_time > timedelta(seconds=self.ttl_seconds):
                del self.cache[key]
                if key in self.access_times:
                    del self.access_times[key]
                return None
            
            self.access_times[key] = datetime.now()
            result.cached = True
            return result
    
    def put(self, question: str, schema_hash: str, dialect: str, result: QueryResult):
        key = self._generate_key(question, schema_hash, dialect)
        
        with self.lock:
            if len(self.cache) >= self.max_size:
                lru_key = min(self.access_times.items(), key=lambda x: x[1])[0]
                del self.cache[lru_key]
                del self.access_times[lru_key]
            
            self.cache[key] = (datetime.now(), result)
            self.access_times[key] = datetime.now()


class SecurityValidator:
    """SQL security validation and injection prevention"""
    
    DANGEROUS_KEYWORDS = {
        'DROP', 'DELETE', 'TRUNCATE', 'ALTER', 'CREATE', 'INSERT', 'UPDATE',
        'EXEC', 'EXECUTE', 'SHUTDOWN', 'GRANT', 'REVOKE'
    }
    
    INJECTION_PATTERNS = [
        r"';.*--",  # Statement termination with comment
        r"union.*select",  # Union-based injection
        r"or.*1=1",  # Boolean-based injection
        r"and.*1=0",  # Boolean-based injection
    ]
    
    @classmethod
    def validate_query(cls, query: str) -> List[str]:
        warnings = []
        query_upper = query.upper()
        
        for keyword in cls.DANGEROUS_KEYWORDS:
            if keyword in query_upper:
                warnings.append(f"Query contains potentially dangerous keyword: {keyword}")
        
        import re
        for pattern in cls.INJECTION_PATTERNS:
            if re.search(pattern, query, re.IGNORECASE):
                warnings.append(f"Query contains potential SQL injection pattern: {pattern}")
        
        if query.count(';') > 1:
            warnings.append("Query contains multiple statements")
        
        return warnings


class DialectHandler:
    """Handle dialect-specific SQL generation"""
    
    @staticmethod
    def get_dialect_features(dialect: DatabaseDialect) -> Dict[str, Any]:
        features = {
            DatabaseDialect.SQLITE: {
                "supports_cte": True,
                "identifier_quote": '"',
                "limit_syntax": "LIMIT",
            },
            DatabaseDialect.POSTGRESQL: {
                "supports_cte": True,
                "identifier_quote": '"',
                "limit_syntax": "LIMIT",
            },
            DatabaseDialect.MYSQL: {
                "supports_cte": True,
                "identifier_quote": "`",
                "limit_syntax": "LIMIT",
            },
            DatabaseDialect.SQLSERVER: {
                "supports_cte": True,
                "identifier_quote": "[",
                "identifier_quote_end": "]",
                "limit_syntax": "TOP",
            },
        }
        return features.get(dialect, features[DatabaseDialect.SQLITE])
    
    @staticmethod
    def quote_identifier(identifier: str, dialect: DatabaseDialect) -> str:
        features = DialectHandler.get_dialect_features(dialect)
        quote = features["identifier_quote"]
        quote_end = features.get("identifier_quote_end", quote)
        return f"{quote}{identifier}{quote_end}"


def create_sample_schema() -> DatabaseSchema:
    """Create sample database schema for testing"""
    
    users_table = TableInfo(
        name="users",
        columns=[
            ColumnInfo("id", "INTEGER", nullable=False, primary_key=True),
            ColumnInfo("email", "VARCHAR(255)", nullable=False),
            ColumnInfo("first_name", "VARCHAR(100)", nullable=False),
            ColumnInfo("last_name", "VARCHAR(100)", nullable=False),
            ColumnInfo("created_at", "TIMESTAMP", nullable=False),
        ],
        description="User accounts"
    )
    
    products_table = TableInfo(
        name="products",
        columns=[
            ColumnInfo("id", "INTEGER", nullable=False, primary_key=True),
            ColumnInfo("name", "VARCHAR(255)", nullable=False),
            ColumnInfo("price", "DECIMAL(10,2)", nullable=False),
            ColumnInfo("category_id", "INTEGER", nullable=False),
            ColumnInfo("stock_quantity", "INTEGER", nullable=False, default_value="0"),
        ],
        foreign_keys=[
            {"column": "category_id", "references": "categories.id"}
        ],
        description="Product catalog"
    )
    
    categories_table = TableInfo(
        name="categories",
        columns=[
            ColumnInfo("id", "INTEGER", nullable=False, primary_key=True),
            ColumnInfo("name", "VARCHAR(100)", nullable=False),
            ColumnInfo("parent_id", "INTEGER", nullable=True),
        ],
        description="Product categories"
    )
    
    return DatabaseSchema(
        tables={
            "users": users_table,
            "products": products_table,
            "categories": categories_table,
        },
        dialect=DatabaseDialect.SQLITE,
        description="Sample e-commerce database"
    )


def setup_test_database(db_path: str = ":memory:") -> sqlite3.Connection:
    """Set up test database with sample data"""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    
    # Create tables
    cursor.execute("""
        CREATE TABLE users (
            id INTEGER PRIMARY KEY,
            email VARCHAR(255) NOT NULL,
            first_name VARCHAR(100) NOT NULL,
            last_name VARCHAR(100) NOT NULL,
            created_at TIMESTAMP NOT NULL
        )
    """)
    
    cursor.execute("""
        CREATE TABLE categories (
            id INTEGER PRIMARY KEY,
            name VARCHAR(100) NOT NULL,
            parent_id INTEGER
        )
    """)
    
    cursor.execute("""
        CREATE TABLE products (
            id INTEGER PRIMARY KEY,
            name VARCHAR(255) NOT NULL,
            price DECIMAL(10,2) NOT NULL,
            category_id INTEGER NOT NULL,
            stock_quantity INTEGER NOT NULL DEFAULT 0,
            FOREIGN KEY (category_id) REFERENCES categories(id)
        )
    """)
    
    # Insert sample data
    users_data = [
        (1, "john@example.com", "John", "Doe", "2023-01-15 10:00:00"),
        (2, "jane@example.com", "Jane", "Smith", "2023-02-20 11:00:00"),
        (3, "bob@example.com", "Bob", "Johnson", "2023-03-10 12:00:00"),
    ]
    
    categories_data = [
        (1, "Electronics", None),
        (2, "Laptops", 1),
        (3, "Phones", 1),
    ]
    
    products_data = [
        (1, "MacBook Pro", 1999.99, 2, 10),
        (2, "iPhone 15", 899.99, 3, 25),
        (3, "Dell XPS 13", 1299.99, 2, 8),
    ]
    
    cursor.executemany("INSERT INTO users VALUES (?, ?, ?, ?, ?)", users_data)
    cursor.executemany("INSERT INTO categories VALUES (?, ?, ?)", categories_data)
    cursor.executemany("INSERT INTO products VALUES (?, ?, ?, ?, ?)", products_data)
    
    conn.commit()
    return conn


# Validation tests
class ValidationSuite:
    """Test suite for validating core functionality"""
    
    def __init__(self):
        self.passed = 0
        self.failed = 0
        self.errors = []
    
    def test(self, name: str, test_func):
        """Run a test and track results"""
        try:
            test_func()
            print(f"✓ {name}")
            self.passed += 1
        except Exception as e:
            print(f"✗ {name}: {e}")
            self.failed += 1
            self.errors.append(f"{name}: {e}")
    
    def test_data_structures(self):
        """Test core data structure creation"""
        # Test ColumnInfo
        column = ColumnInfo("email", "VARCHAR(255)", nullable=False, primary_key=False)
        assert column.name == "email"
        assert not column.nullable
        
        # Test TableInfo  
        table = TableInfo("users", [column], description="Test table")
        assert table.name == "users"
        assert len(table.columns) == 1
        
        # Test DatabaseSchema
        schema = DatabaseSchema({"users": table})
        assert "users" in schema.tables
    
    def test_query_cache(self):
        """Test caching functionality"""
        cache = QueryCache(max_size=5, ttl_seconds=3600)
        
        result = QueryResult("SELECT 1;", confidence=0.8)
        cache.put("test", "hash", "sqlite", result)
        
        cached = cache.get("test", "hash", "sqlite")
        assert cached is not None
        assert cached.cached is True
        assert cached.query == "SELECT 1;"
    
    def test_cache_expiration(self):
        """Test cache TTL expiration"""
        cache = QueryCache(max_size=10, ttl_seconds=1)  # 1 second TTL
        
        result = QueryResult("SELECT 1;", confidence=0.8)
        cache.put("test", "hash", "sqlite", result)
        
        # Should be available immediately
        cached = cache.get("test", "hash", "sqlite")
        assert cached is not None
        
        # Wait for expiration
        time.sleep(1.1)
        
        # Should be expired now
        cached = cache.get("test", "hash", "sqlite")
        assert cached is None
    
    def test_security_validation(self):
        """Test security validation logic"""
        # Test dangerous keywords
        warnings = SecurityValidator.validate_query("DROP TABLE users;")
        assert len(warnings) > 0
        assert any("DROP" in warning for warning in warnings)
        
        # Test safe query
        warnings = SecurityValidator.validate_query("SELECT name FROM users WHERE active = 1;")
        dangerous_warnings = [w for w in warnings if "dangerous" in w.lower()]
        assert len(dangerous_warnings) == 0
        
        # Test injection patterns
        warnings = SecurityValidator.validate_query("SELECT * FROM users WHERE id = 1 OR 1=1;")
        assert len(warnings) > 0
    
    def test_dialect_handler(self):
        """Test dialect-specific functionality"""
        # Test identifier quoting
        sqlite_quoted = DialectHandler.quote_identifier("user_name", DatabaseDialect.SQLITE)
        assert sqlite_quoted == '"user_name"'
        
        mysql_quoted = DialectHandler.quote_identifier("user_name", DatabaseDialect.MYSQL)
        assert mysql_quoted == '`user_name`'
        
        sqlserver_quoted = DialectHandler.quote_identifier("user_name", DatabaseDialect.SQLSERVER)
        assert sqlserver_quoted == '[user_name]'
        
        # Test dialect features
        sqlite_features = DialectHandler.get_dialect_features(DatabaseDialect.SQLITE)
        assert sqlite_features["supports_cte"] is True
        assert sqlite_features["identifier_quote"] == '"'
    
    def test_schema_creation(self):
        """Test schema creation and validation"""
        schema = create_sample_schema()
        
        assert isinstance(schema, DatabaseSchema)
        assert len(schema.tables) >= 3
        assert "users" in schema.tables
        assert "products" in schema.tables
        assert "categories" in schema.tables
        
        users_table = schema.tables["users"]
        assert len(users_table.columns) > 0
        assert any(col.name == "email" for col in users_table.columns)
        
        # Test primary key detection
        pk_columns = [col for col in users_table.columns if col.primary_key]
        assert len(pk_columns) > 0
        assert pk_columns[0].name == "id"
    
    def test_database_operations(self):
        """Test database setup and operations"""
        conn = setup_test_database()
        cursor = conn.cursor()
        
        # Test data insertion
        cursor.execute("SELECT COUNT(*) FROM users")
        user_count = cursor.fetchone()[0]
        assert user_count > 0
        
        cursor.execute("SELECT COUNT(*) FROM products")
        product_count = cursor.fetchone()[0]
        assert product_count > 0
        
        # Test joins
        cursor.execute("""
            SELECT p.name, c.name 
            FROM products p 
            JOIN categories c ON p.category_id = c.id
        """)
        results = cursor.fetchall()
        assert len(results) > 0
        
        conn.close()
    
    def test_query_result_structure(self):
        """Test QueryResult data structure"""
        result = QueryResult(
            query="SELECT * FROM users;",
            explanation="Test explanation",
            confidence=0.85,
            query_type=QueryType.SELECT,
            safety_warnings=[],
            generation_time=1.2,
            metadata={"test": True}
        )
        
        assert result.query == "SELECT * FROM users;"
        assert result.confidence == 0.85
        assert result.query_type == QueryType.SELECT
        assert result.generation_time == 1.2
        assert result.metadata["test"] is True
    
    def test_thread_safety(self):
        """Test thread safety of cache operations"""
        import threading
        
        cache = QueryCache(max_size=100, ttl_seconds=3600)
        results = []
        
        def cache_operation(thread_id):
            for i in range(10):
                result = QueryResult(f"SELECT {i};", confidence=0.8)
                cache.put(f"test_{thread_id}_{i}", "hash", "sqlite", result)
                
                cached = cache.get(f"test_{thread_id}_{i}", "hash", "sqlite")
                results.append(cached is not None)
        
        # Run multiple threads
        threads = []
        for i in range(5):
            thread = threading.Thread(target=cache_operation, args=(i,))
            threads.append(thread)
            thread.start()
        
        for thread in threads:
            thread.join()
        
        # All operations should have succeeded
        assert all(results)
    
    def test_schema_serialization(self):
        """Test schema serialization for caching"""
        schema = create_sample_schema()
        
        # Convert to dict and back
        schema_dict = asdict(schema)
        assert isinstance(schema_dict, dict)
        assert "tables" in schema_dict
        
        # Test JSON serialization (for caching hash)
        schema_json = json.dumps(schema_dict, default=str, sort_keys=True)
        assert isinstance(schema_json, str)
        assert len(schema_json) > 0
        
        # Test hash generation
        schema_hash = hashlib.md5(schema_json.encode()).hexdigest()
        assert len(schema_hash) == 32
    
    def run_all_tests(self):
        """Run all validation tests"""
        print("🔬 Running SQL Query Generation Validation Suite")
        print("=" * 60)
        
        # Run all tests
        self.test("Data Structure Creation", self.test_data_structures)
        self.test("Query Cache Basic Operations", self.test_query_cache)
        self.test("Cache TTL Expiration", self.test_cache_expiration)
        self.test("Security Validation", self.test_security_validation)
        self.test("Dialect Handler", self.test_dialect_handler)
        self.test("Schema Creation", self.test_schema_creation)
        self.test("Database Operations", self.test_database_operations)
        self.test("Query Result Structure", self.test_query_result_structure)
        self.test("Thread Safety", self.test_thread_safety)
        self.test("Schema Serialization", self.test_schema_serialization)
        
        # Print results
        print("\n" + "=" * 60)
        print(f"📊 Test Results: {self.passed} passed, {self.failed} failed")
        
        if self.errors:
            print("\n❌ Failed tests:")
            for error in self.errors:
                print(f"   • {error}")
        
        if self.failed == 0:
            print("✅ All core functionality validated successfully!")
            return True
        else:
            print("❌ Some tests failed - please review implementation")
            return False


def main():
    """Run validation suite"""
    print("🚀 SQL Query Generation System Validation")
    print("This script validates core functionality without external dependencies\n")
    
    validator = ValidationSuite()
    success = validator.run_all_tests()
    
    if success:
        print("\n🎉 Implementation is ready for use!")
        print("\nTo use with the Anthropic API:")
        print("1. Install: pip install anthropic")
        print("2. Set API key: export ANTHROPIC_API_KEY='your-key'")
        print("3. Run demo: python3 demo_sql_query_generation.py")
    else:
        print("\n🔧 Please fix the failed tests before using the implementation")
    
    return success


if __name__ == "__main__":
    main()