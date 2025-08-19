#!/usr/bin/env python3
"""
Standalone SQL Query Generation Demo
===================================

This demo shows the SQL Query Generation system working with mock responses
to demonstrate functionality without requiring external API dependencies.
"""

import sqlite3
import time
from validate_implementation import (
    create_sample_schema,
    setup_test_database,
    QueryResult,
    QueryType,
    SecurityValidator,
    DialectHandler,
    DatabaseDialect
)


class MockQueryGenerator:
    """Mock SQL query generator for demonstration"""
    
    def __init__(self):
        self.cache = {}
        self.call_count = 0
        
        # Pre-defined responses for common questions
        self.responses = {
            "show me all users": {
                "query": "SELECT * FROM users;",
                "explanation": "This query retrieves all columns and rows from the users table, showing complete user information including ID, email, names, and creation timestamp.",
                "confidence": 0.95
            },
            "what are the top 5 most expensive products": {
                "query": "SELECT name, price FROM products ORDER BY price DESC LIMIT 5;", 
                "explanation": "This query selects product names and prices, orders them by price in descending order, and limits results to the top 5 most expensive items.",
                "confidence": 0.92
            },
            "how many orders has each user made": {
                "query": "SELECT u.first_name, u.last_name, COUNT(o.id) as order_count FROM users u LEFT JOIN orders o ON u.id = o.user_id GROUP BY u.id, u.first_name, u.last_name;",
                "explanation": "This query uses a LEFT JOIN to connect users with their orders, then groups by user and counts orders per user, including users with zero orders.",
                "confidence": 0.88
            },
            "which products are running low on stock": {
                "query": "SELECT name, stock_quantity FROM products WHERE stock_quantity < 10 ORDER BY stock_quantity ASC;",
                "explanation": "This query finds products with less than 10 items in stock and orders them by stock level to identify products that need restocking.",
                "confidence": 0.90
            },
            "count how many users we have": {
                "query": "SELECT COUNT(*) FROM users;",
                "explanation": "This query counts the total number of rows in the users table to get the total user count.",
                "confidence": 0.98
            }
        }
    
    def generate_query(self, question: str, schema, **kwargs) -> QueryResult:
        """Generate mock query response"""
        self.call_count += 1
        
        # Check cache first
        cache_key = question.lower()
        if cache_key in self.cache:
            result = self.cache[cache_key]
            result.cached = True
            return result
        
        # Get response or create generic one
        response = self.responses.get(question.lower(), {
            "query": f"-- Generated query for: {question}",
            "explanation": f"This would be a SQL query to handle the question: {question}",
            "confidence": 0.75
        })
        
        # Validate security
        warnings = SecurityValidator.validate_query(response["query"])
        
        result = QueryResult(
            query=response["query"],
            explanation=response["explanation"] if kwargs.get('include_explanation') else None,
            confidence=response["confidence"],
            query_type=QueryType.SELECT if response["query"].upper().startswith("SELECT") else None,
            safety_warnings=warnings,
            generation_time=0.1,  # Mock generation time
            cached=False,
            metadata={"mock": True, "call_count": self.call_count}
        )
        
        # Cache the result
        self.cache[cache_key] = result
        return result
    
    def execute_query(self, query: str, connection):
        """Execute query on real database"""
        try:
            cursor = connection.cursor()
            cursor.execute(query)
            return cursor.fetchall()
        except Exception as e:
            print(f"Query execution failed: {e}")
            return []


def run_demo():
    """Run the standalone demo"""
    print("🚀 SQL Query Generation - Standalone Demo")
    print("=" * 50)
    print("This demo uses mock responses to show system capabilities\n")
    
    # Setup
    generator = MockQueryGenerator()
    schema = create_sample_schema()
    db_connection = setup_test_database()
    
    print(f"📊 Created sample database with {len(schema.tables)} tables:")
    for table_name, table_info in schema.tables.items():
        print(f"   • {table_name}: {len(table_info.columns)} columns")
    
    print("\n1️⃣  BASIC QUERY GENERATION")
    print("-" * 40)
    
    test_questions = [
        "Show me all users",
        "What are the top 5 most expensive products?",
        "How many orders has each user made?", 
        "Which products are running low on stock?",
        "Count how many users we have"
    ]
    
    for i, question in enumerate(test_questions, 1):
        print(f"\n{i}. Question: {question}")
        
        # Generate query
        start_time = time.time()
        result = generator.generate_query(question, schema, include_explanation=True)
        end_time = time.time()
        
        print(f"   📝 Query: {result.query}")
        print(f"   🎯 Confidence: {result.confidence:.2f}")
        print(f"   ⏱️  Time: {end_time - start_time:.3f}s")
        print(f"   💡 Explanation: {result.explanation[:100]}...")
        
        if result.safety_warnings:
            print(f"   ⚠️  Safety Warnings: {result.safety_warnings}")
        
        # Try to execute on real database (for SELECT queries)
        if result.query.upper().startswith("SELECT") and not result.safety_warnings:
            try:
                results = generator.execute_query(result.query, db_connection)
                if results:
                    print(f"   📊 Results: {len(results)} rows")
                    for row in results[:2]:  # Show first 2 rows
                        print(f"      {row}")
                    if len(results) > 2:
                        print(f"      ... and {len(results) - 2} more rows")
            except Exception as e:
                print(f"   ❌ Execution failed: {e}")
    
    print("\n\n2️⃣  CACHING DEMONSTRATION") 
    print("-" * 40)
    
    question = "Count how many users we have"
    print(f"Question: {question}")
    
    # First call
    print("\n🔄 First call (generating):")
    start_time = time.time()
    result1 = generator.generate_query(question, schema)
    end_time = time.time()
    print(f"   Time: {end_time - start_time:.3f}s")
    print(f"   Cached: {result1.cached}")
    
    # Second call (should be cached)
    print("\n⚡ Second call (from cache):")
    start_time = time.time()
    result2 = generator.generate_query(question, schema)
    end_time = time.time()
    print(f"   Time: {end_time - start_time:.3f}s")
    print(f"   Cached: {result2.cached}")
    
    print("\n\n3️⃣  SECURITY VALIDATION")
    print("-" * 40)
    
    # Test security validation
    dangerous_queries = [
        "DROP TABLE users;",
        "DELETE FROM products;",
        "SELECT * FROM users; DROP TABLE categories;--"
    ]
    
    for query in dangerous_queries:
        print(f"\n🔍 Testing: {query}")
        warnings = SecurityValidator.validate_query(query)
        if warnings:
            print(f"   ⚠️  Warnings: {warnings}")
        else:
            print("   ✅ No warnings")
    
    print("\n\n4️⃣  MULTI-DIALECT SUPPORT")
    print("-" * 40)
    
    identifier = "user_name"
    dialects = [DatabaseDialect.SQLITE, DatabaseDialect.POSTGRESQL, 
               DatabaseDialect.MYSQL, DatabaseDialect.SQLSERVER]
    
    print(f"Quoting identifier '{identifier}' for different dialects:")
    for dialect in dialects:
        quoted = DialectHandler.quote_identifier(identifier, dialect)
        print(f"   {dialect.value:12}: {quoted}")
    
    print("\n\n5️⃣  REAL DATABASE QUERIES")
    print("-" * 40)
    
    # Execute some real queries on the test database
    real_queries = [
        ("User count", "SELECT COUNT(*) FROM users"),
        ("Product count", "SELECT COUNT(*) FROM products"), 
        ("Most expensive product", "SELECT name, price FROM products ORDER BY price DESC LIMIT 1"),
        ("Categories", "SELECT name FROM categories"),
        ("Products with categories", "SELECT p.name, c.name FROM products p JOIN categories c ON p.category_id = c.id")
    ]
    
    cursor = db_connection.cursor()
    for name, query in real_queries:
        print(f"\n📊 {name}:")
        print(f"   Query: {query}")
        try:
            cursor.execute(query)
            results = cursor.fetchall()
            print(f"   Results: {results}")
        except Exception as e:
            print(f"   Error: {e}")
    
    # Cleanup
    db_connection.close()
    
    print("\n" + "=" * 50)
    print("✅ Demo completed successfully!")
    print("\n📋 Summary:")
    print(f"   • Generated {generator.call_count} queries")
    print(f"   • Cached {len(generator.cache)} results")
    print("   • Demonstrated security validation")
    print("   • Showed multi-dialect support")
    print("   • Executed real database queries")
    
    print("\n🚀 To use with real Claude API:")
    print("   1. Install: pip install anthropic")
    print("   2. Set API key: export ANTHROPIC_API_KEY='your-key'")
    print("   3. Import and use SQLQueryGenerator from sql_query_generation.py")


if __name__ == "__main__":
    run_demo()