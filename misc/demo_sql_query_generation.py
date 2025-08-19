#!/usr/bin/env python3
"""
SQL Query Generation System - Interactive Demo
==============================================

This script demonstrates the key features of the SQL Query Generation system:
- Natural language to SQL conversion
- Schema-aware query generation  
- Multi-dialect support
- Query optimization and security validation
- Caching and performance analysis

Run this script to see the system in action with sample data.
"""

import os
import sys
import sqlite3
from typing import List
import time

# Add the current directory to Python path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from sql_query_generation import (
    SQLQueryGenerator,
    DatabaseDialect,
    QueryType,
    create_sample_ecommerce_schema,
    setup_test_database
)


class DemoRunner:
    """Interactive demo runner for SQL Query Generation system"""
    
    def __init__(self, api_key: str = None):
        """Initialize demo with optional API key"""
        self.api_key = api_key
        self.generator = None
        self.schema = None
        self.db_connection = None
        
    def setup(self):
        """Set up the demo environment"""
        print("🚀 SQL Query Generation System Demo")
        print("=" * 50)
        
        # Check for API key
        if not self.api_key:
            self.api_key = os.getenv("ANTHROPIC_API_KEY")
        
        if self.api_key:
            print("✅ Anthropic API key found")
            self.generator = SQLQueryGenerator(
                api_key=self.api_key,
                dialect=DatabaseDialect.SQLITE,
                enable_caching=True
            )
        else:
            print("⚠️  No Anthropic API key found - using mock responses")
            self.generator = MockSQLQueryGenerator()
        
        # Create sample schema and database
        print("📊 Setting up sample e-commerce database...")
        self.schema = create_sample_ecommerce_schema()
        self.db_connection = setup_test_database()
        
        print(f"✅ Database ready with {len(self.schema.tables)} tables")
        for table_name, table_info in self.schema.tables.items():
            print(f"   - {table_name}: {len(table_info.columns)} columns")
        print()
    
    def run_basic_demo(self):
        """Demonstrate basic query generation"""
        print("1️⃣  BASIC QUERY GENERATION")
        print("-" * 30)
        
        questions = [
            "Show me all users",
            "What are the top 5 most expensive products?",
            "How many orders has each user made?",
            "Which products are running low on stock?"
        ]
        
        for i, question in enumerate(questions, 1):
            print(f"\n{i}. Question: {question}")
            
            start_time = time.time()
            result = self.generator.generate_query(question, self.schema)
            end_time = time.time()
            
            print(f"   Generated Query: {result.query}")
            print(f"   Query Type: {result.query_type.value if result.query_type else 'Unknown'}")
            print(f"   Confidence: {result.confidence:.2f}")
            print(f"   Generation Time: {end_time - start_time:.2f}s")
            print(f"   Cached: {result.cached}")
            
            if result.safety_warnings:
                print(f"   ⚠️  Safety Warnings: {result.safety_warnings}")
    
    def run_caching_demo(self):
        """Demonstrate caching functionality"""
        print("\n\n2️⃣  CACHING DEMONSTRATION")
        print("-" * 30)
        
        question = "Count how many users we have"
        
        print(f"Question: {question}")
        
        # First call - should generate new query
        print("\nFirst call (generating new query):")
        start_time = time.time()
        result1 = self.generator.generate_query(question, self.schema)
        end_time = time.time()
        print(f"   Time: {end_time - start_time:.3f}s")
        print(f"   Cached: {result1.cached}")
        
        # Second call - should return cached result
        print("\nSecond call (from cache):")
        start_time = time.time()
        result2 = self.generator.generate_query(question, self.schema)
        end_time = time.time()
        print(f"   Time: {end_time - start_time:.3f}s")
        print(f"   Cached: {result2.cached}")
        
        print(f"   Speed improvement: {((result1.generation_time / result2.generation_time) - 1) * 100:.1f}x faster")
    
    def run_optimization_demo(self):
        """Demonstrate query optimization features"""
        print("\n\n3️⃣  QUERY OPTIMIZATION")
        print("-" * 30)
        
        question = "Show all product details with their category names"
        result = self.generator.generate_query(
            question, 
            self.schema,
            include_optimization=True
        )
        
        print(f"Question: {question}")
        print(f"Generated Query: {result.query}")
        
        if result.optimization:
            print("\n📈 Optimization Analysis:")
            
            if result.optimization.suggestions:
                print("   Suggestions:")
                for suggestion in result.optimization.suggestions:
                    print(f"     • {suggestion}")
            
            if result.optimization.index_recommendations:
                print("   Index Recommendations:")
                for rec in result.optimization.index_recommendations:
                    print(f"     • {rec}")
            
            if result.optimization.performance_warnings:
                print("   Performance Warnings:")
                for warning in result.optimization.performance_warnings:
                    print(f"     ⚠️  {warning}")
    
    def run_security_demo(self):
        """Demonstrate security validation"""
        print("\n\n4️⃣  SECURITY VALIDATION")
        print("-" * 30)
        
        # Test with potentially dangerous question
        dangerous_question = "Delete all user data permanently"
        result = self.generator.generate_query(dangerous_question, self.schema)
        
        print(f"Question: {dangerous_question}")
        print(f"Generated Query: {result.query}")
        
        if result.safety_warnings:
            print("\n🔒 Security Warnings:")
            for warning in result.safety_warnings:
                print(f"   ⚠️  {warning}")
        else:
            print("   ✅ No security issues detected")
    
    def run_multi_dialect_demo(self):
        """Demonstrate multi-dialect support"""
        print("\n\n5️⃣  MULTI-DIALECT SUPPORT")
        print("-" * 30)
        
        question = "Get the first 10 users ordered by registration date"
        dialects = [
            DatabaseDialect.SQLITE,
            DatabaseDialect.POSTGRESQL, 
            DatabaseDialect.MYSQL,
            DatabaseDialect.SQLSERVER
        ]
        
        print(f"Question: {question}")
        print("\nGenerated queries for different dialects:")
        
        for dialect in dialects:
            if hasattr(self.generator, 'dialect'):
                # Create temporary generator for each dialect
                temp_generator = SQLQueryGenerator(
                    api_key=self.api_key,
                    dialect=dialect
                ) if self.api_key else MockSQLQueryGenerator()
                
                result = temp_generator.generate_query(question, self.schema)
                print(f"   {dialect.value:12}: {result.query}")
    
    def run_execution_demo(self):
        """Demonstrate query execution"""
        print("\n\n6️⃣  QUERY EXECUTION")
        print("-" * 30)
        
        questions = [
            "Count total number of users",
            "Show top 3 products by price", 
            "List all categories"
        ]
        
        for question in questions:
            print(f"\nQuestion: {question}")
            result = self.generator.generate_query(question, self.schema)
            print(f"Query: {result.query}")
            
            # Execute query if safe
            if not result.safety_warnings or not any("dangerous" in w.lower() for w in result.safety_warnings):
                try:
                    execution = self.generator.execute_query(
                        result.query, 
                        self.db_connection,
                        explain=True
                    )
                    
                    if execution.result_set:
                        print(f"Results ({len(execution.result_set)} rows):")
                        for row in execution.result_set[:3]:  # Show first 3 rows
                            print(f"   {row}")
                        if len(execution.result_set) > 3:
                            print(f"   ... and {len(execution.result_set) - 3} more rows")
                    
                    print(f"Execution Time: {execution.execution_time:.3f}s")
                    
                except Exception as e:
                    print(f"Execution failed: {e}")
            else:
                print("⚠️  Skipping execution due to security warnings")
    
    def run_schema_introspection_demo(self):
        """Demonstrate schema introspection"""
        print("\n\n7️⃣  SCHEMA INTROSPECTION")
        print("-" * 30)
        
        if hasattr(self.generator, 'introspect_database'):
            print("Introspecting database schema...")
            introspected_schema = self.generator.introspect_database(self.db_connection)
            
            print(f"Discovered {len(introspected_schema.tables)} tables:")
            for table_name, table_info in introspected_schema.tables.items():
                print(f"\n📋 Table: {table_name}")
                print(f"   Columns: {len(table_info.columns)}")
                print(f"   Rows: ~{table_info.row_count}")
                
                if table_info.indexes:
                    print(f"   Indexes: {[idx.name for idx in table_info.indexes]}")
                
                if table_info.sample_data:
                    print("   Sample data:")
                    for i, row in enumerate(table_info.sample_data[:2]):
                        print(f"     Row {i+1}: {row}")
        else:
            print("Schema introspection not available in mock mode")
    
    def run_interactive_mode(self):
        """Run interactive question-answering mode"""
        print("\n\n🎯 INTERACTIVE MODE")
        print("-" * 30)
        print("Ask any question about the e-commerce database (type 'quit' to exit):")
        print("Example questions:")
        print("  - What is the total revenue?")
        print("  - Which users have never placed an order?") 
        print("  - Show me products that need restocking")
        print()
        
        while True:
            try:
                question = input("❓ Your question: ").strip()
                
                if question.lower() in ['quit', 'exit', 'q']:
                    break
                
                if not question:
                    continue
                
                print("\n🤖 Generating SQL query...")
                result = self.generator.generate_query(
                    question, 
                    self.schema,
                    include_explanation=True,
                    include_optimization=True
                )
                
                print(f"📝 Generated Query: {result.query}")
                print(f"💡 Explanation: {result.explanation}")
                print(f"📊 Confidence: {result.confidence:.2f}")
                
                if result.optimization and result.optimization.suggestions:
                    print(f"⚡ Optimization Tips:")
                    for suggestion in result.optimization.suggestions[:2]:
                        print(f"   • {suggestion}")
                
                # Execute if safe and user wants to
                if not result.safety_warnings:
                    execute = input("\n🚀 Execute query? (y/n): ").lower().startswith('y')
                    if execute:
                        try:
                            execution = self.generator.execute_query(result.query, self.db_connection)
                            if execution.result_set:
                                print(f"\n📋 Results ({len(execution.result_set)} rows):")
                                for row in execution.result_set[:5]:
                                    print(f"   {row}")
                                if len(execution.result_set) > 5:
                                    print(f"   ... and {len(execution.result_set) - 5} more rows")
                        except Exception as e:
                            print(f"❌ Execution error: {e}")
                else:
                    print("⚠️  Query not executed due to safety warnings:")
                    for warning in result.safety_warnings:
                        print(f"   • {warning}")
                
                print()
                
            except KeyboardInterrupt:
                print("\n\nDemo interrupted by user")
                break
            except Exception as e:
                print(f"Error: {e}")
    
    def cleanup(self):
        """Clean up resources"""
        if self.db_connection:
            self.db_connection.close()
        print("\n✅ Demo completed successfully!")


class MockSQLQueryGenerator:
    """Mock generator for demonstration when no API key is available"""
    
    def __init__(self):
        self.dialect = DatabaseDialect.SQLITE
        self.cache = {}
        
        # Pre-defined mock responses
        self.mock_responses = {
            "show me all users": {
                "query": "SELECT * FROM users;",
                "explanation": "This query retrieves all columns and rows from the users table.",
                "confidence": 0.95
            },
            "what are the top 5 most expensive products": {
                "query": "SELECT name, price FROM products ORDER BY price DESC LIMIT 5;",
                "explanation": "This query gets the product names and prices, sorted by price in descending order, limited to 5 results.",
                "confidence": 0.92
            },
            "how many orders has each user made": {
                "query": "SELECT u.first_name, u.last_name, COUNT(o.id) as order_count FROM users u LEFT JOIN orders o ON u.id = o.user_id GROUP BY u.id, u.first_name, u.last_name;",
                "explanation": "This query joins users with orders and counts the number of orders per user, including users with zero orders.",
                "confidence": 0.88
            },
            "count how many users we have": {
                "query": "SELECT COUNT(*) FROM users;",
                "explanation": "This query counts the total number of rows in the users table.",
                "confidence": 0.98
            },
            "show all product details with their category names": {
                "query": "SELECT p.*, c.name as category_name FROM products p JOIN categories c ON p.category_id = c.id;",
                "explanation": "This query joins products with categories to show all product details along with category names.",
                "confidence": 0.90
            }
        }
    
    def generate_query(self, question, schema, **kwargs):
        """Generate mock query response"""
        from sql_query_generation import QueryResult, QueryType, QueryOptimization
        
        # Check cache first
        cache_key = question.lower()
        if cache_key in self.cache:
            result = self.cache[cache_key]
            result.cached = True
            return result
        
        # Get mock response
        mock_data = self.mock_responses.get(
            question.lower(),
            {
                "query": f"-- Mock query for: {question}",
                "explanation": f"This would be a query to handle: {question}",
                "confidence": 0.75
            }
        )
        
        # Create optimization suggestions
        optimization = None
        if kwargs.get('include_optimization'):
            optimization = QueryOptimization(
                original_query=mock_data["query"],
                suggestions=["Consider using specific column names instead of SELECT *"],
                index_recommendations=["CREATE INDEX idx_products_price ON products(price)"],
                performance_warnings=[]
            )
        
        result = QueryResult(
            query=mock_data["query"],
            explanation=mock_data["explanation"] if kwargs.get('include_explanation') else None,
            confidence=mock_data["confidence"],
            query_type=QueryType.SELECT,
            safety_warnings=[],
            optimization=optimization,
            generation_time=0.1,
            cached=False,
            metadata={"mock": True}
        )
        
        # Cache result
        self.cache[cache_key] = result
        return result
    
    def execute_query(self, query, connection, explain=False):
        """Execute query using the real database connection"""
        from sql_query_generation import QueryExecution
        
        start_time = time.time()
        execution = QueryExecution()
        
        try:
            cursor = connection.cursor()
            cursor.execute(query)
            execution.result_set = cursor.fetchall()
            execution.execution_time = time.time() - start_time
        except Exception as e:
            execution.error = str(e)
            execution.execution_time = time.time() - start_time
        
        return execution


def main():
    """Main demo function"""
    print("🎬 Starting SQL Query Generation Demo...")
    
    # Get API key from environment or user
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("\nNo ANTHROPIC_API_KEY found in environment.")
        print("You can:")
        print("1. Set the environment variable: export ANTHROPIC_API_KEY='your-key'")
        print("2. Run demo with mock responses (limited functionality)")
        print()
        
        choice = input("Continue with mock responses? (y/n): ").lower().strip()
        if not choice.startswith('y'):
            print("Demo cancelled. Please set your API key and try again.")
            return
    
    # Initialize and run demo
    demo = DemoRunner(api_key)
    
    try:
        demo.setup()
        
        # Run all demo sections
        demo.run_basic_demo()
        demo.run_caching_demo()
        demo.run_optimization_demo()
        demo.run_security_demo()
        demo.run_multi_dialect_demo()
        demo.run_execution_demo()
        demo.run_schema_introspection_demo()
        
        # Ask if user wants interactive mode
        print("\n" + "="*50)
        interactive = input("Would you like to try interactive mode? (y/n): ").lower().strip()
        if interactive.startswith('y'):
            demo.run_interactive_mode()
        
    except KeyboardInterrupt:
        print("\n\nDemo interrupted by user")
    except Exception as e:
        print(f"\nDemo error: {e}")
    finally:
        demo.cleanup()


if __name__ == "__main__":
    main()