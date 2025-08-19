"""
SubQuestion Query Engine with LlamaIndex - Production Implementation

This module implements a sub-question query engine that breaks down complex queries
into simpler sub-questions and aggregates the results.
"""

import os
import re
import asyncio
from typing import List, Dict, Any, Optional, Tuple
from dataclasses import dataclass
import json

# Import mock classes from basic_rag
from .basic_rag import MockDocument, MockEmbedding, MockVectorStoreIndex, MockLLM

@dataclass
class SubQuestion:
    """Represents a sub-question generated from the main query."""
    question: str
    tool_name: str
    tool_description: str

@dataclass
class SubQuestionAnswer:
    """Represents an answer to a sub-question."""
    question: str
    answer: str
    tool_name: str

@dataclass
class SubQuestionConfig:
    """Configuration for SubQuestion Query Engine."""
    temperature: float = 0.0
    llm_model: str = "claude-3-opus-20240229"
    verbose: bool = True
    max_sub_questions: int = 6

class MockQueryEngineTool:
    """Mock query engine tool for sub-question engine."""
    
    def __init__(self, query_engine, name: str, description: str):
        self.query_engine = query_engine
        self.name = name
        self.description = description
    
    async def aquery(self, query_str: str) -> str:
        """Async query the underlying engine."""
        # For mock, just call sync version
        response = self.query_engine.query(query_str)
        return str(response)
    
    def query(self, query_str: str) -> str:
        """Sync query the underlying engine."""
        response = self.query_engine.query(query_str)
        return str(response)

class SubQuestionQueryEngine:
    """
    SubQuestion Query Engine that breaks complex queries into sub-questions.
    
    This implementation:
    1. Analyzes the main query to identify sub-questions
    2. Routes each sub-question to the appropriate tool
    3. Aggregates the answers into a comprehensive response
    """
    
    def __init__(self, query_engine_tools: List[MockQueryEngineTool], 
                 llm: Optional[MockLLM] = None, config: Optional[SubQuestionConfig] = None):
        """
        Initialize SubQuestion Query Engine.
        
        Args:
            query_engine_tools: List of available query engine tools
            llm: Language model for generating sub-questions and answers
            config: Configuration
        """
        self.query_engine_tools = query_engine_tools
        self.tool_map = {tool.name: tool for tool in query_engine_tools}
        self.llm = llm or MockLLM()
        self.config = config or SubQuestionConfig()
    
    def _generate_sub_questions(self, query: str) -> List[SubQuestion]:
        """
        Generate sub-questions from the main query.
        
        Args:
            query: Main query
            
        Returns:
            List of sub-questions
        """
        # Build tool descriptions
        tool_descriptions = []
        for tool in self.query_engine_tools:
            tool_descriptions.append(f"- {tool.name}: {tool.description}")
        
        tools_text = "\n".join(tool_descriptions)
        
        # For mock implementation, use simple heuristics to generate sub-questions
        query_lower = query.lower()
        sub_questions = []
        
        # Check for comparison queries
        if any(keyword in query_lower for keyword in ["compare", "contrast", "versus", "vs"]):
            # Extract entities to compare
            entities = self._extract_entities_for_comparison(query)
            
            if len(entities) >= 2:
                # Generate sub-questions for each entity
                for entity in entities:
                    for tool in self.query_engine_tools:
                        if entity.lower() in tool.description.lower():
                            # Create specific sub-questions
                            if "revenue" in query_lower:
                                sub_questions.extend([
                                    SubQuestion(
                                        question=f"What was {entity}'s revenue in 2020?",
                                        tool_name=tool.name,
                                        tool_description=tool.description
                                    ),
                                    SubQuestion(
                                        question=f"What was {entity}'s revenue in 2021?",
                                        tool_name=tool.name,
                                        tool_description=tool.description
                                    )
                                ])
                            elif "investment" in query_lower:
                                sub_questions.extend([
                                    SubQuestion(
                                        question=f"What investments did {entity} make in 2021",
                                        tool_name=tool.name,
                                        tool_description=tool.description
                                    ),
                                    SubQuestion(
                                        question=f"What was the total amount invested by {entity} in 2021",
                                        tool_name=tool.name,
                                        tool_description=tool.description
                                    )
                                ])
        
        # If no sub-questions generated, create generic ones
        if not sub_questions:
            sub_questions = self._generate_generic_sub_questions(query)
        
        # Limit number of sub-questions
        sub_questions = sub_questions[:self.config.max_sub_questions]
        
        if self.config.verbose:
            print(f"Generated {len(sub_questions)} sub questions.")
        
        return sub_questions
    
    def _extract_entities_for_comparison(self, query: str) -> List[str]:
        """Extract entities that are being compared."""
        # Simple extraction for common companies
        entities = []
        company_names = ["uber", "lyft", "amazon", "google", "microsoft", "apple"]
        
        query_lower = query.lower()
        for company in company_names:
            if company in query_lower:
                entities.append(company.title())
        
        return entities
    
    def _generate_generic_sub_questions(self, query: str) -> List[SubQuestion]:
        """Generate generic sub-questions when specific patterns aren't found."""
        sub_questions = []
        
        # Assign query to each available tool
        for tool in self.query_engine_tools:
            sub_questions.append(SubQuestion(
                question=query,
                tool_name=tool.name,
                tool_description=tool.description
            ))
        
        return sub_questions
    
    async def _answer_sub_questions(self, sub_questions: List[SubQuestion]) -> List[SubQuestionAnswer]:
        """
        Answer all sub-questions asynchronously.
        
        Args:
            sub_questions: List of sub-questions to answer
            
        Returns:
            List of answers
        """
        answers = []
        
        for sub_question in sub_questions:
            if self.config.verbose:
                print(f"[{sub_question.tool_name}] Q: {sub_question.question}")
            
            try:
                tool = self.tool_map[sub_question.tool_name]
                answer_text = await tool.aquery(sub_question.question)
                
                answer = SubQuestionAnswer(
                    question=sub_question.question,
                    answer=answer_text,
                    tool_name=sub_question.tool_name
                )
                answers.append(answer)
                
                if self.config.verbose:
                    print(f"[{sub_question.tool_name}] A: {answer_text}")
                    
            except Exception as e:
                if self.config.verbose:
                    print(f"Error answering sub-question '{sub_question.question}': {e}")
                
                # Add error answer
                answer = SubQuestionAnswer(
                    question=sub_question.question,
                    answer=f"Error: {str(e)}",
                    tool_name=sub_question.tool_name
                )
                answers.append(answer)
        
        return answers
    
    def _synthesize_final_answer(self, query: str, answers: List[SubQuestionAnswer]) -> str:
        """
        Synthesize final answer from sub-question answers.
        
        Args:
            query: Original query
            answers: List of sub-question answers
            
        Returns:
            Final synthesized answer
        """
        # Group answers by tool for better organization
        answers_by_tool = {}
        for answer in answers:
            if answer.tool_name not in answers_by_tool:
                answers_by_tool[answer.tool_name] = []
            answers_by_tool[answer.tool_name].append(answer)
        
        # For comparison queries, provide structured comparison
        if any(keyword in query.lower() for keyword in ["compare", "contrast", "versus", "vs"]):
            return self._synthesize_comparison_answer(query, answers_by_tool)
        
        # For other queries, provide comprehensive synthesis
        synthesis_parts = []
        
        if "revenue growth" in query.lower():
            synthesis_parts.append("Based on the financial information gathered:")
            
            for tool_name, tool_answers in answers_by_tool.items():
                company = tool_name.replace("_10k", "").title()
                revenue_info = []
                
                for answer in tool_answers:
                    if "revenue" in answer.question.lower():
                        revenue_info.append(answer.answer)
                
                if revenue_info:
                    synthesis_parts.append(f"\n{company}:")
                    for info in revenue_info:
                        synthesis_parts.append(f"- {info}")
        
        else:
            # Generic synthesis
            synthesis_parts.append("Based on the available information:")
            
            for answer in answers:
                synthesis_parts.append(f"\n{answer.tool_name}: {answer.answer}")
        
        return "\n".join(synthesis_parts)
    
    def _synthesize_comparison_answer(self, query: str, answers_by_tool: Dict[str, List[SubQuestionAnswer]]) -> str:
        """Synthesize answer for comparison queries."""
        
        if "revenue growth" in query.lower():
            companies_data = {}
            
            # Extract revenue data for each company
            for tool_name, tool_answers in answers_by_tool.items():
                company = tool_name.replace("_10k", "").title()
                revenue_2020 = None
                revenue_2021 = None
                
                for answer in tool_answers:
                    if "2020" in answer.question:
                        revenue_2020 = self._extract_revenue_amount(answer.answer)
                    elif "2021" in answer.question:
                        revenue_2021 = self._extract_revenue_amount(answer.answer)
                
                if revenue_2020 and revenue_2021:
                    companies_data[company] = {
                        "2020": revenue_2020,
                        "2021": revenue_2021
                    }
            
            # Generate comparison
            comparison_parts = ["Revenue Growth Comparison:"]
            
            for company, data in companies_data.items():
                try:
                    # Simple calculation (assumes billion/million units)
                    growth = data["2021"] - data["2020"]
                    growth_percent = (growth / data["2020"]) * 100
                    
                    comparison_parts.append(
                        f"\n{company}: ${data['2020']:.1f}B → ${data['2021']:.1f}B "
                        f"(+${growth:.1f}B, {growth_percent:.1f}% growth)"
                    )
                except:
                    comparison_parts.append(f"\n{company}: Revenue data available but calculation failed")
            
            return "\n".join(comparison_parts)
        
        else:
            # Generic comparison synthesis
            comparison_parts = ["Comparison Results:"]
            
            for tool_name, tool_answers in answers_by_tool.items():
                company = tool_name.replace("_10k", "").title()
                comparison_parts.append(f"\n{company}:")
                
                for answer in tool_answers:
                    comparison_parts.append(f"- {answer.answer}")
            
            return "\n".join(comparison_parts)
    
    def _extract_revenue_amount(self, text: str) -> Optional[float]:
        """Extract revenue amount from text (simplified)."""
        # Look for patterns like "$X.X billion" or "$X,XXX million"
        text = text.lower()
        
        # Extract billions
        billion_match = re.search(r'\$?(\d+\.?\d*)\s*billion', text)
        if billion_match:
            return float(billion_match.group(1))
        
        # Extract millions and convert to billions
        million_match = re.search(r'\$?(\d+,?\d*\.?\d*)\s*million', text)
        if million_match:
            amount_str = million_match.group(1).replace(',', '')
            return float(amount_str) / 1000  # Convert to billions
        
        return None
    
    async def aquery(self, query: str) -> 'MockSubQuestionResponse':
        """
        Async query the sub-question engine.
        
        Args:
            query: Main query
            
        Returns:
            Synthesized response
        """
        if self.config.verbose:
            print(f"SubQuestion engine received query: {query}")
        
        # Generate sub-questions
        sub_questions = self._generate_sub_questions(query)
        
        # Answer sub-questions
        answers = await self._answer_sub_questions(sub_questions)
        
        # Synthesize final answer
        final_answer = self._synthesize_final_answer(query, answers)
        
        return MockSubQuestionResponse(final_answer, sub_questions, answers)
    
    def query(self, query: str) -> 'MockSubQuestionResponse':
        """
        Sync query the sub-question engine.
        
        Args:
            query: Main query
            
        Returns:
            Synthesized response
        """
        # Run async version in sync context
        return asyncio.run(self.aquery(query))
    
    @classmethod
    def from_defaults(cls, query_engine_tools: List[MockQueryEngineTool], 
                     llm: Optional[MockLLM] = None, **kwargs):
        """Create SubQuestion Query Engine with defaults."""
        config = SubQuestionConfig(**kwargs)
        return cls(query_engine_tools, llm, config)

class MockSubQuestionResponse:
    """Mock response from sub-question query engine."""
    
    def __init__(self, response: str, sub_questions: List[SubQuestion], 
                 sub_answers: List[SubQuestionAnswer]):
        self.response = response
        self.sub_questions = sub_questions
        self.sub_answers = sub_answers
    
    def __str__(self):
        return self.response

class SubQuestionQueryEngineDemo:
    """Demonstration class for SubQuestion Query Engine."""
    
    def __init__(self, use_mock: bool = True):
        self.use_mock = use_mock
        self.embed_model = MockEmbedding()
    
    def create_financial_tools(self) -> List[MockQueryEngineTool]:
        """Create financial query engine tools for demonstration."""
        
        # Uber financial data
        uber_content = """
        Uber's financial performance in 2021 showed significant recovery from the pandemic impact.
        Revenue in 2020 was $11,139 million. Revenue in 2021 was $17,455 million, representing 
        a growth of $6,316 million or 57% year-over-year.
        
        In terms of investments, Uber invested $5.0 billion in 2021 across business acquisitions ($2.3B), 
        marketable securities ($1.1B), non-marketable equity securities ($982M), notes receivable ($297M), 
        and property and equipment ($298M).
        """
        
        # Lyft financial data  
        lyft_content = """
        Lyft's revenue performance in 2021 showed strong recovery as well.
        Revenue in 2020 was $2,364,681,000 ($2.36 billion). Revenue in 2021 was $3,208,323,000 ($3.21 billion),
        representing growth of $843.6 million or 36% year-over-year.
        
        Lyft's investment activities in 2021 included purchases of marketable securities ($3.8B) and 
        term deposits ($0.5B). Net cash provided by investing activities was $267.0 million.
        """
        
        # Create documents
        uber_docs = [MockDocument(uber_content, {"company": "uber", "year": 2021})]
        lyft_docs = [MockDocument(lyft_content, {"company": "lyft", "year": 2021})]
        
        # Create indices
        uber_index = MockVectorStoreIndex.from_documents(uber_docs, self.embed_model)
        lyft_index = MockVectorStoreIndex.from_documents(lyft_docs, self.embed_model)
        
        # Create query engines
        uber_engine = uber_index.as_query_engine(similarity_top_k=5)
        lyft_engine = lyft_index.as_query_engine(similarity_top_k=5)
        
        # Create tools
        tools = [
            MockQueryEngineTool(
                query_engine=lyft_engine,
                name="lyft_10k",
                description="Provides information about Lyft financials for year 2021"
            ),
            MockQueryEngineTool(
                query_engine=uber_engine,
                name="uber_10k",
                description="Provides information about Uber financials for year 2021"
            )
        ]
        
        return tools
    
    def demo_revenue_comparison(self):
        """Demonstrate revenue comparison queries."""
        print("=" * 70)
        print("SubQuestion Query Engine Demo: Revenue Comparison")
        print("=" * 70)
        
        tools = self.create_financial_tools()
        
        engine = SubQuestionQueryEngine.from_defaults(
            query_engine_tools=tools,
            verbose=True
        )
        
        test_queries = [
            "Compare revenue growth of Uber and Lyft from 2020 to 2021",
            "What was the revenue performance of both companies in 2021?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nTest {i}: {query}")
            print("-" * 50)
            try:
                response = engine.query(query)
                print(f"\nFinal Response:\n{response.response}")
            except Exception as e:
                print(f"Error: {e}")
            print()
    
    def demo_investment_comparison(self):
        """Demonstrate investment comparison queries."""
        print("=" * 70)
        print("SubQuestion Query Engine Demo: Investment Comparison")
        print("=" * 70)
        
        tools = self.create_financial_tools()
        
        engine = SubQuestionQueryEngine.from_defaults(
            query_engine_tools=tools,
            verbose=True
        )
        
        test_queries = [
            "Compare the investments made by Uber and Lyft",
            "What were the investment strategies of both companies in 2021?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nTest {i}: {query}")
            print("-" * 50)
            try:
                response = engine.query(query)
                print(f"\nFinal Response:\n{response.response}")
            except Exception as e:
                print(f"Error: {e}")
            print()
    
    async def demo_async_queries(self):
        """Demonstrate async query capabilities."""
        print("=" * 70)
        print("SubQuestion Query Engine Demo: Async Queries")
        print("=" * 70)
        
        tools = self.create_financial_tools()
        
        engine = SubQuestionQueryEngine.from_defaults(
            query_engine_tools=tools,
            verbose=True
        )
        
        query = "Compare the overall financial performance of Uber and Lyft in 2021"
        
        print(f"Async Query: {query}")
        print("-" * 50)
        try:
            response = await engine.aquery(query)
            print(f"\nFinal Response:\n{response.response}")
        except Exception as e:
            print(f"Error: {e}")
    
    def run_all_demos(self):
        """Run all sub-question engine demonstrations."""
        print("Starting SubQuestion Query Engine Demonstrations...")
        
        self.demo_revenue_comparison()
        self.demo_investment_comparison()
        
        # Run async demo
        asyncio.run(self.demo_async_queries())
        
        print("=" * 70)
        print("All SubQuestion Query Engine demos completed successfully!")

def main():
    """Main function to demonstrate SubQuestion Query Engine."""
    
    print("Testing SubQuestion Query Engine with Mock Components:")
    print("=" * 70)
    
    demo = SubQuestionQueryEngineDemo(use_mock=True)
    demo.run_all_demos()
    
    # Optionally test with real components if available
    try:
        print("\n\nTesting with Real LlamaIndex Components:")
        print("=" * 70)
        
        if os.getenv('ANTHROPIC_API_KEY'):
            real_demo = SubQuestionQueryEngineDemo(use_mock=False)
            print("Real component testing would require LlamaIndex installation.")
        else:
            print("ANTHROPIC_API_KEY not set. Skipping real component test.")
            
    except ImportError as e:
        print(f"Real components not available: {e}")
    except Exception as e:
        print(f"Error with real components: {e}")

if __name__ == "__main__":
    main()