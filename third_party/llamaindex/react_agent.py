"""
ReAct Agent with LlamaIndex - Production Implementation

This module implements ReAct (Reasoning + Acting) agents that can use tools
to solve complex problems step by step.
"""

import os
import json
import re
from typing import List, Dict, Any, Optional, Callable
from dataclasses import dataclass, field
from abc import ABC, abstractmethod

# Import mock classes from basic_rag
from .basic_rag import MockDocument, MockEmbedding, MockVectorStoreIndex, MockLLM

class MockBaseTool(ABC):
    """Mock base tool interface."""
    
    def __init__(self, name: str, description: str):
        self.name = name
        self.description = description
    
    @abstractmethod
    def call(self, **kwargs) -> Any:
        """Call the tool with given arguments."""
        pass

class MockFunctionTool(MockBaseTool):
    """Mock function tool that wraps a Python function."""
    
    def __init__(self, fn: Callable, name: Optional[str] = None, description: Optional[str] = None):
        self.fn = fn
        name = name or fn.__name__
        description = description or fn.__doc__ or f"Function tool for {name}"
        super().__init__(name, description)
    
    def call(self, **kwargs) -> Any:
        """Call the wrapped function."""
        return self.fn(**kwargs)
    
    @classmethod
    def from_defaults(cls, fn: Callable, name: Optional[str] = None, description: Optional[str] = None):
        """Create tool from function with defaults."""
        return cls(fn, name, description)

class MockQueryEngineTool(MockBaseTool):
    """Mock query engine tool."""
    
    def __init__(self, query_engine, name: str, description: str):
        super().__init__(name, description)
        self.query_engine = query_engine
    
    def call(self, input: str, **kwargs) -> str:
        """Call the query engine with input."""
        response = self.query_engine.query(input)
        return str(response)

@dataclass
class ToolMetadata:
    """Metadata for tools."""
    name: str
    description: str

@dataclass
class ReActConfig:
    """Configuration for ReAct Agent."""
    max_iterations: int = 10
    temperature: float = 0.0
    llm_model: str = "claude-3-opus-20240229"
    verbose: bool = True

class ReActAgent:
    """
    ReAct Agent implementation that can reason about and use tools.
    
    The agent follows the ReAct pattern:
    1. Thought: Reason about what to do next
    2. Action: Choose a tool to use
    3. Action Input: Provide input to the tool
    4. Observation: See the result of the tool
    5. Repeat until the problem is solved
    """
    
    def __init__(self, tools: List[MockBaseTool], llm: Optional[MockLLM] = None, 
                 config: Optional[ReActConfig] = None):
        """
        Initialize ReAct Agent.
        
        Args:
            tools: List of tools available to the agent
            llm: Language model to use for reasoning
            config: Agent configuration
        """
        self.tools = tools
        self.tool_map = {tool.name: tool for tool in tools}
        self.llm = llm or MockLLM()
        self.config = config or ReActConfig()
        
        # Build tool descriptions
        self.tool_descriptions = self._build_tool_descriptions()
        self.system_prompt = self._build_system_prompt()
    
    def _build_tool_descriptions(self) -> str:
        """Build formatted tool descriptions."""
        tool_desc = []
        for tool in self.tools:
            tool_desc.append(f"- {tool.name}: {tool.description}")
        return "\n".join(tool_desc)
    
    def _build_system_prompt(self) -> str:
        """Build the system prompt for the ReAct agent."""
        tool_names = [tool.name for tool in self.tools]
        
        return f"""You are designed to help with a variety of tasks, from answering questions to providing summaries to other types of analyses.

## Tools
You have access to a wide variety of tools. You are responsible for using the tools in any sequence you deem appropriate to complete the task at hand. This may require breaking the task into subtasks and using different tools to complete each subtask.

You have access to the following tools:
{self.tool_descriptions}

## Output Format
To answer the question, please use the following format.

```
Thought: I need to use a tool to help me answer the question.
Action: tool name (one of {tool_names}) if using a tool.
Action Input: the input to the tool, in a JSON format representing the kwargs (e.g. {{"input": "hello world", "num_beams": 5}})
```

Please ALWAYS start with a Thought.

Please use a valid JSON format for the Action Input. Do NOT do this {{'input': 'hello world', 'num_beams': 5}}.

If this format is used, the user will respond in the following format:

```
Observation: tool response
```

You should keep repeating the above format until you have enough information to answer the question without using any more tools. At that point, you MUST respond in the one of the following two formats:

```
Thought: I can answer without using any more tools.
Answer: [your answer here]
```

```
Thought: I cannot answer the question with the provided tools.
Answer: Sorry, I cannot answer your query.
```

## Current Conversation
Below is the current conversation consisting of interleaving human and assistant messages.
"""
    
    def _parse_action(self, response: str) -> tuple[Optional[str], Optional[Dict], bool]:
        """
        Parse action from agent response.
        
        Returns:
            (action_name, action_input, is_final_answer)
        """
        # Check if this is a final answer
        if "Answer:" in response and ("I can answer without using any more tools" in response 
                                     or "I cannot answer the question" in response):
            return None, None, True
        
        # Extract action and action input
        action_match = re.search(r"Action:\s*(.+)", response)
        action_input_match = re.search(r"Action Input:\s*(.+)", response, re.DOTALL)
        
        if not action_match or not action_input_match:
            return None, None, False
        
        action_name = action_match.group(1).strip()
        action_input_str = action_input_match.group(1).strip()
        
        # Parse JSON input
        try:
            action_input = json.loads(action_input_str)
        except json.JSONDecodeError:
            # Try to extract simple key-value pairs
            action_input = {"input": action_input_str}
        
        return action_name, action_input, False
    
    def _execute_tool(self, tool_name: str, tool_input: Dict) -> str:
        """Execute a tool with given input."""
        if tool_name not in self.tool_map:
            return f"Error: Tool '{tool_name}' not found. Available tools: {list(self.tool_map.keys())}"
        
        tool = self.tool_map[tool_name]
        
        try:
            result = tool.call(**tool_input)
            return str(result)
        except Exception as e:
            return f"Error executing tool '{tool_name}': {str(e)}"
    
    def chat(self, message: str) -> 'MockChatResponse':
        """
        Chat with the ReAct agent.
        
        Args:
            message: User message/query
            
        Returns:
            Agent response
        """
        conversation = [self.system_prompt, f"\nHuman: {message}\n\nAssistant:"]
        
        if self.config.verbose:
            print(f"Starting ReAct Agent conversation with query: {message}")
        
        for iteration in range(self.config.max_iterations):
            # Get agent response
            prompt = " ".join(conversation)
            response = self.llm.complete(prompt)
            
            if self.config.verbose:
                print(response)
            
            conversation.append(response)
            
            # Parse the response
            action_name, action_input, is_final = self._parse_action(response)
            
            if is_final:
                # Extract final answer
                answer_match = re.search(r"Answer:\s*(.+)", response, re.DOTALL)
                final_answer = answer_match.group(1).strip() if answer_match else response
                return MockChatResponse(final_answer)
            
            if action_name and action_input:
                # Execute the tool
                observation = self._execute_tool(action_name, action_input)
                
                if self.config.verbose:
                    print(f"Observation: {observation}")
                
                conversation.append(f"\nObservation: {observation}\n")
            else:
                # If we can't parse an action, return what we have
                return MockChatResponse(response)
        
        # Max iterations reached
        return MockChatResponse("I've reached the maximum number of reasoning steps. Please try rephrasing your question.")
    
    def get_prompts(self) -> Dict[str, Any]:
        """Get the prompts used by the agent."""
        return {
            "agent_worker:system_prompt": MockPromptTemplate(self.system_prompt)
        }
    
    @classmethod
    def from_tools(cls, tools: List[MockBaseTool], llm: Optional[MockLLM] = None, 
                   verbose: bool = True, **kwargs):
        """Create ReAct agent from tools."""
        config = ReActConfig(verbose=verbose, **kwargs)
        return cls(tools, llm, config)

class MockChatResponse:
    """Mock chat response object."""
    
    def __init__(self, response: str):
        self.response = response
    
    def __str__(self):
        return self.response

class MockPromptTemplate:
    """Mock prompt template object."""
    
    def __init__(self, template: str):
        self.template = template

class ReActAgentDemo:
    """Demonstration class for ReAct Agent functionality."""
    
    def __init__(self, use_mock: bool = True):
        self.use_mock = use_mock
        self.llm = MockLLM()
    
    def create_calculator_tools(self) -> List[MockBaseTool]:
        """Create simple calculator tools."""
        
        def multiply(a: int, b: int) -> int:
            """Multiply two integers and returns the result integer"""
            return a * b
        
        def add(a: int, b: int) -> int:
            """Add two integers and returns the result integer"""
            return a + b
        
        def subtract(a: int, b: int) -> int:
            """Subtract two integers and returns the result integer"""
            return a - b
        
        def divide(a: float, b: float) -> float:
            """Divide two numbers and returns the result"""
            if b == 0:
                raise ValueError("Cannot divide by zero")
            return a / b
        
        tools = [
            MockFunctionTool.from_defaults(fn=add),
            MockFunctionTool.from_defaults(fn=multiply),
            MockFunctionTool.from_defaults(fn=subtract),
            MockFunctionTool.from_defaults(fn=divide),
        ]
        
        return tools
    
    def create_rag_tools(self) -> List[MockBaseTool]:
        """Create RAG-based query engine tools."""
        
        # Create sample documents for Uber and Lyft
        uber_docs = [
            MockDocument(
                text="""Uber's revenue grew by $8.5 billion, or 57%, from $14.1 billion in 2020 to $22.6 billion in 2021. 
                This significant growth was driven by recovery in mobility demand as COVID-19 restrictions eased, 
                expansion of delivery services, and growth in international markets. Uber operates ridesharing, 
                food delivery, and freight services across multiple countries.""",
                metadata={"company": "uber", "year": 2021}
            )
        ]
        
        lyft_docs = [
            MockDocument(
                text="""Lyft's revenue increased by $843.6 million, or 36%, in 2021 compared to 2020, 
                growing from $2.4 billion to $3.2 billion. This growth was primarily driven by a significant 
                increase in the number of Active Riders in 2021 as vaccines became more widely distributed 
                and more communities reopened. The revenue growth was partially offset by increased driver 
                incentives recorded as a reduction to revenue.""",
                metadata={"company": "lyft", "year": 2021}
            )
        ]
        
        # Create indices and query engines
        embed_model = MockEmbedding()
        
        uber_index = MockVectorStoreIndex.from_documents(uber_docs, embed_model)
        lyft_index = MockVectorStoreIndex.from_documents(lyft_docs, embed_model)
        
        uber_engine = uber_index.as_query_engine(similarity_top_k=3)
        lyft_engine = lyft_index.as_query_engine(similarity_top_k=3)
        
        # Create query engine tools
        tools = [
            MockQueryEngineTool(
                query_engine=lyft_engine,
                name="lyft_10k",
                description="Provides information about Lyft financials for year 2021. Use a detailed plain text question as input to the tool."
            ),
            MockQueryEngineTool(
                query_engine=uber_engine,
                name="uber_10k", 
                description="Provides information about Uber financials for year 2021. Use a detailed plain text question as input to the tool."
            )
        ]
        
        return tools
    
    def demo_calculator_agent(self):
        """Demonstrate ReAct agent with calculator tools."""
        print("=" * 60)
        print("ReAct Agent Demo: Calculator Tools")
        print("=" * 60)
        
        tools = self.create_calculator_tools()
        agent = ReActAgent.from_tools(tools, llm=self.llm, verbose=True)
        
        test_queries = [
            "What is 20+(2*4)? Calculate step by step",
            "Calculate (15 * 3) - (8 / 2)",
            "What is 100 divided by 5, then multiply by 3?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nTest {i}: {query}")
            print("-" * 40)
            try:
                response = agent.chat(query)
                print(f"Final Answer: {response.response}")
            except Exception as e:
                print(f"Error: {e}")
            print()
    
    def demo_rag_agent(self):
        """Demonstrate ReAct agent with RAG tools."""
        print("=" * 60)
        print("ReAct Agent Demo: RAG Query Engine Tools")
        print("=" * 60)
        
        tools = self.create_rag_tools()
        agent = ReActAgent.from_tools(tools, llm=self.llm, verbose=True)
        
        test_queries = [
            "What was Lyft's revenue growth in 2021?",
            "Compare and contrast the revenue growth of Uber and Lyft in 2021",
            "Which company had better financial performance in 2021?"
        ]
        
        for i, query in enumerate(test_queries, 1):
            print(f"\nTest {i}: {query}")
            print("-" * 40)
            try:
                response = agent.chat(query)
                print(f"Final Answer: {response.response}")
            except Exception as e:
                print(f"Error: {e}")
            print()
    
    def demo_prompt_inspection(self):
        """Demonstrate prompt inspection."""
        print("=" * 60)
        print("ReAct Agent Demo: Prompt Inspection")
        print("=" * 60)
        
        tools = self.create_calculator_tools()
        agent = ReActAgent.from_tools(tools, llm=self.llm)
        
        prompt_dict = agent.get_prompts()
        for k, v in prompt_dict.items():
            print(f"Prompt: {k}\n")
            print(f"Value: {v.template}")
            print()
    
    def run_all_demos(self):
        """Run all demonstrations."""
        print("Starting ReAct Agent Demonstrations...")
        
        self.demo_calculator_agent()
        self.demo_rag_agent()
        self.demo_prompt_inspection()
        
        print("=" * 60)
        print("All ReAct Agent demos completed successfully!")

def main():
    """Main function to demonstrate ReAct Agent."""
    
    print("Testing ReAct Agent with Mock Components:")
    print("=" * 60)
    
    demo = ReActAgentDemo(use_mock=True)
    demo.run_all_demos()
    
    # Optionally test with real components if available
    try:
        print("\n\nTesting with Real LlamaIndex Components:")
        print("=" * 60)
        
        if os.getenv('ANTHROPIC_API_KEY'):
            real_demo = ReActAgentDemo(use_mock=False)
            # Note: Real implementation would require actual LlamaIndex imports
            print("Real component testing would require LlamaIndex installation.")
        else:
            print("ANTHROPIC_API_KEY not set. Skipping real component test.")
            
    except ImportError as e:
        print(f"Real components not available: {e}")
    except Exception as e:
        print(f"Error with real components: {e}")

if __name__ == "__main__":
    main()