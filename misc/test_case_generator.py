"""
Test Case Generator
==================

A production-ready system for generating synthetic test data for prompt templates.
Extracts variables from templates and generates realistic test cases using Claude.
"""

import re
import json
import logging
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Any, Union
from anthropic import Anthropic


@dataclass
class TestCase:
    """A generated test case with variable values"""
    variables: Dict[str, str]
    planning: Optional[str] = None
    metadata: Optional[Dict[str, Any]] = None
    generation_time: Optional[float] = None


@dataclass
class PromptTemplate:
    """A prompt template with variables and metadata"""
    template: str
    variables: List[str]
    description: Optional[str] = None
    examples: List[Dict[str, str]] = field(default_factory=list)


class TestCaseGenerator:
    """
    Production-ready test case generator for prompt templates.
    
    Features:
    - Automatic variable extraction from templates
    - Customizable generation prompts
    - Support for example-guided generation
    - Batch generation capabilities
    - Comprehensive error handling
    - Quality validation
    """
    
    def __init__(
        self,
        api_key: Optional[str] = None,
        model: str = "claude-3-5-sonnet-20241022",
        max_retries: int = 3,
        timeout: float = 60.0
    ):
        """
        Initialize the test case generator.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use
            max_retries: Maximum retry attempts for API calls
            timeout: Request timeout in seconds
        """
        self.client = Anthropic(api_key=api_key)
        self.model = model
        self.max_retries = max_retries
        self.timeout = timeout
        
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
    
    def extract_variables(self, prompt_template: str) -> List[str]:
        """
        Extract variables from a prompt template.
        
        Args:
            prompt_template: Template string with {{variable}} placeholders
            
        Returns:
            List of unique variable names
        """
        pattern = r'{{([^}]+)}}'
        variables = re.findall(pattern, prompt_template)
        return list(set(variables))
    
    def create_prompt_template(
        self,
        template: str,
        description: Optional[str] = None,
        examples: Optional[List[Dict[str, str]]] = None
    ) -> PromptTemplate:
        """
        Create a PromptTemplate object from a template string.
        
        Args:
            template: Template string with {{variable}} placeholders
            description: Optional description of the template's purpose
            examples: Optional list of example variable assignments
            
        Returns:
            PromptTemplate object
        """
        variables = self.extract_variables(template)
        return PromptTemplate(
            template=template,
            variables=variables,
            description=description,
            examples=examples or []
        )
    
    def _construct_variables_block(self, variables: List[str]) -> str:
        """Construct the variables block for the generation prompt"""
        output = ""
        for var in variables:
            output += f"<{var}>\n"
            output += f"[a full, complete, value for the variable \"{var}\". (You do not need to repeat the variable name inside the tags.)]\n"
            output += f"</{var}>\n"
        return output.strip()
    
    def _construct_example_block(self, example: Dict[str, str]) -> str:
        """Construct an example block from a dictionary of variables"""
        output = "<example>\n<variables>\n"
        for key, value in example.items():
            output += f"<{key}>\n{value}\n</{key}>\n"
        output = output.strip()
        output += "\n</variables>\n</example>"
        return output
    
    def _build_generation_prompt(
        self,
        prompt_template: PromptTemplate,
        custom_planning: Optional[str] = None
    ) -> str:
        """Build the prompt for generating test cases"""
        
        variables_list = "\n".join(prompt_template.variables)
        variables_block = self._construct_variables_block(prompt_template.variables)
        
        if prompt_template.examples:
            examples_section = "\n\nHere are the example test cases provided by the user.\n<examples>\n"
            for example in prompt_template.examples:
                examples_section += self._construct_example_block(example) + "\n"
            examples_section += "</examples>"
            
            base_prompt = f"""<Prompt Template>
{prompt_template.template}
</Prompt Template>

Your job is to construct a test case for the prompt template above. This template contains "variables", which are placeholders to be filled in later. In this case, the variables are:

<variables>
{variables_list}
</variables>
{examples_section}

First, in <planning> tags, do the following:

1. Summarize the prompt template. What is the goal of the user who created it?
2. For each variable in <variables>, carefully consider what a paradigmatic, realistic example of that variable would look like. You'll want to note who will be responsible "in prod" for supplying values. Written by a human "end user"? Downloaded from a website? Extracted from a database? Think about things like length, format, and tone in addition to semantic content. Use the examples provided by the user to guide this exercise. The goal is to acquire a sense of the statistical distribution the examples are being drawn from. The example you write should be drawn from that same distribution, but sufficiently different from the examples that it provides additional signal. A tricky balancing act, but I have faith in you.

Once you're done, output a test case for this prompt template with a full, complete, value for each variable. The output format should consist of a tagged block for each variable, with the value inside the block, like the below:

<variables>
{variables_block}
</variables>"""
        else:
            base_prompt = f"""<Prompt Template>
{prompt_template.template}
</Prompt Template>

Your job is to construct a test case for the prompt template above. This template contains "variables", which are placeholders to be filled in later. In this case, the variables are:

<variables>
{variables_list}
</variables>

First, in <planning> tags, do the following:

1. Summarize the prompt template. What is the goal of the user who created it?
2. For each variable in <variables>, carefully consider what a paradigmatic, realistic example of that variable would look like. You'll want to note who will be responsible "in prod" for supplying values. Written by a human "end user"? Downloaded from a website? Extracted from a database? Think about things like length, format, and tone in addition to semantic content.

Then, output a test case for this prompt template with a full, complete, value for each variable. The output format should consist of a tagged block for each variable, with the value inside the block, like the below:

<variables>
{variables_block}
</variables>"""
        
        return base_prompt
    
    def _parse_test_case_response(self, response_text: str, variables: List[str]) -> TestCase:
        """Parse Claude's response to extract test case variables and planning"""
        # Extract planning
        planning_match = re.search(r'<planning>(.*?)</planning>', response_text, re.DOTALL)
        planning = planning_match.group(1).strip() if planning_match else None
        
        # Extract variables
        extracted_variables = {}
        
        # First try to find the variables block
        variables_block_match = re.search(r'<variables>(.*?)</variables>', response_text, re.DOTALL)
        if variables_block_match:
            variables_content = variables_block_match.group(1)
            
            # Extract each variable from within the block
            for var in variables:
                var_match = re.search(f'<{var}>(.*?)</{var}>', variables_content, re.DOTALL)
                if var_match:
                    extracted_variables[var] = var_match.group(1).strip()
        
        # Fallback: try to extract variables from anywhere in the response
        for var in variables:
            if var not in extracted_variables:
                var_match = re.search(f'<{var}>(.*?)</{var}>', response_text, re.DOTALL)
                if var_match:
                    extracted_variables[var] = var_match.group(1).strip()
        
        return TestCase(
            variables=extracted_variables,
            planning=planning
        )
    
    def generate_test_case(
        self,
        prompt_template: Union[str, PromptTemplate],
        custom_planning: Optional[str] = None,
        include_metadata: bool = True
    ) -> TestCase:
        """
        Generate a single test case for a prompt template.
        
        Args:
            prompt_template: Template string or PromptTemplate object
            custom_planning: Optional custom planning instructions
            include_metadata: Whether to include generation metadata
            
        Returns:
            TestCase with generated variable values
        """
        start_time = time.time()
        
        # Convert string to PromptTemplate if needed
        if isinstance(prompt_template, str):
            prompt_template = self.create_prompt_template(prompt_template)
        
        try:
            self.logger.info(f"Generating test case for template with {len(prompt_template.variables)} variables")
            
            generation_prompt = self._build_generation_prompt(prompt_template, custom_planning)
            
            messages = [{"role": "user", "content": generation_prompt}]
            if custom_planning:
                messages.append({"role": "assistant", "content": custom_planning})
            
            # Make API call with retries
            for attempt in range(self.max_retries):
                try:
                    response = self.client.messages.create(
                        model=self.model,
                        max_tokens=4000,
                        temperature=1.0,  # Higher temperature for diverse test cases
                        messages=messages
                    )
                    response_text = response.content[0].text
                    break
                except Exception as e:
                    self.logger.warning(f"API call attempt {attempt + 1} failed: {e}")
                    if attempt == self.max_retries - 1:
                        raise
                    time.sleep(2 ** attempt)  # Exponential backoff
            
            # Parse response
            test_case = self._parse_test_case_response(response_text, prompt_template.variables)
            
            generation_time = time.time() - start_time
            test_case.generation_time = generation_time
            
            if include_metadata:
                test_case.metadata = {
                    "model_used": self.model,
                    "template_variables": prompt_template.variables,
                    "prompt_length": len(generation_prompt),
                    "response_length": len(response_text),
                    "generation_time": generation_time,
                    "has_examples": len(prompt_template.examples) > 0
                }
            
            # Validate test case
            missing_vars = [var for var in prompt_template.variables if var not in test_case.variables]
            if missing_vars:
                self.logger.warning(f"Missing variables in generated test case: {missing_vars}")
            
            self.logger.info(f"Test case generated successfully in {generation_time:.2f}s")
            return test_case
            
        except Exception as e:
            self.logger.error(f"Error generating test case: {e}")
            # Return empty test case with error info
            return TestCase(
                variables={var: f"[Error: {str(e)}]" for var in prompt_template.variables},
                planning=f"Error during generation: {str(e)}",
                generation_time=time.time() - start_time
            )
    
    def generate_test_cases(
        self,
        prompt_template: Union[str, PromptTemplate],
        num_cases: int = 5,
        custom_planning: Optional[str] = None
    ) -> List[TestCase]:
        """
        Generate multiple test cases for a prompt template.
        
        Args:
            prompt_template: Template string or PromptTemplate object
            num_cases: Number of test cases to generate
            custom_planning: Optional custom planning instructions
            
        Returns:
            List of TestCase objects
        """
        test_cases = []
        
        for i in range(num_cases):
            self.logger.info(f"Generating test case {i+1}/{num_cases}")
            test_case = self.generate_test_case(prompt_template, custom_planning)
            test_cases.append(test_case)
        
        return test_cases
    
    def fill_template(self, template: str, variables: Dict[str, str]) -> str:
        """
        Fill a template with variable values.
        
        Args:
            template: Template string with {{variable}} placeholders
            variables: Dictionary mapping variable names to values
            
        Returns:
            Template with variables filled in
        """
        filled_template = template
        for var, value in variables.items():
            filled_template = filled_template.replace(f"{{{{{var}}}}}", value)
        return filled_template
    
    def test_filled_template(
        self,
        template: str,
        test_case: TestCase,
        test_model: str = "claude-3-haiku-20240307"
    ) -> str:
        """
        Test a filled template by sending it to Claude.
        
        Args:
            template: Template string
            test_case: TestCase with variable values
            test_model: Model to use for testing
            
        Returns:
            Claude's response to the filled template
        """
        filled_template = self.fill_template(template, test_case.variables)
        
        try:
            response = self.client.messages.create(
                model=test_model,
                max_tokens=4000,
                temperature=0.7,
                messages=[{"role": "user", "content": filled_template}]
            )
            return response.content[0].text
        except Exception as e:
            return f"Error testing template: {str(e)}"
    
    def export_test_cases(self, test_cases: List[TestCase], filename: str):
        """Export test cases to JSON file"""
        export_data = []
        for test_case in test_cases:
            export_data.append({
                "variables": test_case.variables,
                "planning": test_case.planning,
                "generation_time": test_case.generation_time,
                "metadata": test_case.metadata
            })
        
        with open(filename, 'w', encoding='utf-8') as f:
            json.dump(export_data, f, indent=2, ensure_ascii=False)
        
        self.logger.info(f"Exported {len(test_cases)} test cases to {filename}")


# Helper functions
def create_example_template() -> PromptTemplate:
    """Create an example customer support template"""
    template = """You are a customer support bot for {{COMPANY_NAME}}. 
Here is an FAQ with relevant policies:

<documents>
{{DOCUMENTS}}
</documents>

Please respond to this customer support question using details from the policies:

<question>
{{QUESTION}}
</question>"""
    
    examples = [
        {
            "COMPANY_NAME": "Acme Corporation",
            "DOCUMENTS": "Return Policy: Items may be returned within 30 days...",
            "QUESTION": "Can I return my sweater after 45 days?"
        }
    ]
    
    return PromptTemplate(
        template=template,
        variables=["COMPANY_NAME", "DOCUMENTS", "QUESTION"],
        description="Customer support chatbot with FAQ-based responses",
        examples=examples
    )


# Example usage and testing
if __name__ == "__main__":
    # Example usage
    generator = TestCaseGenerator()
    
    # Create example template
    template = create_example_template()
    
    print("Test Case Generation Example:")
    print("=" * 50)
    print(f"Template: {template.description}")
    print(f"Variables: {template.variables}")
    
    # Generate test cases
    test_cases = generator.generate_test_cases(template, num_cases=3)
    
    for i, test_case in enumerate(test_cases, 1):
        print(f"\nTest Case {i}:")
        print("-" * 30)
        for var, value in test_case.variables.items():
            print(f"{var}: {value[:100]}..." if len(value) > 100 else f"{var}: {value}")
        
        if test_case.planning:
            print(f"Planning: {test_case.planning[:200]}...")
        
        print(f"Generation time: {test_case.generation_time:.2f}s")
    
    # Test a filled template
    print(f"\nTesting filled template with Test Case 1:")
    print("-" * 50)
    filled = generator.fill_template(template.template, test_cases[0].variables)
    print(filled[:500] + "..." if len(filled) > 500 else filled)