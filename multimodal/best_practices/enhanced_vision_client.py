"""
Enhanced vision client implementing best practices from the cookbook.
"""

from typing import List, Dict, Any, Union, Optional, Tuple
from pathlib import Path
from anthropic import Anthropic
from ..basic_vision import VisionClient
from ..utils import EncodingUtils


class EnhancedVisionClient(VisionClient):
    """
    Enhanced vision client implementing best practices for vision tasks.
    
    Based on best_practices_for_vision.ipynb from the Anthropic Cookbook.
    Includes techniques like:
    - Role assignment for better accuracy
    - Few-shot prompting with examples
    - Visual prompting
    - Chain of thought reasoning
    """
    
    def __init__(self, api_key: Optional[str] = None, model: str = "claude-3-opus-20240229"):
        """
        Initialize the enhanced vision client.
        
        Args:
            api_key: Anthropic API key
            model: Claude model to use
        """
        super().__init__(api_key, model)
        self.temperature = 0  # Use deterministic responses by default
    
    def count_objects_accurately(self,
                                image_path: Union[str, Path],
                                object_type: str,
                                use_expert_prompt: bool = True) -> str:
        """
        Count objects in an image with enhanced accuracy using expert prompting.
        
        Args:
            image_path: Path to the image
            object_type: Type of object to count (e.g., "dogs", "cars", "people")
            use_expert_prompt: Whether to use expert role assignment
            
        Returns:
            Detailed count analysis
        """
        if use_expert_prompt:
            prompt = f"""You have perfect vision and pay great attention to detail which makes you an expert at counting objects in images. How many {object_type} are in this picture? 

Before providing the answer in <answer> tags, think step by step in <thinking> tags and analyze every part of the image."""
        else:
            prompt = f"How many {object_type} are in this picture?"
        
        return self.analyze_image_from_path(image_path, prompt)
    
    def few_shot_recognition(self,
                           examples: List[Tuple[Union[str, Path], str]],
                           target_image: Union[str, Path],
                           task_description: str) -> str:
        """
        Perform image recognition using few-shot examples.
        
        Args:
            examples: List of (image_path, expected_answer) tuples
            target_image: Image to analyze
            task_description: Description of the task
            
        Returns:
            Analysis result based on examples
        """
        messages = []
        
        # Add examples as conversation pairs
        for example_image, example_answer in examples:
            # User message with example image
            image_data = EncodingUtils.encode_image_from_path(example_image)
            media_type = EncodingUtils.get_media_type(example_image)
            
            messages.append({
                "role": "user",
                "content": [
                    EncodingUtils.create_image_message(image_data, media_type),
                    {"type": "text", "text": task_description}
                ]
            })
            
            # Assistant response with example answer
            messages.append({
                "role": "assistant",
                "content": [{"type": "text", "text": example_answer}]
            })
        
        # Add target image
        target_data = EncodingUtils.encode_image_from_path(target_image)
        target_media_type = EncodingUtils.get_media_type(target_image)
        
        messages.append({
            "role": "user",
            "content": [
                EncodingUtils.create_image_message(target_data, target_media_type),
                {"type": "text", "text": task_description}
            ]
        })
        
        response = self.client.messages.create(
            model=self.model,
            max_tokens=2048,
            messages=messages,
            temperature=self.temperature
        )
        
        return response.content[0].text
    
    def visual_prompting(self, image_path: Union[str, Path], include_text: bool = False) -> str:
        """
        Use visual prompting where the image itself contains the prompt.
        
        Args:
            image_path: Path to image that contains visual prompts (arrows, text, etc.)
            include_text: Whether to include additional text prompt
            
        Returns:
            Response to the visual prompt
        """
        if include_text:
            prompt = "Please respond to the question or instruction shown in this image."
            return self.analyze_image_from_path(image_path, prompt)
        else:
            # Send image without text prompt
            image_data = EncodingUtils.encode_image_from_path(image_path)
            media_type = EncodingUtils.get_media_type(image_path)
            
            message_content = [EncodingUtils.create_image_message(image_data, media_type)]
            return self._send_message(message_content, 2048)
    
    def analyze_highlighted_regions(self,
                                   image_path: Union[str, Path],
                                   question: str) -> str:
        """
        Analyze specific regions that are highlighted or marked in an image.
        
        Args:
            image_path: Path to image with highlighted regions
            question: Question about the highlighted regions
            
        Returns:
            Analysis of the highlighted regions
        """
        enhanced_prompt = f"""Focus specifically on the highlighted, circled, or marked regions in this image. {question}

Pay special attention to any arrows, boxes, circles, or other visual indicators that point to or emphasize specific parts of the image."""
        
        return self.analyze_image_from_path(image_path, enhanced_prompt)
    
    def read_complex_data(self,
                         image_path: Union[str, Path],
                         data_type: str = "table",
                         output_format: str = "structured") -> str:
        """
        Read complex data from images with enhanced accuracy.
        
        Args:
            image_path: Path to image containing data
            data_type: Type of data ("table", "chart", "form", "receipt")
            output_format: Output format ("structured", "json", "csv")
            
        Returns:
            Extracted data in requested format
        """
        prompts = {
            "table": f"""You are an expert at reading tables and extracting data accurately. 
Analyze this {data_type} and extract all the data in {output_format} format.

First, identify the structure and headers, then systematically read each row and column.
Pay careful attention to numbers, dates, and text alignment.""",
            
            "chart": f"""You are an expert data analyst. Extract all data points from this chart and present them in {output_format} format.

First describe the chart type, axes, and labels, then extract each data point systematically.""",
            
            "form": f"""You are an expert at reading forms accurately. Extract all filled-in information from this form and present it in {output_format} format.

Go through each field systematically and capture both the field names and their values.""",
            
            "receipt": f"""You are an expert at reading receipts and invoices. Extract all information from this receipt and present it in {output_format} format.

Include: business name, items purchased, quantities, prices, taxes, and totals."""
        }
        
        prompt = prompts.get(data_type, prompts["table"])
        return self.analyze_image_from_path(image_path, prompt)
    
    def object_identification_with_examples(self,
                                          reference_images: Dict[str, Union[str, Path]],
                                          target_image: Union[str, Path]) -> str:
        """
        Identify objects by comparing with reference examples.
        
        Args:
            reference_images: Dict of {category_name: image_path} for references
            target_image: Image to analyze
            
        Returns:
            Identification result based on references
        """
        message_content = []
        
        # Add reference images
        categories = []
        for category, ref_image in reference_images.items():
            image_data = EncodingUtils.encode_image_from_path(ref_image)
            media_type = EncodingUtils.get_media_type(ref_image)
            message_content.append(EncodingUtils.create_image_message(image_data, media_type))
            categories.append(category)
        
        # Add target image
        target_data = EncodingUtils.encode_image_from_path(target_image)
        target_media_type = EncodingUtils.get_media_type(target_image)
        message_content.append(EncodingUtils.create_image_message(target_data, target_media_type))
        
        # Create prompt
        category_list = ", ".join(categories)
        prompt = f"""The first {len(reference_images)} images show examples of: {category_list} (in that order).

Based on these examples, identify what type of object is shown in the last image. Explain your reasoning by comparing it to the reference examples."""
        
        message_content.append({"type": "text", "text": prompt})
        
        return self._send_message(message_content, 2048)
    
    def chain_of_thought_analysis(self,
                                 image_path: Union[str, Path],
                                 task: str,
                                 reasoning_steps: List[str] = None) -> str:
        """
        Perform analysis using chain of thought reasoning.
        
        Args:
            image_path: Path to the image
            task: Task to perform
            reasoning_steps: Optional specific reasoning steps to follow
            
        Returns:
            Analysis with step-by-step reasoning
        """
        if reasoning_steps:
            steps_text = "\n".join([f"{i+1}. {step}" for i, step in enumerate(reasoning_steps)])
            prompt = f"""{task}

Before providing your final answer, work through this step by step:
{steps_text}

Provide your reasoning in <thinking> tags and your final answer in <answer> tags."""
        else:
            prompt = f"""{task}

Think through this step by step before providing your answer. Use <thinking> tags for your reasoning process and <answer> tags for your final answer."""
        
        return self.analyze_image_from_path(image_path, prompt)
    
    def color_aware_analysis(self,
                           image_path: Union[str, Path],
                           task: str) -> str:
        """
        Perform analysis with enhanced color awareness.
        
        Args:
            image_path: Path to the image
            task: Task to perform
            
        Returns:
            Analysis with detailed color information
        """
        enhanced_prompt = f"""First, identify and describe all the colors you see in this image using specific color names or HEX codes when possible.

Then, {task}

Pay special attention to how colors are used to convey information, group elements, or differentiate between categories."""
        
        return self.analyze_image_from_path(image_path, enhanced_prompt)
    
    def multi_step_verification(self,
                               image_path: Union[str, Path],
                               task: str,
                               verification_questions: List[str] = None) -> str:
        """
        Perform analysis with built-in verification steps.
        
        Args:
            image_path: Path to the image
            task: Main task to perform
            verification_questions: Additional questions to verify accuracy
            
        Returns:
            Analysis with verification
        """
        base_prompt = f"""{task}

After completing the main task, verify your answer by checking:
1. Have you examined all parts of the image?
2. Are your measurements/counts accurate?
3. Have you considered all relevant details?
4. Does your answer make logical sense?"""
        
        if verification_questions:
            additional_checks = "\n".join([f"{i+5}. {q}" for i, q in enumerate(verification_questions)])
            prompt = f"{base_prompt}\n{additional_checks}"
        else:
            prompt = base_prompt
        
        return self.analyze_image_from_path(image_path, prompt)