"""
Chart, graph, and presentation analysis using Claude's vision capabilities.
"""

from typing import List, Dict, Any, Union, Optional, Tuple
from pathlib import Path
import json
import re
from anthropic import Anthropic
from ..utils import EncodingUtils


class ChartAnalyzer:
    """
    Advanced analyzer for charts, graphs, and slide decks.
    
    Based on reading_charts_graphs_powerpoints.ipynb from the Anthropic Cookbook.
    Supports:
    - Chart and graph analysis
    - PDF slide deck processing  
    - Financial data extraction
    - Presentation narration
    - Data visualization interpretation
    """
    
    def __init__(self, api_key: Optional[str] = None):
        """
        Initialize the chart analyzer.
        
        Args:
            api_key: Anthropic API key
        """
        # For PDF support, we need the beta header
        self.client = Anthropic(
            api_key=api_key,
            default_headers={"anthropic-beta": "pdfs-2024-09-25"}
        )
        self.model = "claude-3-5-sonnet-20241022"  # PDF support model
    
    def analyze_chart_from_image(self,
                                image_path: Union[str, Path],
                                question: str = None) -> str:
        """
        Analyze a chart or graph from an image file.
        
        Args:
            image_path: Path to the chart image
            question: Specific question about the chart
            
        Returns:
            Chart analysis
        """
        if question is None:
            question = "Describe this chart in detail, including all data points, trends, and key insights."
        
        image_data = EncodingUtils.encode_image_from_path(image_path)
        media_type = EncodingUtils.get_media_type(image_path)
        
        message_content = [
            EncodingUtils.create_image_message(image_data, media_type),
            {"type": "text", "text": question}
        ]
        
        return self._send_message(message_content)
    
    def analyze_chart_from_pdf(self,
                              pdf_path: Union[str, Path],
                              question: str = None) -> str:
        """
        Analyze charts and graphs from a PDF document.
        
        Args:
            pdf_path: Path to the PDF containing charts
            question: Specific question about the charts
            
        Returns:
            Chart analysis
        """
        if question is None:
            question = "What's in this document? Describe all charts and graphs with their data points."
        
        pdf_data = EncodingUtils.encode_pdf_from_path(pdf_path)
        
        message_content = [
            EncodingUtils.create_document_message(pdf_data, "application/pdf"),
            {"type": "text", "text": question}
        ]
        
        return self._send_message(message_content)
    
    def extract_data_points(self,
                           source: Union[str, Path],
                           chart_type: str = "auto") -> Dict[str, Any]:
        """
        Extract specific data points from charts.
        
        Args:
            source: Path to image or PDF containing the chart
            chart_type: Type of chart ("bar", "line", "pie", "auto")
            
        Returns:
            Dictionary with extracted data points
        """
        if chart_type == "auto":
            identify_prompt = "What type of chart is this? (bar chart, line chart, pie chart, scatter plot, etc.)"
            chart_type_result = self._analyze_source(source, identify_prompt)
            detected_type = chart_type_result.lower()
        else:
            detected_type = chart_type
        
        # Tailored prompts for different chart types
        if "bar" in detected_type:
            prompt = """Extract all data from this bar chart in JSON format:
{
  "chart_type": "bar_chart",
  "title": "chart title",
  "x_axis": "x-axis label", 
  "y_axis": "y-axis label",
  "data": [
    {"category": "category1", "value": number},
    {"category": "category2", "value": number}
  ]
}"""
        elif "line" in detected_type:
            prompt = """Extract all data from this line chart in JSON format:
{
  "chart_type": "line_chart",
  "title": "chart title",
  "x_axis": "x-axis label",
  "y_axis": "y-axis label", 
  "series": [
    {
      "name": "series1",
      "data": [{"x": value, "y": value}, {"x": value, "y": value}]
    }
  ]
}"""
        elif "pie" in detected_type:
            prompt = """Extract all data from this pie chart in JSON format:
{
  "chart_type": "pie_chart",
  "title": "chart title",
  "data": [
    {"label": "segment1", "value": number, "percentage": number},
    {"label": "segment2", "value": number, "percentage": number}
  ]
}"""
        else:
            prompt = """Extract all data from this chart in JSON format. Structure it appropriately based on the chart type."""
        
        result = self._analyze_source(source, prompt)
        
        try:
            return json.loads(result)
        except json.JSONDecodeError:
            return {"raw_response": result, "parse_error": "Failed to parse JSON"}
    
    def answer_specific_questions(self,
                                 source: Union[str, Path],
                                 questions: List[str]) -> Dict[str, str]:
        """
        Answer specific questions about charts or presentations.
        
        Args:
            source: Path to image or PDF
            questions: List of questions to answer
            
        Returns:
            Dictionary mapping questions to answers
        """
        answers = {}
        
        for question in questions:
            try:
                answer = self._analyze_source(source, question)
                answers[question] = answer
            except Exception as e:
                answers[question] = f"Error: {str(e)}"
        
        return answers
    
    def calculate_metrics(self,
                         source: Union[str, Path],
                         metric_type: str) -> str:
        """
        Calculate specific metrics from chart data.
        
        Args:
            source: Path to image or PDF containing chart
            metric_type: Type of metric ("growth_rate", "percentage_change", "average", "total")
            
        Returns:
            Calculated metrics
        """
        prompts = {
            "growth_rate": "Calculate the year-over-year growth rate from this chart. Show your calculations.",
            "percentage_change": "Calculate the percentage change between the highest and lowest values in this chart.",
            "average": "Calculate the average value from all data points in this chart.",
            "total": "Calculate the total sum of all values in this chart.",
            "revenue_per_unit": "If this chart shows revenue and units, calculate revenue per unit for each period."
        }
        
        prompt = prompts.get(metric_type, f"Calculate {metric_type} from the data in this chart.")
        return self._analyze_source(source, prompt)
    
    def narrate_presentation(self,
                           pdf_path: Union[str, Path],
                           narration_style: str = "detailed") -> str:
        """
        Create a narrative description of an entire presentation.
        
        Args:
            pdf_path: Path to the presentation PDF
            narration_style: Style of narration ("brief", "detailed", "executive")
            
        Returns:
            Complete narration of the presentation
        """
        style_prompts = {
            "brief": """Provide a brief executive summary of this presentation, hitting only the main points and key data.""",
            
            "detailed": """You are presenting this slide deck. Narrate this presentation in excruciating detail as if you were the presenter.
Do not leave any details un-narrated as some viewers are vision-impaired, so if you don't narrate every number they won't know it.

Structure your response like this:
<narration>
    <page_narration id=1>
    [Your narration for page 1]
    </page_narration>
    
    <page_narration id=2>
    [Your narration for page 2]  
    </page_narration>
    
    ... and so on for each page
</narration>

Use excruciating detail for each page, ensuring you describe every visual element and number present.""",
            
            "executive": """Provide an executive-level overview of this presentation, focusing on strategic insights, key metrics, and business implications."""
        }
        
        prompt = style_prompts.get(narration_style, style_prompts["detailed"])
        return self.analyze_chart_from_pdf(pdf_path, prompt)
    
    def extract_financial_data(self,
                              source: Union[str, Path],
                              data_type: str = "revenue") -> Dict[str, Any]:
        """
        Extract specific financial data from charts or presentations.
        
        Args:
            source: Path to image or PDF
            data_type: Type of financial data ("revenue", "profit", "expenses", "growth")
            
        Returns:
            Extracted financial data
        """
        prompts = {
            "revenue": """Extract all revenue data from this document in JSON format:
{
  "periods": ["Q1", "Q2", "Q3", "Q4"],
  "revenue_values": [value1, value2, value3, value4],
  "currency": "USD",
  "year": 2023
}""",
            
            "profit": """Extract profit/earnings data from this document in JSON format:
{
  "net_profit": value,
  "gross_profit": value,
  "operating_profit": value,
  "profit_margin": percentage
}""",
            
            "expenses": """Extract expense data from this document in JSON format:
{
  "total_expenses": value,
  "operating_expenses": value,
  "cost_of_goods_sold": value,
  "expense_breakdown": {"category1": value, "category2": value}
}""",
            
            "growth": """Extract growth metrics from this document in JSON format:
{
  "revenue_growth": percentage,
  "profit_growth": percentage,
  "year_over_year_change": percentage
}"""
        }
        
        prompt = prompts.get(data_type, f"Extract {data_type} data from this document in JSON format.")
        result = self._analyze_source(source, prompt)
        
        try:
            return json.loads(result)
        except json.JSONDecodeError:
            return {"raw_response": result, "parse_error": "Failed to parse JSON"}
    
    def compare_charts(self,
                      sources: List[Union[str, Path]],
                      comparison_focus: str = "trends") -> str:
        """
        Compare multiple charts or presentations.
        
        Args:
            sources: List of paths to images or PDFs
            comparison_focus: What to focus on ("trends", "values", "growth", "performance")
            
        Returns:
            Comparison analysis
        """
        if len(sources) < 2:
            raise ValueError("At least 2 sources are required for comparison")
        
        # For now, handle image comparisons (PDF comparison would need special handling)
        if all(EncodingUtils.get_media_type(source).startswith("image") for source in sources):
            message_content = []
            
            for source in sources:
                image_data = EncodingUtils.encode_image_from_path(source)
                media_type = EncodingUtils.get_media_type(source)
                message_content.append(EncodingUtils.create_image_message(image_data, media_type))
            
            prompt = f"Compare these charts focusing on {comparison_focus}. Identify similarities, differences, and key insights."
            message_content.append({"type": "text", "text": prompt})
            
            return self._send_message(message_content)
        else:
            raise NotImplementedError("PDF comparison not yet implemented")
    
    def identify_chart_errors(self, source: Union[str, Path]) -> str:
        """
        Identify potential errors or issues in chart presentation.
        
        Args:
            source: Path to image or PDF containing chart
            
        Returns:
            Analysis of potential errors or issues
        """
        prompt = """Analyze this chart for potential errors or misleading elements:
1. Are the axes properly labeled and scaled?
2. Is the data accurately represented?
3. Are there any misleading visual elements?
4. Are colors used appropriately for accessibility?
5. Is the chart type appropriate for the data?
6. Are there any mathematical inconsistencies?

Provide specific feedback on any issues found."""
        
        return self._analyze_source(source, prompt)
    
    def extract_text_based_narration(self, pdf_path: Union[str, Path]) -> str:
        """
        Extract a text-based narration suitable for RAG systems.
        
        Args:
            pdf_path: Path to the presentation PDF
            
        Returns:
            Clean text narration for embedding/search
        """
        narration = self.narrate_presentation(pdf_path, "detailed")
        
        # Parse the structured narration
        pattern = r"<narration>(.*?)</narration>"
        match = re.search(pattern, narration, re.DOTALL)
        
        if match:
            return match.group(1).strip()
        else:
            return narration
    
    def _analyze_source(self, source: Union[str, Path], prompt: str) -> str:
        """
        Analyze either an image or PDF source.
        
        Args:
            source: Path to image or PDF
            prompt: Analysis prompt
            
        Returns:
            Analysis result
        """
        media_type = EncodingUtils.get_media_type(source)
        
        if media_type == "application/pdf":
            return self.analyze_chart_from_pdf(source, prompt)
        else:
            return self.analyze_chart_from_image(source, prompt)
    
    def _send_message(self, message_content: List[Dict[str, Any]]) -> str:
        """
        Send a message to Claude and return the response.
        
        Args:
            message_content: List of message content items
            
        Returns:
            Claude's response text
        """
        messages = [{
            "role": "user", 
            "content": message_content
        }]
        
        response = self.client.messages.create(
            model=self.model,
            max_tokens=8192,
            temperature=0,
            messages=messages
        )
        
        return response.content[0].text