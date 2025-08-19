"""
Sub-agent coordination system for complex multimodal tasks.
"""

from typing import List, Dict, Any, Union, Optional, Callable
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import requests
import os
from anthropic import Anthropic
from ..utils import EncodingUtils, ImageUtils


class SubAgentCoordinator:
    """
    Coordinate multiple Claude instances for complex multimodal analysis.
    
    Based on using_sub_agents.ipynb from the Anthropic Cookbook.
    Uses Haiku sub-agents for data extraction and Opus for orchestration.
    """
    
    def __init__(self, 
                 api_key: Optional[str] = None,
                 orchestrator_model: str = "claude-3-opus-20240229",
                 sub_agent_model: str = "claude-3-haiku-20240307"):
        """
        Initialize the sub-agent coordinator.
        
        Args:
            api_key: Anthropic API key
            orchestrator_model: Model for orchestration tasks
            sub_agent_model: Model for sub-agent tasks
        """
        self.client = Anthropic(api_key=api_key)
        self.orchestrator_model = orchestrator_model
        self.sub_agent_model = sub_agent_model
    
    def analyze_financial_documents(self,
                                   document_urls: List[str],
                                   question: str,
                                   download_dir: Optional[str] = None) -> Dict[str, Any]:
        """
        Analyze multiple financial documents using sub-agents.
        
        Args:
            document_urls: List of URLs to PDF documents
            question: Question to analyze across all documents
            download_dir: Directory to save downloaded files
            
        Returns:
            Comprehensive analysis combining all sub-agent results
        """
        if download_dir is None:
            download_dir = "./temp_downloads"
        
        os.makedirs(download_dir, exist_ok=True)
        
        # Step 1: Generate specific prompt for sub-agents using orchestrator
        sub_agent_prompt = self._generate_sub_agent_prompt(question)
        
        # Step 2: Download documents
        pdf_paths = self._download_documents(document_urls, download_dir)
        
        # Step 3: Process documents with sub-agents
        extracted_info = self._process_documents_parallel(pdf_paths, sub_agent_prompt)
        
        # Step 4: Use orchestrator to synthesize results
        final_analysis = self._synthesize_results(extracted_info, question)
        
        return {
            "question": question,
            "sub_agent_prompt": sub_agent_prompt,
            "individual_results": extracted_info,
            "final_analysis": final_analysis,
            "documents_processed": len(pdf_paths)
        }
    
    def analyze_image_collection(self,
                                image_paths: List[Union[str, Path]],
                                analysis_task: str,
                                max_workers: int = 3) -> Dict[str, Any]:
        """
        Analyze a collection of images using sub-agents.
        
        Args:
            image_paths: List of image file paths
            analysis_task: Task to perform on each image
            max_workers: Maximum number of concurrent sub-agents
            
        Returns:
            Combined analysis from all sub-agents
        """
        # Generate specific prompt for sub-agents
        sub_agent_prompt = self._generate_sub_agent_prompt(analysis_task)
        
        # Process images with sub-agents
        results = []
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            future_to_path = {
                executor.submit(self._analyze_single_image, image_path, sub_agent_prompt): image_path
                for image_path in image_paths
            }
            
            for future in as_completed(future_to_path):
                image_path = future_to_path[future]
                try:
                    result = future.result()
                    results.append({
                        "image_path": str(image_path),
                        "analysis": result,
                        "status": "success"
                    })
                except Exception as e:
                    results.append({
                        "image_path": str(image_path),
                        "error": str(e),
                        "status": "error"
                    })
        
        # Synthesize results with orchestrator
        successful_results = [r for r in results if r["status"] == "success"]
        if successful_results:
            combined_analysis = self._synthesize_image_results(successful_results, analysis_task)
        else:
            combined_analysis = "No successful analyses to synthesize."
        
        return {
            "task": analysis_task,
            "individual_results": results,
            "combined_analysis": combined_analysis,
            "total_images": len(image_paths),
            "successful": len(successful_results)
        }
    
    def extract_structured_data_parallel(self,
                                        sources: List[Union[str, Path]],
                                        data_schema: Dict[str, str],
                                        source_type: str = "auto") -> List[Dict[str, Any]]:
        """
        Extract structured data from multiple sources in parallel.
        
        Args:
            sources: List of image or PDF paths
            data_schema: Schema describing data to extract
            source_type: Type of sources ("image", "pdf", "auto")
            
        Returns:
            List of extracted structured data
        """
        # Build extraction prompt
        schema_fields = []
        for field, description in data_schema.items():
            schema_fields.append(f"- {field}: {description}")
        
        extraction_prompt = f"""Extract the following information and return it in JSON format:
        
{chr(10).join(schema_fields)}

Only return the JSON data, nothing else."""
        
        results = []
        with ThreadPoolExecutor(max_workers=3) as executor:
            if source_type == "auto":
                # Determine source type automatically
                futures = []
                for source in sources:
                    media_type = EncodingUtils.get_media_type(source)
                    if media_type == "application/pdf":
                        future = executor.submit(self._extract_from_pdf, source, extraction_prompt)
                    else:
                        future = executor.submit(self._extract_from_image, source, extraction_prompt)
                    futures.append((future, source))
            else:
                # Use specified source type
                if source_type == "pdf":
                    futures = [(executor.submit(self._extract_from_pdf, source, extraction_prompt), source) 
                              for source in sources]
                else:
                    futures = [(executor.submit(self._extract_from_image, source, extraction_prompt), source) 
                              for source in sources]
            
            for future, source in futures:
                try:
                    result = future.result()
                    # Try to parse JSON
                    try:
                        parsed_data = json.loads(result)
                        results.append({
                            "source": str(source),
                            "data": parsed_data,
                            "status": "success"
                        })
                    except json.JSONDecodeError:
                        results.append({
                            "source": str(source),
                            "raw_response": result,
                            "status": "parse_error"
                        })
                except Exception as e:
                    results.append({
                        "source": str(source),
                        "error": str(e),
                        "status": "error"
                    })
        
        return results
    
    def multi_stage_analysis(self,
                           source: Union[str, Path],
                           stages: List[Dict[str, str]],
                           use_chain_of_thought: bool = True) -> Dict[str, Any]:
        """
        Perform multi-stage analysis where each stage builds on the previous.
        
        Args:
            source: Image or PDF to analyze
            stages: List of dicts with 'name' and 'prompt' keys
            use_chain_of_thought: Whether to include previous results in subsequent stages
            
        Returns:
            Results from all stages
        """
        results = {}
        context = ""
        
        for i, stage in enumerate(stages):
            stage_name = stage["name"]
            stage_prompt = stage["prompt"]
            
            if use_chain_of_thought and context:
                enhanced_prompt = f"""Previous analysis context:
{context}

Current task: {stage_prompt}"""
            else:
                enhanced_prompt = stage_prompt
            
            # Analyze with sub-agent
            stage_result = self._analyze_source(source, enhanced_prompt)
            results[stage_name] = stage_result
            
            # Update context for next stage
            if use_chain_of_thought:
                context += f"\n{stage_name}: {stage_result}"
        
        return results
    
    def comparative_analysis(self,
                           sources: List[Union[str, Path]],
                           comparison_criteria: str,
                           individual_analysis: bool = True) -> Dict[str, Any]:
        """
        Perform comparative analysis across multiple sources.
        
        Args:
            sources: List of images or PDFs to compare
            comparison_criteria: What to compare
            individual_analysis: Whether to analyze each source individually first
            
        Returns:
            Individual and comparative analysis
        """
        results = {
            "comparison_criteria": comparison_criteria,
            "sources": [str(s) for s in sources]
        }
        
        if individual_analysis:
            # Analyze each source individually
            individual_prompt = f"Analyze this document/image focusing on: {comparison_criteria}"
            individual_results = []
            
            with ThreadPoolExecutor(max_workers=3) as executor:
                futures = [executor.submit(self._analyze_source, source, individual_prompt) 
                          for source in sources]
                
                for i, future in enumerate(as_completed(futures)):
                    try:
                        result = future.result()
                        individual_results.append({
                            "source_index": i,
                            "source": str(sources[i]),
                            "analysis": result
                        })
                    except Exception as e:
                        individual_results.append({
                            "source_index": i,
                            "source": str(sources[i]),
                            "error": str(e)
                        })
            
            results["individual_analyses"] = individual_results
            
            # Combine for comparison using orchestrator
            combined_info = "\n\n".join([
                f"Source {r['source_index']} ({r['source']}): {r.get('analysis', 'Error occurred')}"
                for r in individual_results
            ])
            
            comparison_prompt = f"""Based on the following individual analyses, provide a comparative analysis focusing on {comparison_criteria}:

{combined_info}

Identify similarities, differences, trends, and key insights across all sources."""
            
            comparative_result = self._use_orchestrator(comparison_prompt)
            results["comparative_analysis"] = comparative_result
        
        return results
    
    def _generate_sub_agent_prompt(self, question: str) -> str:
        """Generate a specific prompt for sub-agents based on the question."""
        orchestrator_prompt = f"""Based on the following question, please generate a specific prompt for an LLM sub-agent to extract relevant information from a document. Each sub-agent only has access to a single document. Output only the prompt and nothing else.

Question: {question}"""
        
        messages = [{
            "role": "user",
            "content": [{"type": "text", "text": orchestrator_prompt}]
        }]
        
        response = self.client.messages.create(
            model=self.orchestrator_model,
            max_tokens=2048,
            messages=messages
        )
        
        return response.content[0].text
    
    def _download_documents(self, urls: List[str], download_dir: str) -> List[str]:
        """Download documents from URLs."""
        pdf_paths = []
        
        with ThreadPoolExecutor() as executor:
            future_to_url = {executor.submit(self._download_pdf, url, download_dir): url 
                           for url in urls}
            
            for future in as_completed(future_to_url):
                url = future_to_url[future]
                try:
                    path = future.result()
                    if path:
                        pdf_paths.append(path)
                except Exception as e:
                    print(f"Failed to download {url}: {e}")
        
        return pdf_paths
    
    def _download_pdf(self, url: str, folder: str) -> Optional[str]:
        """Download a single PDF file."""
        try:
            response = requests.get(url)
            response.raise_for_status()
            
            filename = os.path.join(folder, url.split("/")[-1])
            with open(filename, "wb") as f:
                f.write(response.content)
            return filename
        except Exception:
            return None
    
    def _process_documents_parallel(self, pdf_paths: List[str], prompt: str) -> List[Dict[str, Any]]:
        """Process documents in parallel with sub-agents."""
        results = []
        
        with ThreadPoolExecutor() as executor:
            future_to_path = {
                executor.submit(self._extract_from_pdf_images, pdf_path, prompt): pdf_path
                for pdf_path in pdf_paths
            }
            
            for future in as_completed(future_to_path):
                pdf_path = future_to_path[future]
                try:
                    result = future.result()
                    quarter = self._extract_quarter_from_filename(pdf_path)
                    results.append({
                        "quarter": quarter,
                        "document": pdf_path,
                        "analysis": result
                    })
                except Exception as e:
                    results.append({
                        "document": pdf_path,
                        "error": str(e)
                    })
        
        return results
    
    def _extract_from_pdf_images(self, pdf_path: str, prompt: str) -> str:
        """Extract information from PDF by converting to images."""
        # Convert PDF to base64 images
        base64_images = ImageUtils.pdf_to_base64_images(pdf_path)
        
        # Create message content with all images
        message_content = []
        for base64_image in base64_images:
            message_content.append(
                EncodingUtils.create_image_message(base64_image, "image/png")
            )
        
        message_content.append({"type": "text", "text": prompt})
        
        # Send to sub-agent
        messages = [{"role": "user", "content": message_content}]
        
        response = self.client.messages.create(
            model=self.sub_agent_model,
            max_tokens=2048,
            messages=messages
        )
        
        return response.content[0].text
    
    def _extract_quarter_from_filename(self, filename: str) -> str:
        """Extract quarter information from filename."""
        filename = Path(filename).name
        if "Q1" in filename:
            return "Q1"
        elif "Q2" in filename:
            return "Q2"  
        elif "Q3" in filename:
            return "Q3"
        elif "Q4" in filename:
            return "Q4"
        else:
            return "Unknown"
    
    def _synthesize_results(self, extracted_info: List[Dict[str, Any]], question: str) -> str:
        """Use orchestrator to synthesize sub-agent results."""
        # Format extracted information
        info_text = ""
        for info in extracted_info:
            quarter = info.get("quarter", "Unknown")
            analysis = info.get("analysis", "No analysis available")
            info_text += f'<info quarter="{quarter}">{analysis}</info>\n'
        
        synthesize_prompt = f"""Based on the following extracted information from multiple documents, please provide a comprehensive response to the question: {question}

Extracted Information:
{info_text}

Please analyze the information across all documents and provide insights, trends, and a complete answer to the question."""
        
        return self._use_orchestrator(synthesize_prompt)
    
    def _synthesize_image_results(self, results: List[Dict[str, Any]], task: str) -> str:
        """Synthesize results from multiple image analyses."""
        combined_analyses = []
        for result in results:
            image_path = result["image_path"]
            analysis = result["analysis"]
            combined_analyses.append(f"Image: {image_path}\nAnalysis: {analysis}")
        
        combined_text = "\n\n---\n\n".join(combined_analyses)
        
        synthesize_prompt = f"""Based on the following individual image analyses for the task "{task}", provide a comprehensive summary and insights:

{combined_text}

Identify common themes, patterns, differences, and overall insights across all images."""
        
        return self._use_orchestrator(synthesize_prompt)
    
    def _analyze_single_image(self, image_path: Union[str, Path], prompt: str) -> str:
        """Analyze a single image with a sub-agent."""
        image_data = EncodingUtils.encode_image_from_path(image_path)
        media_type = EncodingUtils.get_media_type(image_path)
        
        message_content = [
            EncodingUtils.create_image_message(image_data, media_type),
            {"type": "text", "text": prompt}
        ]
        
        messages = [{"role": "user", "content": message_content}]
        
        response = self.client.messages.create(
            model=self.sub_agent_model,
            max_tokens=2048,
            messages=messages
        )
        
        return response.content[0].text
    
    def _extract_from_image(self, image_path: Union[str, Path], prompt: str) -> str:
        """Extract information from an image."""
        return self._analyze_single_image(image_path, prompt)
    
    def _extract_from_pdf(self, pdf_path: Union[str, Path], prompt: str) -> str:
        """Extract information from a PDF."""
        return self._extract_from_pdf_images(str(pdf_path), prompt)
    
    def _analyze_source(self, source: Union[str, Path], prompt: str) -> str:
        """Analyze either an image or PDF source."""
        media_type = EncodingUtils.get_media_type(source)
        
        if media_type == "application/pdf":
            return self._extract_from_pdf(source, prompt)
        else:
            return self._extract_from_image(source, prompt)
    
    def _use_orchestrator(self, prompt: str) -> str:
        """Use the orchestrator model for synthesis tasks."""
        messages = [{
            "role": "user",
            "content": [{"type": "text", "text": prompt}]
        }]
        
        response = self.client.messages.create(
            model=self.orchestrator_model,
            max_tokens=4096,
            messages=messages
        )
        
        return response.content[0].text