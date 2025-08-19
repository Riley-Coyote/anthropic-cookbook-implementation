#!/usr/bin/env python3
"""
Memory System Implementation for Claude
Based on the Anthropic Cookbook memory_cookbook.ipynb example

This module provides production-ready memory management systems including:
- Simple string-based memory
- Compactify memory with automatic summarization
- File-based hierarchical memory system

The implementations allow Claude to manage its own memory effectively
across long-running conversations and tasks.
"""

import os
import json
import logging
import re
import tempfile
from typing import Dict, Any, Optional, List, Union
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
from abc import ABC, abstractmethod
from pathlib import Path
from anthropic import Anthropic
from dotenv import load_dotenv

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


class MemoryType(Enum):
    """Types of memory implementations"""
    SIMPLE = "simple"
    COMPACTIFY = "compactify"
    FILE_BASED = "file_based"


@dataclass
class MemoryOperation:
    """Record of a memory operation"""
    operation_type: str
    timestamp: str
    success: bool
    details: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    
    def __post_init__(self):
        if not self.timestamp:
            self.timestamp = datetime.now().isoformat()


class BaseMemoryTool(ABC):
    """Base class for memory tools"""
    
    def __init__(self, client: Optional[Anthropic] = None):
        self.client = client or Anthropic()
        self.operation_history: List[MemoryOperation] = []
    
    @abstractmethod
    async def execute(self, **kwargs) -> str:
        """Execute memory operation"""
        pass
    
    def _log_operation(self, operation_type: str, success: bool, details: Optional[Dict[str, Any]] = None, error: Optional[str] = None):
        """Log a memory operation"""
        operation = MemoryOperation(
            operation_type=operation_type,
            timestamp=datetime.now().isoformat(),
            success=success,
            details=details,
            error=error
        )
        self.operation_history.append(operation)
        
        if success:
            logger.info(f"Memory operation successful: {operation_type}")
        else:
            logger.error(f"Memory operation failed: {operation_type} - {error}")


class SimpleMemoryTool(BaseMemoryTool):
    """
    Simple string-based memory tool for storing and modifying persistent text.
    
    This tool maintains a single in-memory string that can be read,
    replaced, or selectively edited using string replacement.
    """
    
    def __init__(self, client: Optional[Anthropic] = None):
        super().__init__(client)
        self.memory_content = ""
        self.name = "simple_memory"
        self.description = """Tool for managing persistent text memory with read, write and edit operations.
            Read: Retrieves full memory contents as a string
            Write: Replaces entire memory (warns when overwriting existing data)
            Edit: Performs targeted string replacement (warns on multiple matches)"""
        
        self.input_schema = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["read", "write", "edit"],
                    "description": "The memory operation to perform: read retrieves current content, write replaces everything, edit performs string replacement",
                },
                "content": {
                    "type": "string",
                    "description": "Full text content to store when using write action (ignored for read/edit)",
                },
                "old_string": {
                    "type": "string",
                    "description": "Exact text to find and replace when using edit action (must be unique in memory)",
                },
                "new_string": {
                    "type": "string",
                    "description": "Replacement text to insert when using edit action",
                },
            },
            "required": ["action"],
        }
    
    async def execute(self, **kwargs) -> str:
        """Execute the memory tool with provided parameters."""
        action = kwargs.get("action")
        content = kwargs.get("content", "")
        old_string = kwargs.get("old_string", "")
        new_string = kwargs.get("new_string", "")
        
        try:
            if action == "read":
                result = self._read_memory()
                self._log_operation("read", True, {"content_length": len(result)})
                return result
                
            elif action == "write":
                result = self._write_memory(content)
                self._log_operation("write", True, {"content_length": len(content)})
                return result
                
            elif action == "edit":
                result = self._edit_memory(old_string, new_string)
                self._log_operation("edit", True, {"old_string": old_string, "new_string": new_string})
                return result
                
            else:
                error_msg = f"Unknown action '{action}'. Valid actions are read, write, edit."
                self._log_operation(action or "unknown", False, error=error_msg)
                return f"Error: {error_msg}"
                
        except Exception as e:
            error_msg = str(e)
            self._log_operation(action or "unknown", False, error=error_msg)
            return f"Error: {error_msg}"
    
    def _read_memory(self) -> str:
        """Read the current memory contents."""
        if not self.memory_content:
            return "Memory is currently empty."
        return self.memory_content
    
    def _write_memory(self, content: str) -> str:
        """Replace the entire memory with new content."""
        if self.memory_content.strip():
            previous_length = len(self.memory_content)
            self.memory_content = content
            return f"Warning: Overwriting existing content ({previous_length} characters). Memory has been updated successfully with {len(content)} characters."
        
        self.memory_content = content
        return f"Memory updated successfully with {len(content)} characters."
    
    def _edit_memory(self, old_string: str, new_string: str) -> str:
        """Replace occurrences of old string with new string."""
        if not old_string:
            return "Error: old_string cannot be empty for edit operation."
        
        if old_string not in self.memory_content:
            return f"Error: '{old_string}' not found in memory."
        
        count = self.memory_content.count(old_string)
        
        if count > 1:
            return f"Warning: Found {count} occurrences of '{old_string}'. Please be more specific to avoid unintended changes."
        
        self.memory_content = self.memory_content.replace(old_string, new_string)
        return f"Memory edited successfully: 1 occurrence replaced."
    
    def clear_memory(self):
        """Clear all memory content"""
        self.memory_content = ""
        self._log_operation("clear", True)
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get statistics about current memory"""
        return {
            "content_length": len(self.memory_content),
            "word_count": len(self.memory_content.split()),
            "line_count": len(self.memory_content.splitlines()),
            "is_empty": not self.memory_content.strip()
        }


class CompactifyMemoryTool(BaseMemoryTool):
    """
    Memory summarization tool that can compress conversation history.
    
    This tool allows Claude to summarize and compress long conversations
    when memory usage becomes too high.
    """
    
    def __init__(self, client: Optional[Anthropic] = None, model_name: str = "claude-3-sonnet-20240229"):
        super().__init__(client)
        self.model_name = model_name
        self.compressed_memory = ""
        self.conversation_history = []
        self.name = "compactify_memory"
        self.description = """The memory compactifier tool will compress the current conversation history and memory.
            Should be used when there is sufficient information that requires summarization.
            The summary should keep relevant information from any previous summaries."""
        
        self.input_schema = {
            "type": "object",
            "properties": {
                "focus_areas": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "Specific topics or areas to focus on during summarization (optional)"
                },
                "compression_level": {
                    "type": "string",
                    "enum": ["light", "medium", "heavy"],
                    "default": "medium",
                    "description": "Level of compression to apply"
                }
            },
            "required": []
        }
    
    async def execute(self, **kwargs) -> str:
        """Execute memory compactification"""
        focus_areas = kwargs.get("focus_areas", [])
        compression_level = kwargs.get("compression_level", "medium")
        
        try:
            if not self.conversation_history:
                return "No conversation history to compress."
            
            # Create summarization prompt
            focus_instruction = ""
            if focus_areas:
                focus_instruction = f"\nPay special attention to these topics: {', '.join(focus_areas)}"
            
            compression_instructions = {
                "light": "Provide a comprehensive summary, retaining most details.",
                "medium": "Provide a balanced summary, keeping key points and context.",
                "heavy": "Provide a concise summary, focusing only on essential information."
            }
            
            messages = self.conversation_history.copy()
            if self.compressed_memory:
                messages.insert(0, {"role": "assistant", "content": f"Previous summary: {self.compressed_memory}"})
            
            messages.append({
                "role": "user",
                "content": f"""Your task is to summarize the conversation using any previous summary and the messages that follow.
                
                {compression_instructions[compression_level]}
                {focus_instruction}
                
                This summary will replace the previous conversation history, so ensure it captures:
                1. Key decisions made
                2. Important information discovered
                3. Current status of ongoing tasks
                4. Relevant context for future interactions
                
                Provide a clear, organized summary that maintains continuity."""
            })
            
            # Generate summary
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=2000,
                messages=messages
            )
            
            summary_text = response.content[0].text
            
            # Update memory
            old_history_count = len(self.conversation_history)
            self.compressed_memory = summary_text
            self.conversation_history = [{
                "role": "assistant",
                "content": f"Conversation Summary: {summary_text}"
            }]
            
            self._log_operation(
                "compactify",
                True,
                {
                    "compression_level": compression_level,
                    "focus_areas": focus_areas,
                    "original_messages": old_history_count,
                    "summary_length": len(summary_text)
                }
            )
            
            return f"Memory compressed successfully. Reduced {old_history_count} messages to 1 summary ({len(summary_text)} characters)."
            
        except Exception as e:
            error_msg = str(e)
            self._log_operation("compactify", False, error=error_msg)
            return f"Error compacting memory: {error_msg}"
    
    def add_message(self, role: str, content: str):
        """Add a message to conversation history"""
        self.conversation_history.append({"role": role, "content": content})
    
    def get_memory_size(self) -> int:
        """Estimate memory size in tokens (rough approximation)"""
        total_chars = sum(len(msg.get("content", "")) for msg in self.conversation_history)
        return total_chars // 4  # Rough token estimate
    
    def should_compress(self, max_tokens: int = 8000) -> bool:
        """Check if memory should be compressed based on size"""
        return self.get_memory_size() > max_tokens


class MemoryNode:
    """Node in a hierarchical file-based memory system"""
    
    def __init__(self, name: str, is_directory: bool = False, parent: Optional['MemoryNode'] = None, content: Optional[str] = None):
        self.name = name
        self.is_directory = is_directory
        self.parent = parent
        self.content = content if not is_directory else None
        self.children = {} if is_directory else None
        self.created_at = datetime.now().isoformat()
        self.modified_at = self.created_at
    
    def add_child(self, name: str, is_directory: bool = False, content: Optional[str] = None):
        """Add a child node"""
        if not self.is_directory:
            raise ValueError(f"Cannot add child to file '{self.name}'")
        
        if name in self.children:
            # Update existing child
            child = self.children[name]
            if not is_directory and content is not None:
                child.content = content
                child.modified_at = datetime.now().isoformat()
        else:
            # Create new child
            child = MemoryNode(name, is_directory, parent=self, content=content)
            self.children[name] = child
        
        self.modified_at = datetime.now().isoformat()
        return child
    
    def remove_child(self, name: str):
        """Remove a child node"""
        if not self.is_directory:
            raise ValueError(f"Cannot remove child from file '{self.name}'")
        
        if name not in self.children:
            raise ValueError(f"Child '{name}' not found")
        
        del self.children[name]
        self.modified_at = datetime.now().isoformat()
    
    def find(self, path: str):
        """Find a node by path"""
        if not path or path == "/":
            return self
        
        path = path.strip('/')
        parts = path.split('/', 1)
        child_name = parts[0]
        
        if not self.is_directory or child_name not in self.children:
            return None
        
        child = self.children[child_name]
        
        if len(parts) == 1:
            return child
        else:
            return child.find(parts[1])
    
    def get_path(self) -> str:
        """Get the full path to this node"""
        if not self.parent:
            return self.name
        return f"{self.parent.get_path()}/{self.name}"


class FileBasedMemoryTool(BaseMemoryTool):
    """
    File-based hierarchical memory system.
    
    Represents memory as a hierarchical file structure that Claude can
    navigate and modify like a file system.
    """
    
    def __init__(self, client: Optional[Anthropic] = None):
        super().__init__(client)
        self.root = MemoryNode("memory", is_directory=True)
        self.name = "file_memory"
        self.description = """Interact with hierarchical file-based memory system for organizing and storing information.
            Supports getting file/directory contents, editing files, creating new files/directories, 
            and listing directory structures."""
        
        self.input_schema = {
            "type": "object",
            "properties": {
                "action": {
                    "type": "string",
                    "enum": ["get", "edit", "create", "list", "delete", "move"],
                    "description": "The file operation to perform"
                },
                "path": {
                    "type": "string",
                    "description": "Path to the file or directory (e.g., 'notes/meeting.txt', 'projects/')"
                },
                "content": {
                    "type": "string",
                    "description": "Content for create/edit operations"
                },
                "is_directory": {
                    "type": "boolean",
                    "default": False,
                    "description": "Whether to create a directory (for create action)"
                },
                "new_path": {
                    "type": "string",
                    "description": "New path for move operation"
                }
            },
            "required": ["action", "path"]
        }
        
        # Create initial structure
        self._initialize_default_structure()
    
    def _initialize_default_structure(self):
        """Initialize with a basic directory structure"""
        try:
            self.root.add_child("notes", is_directory=True)
            self.root.add_child("tasks", is_directory=True)
            self.root.add_child("archive", is_directory=True)
            
            # Add some example files
            notes_dir = self.root.find("notes")
            notes_dir.add_child("general.txt", content="General notes and observations")
            
            tasks_dir = self.root.find("tasks")
            tasks_dir.add_child("current.txt", content="Current tasks and priorities")
            
        except Exception as e:
            logger.warning(f"Failed to initialize default structure: {e}")
    
    async def execute(self, **kwargs) -> str:
        """Execute file-based memory operation"""
        action = kwargs.get("action")
        path = kwargs.get("path", "")
        content = kwargs.get("content", "")
        is_directory = kwargs.get("is_directory", False)
        new_path = kwargs.get("new_path", "")
        
        try:
            if action == "get":
                return self._get_file_or_directory(path)
            elif action == "edit":
                return self._edit_file(path, content)
            elif action == "create":
                return self._create_file_or_directory(path, content, is_directory)
            elif action == "list":
                return self._list_directory(path)
            elif action == "delete":
                return self._delete_file_or_directory(path)
            elif action == "move":
                return self._move_file_or_directory(path, new_path)
            else:
                error_msg = f"Unknown action '{action}'"
                self._log_operation(action or "unknown", False, error=error_msg)
                return f"Error: {error_msg}"
                
        except Exception as e:
            error_msg = str(e)
            self._log_operation(action or "unknown", False, error=error_msg)
            return f"Error: {error_msg}"
    
    def _get_file_or_directory(self, path: str) -> str:
        """Get contents of a file or directory"""
        node = self.root.find(path)
        if not node:
            return f"Path '{path}' not found"
        
        if node.is_directory:
            return self._list_directory(path)
        else:
            content = node.content or ""
            self._log_operation("get", True, {"path": path, "content_length": len(content)})
            return f"File: {path}\nContent: {content}"
    
    def _edit_file(self, path: str, content: str) -> str:
        """Edit a file's content"""
        node = self.root.find(path)
        if not node:
            return f"File '{path}' not found"
        
        if node.is_directory:
            return f"Cannot edit directory '{path}'"
        
        old_content = node.content or ""
        node.content = content
        node.modified_at = datetime.now().isoformat()
        
        self._log_operation("edit", True, {
            "path": path,
            "old_length": len(old_content),
            "new_length": len(content)
        })
        
        return f"File '{path}' updated successfully ({len(content)} characters)"
    
    def _create_file_or_directory(self, path: str, content: str, is_directory: bool) -> str:
        """Create a new file or directory"""
        path_parts = path.strip('/').split('/')
        parent_path = '/'.join(path_parts[:-1]) if len(path_parts) > 1 else ""
        name = path_parts[-1]
        
        parent = self.root.find(parent_path) if parent_path else self.root
        if not parent:
            return f"Parent directory '{parent_path}' not found"
        
        if not parent.is_directory:
            return f"Parent '{parent_path}' is not a directory"
        
        try:
            child = parent.add_child(name, is_directory, content if not is_directory else None)
            
            self._log_operation("create", True, {
                "path": path,
                "is_directory": is_directory,
                "content_length": len(content) if not is_directory else 0
            })
            
            type_name = "directory" if is_directory else "file"
            return f"{type_name.capitalize()} '{path}' created successfully"
            
        except Exception as e:
            return f"Failed to create {path}: {str(e)}"
    
    def _list_directory(self, path: str) -> str:
        """List contents of a directory"""
        node = self.root.find(path) if path else self.root
        if not node:
            return f"Directory '{path}' not found"
        
        if not node.is_directory:
            return f"'{path}' is not a directory"
        
        if not node.children:
            return f"Directory '{path}' is empty"
        
        lines = [f"Directory listing for '{path or 'memory'}':"]
        for name, child in sorted(node.children.items()):
            type_indicator = "/" if child.is_directory else ""
            size_info = f" ({len(child.content or '')} chars)" if not child.is_directory else ""
            lines.append(f"  {name}{type_indicator}{size_info}")
        
        self._log_operation("list", True, {"path": path, "item_count": len(node.children)})
        return "\n".join(lines)
    
    def _delete_file_or_directory(self, path: str) -> str:
        """Delete a file or directory"""
        node = self.root.find(path)
        if not node:
            return f"Path '{path}' not found"
        
        if not node.parent:
            return "Cannot delete root directory"
        
        try:
            node.parent.remove_child(node.name)
            self._log_operation("delete", True, {"path": path})
            return f"'{path}' deleted successfully"
        except Exception as e:
            return f"Failed to delete '{path}': {str(e)}"
    
    def _move_file_or_directory(self, old_path: str, new_path: str) -> str:
        """Move a file or directory"""
        # This is a simplified implementation
        node = self.root.find(old_path)
        if not node:
            return f"Source path '{old_path}' not found"
        
        # For simplicity, we'll implement move as copy + delete
        if node.is_directory:
            return "Moving directories not yet implemented"
        
        # Create at new location
        result = self._create_file_or_directory(new_path, node.content or "", False)
        if "created successfully" in result:
            # Delete old location
            self._delete_file_or_directory(old_path)
            self._log_operation("move", True, {"old_path": old_path, "new_path": new_path})
            return f"Moved '{old_path}' to '{new_path}'"
        else:
            return f"Failed to move: {result}"
    
    def get_tree_structure(self) -> str:
        """Get a visual representation of the entire tree"""
        lines = []
        
        def _build_tree(node: MemoryNode, prefix: str = "", is_last: bool = True):
            connector = "└── " if is_last else "├── "
            name_suffix = "/" if node.is_directory else ""
            lines.append(f"{prefix}{connector}{node.name}{name_suffix}")
            
            if node.is_directory and node.children:
                children = list(node.children.values())
                for i, child in enumerate(children):
                    is_last_child = i == len(children) - 1
                    extension = "    " if is_last else "│   "
                    _build_tree(child, prefix + extension, is_last_child)
        
        lines.append("memory/")
        if self.root.children:
            children = list(self.root.children.values())
            for i, child in enumerate(children):
                is_last_child = i == len(children) - 1
                _build_tree(child, "", is_last_child)
        
        return "\n".join(lines)


class MemoryManager:
    """
    High-level memory manager that coordinates different memory types
    """
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "claude-3-sonnet-20240229"):
        """
        Initialize the memory manager
        
        Args:
            api_key: Anthropic API key
            model_name: Claude model to use
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key not provided")
        
        self.client = Anthropic(api_key=self.api_key)
        self.model_name = model_name
        
        # Initialize memory tools
        self.simple_memory = SimpleMemoryTool(self.client)
        self.compactify_memory = CompactifyMemoryTool(self.client, model_name)
        self.file_memory = FileBasedMemoryTool(self.client)
        
        self.active_memory_type = MemoryType.SIMPLE
        self._conversation_history = []
    
    def get_active_memory_tool(self) -> BaseMemoryTool:
        """Get the currently active memory tool"""
        if self.active_memory_type == MemoryType.SIMPLE:
            return self.simple_memory
        elif self.active_memory_type == MemoryType.COMPACTIFY:
            return self.compactify_memory
        elif self.active_memory_type == MemoryType.FILE_BASED:
            return self.file_memory
        else:
            return self.simple_memory
    
    def switch_memory_type(self, memory_type: MemoryType):
        """Switch to a different memory implementation"""
        self.active_memory_type = memory_type
        logger.info(f"Switched to {memory_type.value} memory")
    
    async def process_memory_operation(self, **kwargs) -> str:
        """Process a memory operation with the active memory tool"""
        tool = self.get_active_memory_tool()
        return await tool.execute(**kwargs)
    
    def get_tool_definitions(self) -> List[Dict[str, Any]]:
        """Get tool definitions for Claude integration"""
        active_tool = self.get_active_memory_tool()
        
        tools = [{
            "name": active_tool.name,
            "description": active_tool.description,
            "input_schema": active_tool.input_schema
        }]
        
        # Add memory type switcher tool
        tools.append({
            "name": "switch_memory_type",
            "description": "Switch between different memory implementations (simple, compactify, file_based)",
            "input_schema": {
                "type": "object",
                "properties": {
                    "memory_type": {
                        "type": "string",
                        "enum": ["simple", "compactify", "file_based"],
                        "description": "The memory type to switch to"
                    }
                },
                "required": ["memory_type"]
            }
        })
        
        return tools
    
    async def process_tool_call(self, tool_name: str, tool_input: Dict[str, Any]) -> str:
        """Process a tool call from Claude"""
        if tool_name == "switch_memory_type":
            memory_type_str = tool_input.get("memory_type")
            try:
                memory_type = MemoryType(memory_type_str)
                self.switch_memory_type(memory_type)
                return f"Switched to {memory_type.value} memory system"
            except ValueError:
                return f"Invalid memory type: {memory_type_str}"
        
        # Check if it matches the active memory tool
        active_tool = self.get_active_memory_tool()
        if tool_name == active_tool.name:
            return await active_tool.execute(**tool_input)
        else:
            return f"Unknown tool: {tool_name}"
    
    def get_memory_stats(self) -> Dict[str, Any]:
        """Get statistics about all memory systems"""
        stats = {
            "active_type": self.active_memory_type.value,
            "simple_memory": self.simple_memory.get_memory_stats() if hasattr(self.simple_memory, 'get_memory_stats') else {},
            "compactify_memory": {
                "conversation_length": len(self.compactify_memory.conversation_history),
                "compressed_memory_length": len(self.compactify_memory.compressed_memory),
                "estimated_tokens": self.compactify_memory.get_memory_size()
            },
            "file_memory": {
                "total_operations": len(self.file_memory.operation_history),
                "tree_structure": self.file_memory.get_tree_structure()
            }
        }
        return stats


def main():
    """
    Main function demonstrating memory system capabilities
    """
    print("\n" + "="*70)
    print("Memory System Demo")
    print("="*70)
    
    # Initialize memory manager
    manager = MemoryManager()
    
    # Test simple memory
    print("\n1. Simple Memory Test")
    print("-" * 30)
    
    async def test_simple_memory():
        # Write some content
        result = await manager.process_memory_operation(
            action="write",
            content="This is a test note about memory systems."
        )
        print(f"Write result: {result}")
        
        # Read it back
        result = await manager.process_memory_operation(action="read")
        print(f"Read result: {result}")
        
        # Edit the content
        result = await manager.process_memory_operation(
            action="edit",
            old_string="test note",
            new_string="comprehensive note"
        )
        print(f"Edit result: {result}")
    
    import asyncio
    asyncio.run(test_simple_memory())
    
    # Test file-based memory
    print("\n2. File-Based Memory Test")
    print("-" * 30)
    
    async def test_file_memory():
        # Switch to file-based memory
        manager.switch_memory_type(MemoryType.FILE_BASED)
        
        # List initial structure
        result = await manager.process_memory_operation(action="list", path="")
        print(f"Directory listing:\n{result}")
        
        # Create a new file
        result = await manager.process_memory_operation(
            action="create",
            path="notes/project_ideas.txt",
            content="Ideas for new AI projects:\n1. Memory systems\n2. Tool orchestration"
        )
        print(f"Create file result: {result}")
        
        # Read the file
        result = await manager.process_memory_operation(action="get", path="notes/project_ideas.txt")
        print(f"File contents:\n{result}")
        
        # Show tree structure
        tree = manager.file_memory.get_tree_structure()
        print(f"Tree structure:\n{tree}")
    
    asyncio.run(test_file_memory())
    
    # Show memory statistics
    print("\n3. Memory Statistics")
    print("-" * 30)
    stats = manager.get_memory_stats()
    print(json.dumps(stats, indent=2, default=str))


if __name__ == "__main__":
    main()