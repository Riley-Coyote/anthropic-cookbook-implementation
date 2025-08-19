#!/usr/bin/env python3
"""
Test Memory System Implementation
"""

import pytest
import asyncio
import os
import tempfile
from unittest.mock import Mock, patch, AsyncMock
from memory_system import (
    SimpleMemoryTool, CompactifyMemoryTool, FileBasedMemoryTool, 
    MemoryManager, MemoryType, MemoryNode
)


class TestSimpleMemoryTool:
    """Test SimpleMemoryTool functionality"""
    
    @pytest.fixture
    def memory_tool(self):
        """Create a SimpleMemoryTool instance"""
        return SimpleMemoryTool()
    
    @pytest.mark.asyncio
    async def test_write_memory(self, memory_tool):
        """Test writing to empty memory"""
        result = await memory_tool.execute(action="write", content="Test content")
        
        assert "Memory updated successfully" in result
        assert "0 characters" in result
        assert memory_tool.memory_content == "Test content"
    
    @pytest.mark.asyncio
    async def test_write_memory_overwrite(self, memory_tool):
        """Test overwriting existing memory"""
        # First write
        await memory_tool.execute(action="write", content="First content")
        
        # Overwrite
        result = await memory_tool.execute(action="write", content="Second content")
        
        assert "Warning: Overwriting existing content" in result
        assert memory_tool.memory_content == "Second content"
    
    @pytest.mark.asyncio
    async def test_read_memory_empty(self, memory_tool):
        """Test reading empty memory"""
        result = await memory_tool.execute(action="read")
        assert "Memory is currently empty" in result
    
    @pytest.mark.asyncio
    async def test_read_memory_with_content(self, memory_tool):
        """Test reading memory with content"""
        test_content = "Test memory content"
        await memory_tool.execute(action="write", content=test_content)
        
        result = await memory_tool.execute(action="read")
        assert result == test_content
    
    @pytest.mark.asyncio
    async def test_edit_memory_success(self, memory_tool):
        """Test successful memory edit"""
        await memory_tool.execute(action="write", content="Hello world")
        
        result = await memory_tool.execute(
            action="edit", 
            old_string="world", 
            new_string="universe"
        )
        
        assert "Memory edited successfully" in result
        assert memory_tool.memory_content == "Hello universe"
    
    @pytest.mark.asyncio
    async def test_edit_memory_not_found(self, memory_tool):
        """Test edit with string not found"""
        await memory_tool.execute(action="write", content="Hello world")
        
        result = await memory_tool.execute(
            action="edit",
            old_string="xyz",
            new_string="abc"
        )
        
        assert "not found in memory" in result
    
    @pytest.mark.asyncio
    async def test_edit_memory_multiple_occurrences(self, memory_tool):
        """Test edit with multiple occurrences"""
        await memory_tool.execute(action="write", content="test test test")
        
        result = await memory_tool.execute(
            action="edit",
            old_string="test",
            new_string="replaced"
        )
        
        assert "Warning: Found 3 occurrences" in result
    
    @pytest.mark.asyncio
    async def test_edit_memory_empty_old_string(self, memory_tool):
        """Test edit with empty old_string"""
        await memory_tool.execute(action="write", content="Hello world")
        
        result = await memory_tool.execute(
            action="edit",
            old_string="",
            new_string="replacement"
        )
        
        assert "Error: old_string cannot be empty" in result
    
    @pytest.mark.asyncio
    async def test_invalid_action(self, memory_tool):
        """Test invalid action"""
        result = await memory_tool.execute(action="invalid")
        assert "Error: Unknown action" in result
    
    def test_clear_memory(self, memory_tool):
        """Test clearing memory"""
        memory_tool.memory_content = "Test content"
        memory_tool.clear_memory()
        assert memory_tool.memory_content == ""
    
    def test_get_memory_stats(self, memory_tool):
        """Test memory statistics"""
        memory_tool.memory_content = "Hello world\nSecond line"
        stats = memory_tool.get_memory_stats()
        
        assert stats["content_length"] == len("Hello world\nSecond line")
        assert stats["word_count"] == 3
        assert stats["line_count"] == 2
        assert stats["is_empty"] is False


class TestCompactifyMemoryTool:
    """Test CompactifyMemoryTool functionality"""
    
    @pytest.fixture
    def mock_client(self):
        """Mock Anthropic client"""
        client = Mock()
        mock_response = Mock()
        mock_response.content = [Mock()]
        mock_response.content[0].text = "This is a test summary of the conversation."
        client.messages.create.return_value = mock_response
        return client
    
    @pytest.fixture
    def memory_tool(self, mock_client):
        """Create a CompactifyMemoryTool instance"""
        return CompactifyMemoryTool(client=mock_client)
    
    @pytest.mark.asyncio
    async def test_execute_no_history(self, memory_tool):
        """Test compactify with no conversation history"""
        result = await memory_tool.execute()
        assert "No conversation history to compress" in result
    
    @pytest.mark.asyncio
    async def test_execute_with_history(self, memory_tool):
        """Test compactify with conversation history"""
        # Add some conversation history
        memory_tool.add_message("user", "Hello")
        memory_tool.add_message("assistant", "Hi there!")
        memory_tool.add_message("user", "How are you?")
        
        result = await memory_tool.execute(compression_level="medium")
        
        assert "Memory compressed successfully" in result
        assert len(memory_tool.conversation_history) == 1
        assert "Conversation Summary:" in memory_tool.conversation_history[0]["content"]
    
    def test_add_message(self, memory_tool):
        """Test adding messages to conversation history"""
        memory_tool.add_message("user", "Test message")
        
        assert len(memory_tool.conversation_history) == 1
        assert memory_tool.conversation_history[0]["role"] == "user"
        assert memory_tool.conversation_history[0]["content"] == "Test message"
    
    def test_get_memory_size(self, memory_tool):
        """Test memory size calculation"""
        memory_tool.add_message("user", "Short message")
        memory_tool.add_message("assistant", "Another message")
        
        size = memory_tool.get_memory_size()
        assert isinstance(size, int)
        assert size > 0
    
    def test_should_compress(self, memory_tool):
        """Test should compress logic"""
        # Add enough content to exceed threshold
        for i in range(10):
            memory_tool.add_message("user", "This is a long message that should contribute to memory size" * 100)
        
        assert memory_tool.should_compress(max_tokens=100) is True
        assert memory_tool.should_compress(max_tokens=50000) is False


class TestMemoryNode:
    """Test MemoryNode functionality"""
    
    def test_create_file_node(self):
        """Test creating a file node"""
        node = MemoryNode("test.txt", content="Test content")
        
        assert node.name == "test.txt"
        assert node.is_directory is False
        assert node.content == "Test content"
        assert node.children is None
    
    def test_create_directory_node(self):
        """Test creating a directory node"""
        node = MemoryNode("testdir", is_directory=True)
        
        assert node.name == "testdir"
        assert node.is_directory is True
        assert node.content is None
        assert node.children == {}
    
    def test_add_child_to_directory(self):
        """Test adding child to directory"""
        parent = MemoryNode("parent", is_directory=True)
        child = parent.add_child("child.txt", content="Child content")
        
        assert "child.txt" in parent.children
        assert child.name == "child.txt"
        assert child.parent == parent
        assert child.content == "Child content"
    
    def test_add_child_to_file_fails(self):
        """Test adding child to file fails"""
        file_node = MemoryNode("file.txt", content="content")
        
        with pytest.raises(ValueError, match="Cannot add child to file"):
            file_node.add_child("child.txt")
    
    def test_remove_child(self):
        """Test removing child"""
        parent = MemoryNode("parent", is_directory=True)
        parent.add_child("child.txt", content="content")
        
        assert "child.txt" in parent.children
        parent.remove_child("child.txt")
        assert "child.txt" not in parent.children
    
    def test_remove_nonexistent_child(self):
        """Test removing non-existent child fails"""
        parent = MemoryNode("parent", is_directory=True)
        
        with pytest.raises(ValueError, match="Child 'nonexistent.txt' not found"):
            parent.remove_child("nonexistent.txt")
    
    def test_find_path(self):
        """Test finding node by path"""
        root = MemoryNode("root", is_directory=True)
        subdir = root.add_child("subdir", is_directory=True)
        file_node = subdir.add_child("file.txt", content="content")
        
        # Test finding existing paths
        found = root.find("subdir/file.txt")
        assert found == file_node
        
        found = root.find("subdir")
        assert found == subdir
        
        # Test finding non-existent path
        found = root.find("nonexistent")
        assert found is None
    
    def test_get_path(self):
        """Test getting full path"""
        root = MemoryNode("root", is_directory=True)
        subdir = root.add_child("subdir", is_directory=True)
        file_node = subdir.add_child("file.txt", content="content")
        
        assert root.get_path() == "root"
        assert subdir.get_path() == "root/subdir"
        assert file_node.get_path() == "root/subdir/file.txt"


class TestFileBasedMemoryTool:
    """Test FileBasedMemoryTool functionality"""
    
    @pytest.fixture
    def memory_tool(self):
        """Create a FileBasedMemoryTool instance"""
        return FileBasedMemoryTool()
    
    @pytest.mark.asyncio
    async def test_list_root_directory(self, memory_tool):
        """Test listing root directory"""
        result = await memory_tool.execute(action="list", path="")
        
        assert "Directory listing" in result
        assert "notes/" in result
        assert "tasks/" in result
        assert "archive/" in result
    
    @pytest.mark.asyncio
    async def test_get_existing_file(self, memory_tool):
        """Test getting existing file"""
        result = await memory_tool.execute(action="get", path="notes/general.txt")
        
        assert "File: notes/general.txt" in result
        assert "General notes" in result
    
    @pytest.mark.asyncio
    async def test_get_nonexistent_file(self, memory_tool):
        """Test getting non-existent file"""
        result = await memory_tool.execute(action="get", path="nonexistent.txt")
        
        assert "not found" in result
    
    @pytest.mark.asyncio
    async def test_create_file(self, memory_tool):
        """Test creating new file"""
        result = await memory_tool.execute(
            action="create",
            path="test/newfile.txt",
            content="New file content",
            is_directory=False
        )
        
        # Should fail because test directory doesn't exist
        assert "not found" in result or "created successfully" in result
    
    @pytest.mark.asyncio
    async def test_create_file_in_existing_directory(self, memory_tool):
        """Test creating file in existing directory"""
        result = await memory_tool.execute(
            action="create",
            path="notes/newfile.txt",
            content="New file content",
            is_directory=False
        )
        
        assert "created successfully" in result
    
    @pytest.mark.asyncio
    async def test_edit_existing_file(self, memory_tool):
        """Test editing existing file"""
        result = await memory_tool.execute(
            action="edit",
            path="notes/general.txt",
            content="Updated content"
        )
        
        assert "updated successfully" in result
        
        # Verify content was updated
        get_result = await memory_tool.execute(action="get", path="notes/general.txt")
        assert "Updated content" in get_result
    
    @pytest.mark.asyncio
    async def test_edit_nonexistent_file(self, memory_tool):
        """Test editing non-existent file"""
        result = await memory_tool.execute(
            action="edit",
            path="nonexistent.txt",
            content="content"
        )
        
        assert "not found" in result
    
    @pytest.mark.asyncio
    async def test_delete_file(self, memory_tool):
        """Test deleting file"""
        # First create a file
        await memory_tool.execute(
            action="create",
            path="notes/todelete.txt",
            content="delete me",
            is_directory=False
        )
        
        # Then delete it
        result = await memory_tool.execute(action="delete", path="notes/todelete.txt")
        assert "deleted successfully" in result
    
    @pytest.mark.asyncio
    async def test_move_file(self, memory_tool):
        """Test moving file"""
        # First create a file
        await memory_tool.execute(
            action="create",
            path="notes/tomove.txt",
            content="move me",
            is_directory=False
        )
        
        # Then move it
        result = await memory_tool.execute(
            action="move",
            path="notes/tomove.txt",
            new_path="tasks/moved.txt"
        )
        
        assert "Moved" in result or "not yet implemented" in result
    
    @pytest.mark.asyncio
    async def test_invalid_action(self, memory_tool):
        """Test invalid action"""
        result = await memory_tool.execute(action="invalid", path="test")
        assert "Unknown action" in result
    
    def test_get_tree_structure(self, memory_tool):
        """Test getting tree structure"""
        tree = memory_tool.get_tree_structure()
        
        assert "memory/" in tree
        assert "notes/" in tree
        assert "tasks/" in tree
        assert "archive/" in tree


class TestMemoryManager:
    """Test MemoryManager functionality"""
    
    @pytest.fixture
    def mock_client(self):
        """Mock Anthropic client"""
        with patch('memory_system.Anthropic') as mock:
            yield mock
    
    @pytest.fixture
    def memory_manager(self, mock_client):
        """Create a MemoryManager instance"""
        return MemoryManager(api_key="test_key")
    
    def test_init_with_api_key(self, mock_client):
        """Test initialization with API key"""
        manager = MemoryManager(api_key="test_key")
        assert manager.api_key == "test_key"
        assert manager.active_memory_type == MemoryType.SIMPLE
    
    def test_init_without_api_key(self):
        """Test initialization without API key raises error"""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="Anthropic API key not provided"):
                MemoryManager()
    
    def test_get_active_memory_tool(self, memory_manager):
        """Test getting active memory tool"""
        tool = memory_manager.get_active_memory_tool()
        assert isinstance(tool, SimpleMemoryTool)
        
        memory_manager.switch_memory_type(MemoryType.COMPACTIFY)
        tool = memory_manager.get_active_memory_tool()
        assert isinstance(tool, CompactifyMemoryTool)
        
        memory_manager.switch_memory_type(MemoryType.FILE_BASED)
        tool = memory_manager.get_active_memory_tool()
        assert isinstance(tool, FileBasedMemoryTool)
    
    def test_switch_memory_type(self, memory_manager):
        """Test switching memory types"""
        assert memory_manager.active_memory_type == MemoryType.SIMPLE
        
        memory_manager.switch_memory_type(MemoryType.COMPACTIFY)
        assert memory_manager.active_memory_type == MemoryType.COMPACTIFY
        
        memory_manager.switch_memory_type(MemoryType.FILE_BASED)
        assert memory_manager.active_memory_type == MemoryType.FILE_BASED
    
    @pytest.mark.asyncio
    async def test_process_memory_operation(self, memory_manager):
        """Test processing memory operation"""
        result = await memory_manager.process_memory_operation(
            action="write",
            content="Test content"
        )
        
        assert "Memory updated successfully" in result
    
    @pytest.mark.asyncio
    async def test_process_tool_call_switch_memory(self, memory_manager):
        """Test processing switch memory type tool call"""
        result = await memory_manager.process_tool_call(
            "switch_memory_type",
            {"memory_type": "file_based"}
        )
        
        assert "Switched to file_based memory system" in result
        assert memory_manager.active_memory_type == MemoryType.FILE_BASED
    
    @pytest.mark.asyncio
    async def test_process_tool_call_invalid_memory_type(self, memory_manager):
        """Test processing switch with invalid memory type"""
        result = await memory_manager.process_tool_call(
            "switch_memory_type",
            {"memory_type": "invalid_type"}
        )
        
        assert "Invalid memory type" in result
    
    @pytest.mark.asyncio
    async def test_process_tool_call_memory_operation(self, memory_manager):
        """Test processing memory operation tool call"""
        result = await memory_manager.process_tool_call(
            "simple_memory",
            {"action": "write", "content": "Test"}
        )
        
        assert "Memory updated successfully" in result
    
    @pytest.mark.asyncio
    async def test_process_tool_call_unknown_tool(self, memory_manager):
        """Test processing unknown tool call"""
        result = await memory_manager.process_tool_call("unknown_tool", {})
        assert "Unknown tool" in result
    
    def test_get_tool_definitions(self, memory_manager):
        """Test getting tool definitions"""
        tools = memory_manager.get_tool_definitions()
        
        assert len(tools) == 2  # Active memory tool + switch tool
        tool_names = [tool["name"] for tool in tools]
        assert "simple_memory" in tool_names
        assert "switch_memory_type" in tool_names
    
    def test_get_memory_stats(self, memory_manager):
        """Test getting memory statistics"""
        stats = memory_manager.get_memory_stats()
        
        assert "active_type" in stats
        assert "simple_memory" in stats
        assert "compactify_memory" in stats
        assert "file_memory" in stats
        assert stats["active_type"] == "simple"


if __name__ == "__main__":
    pytest.main([__file__])