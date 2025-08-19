#!/usr/bin/env python3
"""
Test Pydantic Tools Implementation
"""

import pytest
from datetime import date, datetime
from pydantic import ValidationError
from unittest.mock import Mock, patch
from pydantic_tools import (
    Author, Note, Task, ContactInfo, MeetingInfo, Priority, NoteCategory,
    SaveNoteResponse, ValidationErrorResponse, PydanticToolRegistry,
    PydanticToolsManager
)


class TestPydanticModels:
    """Test Pydantic model validation"""
    
    def test_author_valid(self):
        """Test valid Author creation"""
        author = Author(
            name="John Doe",
            email="john@example.com",
            department="Engineering"
        )
        
        assert author.name == "John Doe"
        assert author.email == "john@example.com" 
        assert author.department == "Engineering"
    
    def test_author_name_validation(self):
        """Test Author name validation"""
        # Empty name should fail
        with pytest.raises(ValidationError):
            Author(name="", email="test@example.com")
        
        # Whitespace-only name should fail
        with pytest.raises(ValidationError):
            Author(name="   ", email="test@example.com")
        
        # Valid name should be titlecased
        author = Author(name="john doe", email="test@example.com")
        assert author.name == "John Doe"
    
    def test_author_email_validation(self):
        """Test Author email validation"""
        # Invalid email format should fail
        with pytest.raises(ValidationError):
            Author(name="John", email="invalid-email")
        
        # Valid email should work
        author = Author(name="John", email="john@example.com")
        assert author.email == "john@example.com"
    
    def test_note_valid(self):
        """Test valid Note creation"""
        author = Author(name="John Doe", email="john@example.com")
        note = Note(
            title="Test Note",
            content="This is test content for the note.",
            author=author,
            category=NoteCategory.WORK,
            priority=Priority.HIGH,
            tags=["test", "example"],
            is_public=True,
            due_date=date(2024, 12, 31)
        )
        
        assert note.title == "Test Note"
        assert note.content == "This is test content for the note."
        assert note.author == author
        assert note.category == NoteCategory.WORK
        assert note.priority == Priority.HIGH
        assert note.tags == ["test", "example"]
        assert note.is_public is True
        assert note.due_date == date(2024, 12, 31)
    
    def test_note_content_validation(self):
        """Test Note content validation"""
        author = Author(name="John", email="john@example.com")
        
        # Too short content should fail
        with pytest.raises(ValidationError):
            Note(
                title="Test",
                content="Hi",  # Too short
                author=author
            )
        
        # Empty content should fail
        with pytest.raises(ValidationError):
            Note(
                title="Test",
                content="",
                author=author
            )
        
        # Whitespace content should be stripped and validated
        with pytest.raises(ValidationError):
            Note(
                title="Test",
                content="   ",  # Only whitespace
                author=author
            )
    
    def test_note_tags_validation(self):
        """Test Note tags validation"""
        author = Author(name="John", email="john@example.com")
        
        note = Note(
            title="Test",
            content="Test content",
            author=author,
            tags=["  TAG1  ", "", "tag2", "  "]
        )
        
        # Should strip whitespace and remove empty tags
        assert note.tags == ["tag1", "tag2"]
    
    def test_note_due_date_validation(self):
        """Test Note due date validation"""
        author = Author(name="John", email="john@example.com")
        
        # Past due date should fail
        with pytest.raises(ValidationError):
            Note(
                title="Test",
                content="Test content",
                author=author,
                due_date=date(2020, 1, 1)
            )
    
    def test_task_valid(self):
        """Test valid Task creation"""
        assignee = Author(name="Jane Doe", email="jane@example.com")
        task = Task(
            title="Complete project",
            description="Finish the quarterly project",
            assignee=assignee,
            priority=Priority.URGENT,
            status="in_progress",
            estimated_hours=20.5,
            due_date=date(2024, 12, 31)
        )
        
        assert task.title == "Complete project"
        assert task.description == "Finish the quarterly project"
        assert task.assignee == assignee
        assert task.priority == Priority.URGENT
        assert task.status == "in_progress"
        assert task.estimated_hours == 20.5
    
    def test_task_status_validation(self):
        """Test Task status validation"""
        assignee = Author(name="Jane", email="jane@example.com")
        
        # Valid status
        task = Task(
            title="Test",
            assignee=assignee,
            status="completed"
        )
        assert task.status == "completed"
        
        # Invalid status should fail
        with pytest.raises(ValidationError):
            Task(
                title="Test",
                assignee=assignee,
                status="invalid_status"
            )
    
    def test_contact_info_valid(self):
        """Test valid ContactInfo creation"""
        contact = ContactInfo(
            name="John Smith",
            email="john@company.com",
            phone="+1-234-567-8900",
            company="Tech Corp",
            position="Developer"
        )
        
        assert contact.name == "John Smith"
        assert contact.email == "john@company.com"
        assert contact.phone == "+1-234-567-8900"
        assert contact.company == "Tech Corp"
        assert contact.position == "Developer"
    
    def test_contact_phone_validation(self):
        """Test ContactInfo phone validation"""
        # Too short phone number should fail
        with pytest.raises(ValidationError):
            ContactInfo(
                name="John",
                phone="123"  # Too short
            )
        
        # Valid phone number formats should work
        valid_phones = [
            "1234567890",
            "+1-234-567-8900", 
            "(234) 567-8900",
            "234.567.8900"
        ]
        
        for phone in valid_phones:
            contact = ContactInfo(name="John", phone=phone)
            assert contact.phone == phone
    
    def test_meeting_info_valid(self):
        """Test valid MeetingInfo creation"""
        meeting = MeetingInfo(
            title="Team Standup",
            date=date(2024, 12, 31),
            time="14:30",
            location="Conference Room A",
            attendees=["Alice", "Bob", "Carol"],
            agenda_items=["Updates", "Planning"],
            duration_minutes=30
        )
        
        assert meeting.title == "Team Standup"
        assert meeting.date == date(2024, 12, 31)
        assert meeting.time == "14:30"
        assert meeting.location == "Conference Room A"
        assert meeting.attendees == ["Alice", "Bob", "Carol"]
        assert meeting.agenda_items == ["Updates", "Planning"]
        assert meeting.duration_minutes == 30
    
    def test_meeting_date_validation(self):
        """Test MeetingInfo date validation"""
        # Past date should fail
        with pytest.raises(ValidationError):
            MeetingInfo(
                title="Meeting",
                date=date(2020, 1, 1),
                time="10:00",
                location="Room A",
                attendees=["Alice"]
            )
    
    def test_meeting_time_validation(self):
        """Test MeetingInfo time validation"""
        # Invalid time format should fail
        with pytest.raises(ValidationError):
            MeetingInfo(
                title="Meeting",
                date=date(2024, 12, 31),
                time="25:00",  # Invalid hour
                location="Room A",
                attendees=["Alice"]
            )
        
        with pytest.raises(ValidationError):
            MeetingInfo(
                title="Meeting",
                date=date(2024, 12, 31),
                time="14:70",  # Invalid minutes
                location="Room A",
                attendees=["Alice"]
            )
    
    def test_meeting_attendees_validation(self):
        """Test MeetingInfo attendees validation"""
        # Empty attendees list should fail
        with pytest.raises(ValidationError):
            MeetingInfo(
                title="Meeting",
                date=date(2024, 12, 31),
                time="10:00",
                location="Room A",
                attendees=[]
            )
        
        # Attendees with whitespace should be cleaned
        meeting = MeetingInfo(
            title="Meeting",
            date=date(2024, 12, 31),
            time="10:00",
            location="Room A",
            attendees=["  Alice  ", "", "Bob", "  "]
        )
        assert meeting.attendees == ["Alice", "Bob"]


class TestPydanticToolRegistry:
    """Test PydanticToolRegistry functionality"""
    
    @pytest.fixture
    def registry(self):
        """Create a PydanticToolRegistry instance"""
        return PydanticToolRegistry()
    
    def test_register_tool(self, registry):
        """Test registering a tool"""
        def mock_handler(note: Note):
            return SaveNoteResponse(success=True, message="Test")
        
        registry.register_tool(
            name="test_note",
            description="Test note tool",
            input_model=Note,
            handler_func=mock_handler
        )
        
        assert "test_note" in registry.tools
        assert registry.tools["test_note"]["handler"] == mock_handler
        assert registry.tools["test_note"]["input_model"] == Note
    
    def test_get_tool_schemas(self, registry):
        """Test getting tool schemas"""
        def mock_handler(note: Note):
            return SaveNoteResponse(success=True, message="Test")
        
        registry.register_tool(
            name="test_note",
            description="Test note tool",
            input_model=Note,
            handler_func=mock_handler
        )
        
        schemas = registry.get_tool_schemas()
        assert len(schemas) == 5  # 4 default + 1 test tool
        
        # Find our test tool schema
        test_schema = next(s for s in schemas if s["name"] == "test_note")
        assert test_schema["description"] == "Test note tool"
        assert "input_schema" in test_schema
        assert "handler" not in test_schema  # Should be filtered out
    
    def test_execute_tool_success(self, registry):
        """Test successful tool execution"""
        author_data = {
            "name": "John Doe",
            "email": "john@example.com"
        }
        
        note_data = {
            "title": "Test Note",
            "content": "This is a test note with sufficient content.",
            "author": author_data,
            "tags": ["test"]
        }
        
        result = registry.execute_tool("save_note", note_data)
        
        assert isinstance(result, SaveNoteResponse)
        assert result.success is True
        assert "saved successfully" in result.message
    
    def test_execute_tool_validation_error(self, registry):
        """Test tool execution with validation error"""
        invalid_note_data = {
            "title": "",  # Empty title should fail
            "content": "Hi",  # Too short
            "author": {
                "name": "John",
                "email": "invalid-email"  # Invalid email
            }
        }
        
        result = registry.execute_tool("save_note", invalid_note_data)
        
        assert isinstance(result, ValidationErrorResponse)
        assert result.success is False
        assert len(result.errors) > 0
        assert "title" in result.field_errors
        assert "content" in result.field_errors
    
    def test_execute_tool_not_found(self, registry):
        """Test executing non-existent tool"""
        with pytest.raises(ValueError, match="Tool 'nonexistent' not found"):
            registry.execute_tool("nonexistent", {})
    
    def test_save_note(self, registry):
        """Test save_note handler"""
        author = Author(name="John", email="john@example.com")
        note = Note(
            title="Test",
            content="Test content for the note",
            author=author
        )
        
        result = registry.save_note(note)
        
        assert result.success is True
        assert "saved successfully" in result.message
        assert result.note_id.startswith("note_")
        
        # Verify note was stored
        assert len(registry.storage["notes"]) == 1
        assert registry.storage["notes"][0] == note
    
    def test_save_task(self, registry):
        """Test save_task handler"""
        assignee = Author(name="Jane", email="jane@example.com")
        task = Task(
            title="Test Task",
            assignee=assignee
        )
        
        result = registry.save_task(task)
        
        assert result.success is True
        assert "saved successfully" in result.message
        assert result.note_id.startswith("task_")


class TestPydanticToolsManager:
    """Test PydanticToolsManager functionality"""
    
    @pytest.fixture
    def mock_client(self):
        """Mock Anthropic client"""
        with patch('pydantic_tools.Anthropic') as mock_client:
            # Mock response structure
            mock_response = Mock()
            mock_response.content = [Mock()]
            mock_response.content[0].text = "Test response"
            mock_response.stop_reason = "end_turn"
            
            mock_client.return_value.messages.create.return_value = mock_response
            yield mock_client
    
    @pytest.fixture
    def manager(self, mock_client):
        """Create a PydanticToolsManager instance"""
        return PydanticToolsManager(api_key="test_key")
    
    def test_init_with_api_key(self, mock_client):
        """Test initialization with API key"""
        manager = PydanticToolsManager(api_key="test_key")
        assert manager.api_key == "test_key"
        assert manager.model_name == "claude-3-sonnet-20240229"
    
    def test_process_tool_call_success(self, manager):
        """Test successful tool call processing"""
        note_data = {
            "title": "Test Note",
            "content": "This is test content for validation.",
            "author": {
                "name": "John Doe",
                "email": "john@example.com"
            }
        }
        
        result = manager.process_tool_call("save_note", note_data)
        
        assert "✅" in result
        assert "saved successfully" in result
    
    def test_process_tool_call_validation_error(self, manager):
        """Test tool call processing with validation error"""
        invalid_data = {
            "title": "",
            "content": "Hi",
            "author": {
                "name": "John",
                "email": "invalid"
            }
        }
        
        result = manager.process_tool_call("save_note", invalid_data)
        
        assert "Validation Error" in result
        assert "title:" in result
        assert "content:" in result
    
    def test_process_tool_call_exception(self, manager):
        """Test tool call processing with exception"""
        result = manager.process_tool_call("nonexistent_tool", {})
        
        assert "Error processing" in result
    
    def test_get_storage_summary(self, manager):
        """Test getting storage summary"""
        # Add some test data
        author_data = {
            "name": "John Doe",
            "email": "john@example.com"
        }
        note_data = {
            "title": "Test Note",
            "content": "Test content that is long enough to pass validation.",
            "author": author_data
        }
        
        manager.process_tool_call("save_note", note_data)
        
        summary = manager.get_storage_summary()
        
        assert "notes" in summary
        assert summary["notes"]["count"] == 1
        assert len(summary["notes"]["items"]) == 1
        assert summary["notes"]["items"][0] == "Test Note"
    
    def test_validate_model_data_success(self, manager):
        """Test successful model data validation"""
        author_data = {
            "name": "John Doe",
            "email": "john@example.com"
        }
        
        result = manager.validate_model_data(Author, author_data)
        
        assert isinstance(result, Author)
        assert result.name == "John Doe"
        assert result.email == "john@example.com"
    
    def test_validate_model_data_failure(self, manager):
        """Test failed model data validation"""
        invalid_author_data = {
            "name": "",
            "email": "invalid-email"
        }
        
        result = manager.validate_model_data(Author, invalid_author_data)
        
        assert isinstance(result, ValidationErrorResponse)
        assert result.success is False
        assert len(result.errors) > 0


class TestIntegration:
    """Integration tests"""
    
    def test_full_note_creation_flow(self):
        """Test complete note creation and validation flow"""
        registry = PydanticToolRegistry()
        
        # Valid note data
        note_data = {
            "title": "Project Planning Meeting Notes",
            "content": "Discussed Q4 roadmap, resource allocation, and timeline for new AI initiative. Key decisions made regarding team structure.",
            "author": {
                "name": "sarah johnson",  # Should be title-cased
                "email": "sarah.johnson@company.com",
                "department": "Engineering"
            },
            "category": "meeting",
            "priority": 4,
            "tags": ["  planning  ", "", "AI", "  Q4  "],  # Should be cleaned
            "is_public": False,
            "due_date": "2024-12-31"
        }
        
        result = registry.execute_tool("save_note", note_data)
        
        # Verify successful creation
        assert isinstance(result, SaveNoteResponse)
        assert result.success is True
        
        # Verify note was stored with proper validation
        stored_note = registry.storage["notes"][0]
        assert stored_note.title == "Project Planning Meeting Notes"
        assert stored_note.author.name == "Sarah Johnson"  # Title-cased
        assert stored_note.tags == ["planning", "ai", "q4"]  # Cleaned
        assert stored_note.category == NoteCategory.MEETING
        assert stored_note.priority == Priority.HIGH


if __name__ == "__main__":
    pytest.main([__file__])