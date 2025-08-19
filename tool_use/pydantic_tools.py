#!/usr/bin/env python3
"""
Pydantic Tools Implementation for Claude
Based on the Anthropic Cookbook tool_use_with_pydantic.ipynb example

This module provides production-ready Pydantic-based tool integration that enables
type validation, data models, and structured responses when using Claude's tool use feature.
"""

import os
import json
import logging
from typing import Dict, Any, Optional, List, Type, Union
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime, date
from pydantic import BaseModel, EmailStr, Field, ValidationError, validator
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


class Priority(Enum):
    """Priority levels for notes and tasks"""
    LOW = 1
    MEDIUM = 3
    HIGH = 4
    URGENT = 5


class NoteCategory(Enum):
    """Categories for notes"""
    GENERAL = "general"
    WORK = "work"
    PERSONAL = "personal"
    MEETING = "meeting"
    TODO = "todo"
    IDEA = "idea"


# Pydantic Models for Data Validation

class Author(BaseModel):
    """Author information with validation"""
    name: str = Field(..., min_length=1, max_length=100, description="Author's full name")
    email: EmailStr = Field(..., description="Author's email address")
    department: Optional[str] = Field(None, max_length=50, description="Author's department")
    
    @validator('name')
    def validate_name(cls, v):
        if not v.strip():
            raise ValueError('Name cannot be empty or whitespace')
        return v.strip().title()
    
    model_config = {
        "json_schema_extra": {
            "example": {
                "name": "John Doe",
                "email": "john.doe@company.com",
                "department": "Engineering"
            }
        }
    }


class Note(BaseModel):
    """Note with comprehensive validation"""
    title: str = Field(..., min_length=1, max_length=200, description="Note title")
    content: str = Field(..., min_length=1, description="Note content")
    author: Author = Field(..., description="Note author information")
    category: NoteCategory = Field(NoteCategory.GENERAL, description="Note category")
    priority: Priority = Field(Priority.MEDIUM, description="Priority level (1-5)")
    tags: Optional[List[str]] = Field(default_factory=list, description="Note tags")
    is_public: bool = Field(False, description="Whether the note is publicly accessible")
    due_date: Optional[date] = Field(None, description="Due date for the note")
    created_at: datetime = Field(default_factory=datetime.now, description="Creation timestamp")
    
    @validator('tags')
    def validate_tags(cls, v):
        if v is None:
            return []
        return [tag.strip().lower() for tag in v if tag.strip()]
    
    @validator('content')
    def validate_content(cls, v):
        if len(v.strip()) < 5:
            raise ValueError('Content must be at least 5 characters long')
        return v.strip()
    
    @validator('due_date')
    def validate_due_date(cls, v):
        if v and v < date.today():
            raise ValueError('Due date cannot be in the past')
        return v
    
    model_config = {
        "use_enum_values": True,
        "json_schema_extra": {
            "example": {
                "title": "Project Meeting Notes",
                "content": "Discussed project timeline and milestones",
                "author": {
                    "name": "Jane Smith",
                    "email": "jane.smith@company.com",
                    "department": "Product"
                },
                "category": "meeting",
                "priority": 3,
                "tags": ["project", "planning"],
                "is_public": False,
                "due_date": "2024-12-31"
            }
        }
    }


class Task(BaseModel):
    """Task model with validation"""
    title: str = Field(..., min_length=1, max_length=200)
    description: Optional[str] = Field(None, max_length=1000)
    assignee: Author
    priority: Priority = Priority.MEDIUM
    status: str = Field("pending", pattern="^(pending|in_progress|completed|cancelled)$")
    estimated_hours: Optional[float] = Field(None, gt=0, le=40)
    due_date: Optional[date] = None
    
    @validator('due_date')
    def validate_due_date(cls, v):
        if v and v < date.today():
            raise ValueError('Due date cannot be in the past')
        return v


class ContactInfo(BaseModel):
    """Contact information with validation"""
    name: str = Field(..., min_length=1, max_length=100)
    email: Optional[EmailStr] = None
    phone: Optional[str] = Field(None, pattern=r'^\+?[\d\s\-\(\)]+$')
    company: Optional[str] = Field(None, max_length=100)
    position: Optional[str] = Field(None, max_length=100)
    
    @validator('phone')
    def validate_phone(cls, v):
        if v:
            # Remove all non-digit characters for length check
            digits_only = ''.join(c for c in v if c.isdigit())
            if len(digits_only) < 10:
                raise ValueError('Phone number must have at least 10 digits')
        return v


class MeetingInfo(BaseModel):
    """Meeting information with validation"""
    title: str = Field(..., min_length=1, max_length=200)
    date: date
    time: str = Field(..., pattern=r'^([01]?[0-9]|2[0-3]):[0-5][0-9]$')
    location: str = Field(..., min_length=1, max_length=200)
    attendees: List[str] = Field(..., min_items=1)
    agenda_items: List[str] = Field(default_factory=list)
    duration_minutes: int = Field(60, gt=0, le=480)  # Max 8 hours
    
    @validator('date')
    def validate_date(cls, v):
        if v < date.today():
            raise ValueError('Meeting date cannot be in the past')
        return v
    
    @validator('attendees')
    def validate_attendees(cls, v):
        if not v:
            raise ValueError('Meeting must have at least one attendee')
        return [name.strip() for name in v if name.strip()]


# Response Models

class SaveNoteResponse(BaseModel):
    """Response for note saving operations"""
    success: bool
    message: str
    note_id: Optional[str] = None
    created_at: datetime = Field(default_factory=datetime.now)
    validation_errors: Optional[List[str]] = None


class ValidationErrorResponse(BaseModel):
    """Response for validation errors"""
    success: bool = False
    message: str = "Validation failed"
    errors: List[str]
    field_errors: Dict[str, List[str]] = Field(default_factory=dict)


# Tool Registry with Pydantic Integration

class PydanticToolRegistry:
    """Registry for Pydantic-validated tools"""
    
    def __init__(self):
        self.tools: Dict[str, Dict[str, Any]] = {}
        self.storage: Dict[str, List[BaseModel]] = {
            "notes": [],
            "tasks": [],
            "contacts": [],
            "meetings": []
        }
    
    def register_tool(self, name: str, description: str, input_model: Type[BaseModel], 
                     handler_func: callable):
        """Register a tool with Pydantic model validation"""
        
        # Generate JSON schema from Pydantic model
        schema = input_model.schema()
        
        tool_schema = {
            "name": name,
            "description": description,
            "input_schema": {
                "type": "object",
                "properties": schema["properties"],
                "required": schema.get("required", [])
            },
            "handler": handler_func,
            "input_model": input_model
        }
        
        self.tools[name] = tool_schema
        logger.info(f"Registered Pydantic tool: {name}")
    
    def get_tool_schemas(self) -> List[Dict[str, Any]]:
        """Get all tool schemas for Claude integration"""
        return [{k: v for k, v in tool.items() if k not in ["handler", "input_model"]} 
                for tool in self.tools.values()]
    
    def execute_tool(self, tool_name: str, tool_input: Dict[str, Any]) -> BaseModel:
        """Execute a tool with Pydantic validation"""
        if tool_name not in self.tools:
            raise ValueError(f"Tool '{tool_name}' not found")
        
        tool_config = self.tools[tool_name]
        input_model = tool_config["input_model"]
        handler = tool_config["handler"]
        
        try:
            # Validate input using Pydantic model
            validated_input = input_model(**tool_input)
            
            # Execute the tool handler
            result = handler(validated_input)
            return result
            
        except ValidationError as e:
            # Return validation errors in a structured format
            errors = []
            field_errors = {}
            
            for error in e.errors():
                field_path = " -> ".join(str(p) for p in error["loc"])
                error_msg = f"{field_path}: {error['msg']}"
                errors.append(error_msg)
                
                field = str(error["loc"][0]) if error["loc"] else "unknown"
                if field not in field_errors:
                    field_errors[field] = []
                field_errors[field].append(error["msg"])
            
            return ValidationErrorResponse(
                errors=errors,
                field_errors=field_errors
            )
    
    def save_note(self, note: Note) -> SaveNoteResponse:
        """Save a note to storage"""
        note_id = f"note_{len(self.storage['notes']) + 1:04d}"
        self.storage["notes"].append(note)
        
        return SaveNoteResponse(
            success=True,
            message=f"Note '{note.title}' saved successfully",
            note_id=note_id
        )
    
    def save_task(self, task: Task) -> SaveNoteResponse:
        """Save a task to storage"""
        task_id = f"task_{len(self.storage['tasks']) + 1:04d}"
        self.storage["tasks"].append(task)
        
        return SaveNoteResponse(
            success=True,
            message=f"Task '{task.title}' saved successfully",
            note_id=task_id
        )
    
    def save_contact(self, contact: ContactInfo) -> SaveNoteResponse:
        """Save a contact to storage"""
        contact_id = f"contact_{len(self.storage['contacts']) + 1:04d}"
        self.storage["contacts"].append(contact)
        
        return SaveNoteResponse(
            success=True,
            message=f"Contact '{contact.name}' saved successfully",
            note_id=contact_id
        )
    
    def save_meeting(self, meeting: MeetingInfo) -> SaveNoteResponse:
        """Save a meeting to storage"""
        meeting_id = f"meeting_{len(self.storage['meetings']) + 1:04d}"
        self.storage["meetings"].append(meeting)
        
        return SaveNoteResponse(
            success=True,
            message=f"Meeting '{meeting.title}' scheduled successfully",
            note_id=meeting_id
        )


class PydanticToolsManager:
    """
    Main manager for Pydantic-integrated Claude tools
    """
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "claude-3-sonnet-20240229"):
        """
        Initialize the Pydantic tools manager
        
        Args:
            api_key: Anthropic API key (uses env var if not provided)
            model_name: Claude model to use
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key not provided")
        
        self.client = Anthropic(api_key=self.api_key)
        self.model_name = model_name
        self.registry = PydanticToolRegistry()
        
        # Register default tools
        self._register_default_tools()
    
    def _register_default_tools(self):
        """Register the default Pydantic tools"""
        
        self.registry.register_tool(
            name="save_note",
            description="Save a note with author information, content, and metadata. All fields are validated for correctness.",
            input_model=Note,
            handler_func=self.registry.save_note
        )
        
        self.registry.register_tool(
            name="save_task",
            description="Save a task with assignee, priority, and deadline information.",
            input_model=Task,
            handler_func=self.registry.save_task
        )
        
        self.registry.register_tool(
            name="save_contact",
            description="Save contact information with name, email, phone, and company details.",
            input_model=ContactInfo,
            handler_func=self.registry.save_contact
        )
        
        self.registry.register_tool(
            name="schedule_meeting",
            description="Schedule a meeting with date, time, location, attendees, and agenda.",
            input_model=MeetingInfo,
            handler_func=self.registry.save_meeting
        )
    
    def process_tool_call(self, tool_name: str, tool_input: Dict[str, Any]) -> str:
        """
        Process a tool call with Pydantic validation
        
        Args:
            tool_name: Name of the tool to call
            tool_input: Input parameters for the tool
            
        Returns:
            Formatted response string
        """
        try:
            result = self.registry.execute_tool(tool_name, tool_input)
            
            if isinstance(result, ValidationErrorResponse):
                # Format validation errors for Claude
                error_details = []
                for field, field_errors in result.field_errors.items():
                    error_details.append(f"- {field}: {', '.join(field_errors)}")
                
                return f"Validation Error: Unable to process request due to the following issues:\n" + "\n".join(error_details)
            
            elif isinstance(result, SaveNoteResponse):
                if result.success:
                    return f"✅ {result.message} (ID: {result.note_id})"
                else:
                    return f"❌ Failed to save: {result.message}"
            
            else:
                # Handle other response types
                return str(result)
                
        except Exception as e:
            logger.error(f"Error processing tool call {tool_name}: {str(e)}")
            return f"Error processing {tool_name}: {str(e)}"
    
    def chat_with_validation(self, user_message: str, verbose: bool = True) -> str:
        """
        Chat with Claude using Pydantic-validated tools
        
        Args:
            user_message: User's message/question
            verbose: Whether to print detailed output
            
        Returns:
            Claude's final response
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"User: {user_message}")
            print('='*70)
        
        try:
            system_prompt = """You are a helpful assistant that can save various types of information including notes, tasks, contacts, and meetings.

When users provide information to save:
1. Extract all relevant details carefully
2. Use the appropriate tool based on what they're asking for
3. Ensure all required fields are provided
4. If validation fails, explain what needs to be corrected

Available tools:
- save_note: For saving notes with author, content, priority, tags, etc.
- save_task: For saving tasks with assignee, deadlines, and priorities
- save_contact: For saving contact information
- schedule_meeting: For scheduling meetings with all details

Always be helpful and guide users to provide complete information when needed."""

            # Send initial message to Claude
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=4096,
                system=system_prompt,
                messages=[{"role": "user", "content": user_message}],
                tools=self.registry.get_tool_schemas(),
            )
            
            if verbose:
                print(f"\nClaude's Initial Response:")
                print(f"Stop Reason: {response.stop_reason}")
            
            # Process tool calls if any
            messages = [{"role": "user", "content": user_message}]
            messages.append({"role": "assistant", "content": response.content})
            
            while response.stop_reason == "tool_use":
                # Find the tool use block
                tool_use = next(
                    (block for block in response.content if block.type == "tool_use"),
                    None
                )
                
                if tool_use:
                    tool_name = tool_use.name
                    tool_input = tool_use.input
                    
                    if verbose:
                        print(f"\nTool Request:")
                        print(f"  Tool: {tool_name}")
                        print(f"  Input: {json.dumps(tool_input, indent=2)}")
                    
                    # Process the tool call with validation
                    tool_result = self.process_tool_call(tool_name, tool_input)
                    
                    if verbose:
                        print(f"  Result: {tool_result}")
                    
                    # Send tool result back to Claude
                    messages.append({
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use.id,
                                "content": tool_result,
                            }
                        ],
                    })
                    
                    response = self.client.messages.create(
                        model=self.model_name,
                        max_tokens=4096,
                        system=system_prompt,
                        messages=messages,
                        tools=self.registry.get_tool_schemas(),
                    )
                    
                    if response.stop_reason == "tool_use":
                        messages.append({"role": "assistant", "content": response.content})
                else:
                    break
            
            # Extract final text response
            final_response = next(
                (block.text for block in response.content if hasattr(block, "text")),
                "No response generated"
            )
            
            if verbose:
                print(f"\nClaude's Final Response:")
                print(final_response)
                print('='*70)
            
            return final_response
            
        except Exception as e:
            error_msg = f"Error during chat: {str(e)}"
            logger.error(error_msg)
            if verbose:
                print(f"\nError: {error_msg}")
            return error_msg
    
    def get_storage_summary(self) -> Dict[str, Any]:
        """Get a summary of stored items"""
        summary = {}
        for storage_type, items in self.registry.storage.items():
            summary[storage_type] = {
                "count": len(items),
                "items": []
            }
            
            for item in items[-5:]:  # Show last 5 items
                if hasattr(item, 'title'):
                    summary[storage_type]["items"].append(item.title)
                elif hasattr(item, 'name'):
                    summary[storage_type]["items"].append(item.name)
                else:
                    summary[storage_type]["items"].append(str(item)[:50])
        
        return summary
    
    def validate_model_data(self, model_class: Type[BaseModel], data: Dict[str, Any]) -> Union[BaseModel, ValidationErrorResponse]:
        """
        Validate data against a Pydantic model
        
        Args:
            model_class: Pydantic model class
            data: Data to validate
            
        Returns:
            Validated model instance or validation error response
        """
        try:
            return model_class(**data)
        except ValidationError as e:
            errors = []
            field_errors = {}
            
            for error in e.errors():
                field_path = " -> ".join(str(p) for p in error["loc"])
                error_msg = f"{field_path}: {error['msg']}"
                errors.append(error_msg)
                
                field = str(error["loc"][0]) if error["loc"] else "unknown"
                if field not in field_errors:
                    field_errors[field] = []
                field_errors[field].append(error["msg"])
            
            return ValidationErrorResponse(
                errors=errors,
                field_errors=field_errors
            )


def main():
    """
    Main function demonstrating Pydantic tools capabilities
    """
    # Initialize the Pydantic tools manager
    manager = PydanticToolsManager()
    
    print("\n" + "="*70)
    print("Pydantic Tools Demo")
    print("="*70)
    
    # Example interactions with different validation scenarios
    examples = [
        # Valid note
        """Save a note with these details:
        Title: Project Planning Meeting
        Content: Discussed Q4 roadmap and resource allocation for the new AI initiative.
        Author: Sarah Johnson (sarah.johnson@company.com) from Engineering
        Category: meeting
        Priority: 4
        Tags: planning, AI, Q4
        Is public: false""",
        
        # Valid task
        """Create a task:
        Title: Implement user authentication
        Description: Add OAuth2 integration for user login system
        Assignee: Mike Chen (mike.chen@company.com) from Backend team
        Priority: high
        Status: pending
        Estimated hours: 12
        Due date: 2024-12-15""",
        
        # Invalid contact (missing required fields)
        """Save this contact:
        Name: John
        Company: Tech Corp""",
        
        # Valid meeting
        """Schedule a meeting:
        Title: Sprint Planning
        Date: 2024-12-20
        Time: 14:30
        Location: Conference Room A
        Attendees: Alice Smith, Bob Jones, Carol Davis
        Duration: 90 minutes
        Agenda: Sprint goals, Task assignments, Timeline review""",
    ]
    
    for i, example in enumerate(examples, 1):
        print(f"\n{'='*20} Example {i} {'='*20}")
        response = manager.chat_with_validation(example)
        print("\n" + "-"*50)
    
    # Show storage summary
    print(f"\n{'='*70}")
    print("Storage Summary")
    print('='*70)
    summary = manager.get_storage_summary()
    print(json.dumps(summary, indent=2, default=str))
    
    # Demonstrate direct validation
    print(f"\n{'='*70}")
    print("Direct Validation Example")
    print('='*70)
    
    # Test valid data
    valid_note_data = {
        "title": "Test Note",
        "content": "This is a test note with sufficient content.",
        "author": {
            "name": "Test User",
            "email": "test@example.com",
            "department": "QA"
        },
        "priority": 3,
        "tags": ["test", "validation"]
    }
    
    result = manager.validate_model_data(Note, valid_note_data)
    if isinstance(result, Note):
        print("✅ Valid note data:")
        print(f"  Title: {result.title}")
        print(f"  Author: {result.author.name}")
        print(f"  Priority: {result.priority}")
    else:
        print("❌ Validation failed:")
        for error in result.errors:
            print(f"  - {error}")
    
    # Test invalid data
    invalid_note_data = {
        "title": "",  # Too short
        "content": "Hi",  # Too short
        "author": {
            "name": "",  # Empty
            "email": "invalid-email"  # Invalid format
        },
        "priority": 10,  # Invalid enum value
        "due_date": "2020-01-01"  # Past date
    }
    
    result = manager.validate_model_data(Note, invalid_note_data)
    if isinstance(result, ValidationErrorResponse):
        print("\n❌ Invalid note data - Validation errors:")
        for error in result.errors:
            print(f"  - {error}")


if __name__ == "__main__":
    main()