#!/usr/bin/env python3
"""
Customer Service Agent Implementation for Claude
Based on the Anthropic Cookbook customer_service_agent.ipynb example

This module provides a production-ready customer service agent that uses
client-side tools to handle customer inquiries including looking up customer
information, retrieving order details, and processing order cancellations.
"""

import os
import json
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from enum import Enum
from datetime import datetime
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


class ServiceAction(Enum):
    """Types of customer service actions"""
    GET_CUSTOMER_INFO = "get_customer_info"
    GET_ORDER_DETAILS = "get_order_details"
    CANCEL_ORDER = "cancel_order"
    UPDATE_CUSTOMER_INFO = "update_customer_info"
    PROCESS_REFUND = "process_refund"


@dataclass
class Customer:
    """Customer data model"""
    customer_id: str
    name: str
    email: str
    phone: str
    tier: str = "standard"
    created_date: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "customer_id": self.customer_id,
            "name": self.name,
            "email": self.email,
            "phone": self.phone,
            "tier": self.tier,
            "created_date": self.created_date
        }


@dataclass
class Order:
    """Order data model"""
    order_id: str
    customer_id: str
    product: str
    quantity: int
    price: float
    status: str
    order_date: str = field(default_factory=lambda: datetime.now().isoformat())
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            "order_id": self.order_id,
            "customer_id": self.customer_id,
            "product": self.product,
            "quantity": self.quantity,
            "price": self.price,
            "status": self.status,
            "order_date": self.order_date
        }


class CustomerDatabase:
    """
    Simulated customer database for demonstration purposes.
    In production, this would connect to your actual database.
    """
    
    def __init__(self):
        # Sample customers
        self.customers = {
            "C001": Customer("C001", "John Doe", "john@example.com", "123-456-7890", "premium"),
            "C002": Customer("C002", "Jane Smith", "jane@example.com", "987-654-3210", "standard"),
            "C003": Customer("C003", "Alice Johnson", "alice@example.com", "555-123-4567", "gold"),
            "C004": Customer("C004", "Bob Wilson", "bob@example.com", "444-555-6666", "standard")
        }
        
        # Sample orders
        self.orders = {
            "O001": Order("O001", "C001", "Wireless Headphones", 1, 199.99, "Shipped"),
            "O002": Order("O002", "C001", "USB-C Cable", 2, 29.99, "Delivered"),
            "O003": Order("O003", "C002", "Bluetooth Speaker", 1, 89.99, "Processing"),
            "O004": Order("O004", "C003", "Laptop Stand", 1, 79.99, "Cancelled"),
            "O005": Order("O005", "C004", "Wireless Mouse", 1, 49.99, "Shipped")
        }
    
    def get_customer(self, customer_id: str) -> Optional[Customer]:
        """Get customer by ID"""
        return self.customers.get(customer_id)
    
    def get_order(self, order_id: str) -> Optional[Order]:
        """Get order by ID"""
        return self.orders.get(order_id)
    
    def get_orders_by_customer(self, customer_id: str) -> List[Order]:
        """Get all orders for a customer"""
        return [order for order in self.orders.values() if order.customer_id == customer_id]
    
    def cancel_order(self, order_id: str) -> bool:
        """Cancel an order"""
        order = self.orders.get(order_id)
        if order and order.status not in ["Delivered", "Cancelled"]:
            order.status = "Cancelled"
            return True
        return False
    
    def update_customer_info(self, customer_id: str, **kwargs) -> bool:
        """Update customer information"""
        customer = self.customers.get(customer_id)
        if customer:
            for key, value in kwargs.items():
                if hasattr(customer, key):
                    setattr(customer, key, value)
            return True
        return False


@dataclass
class ServiceResult:
    """Result of a customer service operation"""
    success: bool
    data: Optional[Dict[str, Any]] = None
    message: str = ""
    error: Optional[str] = None
    timestamp: str = field(default_factory=lambda: datetime.now().isoformat())


class CustomerServiceAgent:
    """
    Main customer service agent class that integrates with Claude
    """
    
    def __init__(self, api_key: Optional[str] = None, model_name: str = "claude-3-sonnet-20240229"):
        """
        Initialize the customer service agent
        
        Args:
            api_key: Anthropic API key (uses env var if not provided)
            model_name: Claude model to use
        """
        self.api_key = api_key or os.getenv("ANTHROPIC_API_KEY")
        if not self.api_key:
            raise ValueError("Anthropic API key not provided")
        
        self.client = Anthropic(api_key=self.api_key)
        self.model_name = model_name
        self.database = CustomerDatabase()
        self.conversation_history = []
        
        # Define the tools available to the agent
        self.tools = [
            {
                "name": "get_customer_info",
                "description": "Retrieves customer information based on their customer ID. Returns the customer's name, email, phone number, tier, and account creation date.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "customer_id": {
                            "type": "string",
                            "description": "The unique identifier for the customer (e.g., C001, C002)."
                        }
                    },
                    "required": ["customer_id"]
                }
            },
            {
                "name": "get_order_details",
                "description": "Retrieves the details of a specific order based on the order ID. Returns the order ID, customer ID, product name, quantity, price, status, and order date.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The unique identifier for the order (e.g., O001, O002)."
                        }
                    },
                    "required": ["order_id"]
                }
            },
            {
                "name": "cancel_order",
                "description": "Cancels an order based on the provided order ID. Returns a confirmation message if the cancellation is successful. Orders that are already delivered or cancelled cannot be cancelled.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "order_id": {
                            "type": "string",
                            "description": "The unique identifier for the order to be cancelled."
                        }
                    },
                    "required": ["order_id"]
                }
            },
            {
                "name": "get_customer_orders",
                "description": "Retrieves all orders for a specific customer. Useful for getting a complete order history.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "customer_id": {
                            "type": "string",
                            "description": "The unique identifier for the customer."
                        }
                    },
                    "required": ["customer_id"]
                }
            },
            {
                "name": "update_customer_info",
                "description": "Updates customer information such as email or phone number.",
                "input_schema": {
                    "type": "object",
                    "properties": {
                        "customer_id": {
                            "type": "string",
                            "description": "The unique identifier for the customer."
                        },
                        "email": {
                            "type": "string",
                            "description": "New email address (optional)."
                        },
                        "phone": {
                            "type": "string",
                            "description": "New phone number (optional)."
                        }
                    },
                    "required": ["customer_id"]
                }
            }
        ]
    
    def process_tool_call(self, tool_name: str, tool_input: Dict[str, Any]) -> ServiceResult:
        """
        Process a tool call from Claude
        
        Args:
            tool_name: Name of the tool to call
            tool_input: Input parameters for the tool
            
        Returns:
            ServiceResult with the operation result
        """
        try:
            if tool_name == "get_customer_info":
                customer_id = tool_input.get("customer_id")
                customer = self.database.get_customer(customer_id)
                
                if customer:
                    return ServiceResult(
                        success=True,
                        data=customer.to_dict(),
                        message=f"Customer information retrieved for {customer_id}"
                    )
                else:
                    return ServiceResult(
                        success=False,
                        error=f"Customer {customer_id} not found",
                        message="Customer not found in our system"
                    )
            
            elif tool_name == "get_order_details":
                order_id = tool_input.get("order_id")
                order = self.database.get_order(order_id)
                
                if order:
                    return ServiceResult(
                        success=True,
                        data=order.to_dict(),
                        message=f"Order details retrieved for {order_id}"
                    )
                else:
                    return ServiceResult(
                        success=False,
                        error=f"Order {order_id} not found",
                        message="Order not found in our system"
                    )
            
            elif tool_name == "cancel_order":
                order_id = tool_input.get("order_id")
                order = self.database.get_order(order_id)
                
                if not order:
                    return ServiceResult(
                        success=False,
                        error=f"Order {order_id} not found",
                        message="Cannot cancel order - order not found"
                    )
                
                if order.status in ["Delivered", "Cancelled"]:
                    return ServiceResult(
                        success=False,
                        error=f"Order {order_id} cannot be cancelled (status: {order.status})",
                        message=f"Cannot cancel order - current status is {order.status}"
                    )
                
                success = self.database.cancel_order(order_id)
                if success:
                    return ServiceResult(
                        success=True,
                        data={"order_id": order_id, "status": "Cancelled"},
                        message=f"Order {order_id} has been successfully cancelled"
                    )
                else:
                    return ServiceResult(
                        success=False,
                        error=f"Failed to cancel order {order_id}",
                        message="Failed to cancel order due to system error"
                    )
            
            elif tool_name == "get_customer_orders":
                customer_id = tool_input.get("customer_id")
                orders = self.database.get_orders_by_customer(customer_id)
                
                if orders:
                    return ServiceResult(
                        success=True,
                        data={
                            "customer_id": customer_id,
                            "orders": [order.to_dict() for order in orders],
                            "total_orders": len(orders)
                        },
                        message=f"Retrieved {len(orders)} orders for customer {customer_id}"
                    )
                else:
                    return ServiceResult(
                        success=True,
                        data={"customer_id": customer_id, "orders": [], "total_orders": 0},
                        message=f"No orders found for customer {customer_id}"
                    )
            
            elif tool_name == "update_customer_info":
                customer_id = tool_input.get("customer_id")
                update_data = {k: v for k, v in tool_input.items() if k != "customer_id" and v}
                
                if not update_data:
                    return ServiceResult(
                        success=False,
                        error="No update data provided",
                        message="Please provide at least one field to update"
                    )
                
                success = self.database.update_customer_info(customer_id, **update_data)
                if success:
                    updated_customer = self.database.get_customer(customer_id)
                    return ServiceResult(
                        success=True,
                        data=updated_customer.to_dict() if updated_customer else None,
                        message=f"Customer {customer_id} information updated successfully"
                    )
                else:
                    return ServiceResult(
                        success=False,
                        error=f"Customer {customer_id} not found",
                        message="Cannot update customer - customer not found"
                    )
            
            else:
                return ServiceResult(
                    success=False,
                    error=f"Unknown tool '{tool_name}'",
                    message="The requested operation is not supported"
                )
                
        except Exception as e:
            logger.error(f"Error processing tool call {tool_name}: {str(e)}")
            return ServiceResult(
                success=False,
                error=str(e),
                message="An unexpected error occurred while processing your request"
            )
    
    def handle_customer_inquiry(self, customer_message: str, verbose: bool = True) -> str:
        """
        Handle a customer inquiry using Claude with tool capabilities
        
        Args:
            customer_message: The customer's message/inquiry
            verbose: Whether to print detailed output
            
        Returns:
            Claude's response to the customer
        """
        if verbose:
            print(f"\n{'='*70}")
            print(f"Customer: {customer_message}")
            print('='*70)
        
        # Add to conversation history
        self.conversation_history.append({"role": "user", "content": customer_message})
        
        try:
            # Send message to Claude with customer service context
            system_prompt = """You are a helpful customer service agent. You have access to tools that allow you to:
            - Look up customer information by customer ID
            - Retrieve order details by order ID
            - Cancel orders when appropriate
            - View customer order history
            - Update customer contact information
            
            Always be polite, professional, and helpful. When customers provide IDs, use the appropriate tools to assist them.
            If you need a customer ID or order ID to help them, politely ask for it.
            Provide clear, concise responses and explain what actions you're taking."""
            
            response = self.client.messages.create(
                model=self.model_name,
                max_tokens=4096,
                system=system_prompt,
                messages=self.conversation_history,
                tools=self.tools,
            )
            
            if verbose:
                print(f"\nClaude's Initial Response:")
                print(f"Stop Reason: {response.stop_reason}")
            
            # Process tool calls if any
            current_messages = self.conversation_history.copy()
            current_messages.append({"role": "assistant", "content": response.content})
            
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
                    
                    # Process the tool call
                    tool_result = self.process_tool_call(tool_name, tool_input)
                    
                    if verbose:
                        print(f"  Success: {tool_result.success}")
                        print(f"  Message: {tool_result.message}")
                        if tool_result.data:
                            print(f"  Data: {json.dumps(tool_result.data, indent=2)}")
                        if tool_result.error:
                            print(f"  Error: {tool_result.error}")
                    
                    # Send tool result back to Claude
                    tool_result_content = json.dumps({
                        "success": tool_result.success,
                        "data": tool_result.data,
                        "message": tool_result.message,
                        "error": tool_result.error
                    })
                    
                    current_messages.append({
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": tool_use.id,
                                "content": tool_result_content,
                            }
                        ],
                    })
                    
                    response = self.client.messages.create(
                        model=self.model_name,
                        max_tokens=4096,
                        system=system_prompt,
                        messages=current_messages,
                        tools=self.tools,
                    )
                    
                    if response.stop_reason == "tool_use":
                        current_messages.append({"role": "assistant", "content": response.content})
                else:
                    break
            
            # Extract final text response
            final_response = next(
                (block.text for block in response.content if hasattr(block, "text")),
                "I apologize, but I'm having trouble generating a response. Please try again."
            )
            
            # Update conversation history
            self.conversation_history = current_messages
            
            if verbose:
                print(f"\nClaude's Final Response:")
                print(final_response)
                print('='*70)
            
            return final_response
            
        except Exception as e:
            error_msg = f"I apologize, but I encountered an error while processing your request: {str(e)}"
            logger.error(f"Error during customer inquiry: {str(e)}")
            if verbose:
                print(f"\nError: {error_msg}")
            return error_msg
    
    def reset_conversation(self):
        """Reset the conversation history"""
        self.conversation_history = []
        logger.info("Conversation history reset")
    
    def get_conversation_history(self) -> List[Dict[str, Any]]:
        """Get the current conversation history"""
        return self.conversation_history.copy()
    
    def add_customer(self, customer: Customer):
        """Add a new customer to the database"""
        self.database.customers[customer.customer_id] = customer
        logger.info(f"Added customer {customer.customer_id}")
    
    def add_order(self, order: Order):
        """Add a new order to the database"""
        self.database.orders[order.order_id] = order
        logger.info(f"Added order {order.order_id}")


def main():
    """
    Main function demonstrating the customer service agent
    """
    # Initialize the customer service agent
    agent = CustomerServiceAgent()
    
    print("\n" + "="*70)
    print("Customer Service Agent Demo")
    print("="*70)
    
    # Example customer inquiries
    examples = [
        "Hi, I'm customer C001 and I'd like to know my account information.",
        "What's the status of my order O003?",
        "I need to cancel order O001, can you help me with that?",
        "Can you show me all my orders? I'm customer C002.",
        "I'd like to update my email address. My customer ID is C003 and my new email is alice.new@example.com"
    ]
    
    for example in examples:
        response = agent.handle_customer_inquiry(example)
        print("\n" + "-"*50)
    
    # Show conversation history
    print(f"\n{'='*70}")
    print("Conversation Summary")
    print('='*70)
    print(f"Total interactions: {len(agent.conversation_history)}")
    
    # Reset for interactive mode (optional)
    agent.reset_conversation()
    print("\nConversation history reset. Ready for new interactions.")


if __name__ == "__main__":
    main()