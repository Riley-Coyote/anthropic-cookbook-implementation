#!/usr/bin/env python3
"""
Test Customer Service Agent Implementation
"""

import pytest
import os
import tempfile
from unittest.mock import Mock, patch, MagicMock
from customer_service_agent import (
    CustomerServiceAgent, Customer, Order, CustomerDatabase, ServiceResult
)


class TestCustomerDatabase:
    """Test CustomerDatabase functionality"""
    
    def test_get_customer_existing(self):
        db = CustomerDatabase()
        customer = db.get_customer("C001")
        assert customer is not None
        assert customer.name == "John Doe"
        assert customer.email == "john@example.com"
    
    def test_get_customer_nonexistent(self):
        db = CustomerDatabase()
        customer = db.get_customer("C999")
        assert customer is None
    
    def test_get_order_existing(self):
        db = CustomerDatabase()
        order = db.get_order("O001")
        assert order is not None
        assert order.product == "Wireless Headphones"
        assert order.customer_id == "C001"
    
    def test_get_order_nonexistent(self):
        db = CustomerDatabase()
        order = db.get_order("O999")
        assert order is None
    
    def test_get_orders_by_customer(self):
        db = CustomerDatabase()
        orders = db.get_orders_by_customer("C001")
        assert len(orders) == 2
        assert all(order.customer_id == "C001" for order in orders)
    
    def test_cancel_order_success(self):
        db = CustomerDatabase()
        # First verify order exists and is cancellable
        order = db.get_order("O003")  # Processing status
        assert order.status == "Processing"
        
        # Cancel the order
        result = db.cancel_order("O003")
        assert result is True
        
        # Verify order is cancelled
        order_after = db.get_order("O003")
        assert order_after.status == "Cancelled"
    
    def test_cancel_order_delivered(self):
        db = CustomerDatabase()
        # Try to cancel delivered order
        result = db.cancel_order("O002")  # Delivered status
        assert result is False
        
        # Verify order is still delivered
        order = db.get_order("O002")
        assert order.status == "Delivered"
    
    def test_cancel_order_nonexistent(self):
        db = CustomerDatabase()
        result = db.cancel_order("O999")
        assert result is False
    
    def test_update_customer_info(self):
        db = CustomerDatabase()
        result = db.update_customer_info("C001", email="new_email@example.com")
        assert result is True
        
        customer = db.get_customer("C001")
        assert customer.email == "new_email@example.com"
    
    def test_update_customer_info_nonexistent(self):
        db = CustomerDatabase()
        result = db.update_customer_info("C999", email="test@example.com")
        assert result is False


class TestCustomerServiceAgent:
    """Test CustomerServiceAgent functionality"""
    
    @pytest.fixture
    def mock_anthropic_client(self):
        """Mock Anthropic client for testing"""
        with patch('customer_service_agent.Anthropic') as mock_client:
            # Mock response structure
            mock_response = Mock()
            mock_response.content = [Mock()]
            mock_response.content[0].text = "Test response"
            mock_response.stop_reason = "end_turn"
            
            mock_client.return_value.messages.create.return_value = mock_response
            yield mock_client
    
    def test_init_with_api_key(self, mock_anthropic_client):
        """Test initialization with API key"""
        agent = CustomerServiceAgent(api_key="test_key")
        assert agent.api_key == "test_key"
        assert agent.model_name == "claude-3-sonnet-20240229"
    
    def test_init_without_api_key(self):
        """Test initialization without API key raises error"""
        with patch.dict(os.environ, {}, clear=True):
            with pytest.raises(ValueError, match="Anthropic API key not provided"):
                CustomerServiceAgent()
    
    def test_process_tool_call_get_customer_info_success(self, mock_anthropic_client):
        """Test successful customer info retrieval"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        result = agent.process_tool_call("get_customer_info", {"customer_id": "C001"})
        
        assert result.success is True
        assert result.data["name"] == "John Doe"
        assert result.data["email"] == "john@example.com"
    
    def test_process_tool_call_get_customer_info_not_found(self, mock_anthropic_client):
        """Test customer info retrieval for non-existent customer"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        result = agent.process_tool_call("get_customer_info", {"customer_id": "C999"})
        
        assert result.success is False
        assert "not found" in result.error
    
    def test_process_tool_call_get_order_details_success(self, mock_anthropic_client):
        """Test successful order details retrieval"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        result = agent.process_tool_call("get_order_details", {"order_id": "O001"})
        
        assert result.success is True
        assert result.data["product"] == "Wireless Headphones"
        assert result.data["customer_id"] == "C001"
    
    def test_process_tool_call_cancel_order_success(self, mock_anthropic_client):
        """Test successful order cancellation"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        result = agent.process_tool_call("cancel_order", {"order_id": "O003"})
        
        assert result.success is True
        assert "cancelled" in result.message.lower()
    
    def test_process_tool_call_cancel_order_delivered(self, mock_anthropic_client):
        """Test cancellation of delivered order fails"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        result = agent.process_tool_call("cancel_order", {"order_id": "O002"})
        
        assert result.success is False
        assert "cannot be cancelled" in result.message.lower()
    
    def test_process_tool_call_get_customer_orders(self, mock_anthropic_client):
        """Test getting customer orders"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        result = agent.process_tool_call("get_customer_orders", {"customer_id": "C001"})
        
        assert result.success is True
        assert result.data["total_orders"] == 2
        assert len(result.data["orders"]) == 2
    
    def test_process_tool_call_update_customer_info(self, mock_anthropic_client):
        """Test updating customer information"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        result = agent.process_tool_call("update_customer_info", {
            "customer_id": "C001",
            "email": "new@example.com"
        })
        
        assert result.success is True
        assert "updated successfully" in result.message.lower()
    
    def test_process_tool_call_unknown_tool(self, mock_anthropic_client):
        """Test handling unknown tool"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        result = agent.process_tool_call("unknown_tool", {})
        
        assert result.success is False
        assert "unknown tool" in result.error.lower()
    
    def test_add_customer(self, mock_anthropic_client):
        """Test adding new customer"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        new_customer = Customer("C999", "Test User", "test@example.com", "123-456-7890")
        agent.add_customer(new_customer)
        
        # Verify customer was added
        customer = agent.database.get_customer("C999")
        assert customer is not None
        assert customer.name == "Test User"
    
    def test_add_order(self, mock_anthropic_client):
        """Test adding new order"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        new_order = Order("O999", "C001", "Test Product", 1, 99.99, "Pending")
        agent.add_order(new_order)
        
        # Verify order was added
        order = agent.database.get_order("O999")
        assert order is not None
        assert order.product == "Test Product"
    
    def test_reset_conversation(self, mock_anthropic_client):
        """Test conversation history reset"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        # Add some conversation history
        agent.conversation_history.append({"role": "user", "content": "test"})
        assert len(agent.conversation_history) == 1
        
        # Reset and verify
        agent.reset_conversation()
        assert len(agent.conversation_history) == 0
    
    def test_get_conversation_history(self, mock_anthropic_client):
        """Test getting conversation history"""
        agent = CustomerServiceAgent(api_key="test_key")
        
        # Add some conversation history
        test_message = {"role": "user", "content": "test"}
        agent.conversation_history.append(test_message)
        
        history = agent.get_conversation_history()
        assert len(history) == 1
        assert history[0] == test_message
        
        # Verify it returns a copy (modifying returned list doesn't affect original)
        history.append({"role": "assistant", "content": "response"})
        assert len(agent.conversation_history) == 1


class TestDataModels:
    """Test data models"""
    
    def test_customer_model(self):
        """Test Customer data model"""
        customer = Customer("C001", "John Doe", "john@example.com", "123-456-7890", "premium")
        
        assert customer.customer_id == "C001"
        assert customer.name == "John Doe"
        assert customer.email == "john@example.com"
        assert customer.phone == "123-456-7890"
        assert customer.tier == "premium"
        
        # Test to_dict method
        customer_dict = customer.to_dict()
        assert customer_dict["customer_id"] == "C001"
        assert customer_dict["name"] == "John Doe"
    
    def test_order_model(self):
        """Test Order data model"""
        order = Order("O001", "C001", "Test Product", 2, 99.99, "Pending")
        
        assert order.order_id == "O001"
        assert order.customer_id == "C001"
        assert order.product == "Test Product"
        assert order.quantity == 2
        assert order.price == 99.99
        assert order.status == "Pending"
        
        # Test to_dict method
        order_dict = order.to_dict()
        assert order_dict["order_id"] == "O001"
        assert order_dict["product"] == "Test Product"
    
    def test_service_result_model(self):
        """Test ServiceResult data model"""
        result = ServiceResult(success=True, data={"test": "data"}, message="Success")
        
        assert result.success is True
        assert result.data == {"test": "data"}
        assert result.message == "Success"
        assert result.error is None
        assert result.timestamp is not None


if __name__ == "__main__":
    pytest.main([__file__])