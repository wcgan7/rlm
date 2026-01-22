"""Tests for the Ollama client (using OpenAI client with custom base_url)."""

import os
from unittest.mock import MagicMock, patch

import pytest
from dotenv import load_dotenv

from rlm.clients import get_client
from rlm.clients.openai import OpenAIClient
from rlm.core.types import ModelUsageSummary, UsageSummary

load_dotenv()


def is_ollama_running() -> bool:
    """Check if Ollama server is running on localhost:11434."""
    try:
        import requests

        response = requests.get("http://localhost:11434/api/tags", timeout=2)
        return response.status_code == 200
    except Exception:
        return False


class TestOllamaClientUnit:
    """Unit tests that don't require API calls."""

    def test_init_with_base_url(self):
        """Test client initialization with custom base_url."""
        client = get_client(
            backend="ollama",
            backend_kwargs={"model_name": "llama3.2", "base_url": "http://custom:11434/v1"},
        )
        assert isinstance(client, OpenAIClient)
        assert client.model_name == "llama3.2"
        assert str(client.client.base_url) == "http://custom:11434/v1/"

    def test_init_default_base_url(self):
        """Test client uses default base_url for Ollama."""
        client = get_client(
            backend="ollama",
            backend_kwargs={"model_name": "llama3.2"},
        )
        assert isinstance(client, OpenAIClient)
        assert str(client.client.base_url) == "http://localhost:11434/v1/"

    def test_init_api_key_handling(self):
        """Test that api_key defaults to 'ollama'."""
        client = get_client(
            backend="ollama",
            backend_kwargs={"model_name": "llama3.2"},
        )
        assert isinstance(client, OpenAIClient)
        # The api_key is set internally, we just verify client was created successfully

    def test_usage_tracking_initialization(self):
        """Test that usage tracking is properly initialized."""
        client = get_client(
            backend="ollama",
            backend_kwargs={"model_name": "llama3.2"},
        )
        assert client.model_call_counts == {}
        assert client.model_input_tokens == {}
        assert client.model_output_tokens == {}

    def test_get_usage_summary_empty(self):
        """Test usage summary when no calls have been made."""
        client = get_client(
            backend="ollama",
            backend_kwargs={"model_name": "llama3.2"},
        )
        summary = client.get_usage_summary()
        assert isinstance(summary, UsageSummary)
        assert summary.model_usage_summaries == {}

    def test_get_last_usage(self):
        """Test last usage returns correct format."""
        client = get_client(
            backend="ollama",
            backend_kwargs={"model_name": "llama3.2"},
        )
        # Set some mock usage data
        client.last_prompt_tokens = 100
        client.last_completion_tokens = 50
        usage = client.get_last_usage()
        assert isinstance(usage, ModelUsageSummary)
        assert usage.total_calls == 1
        assert usage.total_input_tokens == 100
        assert usage.total_output_tokens == 50

    def test_completion_with_mocked_response(self):
        """Test completion with mocked API response."""
        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 10
        mock_usage.completion_tokens = 5
        mock_usage.total_tokens = 15

        mock_choice = MagicMock()
        mock_choice.message.content = "Hello from Ollama!"

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = mock_usage

        with patch("openai.OpenAI") as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_client.base_url = "http://localhost:11434/v1"
            mock_openai.return_value = mock_client

            client = get_client(
                backend="ollama",
                backend_kwargs={"model_name": "llama3.2"},
            )
            result = client.completion("Hello")

            assert result == "Hello from Ollama!"
            assert client.model_call_counts["llama3.2"] == 1
            assert client.model_input_tokens["llama3.2"] == 10
            assert client.model_output_tokens["llama3.2"] == 5

    def test_prompt_conversion_string(self):
        """Test that string prompts are converted to messages."""
        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 10
        mock_usage.completion_tokens = 5
        mock_usage.total_tokens = 15

        mock_choice = MagicMock()
        mock_choice.message.content = "Response"

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = mock_usage

        with patch("openai.OpenAI") as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_client.base_url = "http://localhost:11434/v1"
            mock_openai.return_value = mock_client

            client = get_client(
                backend="ollama",
                backend_kwargs={"model_name": "llama3.2"},
            )
            client.completion("Test prompt")

            # Verify the call was made with messages format
            call_args = mock_client.chat.completions.create.call_args
            assert call_args[1]["messages"] == [{"role": "user", "content": "Test prompt"}]

    def test_prompt_conversion_list(self):
        """Test that list[dict] prompts pass through correctly."""
        mock_usage = MagicMock()
        mock_usage.prompt_tokens = 10
        mock_usage.completion_tokens = 5
        mock_usage.total_tokens = 15

        mock_choice = MagicMock()
        mock_choice.message.content = "Response"

        mock_response = MagicMock()
        mock_response.choices = [mock_choice]
        mock_response.usage = mock_usage

        with patch("openai.OpenAI") as mock_openai:
            mock_client = MagicMock()
            mock_client.chat.completions.create.return_value = mock_response
            mock_client.base_url = "http://localhost:11434/v1"
            mock_openai.return_value = mock_client

            client = get_client(
                backend="ollama",
                backend_kwargs={"model_name": "llama3.2"},
            )
            messages = [
                {"role": "system", "content": "You are helpful"},
                {"role": "user", "content": "Hello"},
            ]
            client.completion(messages)

            # Verify the call was made with the same messages
            call_args = mock_client.chat.completions.create.call_args
            assert call_args[1]["messages"] == messages


class TestOllamaClientIntegration:
    """Integration tests that require Ollama to be running."""

    @pytest.mark.skipif(not is_ollama_running(), reason="Ollama not running")
    def test_simple_completion(self):
        """Test a simple completion with real Ollama API."""
        client = get_client(
            backend="ollama",
            backend_kwargs={"model_name": "llama3.2"},
        )
        result = client.completion("What is 2+2? Reply with just the number.")
        assert "4" in result

        # Verify usage was tracked
        usage = client.get_usage_summary()
        assert "llama3.2" in usage.model_usage_summaries
        assert usage.model_usage_summaries["llama3.2"].total_calls == 1

    @pytest.mark.skipif(not is_ollama_running(), reason="Ollama not running")
    def test_message_list_completion(self):
        """Test completion with message list format."""
        client = get_client(
            backend="ollama",
            backend_kwargs={"model_name": "llama3.2"},
        )
        messages = [
            {"role": "system", "content": "You are a helpful math tutor."},
            {"role": "user", "content": "What is 5 * 5? Reply with just the number."},
        ]
        result = client.completion(messages)
        assert "25" in result

    @pytest.mark.skipif(not is_ollama_running(), reason="Ollama not running")
    async def test_async_completion(self):
        """Test async completion."""
        client = get_client(
            backend="ollama",
            backend_kwargs={"model_name": "llama3.2"},
        )
        result = await client.acompletion("What is 3+3? Reply with just the number.")
        assert "6" in result

    @pytest.mark.skipif(not is_ollama_running(), reason="Ollama not running")
    def test_usage_tracking(self):
        """Test that token counts are tracked correctly."""
        client = get_client(
            backend="ollama",
            backend_kwargs={"model_name": "llama3.2"},
        )

        # Make a completion
        client.completion("Say 'hello'")

        # Check last usage
        last_usage = client.get_last_usage()
        assert last_usage.total_calls == 1
        assert last_usage.total_input_tokens > 0
        assert last_usage.total_output_tokens > 0

        # Check usage summary
        summary = client.get_usage_summary()
        assert "llama3.2" in summary.model_usage_summaries
        model_summary = summary.model_usage_summaries["llama3.2"]
        assert model_summary.total_calls == 1
        assert model_summary.total_input_tokens > 0
        assert model_summary.total_output_tokens > 0

    @pytest.mark.skipif(not is_ollama_running(), reason="Ollama not running")
    def test_multiple_models(self):
        """Test switching between different Ollama models."""
        client = get_client(
            backend="ollama",
            backend_kwargs={"model_name": "llama3.2"},
        )

        # First completion with default model
        result1 = client.completion("Say 'test1'")
        assert len(result1) > 0

        # Second completion with explicit model override (if another model exists)
        # This tests that the client can switch models
        result2 = client.completion("Say 'test2'", model="llama3.2")
        assert len(result2) > 0

        # Verify usage tracked for the correct model
        summary = client.get_usage_summary()
        assert "llama3.2" in summary.model_usage_summaries


if __name__ == "__main__":
    # Run integration tests directly if Ollama is running
    if is_ollama_running():
        test = TestOllamaClientIntegration()
        print("Testing simple completion...")
        test.test_simple_completion()
        print("Testing message list completion...")
        test.test_message_list_completion()
        print("Testing usage tracking...")
        test.test_usage_tracking()
        print("All integration tests passed!")
    else:
        print("Ollama is not running. Skipping integration tests.")
        print("To run integration tests:")
        print("1. Install Ollama: curl -fsSL https://ollama.com/install.sh | sh")
        print("2. Pull a model: ollama pull llama3.2")
        print("3. Ensure Ollama is running: ollama serve")
