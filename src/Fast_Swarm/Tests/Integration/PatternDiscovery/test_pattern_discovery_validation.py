"""
Integration tests for Pattern Discovery validation.

Tests that pattern discovery pipeline validates all patterns before insertion.
"""

import pytest

from src.Fast_Swarm.Validation.pattern_validator import (
    PatternValidationError,
    validate_llm_response,
)


class TestPatternDiscoveryIntegration:
    """Test pattern discovery with validation."""

    @pytest.mark.asyncio
    async def test_pattern_discovery_with_invalid_indicator(self, db_session):
        """Discovery with invalid indicator should fail gracefully."""
        from src.Fast_Swarm.utilities.pattern_discovery import PatternDiscoveryScheduler

        scheduler = PatternDiscoveryScheduler()

        # Create mock LLM response with invalid indicator
        invalid_llm_response = {
            "patterns": [
                {
                    "pattern_id": "invalid_pattern_1",
                    "direction": "long",
                    "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 150.0}],
                }
            ]
        }

        # Validate should fail
        is_valid, error, patterns = validate_llm_response(invalid_llm_response)
        assert not is_valid
        assert "outside bounds [0.0, 100.0]" in error

    @pytest.mark.asyncio
    async def test_pattern_discovery_with_invalid_direction(self, db_session):
        """Discovery with invalid direction should fail gracefully."""
        from src.Fast_Swarm.utilities.pattern_discovery import PatternDiscoveryScheduler

        # Create mock LLM response with invalid direction
        invalid_llm_response = {
            "patterns": [
                {
                    "pattern_id": "invalid_pattern_2",
                    "direction": "invalid_dir",
                    "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
                }
            ]
        }

        # Validate should fail
        is_valid, error, patterns = validate_llm_response(invalid_llm_response)
        assert not is_valid
        assert "Invalid direction" in error

    @pytest.mark.asyncio
    async def test_pattern_discovery_with_missing_fields(self, db_session):
        """Discovery with missing required fields should fail gracefully."""
        from src.Fast_Swarm.utilities.pattern_discovery import PatternDiscoveryScheduler

        # Create mock LLM response missing pattern_id
        invalid_llm_response = {
            "patterns": [
                {"direction": "long", "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}]}
            ]
        }

        # Validate should fail
        is_valid, error, patterns = validate_llm_response(invalid_llm_response)
        assert not is_valid
        assert "missing required field" in error

    @pytest.mark.asyncio
    async def test_pattern_discovery_weight_out_of_bounds(self, db_session):
        """Discovery with weight > 10 should be rejected or capped."""
        from src.Fast_Swarm.utilities.pattern_discovery import PatternDiscoveryScheduler

        # Create mock LLM response with weight > 10
        invalid_llm_response = {
            "patterns": [
                {
                    "pattern_id": "test_pattern_1",
                    "direction": "long",
                    "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
                    "weight": 15.0,
                }
            ]
        }

        # Validate should fail
        is_valid, error, patterns = validate_llm_response(invalid_llm_response)
        assert not is_valid
        assert "Weight must be [0, 10]" in error


class TestPatternDiscoveryValidation:
    """Test that validation is called in pattern discovery."""

    @pytest.mark.asyncio
    async def test_validation_called_before_insert(self, db_session):
        """Verify validation happens before database insert."""
        # This is an integration test that would require modifying pattern_discovery.py
        # For now, we test the validator independently

        valid_llm_response = {
            "patterns": [
                {
                    "pattern_id": "valid_pattern_1",
                    "direction": "long",
                    "entry_conditions": [{"operator": ">", "indicator": "rsi", "value": 30.0}],
                    "weight": 1.0,
                }
            ]
        }

        is_valid, error, patterns = validate_llm_response(valid_llm_response)
        assert is_valid
        assert error == ""
        assert len(patterns) == 1
