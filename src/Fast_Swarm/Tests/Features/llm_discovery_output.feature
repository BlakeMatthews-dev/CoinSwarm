Feature: LLM Pattern Discovery Output Contract
  Every LLM-generated pattern must survive validation.

  Scenario: Auto-generated pattern_id when missing
    When LLM generates a pattern without "pattern_id"
    Then the system generates a unique pattern_id with prefix "llm-"

  Scenario: Direction inferred from conditions when missing
    When LLM generates a pattern without "direction"
    Then the system infers direction from indicator bias

  Scenario: Success reflects actual insertion count
    When LLM generates 5 valid patterns and 2 invalid ones
    Then discovery returns success based on actual insertions

  Scenario: Partial validation failure does not kill all patterns
    When LLM generates 5 patterns where 2 fail validation
    Then the 3 valid patterns are still inserted
