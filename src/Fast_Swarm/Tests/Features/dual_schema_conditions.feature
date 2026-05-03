Feature: Dual Schema Condition Matching
  The pattern matching engine must handle both range and operator format conditions.

  Scenario: Range format condition matches correctly
    Given condition {"indicator": "rsi", "min": 20, "max": 40}
    And RSI value is 30
    When the condition is evaluated
    Then it is met

  Scenario: Less-than operator condition
    Given condition {"indicator": "rsi", "operator": "<", "value": 30}
    And RSI value is 25
    When the condition is evaluated
    Then it is met

  Scenario: Greater-than operator condition
    Given condition {"indicator": "rsi", "operator": ">", "value": 70}
    And RSI value is 75
    When the condition is evaluated
    Then it is met

  Scenario: Operator condition does not match everything
    Given condition {"indicator": "rsi", "operator": "<", "value": 30}
    And RSI value is 80
    When the condition is evaluated
    Then it is NOT met
