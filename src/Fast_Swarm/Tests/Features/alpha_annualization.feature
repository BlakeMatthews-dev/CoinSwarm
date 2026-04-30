Feature: Alpha Compound Annualization
  Alpha must use compound (geometric) annualization, not linear scaling.

  Scenario: 365-day window produces raw alpha
    Given strategy return of 10% over 365 days
    And benchmark return of 5% over 365 days
    When alpha is calculated
    Then alpha equals approximately 5.0%

  Scenario: 30-day window uses compound annualization
    Given strategy return of 5% over 30 days
    And benchmark return of 2% over 30 days
    When alpha is calculated
    Then alpha uses compound formula (1+r)^(365/days)-1

  Scenario: Linear annualization is NOT used
    Given strategy return of 5% over 30 days
    And benchmark return of 2% over 30 days
    When alpha is calculated
    Then the result does NOT equal (5% * 365/30) - (2% * 365/30)

  Scenario: Negative returns compound correctly
    Given strategy return of -10% over 7 days
    And benchmark return of -5% over 7 days
    When alpha is calculated
    Then alpha is negative

  Scenario: Alpha bounded to -100, +100
    Given extreme returns that would produce alpha outside -100 to +100
    When alpha is calculated
    Then alpha is clamped to the range -100 to +100
