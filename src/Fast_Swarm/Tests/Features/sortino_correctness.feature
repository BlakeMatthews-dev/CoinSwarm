Feature: Sortino Ratio Correctness
  The Sortino ratio must use the standard downside deviation formula
  across ALL observations, not just negative returns.

  Scenario: Standard mixed returns produce correct Sortino
    Given a set of trade returns [0.02, -0.01, 0.03, -0.02, 0.01, 0.04, -0.005]
    When Sortino is calculated by pattern_backtest
    Then the result uses standard downside deviation across all returns

  Scenario: All positive returns produce capped Sortino
    Given a set of trade returns [0.01, 0.02, 0.03, 0.04]
    When Sortino is calculated by pattern_backtest
    Then the result equals 10.0

  Scenario: All negative returns produce negative Sortino
    Given a set of trade returns [-0.01, -0.02, -0.03]
    When Sortino is calculated by pattern_backtest
    Then the result is negative

  Scenario: 80 percent win rate produces lower Sortino than old formula
    Given 80 winning trades of +1% and 20 losing trades of -1%
    When Sortino is calculated by the corrected formula
    Then the result is at least 30% lower than the old formula

  Scenario: Division safety on zero downside deviation
    Given a set of trade returns [0.0, 0.0, 0.0]
    When Sortino is calculated by pattern_backtest
    Then the result is 0.0

  Scenario: No annualization is applied
    Given a set of trade returns [0.01, -0.01, 0.02]
    When Sortino is calculated by pattern_backtest
    Then the result does not include sqrt(252) annualization
