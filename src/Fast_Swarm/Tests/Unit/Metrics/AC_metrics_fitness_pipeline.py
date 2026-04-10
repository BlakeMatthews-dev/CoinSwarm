"""AC #22: Wire Metrics module into production fitness pipeline.

This module defines Gherkin acceptance criteria for the fitness pipeline fix.
Each scenario is tied to specific sub-problems and test evidence.

STATUS: Analysis complete. The Metrics module is already correctly wired in
fitness_service.py (uses _qs_sortino, _qs_max_drawdown from QuantStats).
Remaining work:

1. MINIMUM_TRADE_COUNT enforcement in calculate_fitness()
2. EV gate bug fix (negative alpha passes through)
3. Kelly criterion not wired to position sizing
4. V4 fitness model not wired through feature flag
"""

AC_METRICS_FITNESS_PIPELINE = """
Feature: Fitness Pipeline Metrics (Issue #22)

  Background:
    Given the Metrics module is correctly wired (QuantStats-backed)
    And fitness_service.py imports from Fast_Swarm.Metrics.metrics_engine
    And feature flag fitness_service controls V3 vs V4 selection

  # --------------------------------------------------------------------------
  # MINIMUM TRADE COUNT (critical new fix)
  # --------------------------------------------------------------------------
  Scenario: Fitness returns 0 for agents below minimum trade count
    Given an agent with fewer than 10 trades
    When calculate_fitness is called
    Then the fitness_score is 0.0
    And tier is "DIES"
    And component_breakdown contains "insufficient_trades" flag
    Evidence: test_minimum_trade_count_enforcement()

  Scenario: Fitness is reduced for agents near minimum trade count
    Given an agent with 10-20 trades
    When calculate_fitness is called
    Then the fitness is scaled by trade_count / MINIMUM_TRADE_COUNT
    And component_breakdown contains trade_count_scaling factor
    Evidence: test_trade_count_scaling()

  # --------------------------------------------------------------------------
  # EV GATE BUG (critical new fix)
  # --------------------------------------------------------------------------
  Scenario: EV gate rejects negative alpha strategies
    Given a trade list with negative EV
    When calculate_fitness is called
    Then the fitness_score is 0.0
    And tier is "DIES"
    And "ev_gate" appears in component_breakdown
    Evidence: test_ev_gate_rejects_negative_ev()

  Scenario: EV gate uses benchmark-corrected alpha
    Given a trade list with EV=5% and benchmark=8%
    When calculate_fitness is called
    Then alpha = EV - benchmark = -3%
    And the strategy is rejected by EV gate (negative alpha)
    Evidence: test_ev_gate_uses_alpha()

  # --------------------------------------------------------------------------
  # KELLY CRITERION (new feature)
  # --------------------------------------------------------------------------
  Scenario: Fitness result includes Kelly criterion
    Given a trade list with enough data for Kelly calculation
    When calculate_fitness is called
    Then the FitnessResult includes kelly_fraction
    And kelly_fraction is from calculate_kelly() in metrics_engine
    Evidence: test_kelly_in_fitness_result()

  # --------------------------------------------------------------------------
  # V4 MODEL VIA FEATURE FLAG (wiring)
  # --------------------------------------------------------------------------
  Scenario: V4 model is used when fitness_service=GREEN
    Given feature flag fitness_service is GREEN
    When calculate_fitness is called
    Then the fitness_model.calculate_fitness_v4 is called
    And result includes specialist regime scoring
    Evidence: test_v4_via_feature_flag()

  Scenario: V3 model is used when fitness_service=BLUE
    Given feature flag fitness_service is BLUE
    When calculate_fitness is called
    Then the V3 model is used
    Evidence: test_v3_via_feature_flag()

  # --------------------------------------------------------------------------
  # EXISTING (already verified correct)
  # --------------------------------------------------------------------------
  Scenario: Sortino delegates to QuantStats (already correct)
    Given a trade list
    When calculate_sortino is called in fitness_service
    Then _qs_sortino from metrics_engine is used
    Evidence: sortino uses _qs_sortino (line 370)

  Scenario: Drawdown delegates to QuantStats (already correct)
    Given a trade list
    When calculate_max_drawdown is called in fitness_service
    Then _qs_max_drawdown from metrics_engine is used
    Evidence: drawdown uses _qs_max_drawdown (line 400)

  Scenario: Fitness is bounded [0, 100] (already correct)
    Given extreme metrics that would produce score > 100
    When calculate_fitness is called
    Then fitness_score is clamped to 100.0
    Evidence: line 536: clamped to [0, 100]
"""

AC_METRICS_FITNESS_PIPELINE = """
Feature: Fitness Pipeline Metrics (Issue #22)

  Background:
    Given a production fitness service that uses Metrics module
    And the Metrics module has correct QuantStats-backed implementations
    And the feature flag ENABLE_V4_FITNESS is set to True

  # --------------------------------------------------------------------------
  # Sub-Problem 1: Sortino Ratio
  # --------------------------------------------------------------------------
  Scenario: Sortino ratio uses downside deviation, not total std
    Given a trades list with asymmetric returns: [0.10, -0.05, 0.10, -0.05]
    When calculate_sortino is called
    Then the denominator uses only negative returns
    And the result differs from a simple std calculation
    And the result matches QuantStats output for the same data
    Evidence: test_sortino_matches_quantstats()

  # --------------------------------------------------------------------------
  # Sub-Problem 2: Win Rate bounds
  # --------------------------------------------------------------------------
  Scenario: Win rate is clamped to [0, 1]
    Given a trade list with 15 wins and 5 losses
    When win rate is calculated
    Then the result is exactly 0.75
    And if wins=20, losses=0 the result is 1.0
    And if wins=0, losses=20 the result is 0.0
    And the result never exceeds 1.0 or goes below 0.0
    Evidence: test_win_rate_clamped()

  # --------------------------------------------------------------------------
  # Sub-Problem 3: Drawdown uses running peak
  # --------------------------------------------------------------------------
  Scenario: Max drawdown tracks running peak, not simple max-min
    Given equity curve that rises to 100, drops to 80, rises to 110
    When calculate_max_drawdown is called
    Then max_drawdown is approximately -0.20 (20% from peak)
    And the drawdown is NOT calculated as (110-80)/110
    Evidence: test_drawdown_running_peak()

  # --------------------------------------------------------------------------
  # Sub-Problem 4: Zero-trade agents rejected
  # --------------------------------------------------------------------------
  Scenario: Agent with zero trades gets zero fitness, not a score
    Given an agent with empty trade list
    When fitness is evaluated
    Then the fitness is 0.0 or None
    And no division-by-zero occurs
    And the agent is flagged as "insufficient trades"
    Evidence: test_zero_trades_fitness()

  Scenario: Agent below minimum trade count gets reduced weight
    Given an agent with 5 trades (minimum is 10)
    When fitness is evaluated
    Then the fitness is scaled by (5/10)
    Or the agent is flagged as "low confidence"
    Evidence: test_minimum_trade_count()

  # --------------------------------------------------------------------------
  # Sub-Problem 5: Fitness clamped to [0, 100]
  # --------------------------------------------------------------------------
  Scenario: Fitness output is bounded to [0, 100]
    Given a trade list that produces extreme metrics
    When fitness is calculated
    Then the result is clamped to range [0.0, 100.0]
    And fitness=105.0 becomes 100.0
    And fitness=-10.0 becomes 0.0
    Evidence: test_fitness_bounded()

  # --------------------------------------------------------------------------
  # Sub-Problem 6: Kelly criterion in position sizing
  # --------------------------------------------------------------------------
  Scenario: Position sizing incorporates Kelly criterion
    Given an agent with win_rate=0.6, avg_win=0.05, avg_loss=0.03
    When Kelly-adjusted position size is calculated
    Then the result incorporates (2*0.6-1)/0.03 = ~6.67% Kelly ratio
    And position size is NOT equal to risk_tolerance alone
    Evidence: test_kelly_position_sizing()

  # --------------------------------------------------------------------------
  # Integration: Full pipeline with V4 model
  # --------------------------------------------------------------------------
  Scenario: V4 fitness model produces valid scores for real agent data
    Given a real agent with 50+ trades from database
    When fitness is evaluated with ENABLE_V4_FITNESS=True
    Then all 6 metric components are present in output
    And total fitness is in range [0, 100]
    And no None values in the score components
    Evidence: test_v4_fitness_integration()

  Scenario: V4 and V3 produce different but reasonable scores
    Given the same agent trade history
    When fitness is evaluated with V4 and V3
    Then both scores are in [0, 100]
    And the difference is < 20 points (not wildly divergent)
    Evidence: test_v3_v4_parity()
"""
