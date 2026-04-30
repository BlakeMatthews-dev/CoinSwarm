Feature: Live Trading Service Persistence
  The live trading service must remain initialized across successful refresh cycles.

  Scenario: Successful refresh preserves initialized state
    Given the live trading service has _initialized True
    When instrument metadata refresh succeeds
    Then _initialized remains True

  Scenario: Failed refresh marks uninitialized
    Given the live trading service has _initialized True
    When instrument metadata refresh raises an exception
    Then _initialized is set to False

  Scenario: Panic endpoint uses singleton service
    When POST /trading/panic is called
    Then it uses get_live_trading_service() not a new instance

  Scenario: Cancel orders uses correct client
    When POST /trading/panic/cancel-orders is called
    Then it calls live_service._client.cancel_all_orders()
