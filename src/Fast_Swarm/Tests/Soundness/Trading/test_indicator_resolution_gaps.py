"""
CONTRACT: Tests that on-the-fly indicator computation produces columns
resolvable by the pattern matcher's resolve_indicator() function.

Wave 9: Indicator Resolution Gaps

These tests simulate the exact on-the-fly computation path used by paper trading
when the enrichment pipeline hasn't run (which is the current production state).

The flow is:
1. calculate_indicators_fast() computes indicators from OHLCV
2. get_latest_enriched_candle() renames columns via col_renames dict
3. compute_derived_for_candle() adds derived indicators
4. evaluate_conditions() calls resolve_indicator() for each pattern indicator

Each test verifies that a real pattern indicator name resolves to a column
that actually exists in the enriched candle dict.
"""

from datetime import UTC, datetime

import numpy as np
import pandas as pd

from Fast_Swarm.Infrastructure.Services.indicator_calculation_service import (
    calculate_indicators_fast,
)
from Fast_Swarm.Infrastructure.Services.indicator_enrichment_service import (
    compute_derived_for_candle,
)
from Fast_Swarm.local_agents.backtest.pattern_matcher import (
    compute_derived_indicator,
    evaluate_conditions,
    resolve_indicator,
)


def _build_ohlcv_df(n: int = 250, base_price: float = 100.0) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    returns = rng.normal(0.0001, 0.01, n)
    close = base_price * np.cumprod(1 + returns)
    high = close * (1 + rng.uniform(0, 0.005, n))
    low = close * (1 - rng.uniform(0, 0.005, n))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    volume = rng.uniform(1e6, 5e6, n)
    return pd.DataFrame(
        {
            "time": pd.date_range("2026-01-01", periods=n, freq="1min"),
            "open": open_,
            "high": high,
            "low": low,
            "close": close,
            "volume": volume,
        }
    )


def _simulate_on_the_fly_path() -> dict:
    df = _build_ohlcv_df()
    df = calculate_indicators_fast(df, verbose=False)
    col_renames = {
        "MACD_12_26_9": "macd_line",
        "MACDs_12_26_9": "macd_signal",
        "MACDh_12_26_9": "macd_histogram",
        "BBL_20_2.0": "bb_lower",
        "BBM_20_2.0": "bb_middle",
        "BBU_20_2.0": "bb_upper",
        "BBB_20_2.0": "bb_width",
        "BBP_20_2.0": "bb_percent",
        "STOCHk_14_3_3": "stoch_k",
        "STOCHd_14_3_3": "stoch_d",
        "STOCHRSIk_14_14_3_3": "stochrsi_k",
        "STOCHRSId_14_14_3_3": "stochrsi_d",
        "DMP_14": "plus_di",
        "DMN_14": "minus_di",
        "ATRr_7": "atr_7",
        "ATRr_14": "atr_14",
        "NATR_14": "natr_14",
        "TRUERANGE_14": "true_range",
        "AROONU_14": "aroon_up",
        "AROOND_14": "aroon_down",
        "AROONOSC_14": "aroon_osc",
        "CCI_14": "cci_14",
        "WILLR_14": "willr_14",
        "ROC_10": "roc_10",
        "CMF_20": "cmf_20",
        "MFI_14": "mfi_14",
        "EMV_14": "emv_14",
        "VHF_28": "vhf_28",
        "TRIX_14": "trix",
        "CMO_14": "cmo_14",
        "FISHERTs_9_1": "fisher_signal",
        "FISHERT_9_1": "fisher",
        "UO_7_14_28": "uo",
        "SUPERTd_7_3.0": "supertrend_direction",
        "TSI_25_13": "tsi",
        "SMI_13_25_13": "smi",
        "MOM_10": "mom_10",
    }
    df.columns = [c.lower() if c not in col_renames else c for c in df.columns]
    df.rename(columns={k: v for k, v in col_renames.items() if k in df.columns}, inplace=True)

    last_row = df.iloc[-1].to_dict()
    enriched = {}
    for k, v in last_row.items():
        if k == "time":
            enriched[k] = v
            continue
        if v is None:
            continue
        try:
            if pd.isna(v):
                continue
        except (TypeError, ValueError):
            pass
        enriched[k] = v

    enriched["time"] = datetime.now(UTC)
    derived = compute_derived_for_candle(enriched)
    enriched.update(derived)
    return enriched


class TestOnTheFlyBollingerResolution:
    def test_bollinger_bandwidth_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("bollingerBandwidth", available)
        assert result is not None, f"bollingerBandwidth not resolved. Available: {sorted(available)}"
        assert enriched.get(result) is not None

    def test_bollinger_percentb_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("bollingerPercentB", available)
        assert result is not None, f"bollingerPercentB not resolved. Available: {sorted(available)}"
        assert enriched.get(result) is not None

    def test_bb_squeeze_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("bbSqueeze", available)
        assert result is not None, "bbSqueeze should resolve via compute_derived"
        val = compute_derived_indicator("bbSqueeze", enriched)
        assert val is not None


class TestOnTheFlyMomentumResolution:
    def test_momentum_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("momentum", available)
        assert result is not None, f"momentum not resolved. Available: {sorted(available)}"
        assert enriched.get(result) is not None

    def test_momentum_condition_evaluates(self):
        conditions = [
            {"indicator": "momentum", "operator": "between", "value": [-100, 100]},
        ]
        enriched = _simulate_on_the_fly_path()
        result = evaluate_conditions(conditions, enriched)
        assert result.matched is True, f"momentum condition failed: {result.condition_details}"


class TestOnTheFlyFisherResolution:
    def test_fisher_transform_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("fisherTransform", available)
        assert result is not None, f"fisherTransform not resolved. Available: {sorted(available)}"

    def test_fisher_signal_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("fisherSignal", available)
        assert result is not None, f"fisherSignal not resolved. Available: {sorted(available)}"
        assert enriched.get(result) is not None


class TestOnTheFlySupertrendResolution:
    def test_supertrend_direction_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("superTrendDirection", available)
        assert result is not None, f"superTrendDirection not resolved. Available: {sorted(available)}"
        assert enriched.get(result) is not None


class TestOnTheFlyTSIResolution:
    def test_tsi_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("tsi", available)
        assert result is not None, f"tsi not resolved. Available: {sorted(available)}"


class TestOnTheFlySMIResolution:
    def test_smi_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("smi", available)
        assert result is not None, f"smi not resolved. Available: {sorted(available)}"


class TestOnTheFlyTimeBasedIndicators:
    def test_hour_of_day_in_enriched(self):
        enriched = _simulate_on_the_fly_path()
        assert "hour_of_day" in enriched, "compute_derived_for_candle should produce hour_of_day"
        assert isinstance(enriched["hour_of_day"], int)
        assert 0 <= enriched["hour_of_day"] <= 23

    def test_day_of_week_in_enriched(self):
        enriched = _simulate_on_the_fly_path()
        assert "day_of_week" in enriched, "compute_derived_for_candle should produce day_of_week"
        assert isinstance(enriched["day_of_week"], int)
        assert 0 <= enriched["day_of_week"] <= 6

    def test_hour_of_day_resolves_via_snake_case(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("hourOfDay", available)
        assert result is not None, "hourOfDay should resolve to hour_of_day via snake_case"

    def test_day_of_week_resolves_via_snake_case(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("dayOfWeek", available)
        assert result is not None, "dayOfWeek should resolve to day_of_week via snake_case"

    def test_compute_derived_hour_of_day_with_time_key(self):
        indicators = {"time": datetime(2026, 5, 1, 14, 30, tzinfo=UTC), "close": 100.0}
        result = compute_derived_indicator("hourOfDay", indicators)
        assert result == 14, f"Expected 14, got {result}"

    def test_compute_derived_hour_of_day_with_timestamp_key(self):
        ts_ms = int(datetime(2026, 5, 1, 14, 30, tzinfo=UTC).timestamp() * 1000)
        indicators = {"timestamp": ts_ms, "close": 100.0}
        result = compute_derived_indicator("hourOfDay", indicators)
        assert result == 14, f"Expected 14, got {result}"

    def test_compute_derived_day_of_week_with_time_key(self):
        indicators = {"time": datetime(2026, 4, 27, 12, 0, tzinfo=UTC), "close": 100.0}
        result = compute_derived_indicator("dayOfWeek", indicators)
        assert result == 0, f"2026-04-27 is Monday (0), got {result}"

    def test_compute_derived_month_with_time_key(self):
        indicators = {"time": datetime(2026, 5, 1, 12, 0, tzinfo=UTC), "close": 100.0}
        result = compute_derived_indicator("month", indicators)
        assert result == 5, f"Expected 5 (May), got {result}"


class TestOnTheFlyCoreIndicators:
    def test_adx_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        assert resolve_indicator("adx", available) is not None

    def test_natr_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        assert resolve_indicator("natr", available) is not None

    def test_aroon_osc_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        assert resolve_indicator("aroonOsc", available) is not None

    def test_stochrsi_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        assert resolve_indicator("stochRsi", available) is not None

    def test_macd_line_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        assert resolve_indicator("macdLine", available) is not None

    def test_volatility_regime_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("volatilityRegime", available)
        assert result is not None, "volatilityRegime should resolve via precomputed or COMPUTED_INDICATORS"

    def test_ma_cross_resolves(self):
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        result = resolve_indicator("maCross", available)
        assert result is not None, "maCross should resolve to ma_cross_20_50"


class TestOnTheFlyRealPatternConditions:
    def test_pattern_with_cmf_and_mfi(self):
        conditions = [
            {"indicator": "cmf_20", "operator": ">=", "value": 0.0053},
            {"indicator": "mfi_14", "operator": "<", "value": 46.3354},
        ]
        enriched = _simulate_on_the_fly_path()
        result = evaluate_conditions(conditions, enriched)
        assert result.conditions_total == 2, (
            f"Expected 2 evaluable conditions, got {result.conditions_total}: {result.condition_details}"
        )

    def test_pattern_with_rsi_and_atr(self):
        conditions = [
            {"indicator": "rsi_7", "operator": "<", "value": 41.617},
            {"indicator": "atr_14", "operator": "<", "value": 0.0251},
        ]
        enriched = _simulate_on_the_fly_path()
        result = evaluate_conditions(conditions, enriched)
        assert result.conditions_total == 2, (
            f"Expected 2 evaluable conditions, got {result.conditions_total}: {result.condition_details}"
        )

    def test_pattern_with_bollinger_bandwidth_and_aroon(self):
        conditions = [
            {"indicator": "bollingerBandwidth", "operator": ">", "value": 0.1},
            {"indicator": "aroonOsc", "operator": "<", "value": -47.65},
            {"indicator": "macdLine", "operator": ">=", "value": 0.53},
        ]
        enriched = _simulate_on_the_fly_path()
        result = evaluate_conditions(conditions, enriched)
        missing = [d for d in result.condition_details if d.get("status") == "missing"]
        assert len(missing) == 0, f"Missing indicators: {missing}"

    def test_pattern_with_volatility_regime_and_ma_cross(self):
        conditions = [
            {"indicator": "volatilityRegime", "operator": "==", "value": "medium"},
            {
                "indicator": "maCross",
                "operator": "==",
                "value": -1,
                "params": {"fastType": "sma", "slowType": "ema", "fastPeriod": 9, "slowPeriod": 55},
            },
        ]
        enriched = _simulate_on_the_fly_path()
        result = evaluate_conditions(conditions, enriched)
        missing = [d for d in result.condition_details if d.get("status") == "missing"]
        assert len(missing) == 0, f"Missing indicators: {missing}"

    def test_pattern_with_momentum_between(self):
        conditions = [
            {"indicator": "momentum", "operator": "between", "value": [0.47, 6.13]},
        ]
        enriched = _simulate_on_the_fly_path()
        result = evaluate_conditions(conditions, enriched)
        missing = [d for d in result.condition_details if d.get("status") == "missing"]
        assert len(missing) == 0, f"momentum indicator missing: {missing}"


class TestAllAliasTargetsResolveOnTheFly:
    def test_all_real_pattern_indicators_resolve(self):
        real_pattern_indicators = [
            "williamsR",
            "aroonOsc",
            "priceVsSma200Pct",
            "macdBearishCross",
            "cmf_20",
            "mfi_14",
            "macd_histogram",
            "stoch_k",
            "rsi_7",
            "atr_14",
            "bollingerPercentB",
            "volumeRatio",
            "priceVsEma20Pct",
            "rsi",
            "priceAboveSma",
            "maCross",
            "ultimateOsc",
            "stoch_d",
            "volatilityRegime",
            "emv",
            "bollingerBandwidth",
            "macdLine",
            "cmo",
            "minusDI",
            "fisherTransform",
            "stochasticK",
            "stochasticD",
            "adx",
            "macdSignal",
            "momentum",
            "cci_14",
        ]
        enriched = _simulate_on_the_fly_path()
        available = set(enriched.keys())
        failures = []
        for indicator in real_pattern_indicators:
            resolved = resolve_indicator(indicator, available)
            if resolved is None:
                resolved = compute_derived_indicator(indicator, enriched)
                if resolved is not None:
                    continue
                failures.append(indicator)
        assert len(failures) == 0, f"Failed to resolve: {failures}. Available: {sorted(available)}"
