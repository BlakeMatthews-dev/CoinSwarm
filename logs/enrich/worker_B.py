import asyncio
from Fast_Swarm.Infrastructure.Services.indicator_enrichment_service import run_enrichment
SYMBOLS = ['BONK','ORCA','ENA','EOS']
TIMEFRAMES = ['1d','4h','1h','15m','5m','1m']
asyncio.run(run_enrichment(symbols=SYMBOLS, timeframes=TIMEFRAMES, skip_symbols=set(), yield_to_other_queries=False))
