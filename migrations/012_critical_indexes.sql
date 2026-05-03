-- 012: Add missing indexes for frequently queried columns
-- These indexes are critical for performance with 500+ agents and 70K+ patterns

-- Agents table indexes
CREATE INDEX IF NOT EXISTS idx_agents_status ON agents(status);
CREATE INDEX IF NOT EXISTS idx_agents_fitness_score ON agents(fitness_score DESC);
CREATE INDEX IF NOT EXISTS idx_agents_generation ON agents(generation);
CREATE INDEX IF NOT EXISTS idx_agents_level ON agents(level);
CREATE INDEX IF NOT EXISTS idx_agents_status_fitness ON agents(status, fitness_score DESC);

-- Patterns table indexes
CREATE INDEX IF NOT EXISTS idx_patterns_status ON patterns(status);
CREATE INDEX IF NOT EXISTS idx_patterns_is_active ON patterns(is_active);
CREATE INDEX IF NOT EXISTS idx_patterns_tier ON patterns(tier);
CREATE INDEX IF NOT EXISTS idx_patterns_origin ON patterns(origin);
CREATE INDEX IF NOT EXISTS idx_patterns_fitness_score ON patterns(fitness_score DESC NULLS LAST);
CREATE INDEX IF NOT EXISTS idx_patterns_active_status ON patterns(is_active, status) WHERE is_active = true;

-- Evolution cycles indexes
CREATE INDEX IF NOT EXISTS idx_evolution_cycles_status ON evolution_cycles(status);

-- Evolution events indexes
CREATE INDEX IF NOT EXISTS idx_evolution_events_cycle_id ON evolution_events(cycle_id);

-- Agent memories indexes
CREATE INDEX IF NOT EXISTS idx_agent_memories_agent_id ON agent_memories(agent_id);
CREATE INDEX IF NOT EXISTS idx_agent_memories_type ON agent_memories(memory_type);

-- Verification
SELECT 'Index creation complete' as step,
       (SELECT COUNT(*) FROM pg_indexes WHERE tablename = 'agents' AND indexname LIKE 'idx_agents_%') as agent_indexes,
       (SELECT COUNT(*) FROM pg_indexes WHERE tablename = 'patterns' AND indexname LIKE 'idx_patterns_%') as pattern_indexes;
