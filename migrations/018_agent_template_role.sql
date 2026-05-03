-- 018_agent_template_role.sql
-- ROLE-1a: Adds dominant_role + specialist_regime to agent_templates.
--
-- dominant_role is derived from Phase 1 Crucible regime_scores at graduation.
-- Default 'generalist' means all existing rows are treated as generalists
-- until they re-run the Crucible with the updated scoring path.
-- No backfill is needed: read paths use Field(default="generalist").

ALTER TABLE agent_templates
    ADD COLUMN IF NOT EXISTS dominant_role varchar NOT NULL DEFAULT 'generalist',
    ADD COLUMN IF NOT EXISTS specialist_regime varchar;

CREATE INDEX IF NOT EXISTS idx_agent_templates_dominant_role
    ON agent_templates (dominant_role);
