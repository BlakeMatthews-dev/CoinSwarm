# K3s Migration Spec

## Goal

Migrate Fast_Swarm from docker-compose on a single VM to K3s, enabling:
- Declarative infrastructure (GitOps)
- Zero-downtime deploys
- Horizontal scaling of stateless workers (backtest, enrichment, polling)
- Persistent volumes for PostgreSQL + TimescaleDB
- Secrets management via K8s Secrets (not .env files)
- Health probes and auto-restart on failure

## Architecture

```
┌─────────────────────────────────────────────────┐
│ K3s Cluster (single node initially)             │
│                                                  │
│  ┌──────────────┐  ┌──────────────────────────┐ │
│  │ postgres     │  │ app (FastAPI)             │ │
│  │ StatefulSet  │  │ Deployment                │ │
│  │ PVC: 50Gi    │  │ Replicas: 1               │ │
│  │ TimescaleDB  │  │ + livenessProbe           │ │
│  │              │  │ + readinessProbe          │ │
│  └──────────────┘  │ env from Secret            │ │
│                    │ env from ConfigMap          │ │
│                    └──────────────────────────┘ │
│                                                  │
│  Optional future:                                │
│  ┌──────────────┐  ┌──────────────────────────┐ │
│  │ worker       │  │ enrichment                │ │
│  │ Deployment   │  │ CronJob (every 5 min)     │ │
│  └──────────────┘  └──────────────────────────┘ │
└─────────────────────────────────────────────────┘
```

## Contracts

### C1: PostgreSQL StatefulSet

- Image: `timescale/timescaledb:latest-pg16`
- PVC: 50Gi (or match current volume)
- Port: 5432 (internal only, no NodePort)
- Environment from Secret `coinswarm-db`
- Init: SQL migrations run via initContainer or Job on first deploy
- Backup: Scheduled CronJob → `pg_dump` to PVC or S3

### C2: App Deployment

- Image: built from repo Dockerfile, pushed to registry
- Replicas: 1 (singleton — single AsyncSession, in-memory state)
- Probes:
  - liveness: `GET /system/health` → 200 = healthy
  - readiness: `GET /system/health` → 200 = ready
  - startupProbe: allow 120s initial delay (lifespan is heavy)
- Environment from:
  - Secret `coinswarm-secrets` (DB password, API keys)
  - ConfigMap `coinswarm-config` (DB host, port, user, db name)
- Resources: requests 512Mi/250m, limits 2Gi/1000m

### C3: Secrets

- `coinswarm-db`: POSTGRES_PASSWORD
- `coinswarm-secrets`: COINSWARM_API_KEY
- No .env files. No plaintext secrets in manifests.
- For single-node: literal secrets in sealed file.
- For multi-node: migrate to SealedSecrets or Vault.

### C4: Networking

- postgres: ClusterIP (internal only)
- app: ClusterIP + optional Ingress/Traefik for external access
- No host port mapping (unlike current docker-compose 5440:5432)

### C5: Volumes

- postgres-data: PVC, `storageClassName: local-path` (K3s default)
- Size: 50Gi minimum (current dataset ~5GB, headroom for growth)

### C6: Deployment Strategy

- RollingUpdate with maxSurge=0, maxUnavailable=1 (kill old before new)
- Pre-stop hook: send SIGTERM, wait 30s for graceful shutdown
- The app lifespan cleanup handles session teardown

## Acceptance Tests

### AT1: App starts and passes health check
```python
# test_k3s_health.py
import httpx, pytest

@pytest.mark.asyncio
async def test_app_healthy():
    async with httpx.AsyncClient() as client:
        r = await client.get("http://app:8080/system/health")
        assert r.status_code == 200
        body = r.json()
        assert body["status"] == "healthy"
```

### AT2: PostgreSQL accessible from app
```python
@pytest.mark.asyncio
async def test_db_accessible():
    async with httpx.AsyncClient() as client:
        r = await client.get("http://app:8080/system/health")
        assert r.status_code == 200
        assert "database" in r.json().get("components", {})
```

### AT3: Paper trading restores sessions
```python
@pytest.mark.asyncio
async def test_paper_trading_restores():
    async with httpx.AsyncClient() as client:
        r = await client.get("http://app:8080/agents?live_status=paper_trading")
        assert r.status_code == 200
        assert len(r.json()) > 0
```

### AT4: All 4 exchange WebSocket streams connected
```python
@pytest.mark.asyncio
async def test_all_exchanges_connected():
    async with httpx.AsyncClient() as client:
        r = await client.get("http://app:8080/system/health")
        body = r.json()
        exchanges = body.get("components", {}).get("exchanges", {})
        for ex in ["binance", "coinbase", "dydx", "hyperliquid"]:
            assert exchanges.get(ex, {}).get("connected") is True
```

### AT5: Secrets not in plaintext manifests
```bash
# Ensure no password in kustomization or deploy manifests
grep -r "coinswarm_dev_2024" k8s/ && exit 1 || echo "PASS: no plaintext secrets"
```

### AT6: App survives pod restart
```bash
kubectl delete pod -l app=coinswarm-app
sleep 60
kubectl get pod -l app=coinswarm-app | grep Running
curl -s http://app:8080/system/health | jq .status  # → "healthy"
```

### AT7: PostgreSQL data persists across pod restarts
```bash
kubectl exec deploy/coinswarm-app -- python3 -c "
from Fast_Swarm.Database import async_session_maker
from sqlalchemy import text
import asyncio
async def check():
    async with async_session_maker() as s:
        r = await s.execute(text('SELECT COUNT(*) FROM enhanced_candles'))
        print(r.scalar())
asyncio.run(check())
"
# Record count before/after postgres pod restart — must be identical
```

## Migration Steps (Execution Order)

### Phase 1: Prep (no downtime)
1. Install K3s on VM: `curl -sfL https://get.k3s.io | sh -`
2. Create namespace: `kubectl create ns coinswarm`
3. Create Secrets and ConfigMaps
4. Build and push Docker image to registry (GHCR or local registry)
5. Write kustomization.yaml with all manifests
6. Test manifests with `kubectl apply --dry-run=client`

### Phase 2: Cutover (brief downtime)
1. Stop docker-compose: `docker compose down`
2. Verify PVC data intact (postgres data dir)
3. Import existing postgres data into K3s PVC
4. `kubectl apply -k k8s/`
5. Wait for pods healthy: `kubectl get pods -w`
6. Verify health endpoint
7. Verify paper trading sessions restored

### Phase 3: Validation
1. Run AT1-AT7
2. Monitor for 24h
3. Verify all 4 exchanges streaming
4. Verify enrichment loop running
5. Verify paper trading generating signals

### Phase 4: Cleanup
1. Remove docker-compose.yml (archive to docs/)
2. Update CLAUDE.md with k3s commands
3. Add CI pipeline for image builds

## File Structure

```
k8s/
├── kustomization.yaml
├── namespace.yaml
├── configmap.yaml
├── secret.yaml          # sealed/literal — never committed plaintext
├── postgres/
│   ├── statefulset.yaml
│   ├── service.yaml
│   └── pvc.yaml
├── app/
│   ├── deployment.yaml
│   └── service.yaml
└── tests/
    ├── test_k3s_health.py
    ├── test_k3s_db.py
    └── conftest.py
```

## NOT in Scope (Future)
- Horizontal pod autoscaling (app is singleton)
- Multi-node cluster
- CI/CD pipeline
- Ingress/TLS
- Monitoring (Prometheus/Grafana)
- Log aggregation (Loki)
