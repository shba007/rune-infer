# Rune Infer on three hosts

Connect all three hosts to NetBird first. Run commands from this directory. Copy the matching example to .env on each host and replace the sample IPs. Reserve the LAN addresses in DHCP.

| Host | Example | Start |
| --- | --- | --- |
| A, this PC | a.env.example | docker compose -p rune-a -f master.yml -f worker.yml up -d --wait |
| B, LAN worker | b.env.example | docker compose -p rune-b -f worker.yml -f lan.yml up -d --wait |
| C, remote master | c.env.example | docker compose -p rune-c -f master.yml up -d --wait |

Keep .env private. Generate six independent secrets using openssl rand -hex 32 six times.

- Give each master and each worker its own API key.
- Use one LOCAL_REGISTRATION_KEY on A and B. Keep the reference in A's MASTER_REGISTRATION_KEY.
- Use another key for REMOTE_REGISTRATION_KEY on A and B and MASTER_REGISTRATION_KEY on C.

Allow TCP 8081 from workers to masters and TCP 8082 from masters to workers. A uses Compose DNS locally. B registers with A over the LAN and advertises its LAN address. Both workers register with C over NetBird and advertise their NetBird addresses. Permit both directions in NetBird policies. Restrict LAN ports to the intended hosts. HTTP carries credentials in cleartext on the LAN, so use a trusted LAN only. Keep ports off the public internet.

Open http://127.0.0.1:8081/dashboard on either master. Clients use that master's API key and base URL http://127.0.0.1:8081/v1. Check registration on each master after a heartbeat.

    docker compose -f master.yml -p rune-a exec master sh -c 'curl -fsS -H "Authorization: Bearer $RUNE_API_KEY" http://127.0.0.1:8080/v1/workers'

Use -p rune-c on C. Expect two workers on each master. Each worker starts with empty persistent volumes. Install models and engines from one dashboard. Both masters can manage the same workers. GPU access requires separate runtime configuration.

## Host A GPU reuse

Run from deploy/netbird inside code-infer with Docker Desktop NVIDIA access, PowerShell 7, the sibling code-models folder and the existing rune-muse_worker-engines Docker volume containing cuda, llama-unsloth and sd. The override mounts both weights and engines read-only. Install and remove actions for those paths are unavailable. Stop other workers sharing the GPU before loading large models.

    ./prepare-gpu.ps1
    docker compose -p rune-a -f master.yml -f worker.yml -f gpu.yml up -d --pull never --wait

Regenerate the catalog after native model changes and restart the worker. This replaces only the generated catalog in .local/config. The server allows one loaded model at a time. The script skips missing files and selects llama-server and sd-server entries only.

### Two local masters for testing

Use Compose 2.24.4 or newer. For this alternative use .local/.env with the same variables as a.env.example plus a distinct REMOTE_API_KEY. Set all three IP variables to 127.0.0.1. The override routes internally and only publishes loopback ports.

    docker compose --env-file .local/.env -p rune-a -f master.yml -f worker.yml -f gpu.yml -f dual-local.yml up -d --pull never --wait
    docker exec rune-a-master-1 printenv RUNE_API_KEY
    docker exec rune-a-master-c-1 printenv RUNE_API_KEY

The master APIs listen on http://127.0.0.1:8081/v1 and http://127.0.0.1:18081/v1 respectively. To switch to the physical hosts, stop this test stack first with the same Compose files and down instead of up, then use Host A GPU reuse with the real .env.
