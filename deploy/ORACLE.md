# Host the backend on Oracle Cloud (Always Free)

This puts the backend (the API, the auto trader, alerts, schedules) and its PostgreSQL on an Oracle Cloud server in
Mumbai, behind HTTPS. The ML server stays where it is (`ML_SERVER_URL`); the frontend is hosted elsewhere and talks
to this backend.

What runs on the server (`docker-compose.yml` + `docker-compose.server.yml`):

| Container | What | Open to the internet |
|---|---|---|
| `market-agent` | the backend | no (127.0.0.1:9400 on the server) |
| `market-agent-db` | PostgreSQL | no |
| `market-agent-caddy` | HTTPS in front of the backend, free certificate renewed by itself | ports 80 and 443 |

Every `/v1` call still needs the `X-API-Key` header. `/docs` and `/openapi.json` are closed to the internet.

You need: an Oracle Cloud account (a card is asked for verification), and SSH from your laptop. If the office network
blocks SSH, do the setup on a phone hotspot.

---

## 1. Create the server

1. Sign up at cloud.oracle.com. **Home region: India West (Mumbai)**. It cannot be changed later.
2. Compute → Instances → **Create instance**.
   - Image: **Canonical Ubuntu 24.04** (the aarch64 one is picked with the shape).
   - Shape: **Ampere → VM.Standard.A1.Flex**, 2 OCPUs and 12 GB memory. The free allowance is 4 OCPUs and 24 GB
     in all, so this leaves room. The backend uses about 0.5 GB.
   - Networking: create a new virtual cloud network with a public subnet; assign a public IPv4 address.
   - SSH keys: "Generate a key pair" and download the private key, or paste your own public key.
   - "Out of capacity" means Mumbai has no free Ampere machine at that moment: try another availability domain, or
     again later.
3. Make the address **static** (needed by Upstox for real orders, and so the address never changes):
   - Networking → IP management → **Reserved public IPs** → Reserve public IP address.
   - Instance → Attached VNICs → the VNIC → IPv4 addresses → ⋮ → Edit → **No public IP** → Update.
   - Again ⋮ → Edit → **Reserved public IP** → pick the one you reserved → Update.
   - Write the address down. Below it is `<IP>`, and `<IP-DASHED>` is the same with dashes (`140.245.10.20` →
     `140-245-10-20`).
4. Open ports 80 and 443 in Oracle's firewall: Networking → Virtual cloud networks → your network → Security →
   the Default Security List → **Add ingress rules**, twice: source CIDR `0.0.0.0/0`, IP protocol TCP, destination
   port `80`; then the same with `443`.

## 2. Prepare the server

```bash
ssh -i <private-key-file> ubuntu@<IP>
```

On the server, first open the same ports in Ubuntu's own firewall (Oracle's Ubuntu images block them), then install
Docker. Do it in this order:

```bash
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 80 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p tcp --dport 443 -j ACCEPT
sudo iptables -I INPUT 6 -m state --state NEW -p udp --dport 443 -j ACCEPT
sudo netfilter-persistent save

curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu
exit
```

Log in again (`ssh ...`) so the docker group applies, and check: `docker compose version`.

## 3. Move the backend

On your laptop, stop the laptop's backend first so that only one trader runs and no trade is lost in between (its
database keeps running for the copy):

```bash
cd ~/Desktop/Orchestration/Backend
docker compose stop market-agent

# the database: strategies, trades, learning, agents, alerts...
docker exec market-agent-db pg_dump -U market_agent -d market_agent -Fc > ~/market_agent.dump

# the code (without the local settings, virtualenv and caches)
cd ~/Desktop/Orchestration
tar czf ~/market-backend.tgz --exclude=.venv --exclude=.env --exclude=data --exclude=.pytest_cache --exclude=__pycache__ Backend

scp -i <private-key-file> ~/market-backend.tgz ~/market_agent.dump ubuntu@<IP>:~
scp -i <private-key-file> ~/Desktop/Orchestration/Backend/.env ubuntu@<IP>:~/backend.env
```

The last line copies your settings (API key, Upstox token...) to your own server only.

On the server:

```bash
tar xzf market-backend.tgz
mv backend.env Backend/.env && chmod 600 Backend/.env
nano Backend/.env
```

In `.env` on the server:

- add `SITE_ADDRESS=<IP-DASHED>.sslip.io` (or your own domain, pointed at `<IP>` with an A record);
- set `DASHBOARD_URL=` to where the frontend will be, for the links in alerts;
- set `ANTHROPIC_API_KEY=` (from the Claude Console) if you want the assistant, the builder and the trade notes:
  `ant auth login` signs in one machine only and does not reach a server;
- optional: `BACKEND_MEMORY=2g`.

Also add `MONGO_PASSWORD=` (letters and digits, e.g. `openssl rand -hex 24`): the backend keeps its data in the
compose's MongoDB.

Put the data in before the backend starts for the first time: the dump goes into PostgreSQL, then it is copied into
MongoDB:

```bash
cd ~/Backend
docker compose up -d --wait market-agent-db market-agent-mongo
docker exec -i market-agent-db pg_restore -U market_agent -d market_agent --no-owner < ~/market_agent.dump
docker compose build market-agent
docker compose run --rm --no-deps market-agent python -m app.copy_to_mongo
```

(If the laptop already runs on MongoDB, move that instead: `docker exec market-agent-mongo mongodump
-u market_agent -p <MONGO_PASSWORD> --authenticationDatabase admin --db market_agent --archive > ~/market_agent.archive`
on the laptop, and `docker exec -i market-agent-mongo mongorestore -u market_agent -p <MONGO_PASSWORD>
--authenticationDatabase admin --archive < ~/market_agent.archive` on the server.)

## 4. Start it

```bash
cd ~/Backend
docker compose -f docker-compose.yml -f docker-compose.server.yml up -d --build
```

The first build takes a few minutes. Then, from anywhere:

```bash
curl https://<IP-DASHED>.sslip.io/health
```

`"ok": true` and `market_data.ok: true` mean it works and reaches Upstox. The certificate is fetched on the first
start; if `curl` complains about it, wait a minute (`docker logs market-agent-caddy` says what happened).

Running traders start again by themselves (`TRADING_ENABLED` not set). Keep the laptop's backend stopped; to remove
it there: `cd ~/Desktop/Orchestration/Backend && docker compose down` (its database volume stays).

## 5. Connect the frontend

The browser must never hold the API key. Wherever the frontend is hosted, its server forwards `/api/...` to the
backend and adds the key, as `Frontend/vite.config.ts` does:

```
BACKEND_URL=https://<IP-DASHED>.sslip.io
BACKEND_API_KEY=<the same key as on the server>
```

A plain static host (files only, no server) cannot add the key: then use one that can proxy with a header, or run the
frontend with `npm run build && npm run preview` behind it. Calling the backend straight from the browser would need
`CORS_ORIGINS` and would put the key in the page: don't.

## 6. Real orders later

Upstox accepts API orders only from a registered static IP. In the Upstox developer console → My Apps → your app,
register `<IP>`. The other gates (`LIVE_TRADING_ENABLED=1`, `UPSTOX_TRADING_TOKEN`, the trader's broker, the
permission on the Safety tab) are described in the README.

## Everyday

```bash
cd ~/Backend
C="docker compose -f docker-compose.yml -f docker-compose.server.yml"
$C ps                         # what runs
$C logs -f market-agent       # the backend's log
$C restart market-agent       # after editing .env
```

**Update the code.** On the laptop, make `market-backend.tgz` again (step 3, the `tar` and first `scp` lines). On the
server:

```bash
docker tag market-agent-backend:0.1.0 market-agent-backend:before-update
tar xzf market-backend.tgz           # replaces the code, keeps Backend/.env
cd ~/Backend && $C up -d --build
```

To go back: `docker tag market-agent-backend:before-update market-agent-backend:0.1.0 && $C up -d --no-build`.

**Back up the database** now and then (`<MONGO_PASSWORD>` from `.env`):

```bash
docker exec market-agent-mongo mongodump -u market_agent -p <MONGO_PASSWORD> --authenticationDatabase admin \
  --db market_agent --archive > ~/backup-$(date +%F).archive
```

**Keep the free server.** Oracle may reclaim Always Free machines it sees as idle. Upgrading the account to Pay As You
Go stops that and costs nothing while you stay inside the free limits (check Oracle's current Always Free page).
