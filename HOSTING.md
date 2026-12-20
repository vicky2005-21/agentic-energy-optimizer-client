# Hosting the Energy Scheduling Assistant online

Two ways to put the app on the internet. Both use the same Docker container that runs locally.

| | Option A: Render (recommended) | Option B: your own server (VPS) |
|---|---|---|
| Effort | Lowest: connect GitHub, click Apply | Medium: basic Linux commands |
| HTTPS / SSL | Automatic | Automatic (Caddy, included) |
| Backups | Automatic daily disk snapshots | You set them up |
| Updates | Automatic on every `git push` | `git pull` + one command |
| Cost | ≈ Rs. 3,700 / month (see specification PDF) | ≈ Rs. 1,000–2,500 / month for a 2 GB server |

Requirements in both cases: **2 GB RAM, 1–2 CPU, 10 GB persistent disk** (the free 512 MB plans are too small).

---

## Option A: Render (managed hosting)

Everything is already configured in `render.yaml`: Docker build, Standard plan (2 GB RAM, always on),
Singapore region, health check and a 10 GB persistent disk for the run history.

1. **Put the code on GitHub.** In the project folder:
   ```bash
   git add -A
   git commit -m "Docker hosting setup"
   git push
   ```
2. **Create a Render account** at https://render.com and connect your GitHub account.
3. In the Render dashboard click **New → Blueprint**, choose this repository and click **Apply**.
   Render reads `render.yaml`, builds the Docker image (about 5 minutes the first time) and starts the app.
4. **Add the payment card** in Render (the Standard plan and disk are paid). You enter it yourself in Render.
5. Open the address Render shows, e.g. `https://energy-scheduling-assistant.onrender.com`.
6. **Custom domain (optional):** service → Settings → Custom Domains → add `energy.yourcompany.com`, then
   add the CNAME record Render shows at your domain provider. SSL is issued automatically.

Updating later: `git push` → Render rebuilds and redeploys by itself (about 1 minute of downtime,
because a service with a disk runs as a single instance).

Backups: Render snapshots the disk every 24 hours and keeps snapshots for at least 7 days
(service → Disks → Snapshots).

---

## Option B: your own server (VPS)

Any provider with Ubuntu 24.04 and 2 GB RAM works (for example DigitalOcean, AWS Lightsail, Hetzner,
Hostinger VPS, E2E Networks).

1. **Create the server** (Ubuntu 24.04, 2 GB RAM, 1–2 vCPU, 25+ GB SSD) and note its public IP address.
2. **Point your domain** to it: at your domain provider add an **A record** `energy.yourcompany.com → <server IP>`.
3. **Log in and install Docker:**
   ```bash
   ssh root@<server IP>
   curl -fsSL https://get.docker.com | sh
   ```
4. **Copy the project to the server** (from your own computer):
   ```bash
   scp Energy_Scheduling_Assistant.zip root@<server IP>:/opt/
   ```
   then on the server:
   ```bash
   cd /opt && apt install -y unzip && unzip Energy_Scheduling_Assistant.zip && cd agentic_energy_optimizer
   ```
5. **Put your domain in `deploy/Caddyfile`** (replace `energy.example.com`):
   ```bash
   nano deploy/Caddyfile
   ```
6. **Open the web ports and start:**
   ```bash
   ufw allow OpenSSH && ufw allow 80 && ufw allow 443 && ufw --force enable
   docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
   ```
7. Open `https://energy.yourcompany.com`. Caddy gets the SSL certificate automatically within a minute.

**Daily backup of the run history** (add with `crontab -e`, keeps 14 days):
```bash
0 2 * * * docker run --rm -v agentic_energy_optimizer_energy-data:/data -v /opt/backups:/backup alpine sh -c 'tar czf /backup/energy-$(date +\%F).tgz -C /data . && find /backup -name "energy-*.tgz" -mtime +14 -delete'
```

**Update after a code change:** copy the new files, then
```bash
docker compose -f docker-compose.yml -f docker-compose.prod.yml up -d --build
```

---

## Checking that it is healthy

- Health address: `https://<your address>/_stcore/health` returns `ok`.
- Render: service → Logs / Metrics. VPS: `docker ps` (status `healthy`) and `docker compose logs -f app`.
