# Deploying DocQA on AWS EC2

This guide puts the whole app (backend, frontend and an HTTPS reverse proxy) on **one EC2 instance** with Docker Compose. It is sized for a portfolio demo: light traffic, one shared password.

```
Internet ──HTTPS──▶ Caddy (:443) ──/api/*──▶ backend  (FastAPI, :8000, internal)
                       │  login cookie ──────▶ frontend (Next.js, :3000, internal)
                       └─ automatic Let's Encrypt certificate
```

Only Caddy is reachable from outside. It adds HTTPS, sends visitors who aren't logged in to the app's `/login` page, and serves the frontend and `/api` from the same domain, so the browser never needs CORS.

**Why not Vercel for the frontend?** The backend runs PyTorch, keeps vectors (Chroma) and SQLite on local disk, and stores uploads. That needs about 2 GB of RAM and a persistent disk, which rules out serverless platforms. Since a VM is needed anyway, putting the frontend on the same VM avoids a second deployment, CORS, and HTTPS mixed-content problems.

---

## 0. Cost (and how to keep it at zero)

| Item | Approx. cost |
|---|---|
| `t3.small` (2 vCPU, 2 GB RAM) | ~$15 / month |
| 20–30 GB gp3 disk | ~$2–3 / month |
| Public IPv4 address (Elastic IP) | ~$3.60 / month |
| **Total** | **~$21 / month** |

- **AWS Free plan:** these costs are paid from your credits. A Free-plan account is never charged. When the credits or the plan period run out, AWS closes the account, and **the demo goes offline**, unless you upgrade to a paid plan first. Note the end date shown in *Billing → Credits*.
- **OpenAI is billed separately**, and that bill is real money. In the OpenAI dashboard, set a **monthly budget / hard limit** (for example $5) before going live. The default model, `gpt-4o-mini`, is cheap, but a public URL invites abuse. That's why the password in step 5 matters.
- **Stopping the instance** stops the instance charge, but the disk and the Elastic IP are still billed. **Terminating** the instance and releasing the Elastic IP stops all charges.

## 1. Launch the instance

In the AWS console, go to **EC2 → Launch instance**. On the Free plan, your account is locked to one region, the one shown in the console. Use that region, because switching requires upgrading to a paid plan.


| Setting | Value |
|---|---|
| Name | `docqa` |
| AMI | **Ubuntu Server 24.04 LTS** (x86_64) |
| Instance type | **t3.small**. `t3.micro` (1 GB) is too small for PyTorch and the frontend build. |
| Key pair | Create one (`docqa-key`, `.pem`), download it, then run `chmod 400 docqa-key.pem` |
| Network / security group | Allow **SSH (22) from *My IP*** only, plus **HTTP (80)** and **HTTPS (443)** from *Anywhere*. Check that the HTTP and HTTPS boxes are ticked: without them, Caddy can't get a certificate and the site won't load. |
| Storage | **20–30 GiB gp3**. Measured on 20 GiB after the first build: 12 GB used (OS, 3.8 GB of images, 4.8 GB of build cache). If space gets short, run `docker builder prune -af`. |

Then go to **EC2 → Elastic IPs → Allocate**, and **Associate** it with the instance. Without an Elastic IP, the public IP changes every time the instance stops, and the domain from step 4 would break.

## 2. Prepare the server

```bash
ssh -i docqa-key.pem ubuntu@<ELASTIC-IP>

# 2 GB of swap: the PyTorch install and the Next.js build briefly need more than 2 GB of RAM
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile
sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# Docker Engine + Compose plugin (official install script)
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker ubuntu
exit                                   # log out and back in so the group change applies
```

```bash
ssh -i docqa-key.pem ubuntu@<ELASTIC-IP>
docker compose version                 # should print v2.x
```

## 3. Get the code and configure the backend

```bash
git clone https://github.com/Ibrahim-Awab/AI-Rag-System.git docqa
cd docqa
cp backend/.env.example backend/.env
nano backend/.env
```

In `backend/.env`, set:

```ini
DEMO_PASSWORD=choose-a-demo-password
SESSION_SECRET=<output of: python3 -c "import secrets; print(secrets.token_hex(32))">
# without a key, everything works except writing the final answer
OPENAI_API_KEY=sk-...
# optional: saves one LLM call per uploaded document
LLM_SUGGEST_QUESTIONS=false
```

Keep comments on their own line: Docker Compose reads `KEY=value  # text` as part of the value.

`APP_ENV=production` is already set by the production compose file. `CORS_ORIGINS` doesn't matter here, because everything is served from one origin.

## 4. Choose a domain

- **No domain?** Use **`<ELASTIC-IP-with-dashes-or-dots>.sslip.io`**, for example `13.40.12.7.sslip.io`. sslip.io is a free DNS service that resolves this name to that IP, so Caddy can get a real HTTPS certificate for it.
- **Own a domain?** Create an **A record** (for example `docqa.yourname.dev`) pointing to the Elastic IP, and wait until `dig +short docqa.yourname.dev` returns the IP.

## 5. Configure Caddy (HTTPS + login gate)

```bash
cp deploy/Caddyfile.example deploy/Caddyfile     # deploy/Caddyfile is git-ignored
nano deploy/Caddyfile                            # replace docqa.example.com with your domain from step 4
```

To check the file:

```bash
docker run --rm -v "$PWD/deploy/Caddyfile:/etc/caddy/Caddyfile:ro" caddy:2.11.9 \
  caddy validate --config /etc/caddy/Caddyfile --adapter caddyfile   # → "Valid configuration"
```

**Why a password?** The app has no user accounts. Anyone who can reach it can upload, read and delete documents, and use your OpenAI key. For a portfolio, put the password in your CV or portfolio page next to the link.

**How the login works.** `POST /api/auth/login` checks `DEMO_PASSWORD` and sets an HttpOnly cookie signed with `SESSION_SECRET` (valid `SESSION_DAYS`). The backend rejects every other `/api` call without it (`401 UNAUTHORIZED`, except `/api/health`). For pages, Caddy asks the backend first (`forward_auth` → `GET /api/auth/check`) and redirects visitors who aren't logged in to `/login?next=<page>`.

**Why not Caddy's `basic_auth`?** That was the first version. The browser's password popup didn't reliably appear when the demo was opened from a link on another site in a new tab: the tab just kept loading. Built-in browsers in apps like LinkedIn handle the popup badly too. Putting `user:password@` in the link doesn't help either: Chrome then refuses every `fetch()` the page makes ("Request cannot be constructed from a URL that includes credentials").

## 6. Build and start

```bash
docker compose -f deploy/docker-compose.prod.yml up -d --build
```

On a `t3.small`, the first build takes **roughly 10–20 minutes**: it installs PyTorch and bakes the embedding model into the image. Later builds reuse cached layers.

```bash
docker compose -f deploy/docker-compose.prod.yml ps        # backend should become "healthy"
docker compose -f deploy/docker-compose.prod.yml logs -f caddy   # watch the certificate being issued
```

Open `https://<your-domain>`, enter the demo password on the login page, upload a document and ask a question.

The embedding model loads in the background after start-up. The first upload may wait a few extra seconds.

## 7. Day-to-day operations

```bash
cd ~/docqa
C="docker compose -f deploy/docker-compose.prod.yml"

$C logs -f backend                     # follow backend logs
$C up -d backend                       # apply changes to backend/.env (restart alone won't)
git pull && $C up -d --build           # deploy a new version
$C down                                # stop (data volumes are kept)
docker system prune -f                 # free disk taken by old images/build cache
```

The containers have `restart: unless-stopped` and Docker starts on boot, so the app comes back by itself after a reboot.

**Data** (SQLite, uploads, vectors) lives in Docker volumes and survives restarts and rebuilds. `$C down -v` **deletes** all of it, and so do the Caddy certificates. Avoid running it repeatedly, or you may hit Let's Encrypt's rate limits.

## 8. Troubleshooting

| Symptom | Cause / fix |
|---|---|
| Build fails with *"Temporary failure in name resolution"* | Docker's build network can't reach DNS on Ubuntu hosts. The compose file already builds with `network: host`. Make sure you're using the prod compose file. |
| Build refuses `network: host` (an *entitlement* error) | Newer Compose versions build through Bake, which asks for permission to use the host network. Run with `COMPOSE_BAKE=false docker compose ... up -d --build`. |
| Build gets *Killed* | Out of memory. Check `swapon --show`, since swap from step 2 must be active. |
| Site doesn't load at all; Caddy logs show *"Timeout during connect (likely firewall problem)"* | Ports 80/443 aren't open. EC2 → instance → **Security** tab → security group → **Edit inbound rules**: add HTTP and HTTPS rules with source **Anywhere-IPv4** (`0.0.0.0/0`), then `$C restart caddy`. |
| Browser shows a certificate error / Caddy logs ACME errors | Ports 80 and 443 must be open in the security group, and the domain must resolve to the Elastic IP. If Let's Encrypt fails, Caddy retries automatically, and can fall back to ZeroSSL. |
| `/api/health` shows `"llm": "configured"` without a key | A comment on the same line as an empty value: Compose reads `OPENAI_API_KEY=  # text` as the value `# text`. Keep comments on their own line, then `$C up -d backend` (`restart` does not reload `.env`). |
| Answers say the LLM is unavailable | `OPENAI_API_KEY` is missing, or the OpenAI account has no credit. Fix `backend/.env`, then `$C up -d backend` (a plain `restart` does not re-read `.env`). |
| Disk full | `docker system prune -f`. Check usage with `df -h`. |

## 9. Taking it down

1. `docker compose -f deploy/docker-compose.prod.yml down -v` (optional, deletes the data).
2. EC2 → **Terminate** the instance (the disk is deleted with it by default).
3. EC2 → Elastic IPs → **Disassociate**, then **Release** the address. An unattached Elastic IP is still billed.
4. Revoke or rotate the OpenAI key if it was only used for this demo.
