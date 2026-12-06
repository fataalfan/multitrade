# Panduan Deploy Otomatis via GitHub Actions (Semantic Version + GHCR + SSH ke VPS)

Alur CI/CD ini membuat Anda **cukup `git push` dari PC Windows**:
1. **GitHub Actions** otomatis menentukan **Semantic Version (`vX.Y.Z`)** & membuat Git tag rilis.
2. **GitHub Actions** membangun 2 Docker Image terpisah (`mt5` berbasis `Wine 10 + KasmVNC + MT5 Terminal + RPyC` dan `mt5-bot` berbasis `Linux Python native`) lalu mengunggahnya ke **GHCR (`ghcr.io`)** dengan tag versi `vX.Y.Z`.
3. **GitHub Actions** otomatis **SSH ke VPS**, memperbarui `BOT_IMAGE`, `MT5_IMAGE`, & `BOT_VERSION` di `/opt/mt5-bot/.env`, men-pull image versi terbaru, dan me-restart container — **tanpa source code sedikit pun di VPS**!

---

## Langkah 1 — Siapkan VPS (Hanya 1x Saja)

Login SSH ke VPS Anda (`ubuntu@...`):
```bash
ssh ubuntu@IP_VPS_ANDA
```

Jalankan perintah berikut sebagai root/sudo:
```bash
# 1. Firewall: hanya SSH (22), HTTP (80), HTTPS (443)
sudo ufw allow OpenSSH
sudo ufw allow 80/tcp
sudo ufw allow 443/tcp
sudo ufw --force enable

# 2. (Opsional jika RAM <= 4GB) Swap 2GB
sudo fallocate -l 2G /swapfile && sudo chmod 600 /swapfile && sudo mkswap /swapfile && sudo swapon /swapfile
echo '/swapfile none swap sw 0 0' | sudo tee -a /etc/fstab

# 3. Install Docker & izinkan user ubuntu memakai docker tanpa sudo
curl -fsSL https://get.docker.com | sudo sh
sudo usermod -aG docker $USER

# 4. Buat folder bersih /opt/mt5-bot (hanya untuk .env & docker-compose.yml)
sudo mkdir -p /opt/mt5-bot
sudo chown -R $USER:$USER /opt/mt5-bot
```
Logout lalu login SSH ulang (`exit` → `ssh ubuntu@IP_VPS_ANDA`) agar grup `docker` aktif.

---

## Langkah 2 — Buat SSH Key Khusus Deploy di VPS
Di VPS (sebagai user `ubuntu`), buat keypair khusus untuk GitHub Actions:
```bash
ssh-keygen -t ed25519 -C "github-actions-deploy" -f ~/.ssh/github_deploy -N ""
cat ~/.ssh/github_deploy.pub >> ~/.ssh/authorized_keys
chmod 600 ~/.ssh/authorized_keys
cat ~/.ssh/github_deploy
```
Salin **seluruh output private key** (`-----BEGIN OPENSSH PRIVATE KEY-----` sampai `-----END OPENSSH PRIVATE KEY-----`) untuk dimasukkan ke GitHub Secret pada langkah berikutnya.

---

## Langkah 3 — Isi `.env` Rahasia di VPS (`/opt/mt5-bot/.env`)
Masih di VPS, buat file `.env`:
```bash
nano /opt/mt5-bot/.env
```
Isi dengan kredensial Anda (baris `BOT_IMAGE` & `BOT_VERSION` nanti akan diperbarui otomatis oleh GitHub Actions setiap deploy):
```env
VPS_DOMAIN=bot.domainanda.com
WEB_USERNAME=admin
WEB_PASSWORD=isi_password_web_yang_kuat
WEB_DASHBOARD_TOKEN=isi_token_rahasia_minimal_32_karakter
VNC_PASSWORD=isi_password_vnc_yang_kuat

WEB_HOST=0.0.0.0
WEB_PORT=8000

GEMINI_API_KEY=isi_gemini_api_key_anda

MT5_SYMBOL=XAUUSD
MT5_MAGIC=20261204
MT5_LOGIN=12345678
MT5_PASSWORD=password_mt5
MT5_SERVER=HFMarketsGlobal-Demo4
MT5_PATH=C:\Program Files\MetaTrader 5\terminal64.exe

DEMO_ONLY=true
DRY_RUN=false
ACCOUNT_TZ_OFFSET_HOURS=7
```
*(Pastikan DNS A Record `bot.domainanda.com` sudah diarahkan ke `IP_VPS_ANDA`.)*

---

## Langkah 4 — Push Project ke GitHub & Set Secrets

### 4A. Push dari PC Windows ke GitHub Repo Baru (Private/Public)
Di PowerShell Windows:
```powershell
cd C:\Users\USER\.gemini\antigravity\scratch\mt5-xauusd-agent-bot
git init
git branch -M main
git add .
git status   # Pastikan .env, .venv/, data/*.db TIDAK ikut ter-stage!
git commit -m "chore: initial release v1.0.0"
git remote add origin https://github.com/USERNAME_ANDA/NAMA_REPO.git
git push -u origin main
```

### 4B. Tambahkan Secrets di GitHub Repository
Buka GitHub Repo Anda → **Settings → Secrets and variables → Actions → New repository secret**, lalu tambahkan:
1. `VPS_HOST` = `<IP_PUBLIC_VPS_ANDA>`
2. `VPS_USER` = `ubuntu` (sesuai user SSH Anda)
3. `VPS_SSH_KEY` = isi private key `~/.ssh/github_deploy` dari Langkah 2
4. *(Opsional)* `VPS_PORT` = `22` (jika SSH tidak pakai port 22)

Setelah secrets disimpan, buka tab **Actions** di GitHub → klik workflow **Build SemVer Image & Deploy to VPS** → **Re-run all jobs** (atau lakukan `git commit --allow-empty -m "chore: trigger first deploy" && git push`).

---

## Langkah 5 — Cara Kerja Semantic Versioning Saat Push
Setiap kali Anda melakukan `git push origin main`:
- Commit normal / `fix: ...` → **PATCH** otomatis naik (`v1.0.0` → `v1.0.1` → `v1.0.2`).
- Commit berawalan `feat: ...` atau `[minor]` → **MINOR** otomatis naik (`v1.0.2` → `v1.1.0`).
- Commit berisi `[major]` atau `BREAKING CHANGE:` → **MAJOR** otomatis naik (`v1.1.0` → `v2.0.0`).
- Tag manual (`git tag v1.5.0 && git push origin v1.5.0`) → langsung mem-build dan men-deploy versi `v1.5.0`.

Versi aktif akan langsung terlihat di **sidebar kiri Web Dashboard** (`MT5 Control Panel · vX.Y.Z`).

---

## Langkah 6 — Login MT5 Pertama Kali (1x Saja) & Buka Web Dashboard
Setelah deploy pertama selesai (tunggu 2–3 menit pada boot pertama agar container `mt5` selesai mengunduh dan memasang MT5 secara otomatis ke volume `mt5_config`):
1. Dari PowerShell PC Windows, buka SSH tunnel ke KasmVNC:
   ```powershell
   ssh -L 3000:127.0.0.1:3000 ubuntu@IP_VPS_ANDA
   ```
2. Buka `http://localhost:3000`, login KasmVNC dengan username `admin` dan password `VNC_PASSWORD` dari `.env`. Di layar desktop Wine, terminal MetaTrader 5 sudah otomatis terpasang — cukup login ke akun broker Anda, buka chart `XAUUSD`, dan pastikan tombol **Algo Trading** menyala hijau.
3. Setelah selesai, buka Web Dashboard dari mana saja (HP/Laptop):
   ```
   https://bot.domainanda.com
   ```
   Lalu masukkan `WEB_DASHBOARD_TOKEN`.

---

## Rollback Cepat ke Versi Sebelumnya (Jika Perlu)
Jika ingin kembali ke versi lama (misal `v1.0.1`):
```bash
cd /opt/mt5-bot
sed -i 's|^BOT_IMAGE=.*|BOT_IMAGE=ghcr.io/username_anda/nama_repo:1.0.1|' .env
docker compose up -d
```
