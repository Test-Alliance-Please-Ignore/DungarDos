# Dungardos Deployment Guide

This guide covers deploying the Dungardos Discord bot using Docker.

## Prerequisites

- Docker and Docker Compose installed
- Discord bot token (from [Discord Developer Portal](https://discord.com/developers/applications))
- Neon PostgreSQL database (from [Neon Console](https://console.neon.tech/))
- Anthropic API key (from [Anthropic Console](https://console.anthropic.com/))

## Quick Start

### 1. Configure Environment Variables

Copy the example environment file and fill in your credentials:

```bash
cp .env.example .env
```

Edit `.env` and set the following required variables:

```bash
# Required
POSTGRES_URI=postgresql://user:password@host.neon.tech/database?sslmode=require
BOT_TOKEN=your_discord_bot_token_here
ANTHROPIC_API_KEY=your_anthropic_api_key_here

# Optional (for Cloudflare Vectorize features)
CLOUDFLARE_API_TOKEN=your_cloudflare_api_token_here
CLOUDFLARE_ACCOUNT_ID=your_cloudflare_account_id_here
```

### 2. Initialize Database Schema

The bot requires database tables to be set up. Run this once on your Neon database:

```bash
# Install psql if not already installed
# macOS: brew install postgresql
# Ubuntu: sudo apt-get install postgresql-client

# Apply the schema
psql $POSTGRES_URI < sql/001-init.sql
```

Alternatively, you can run this SQL directly in the Neon console SQL editor.

### 3. Build and Run with Docker Compose

```bash
# Build the Docker image
docker-compose build

# Start the bot
docker-compose up -d

# View logs
docker-compose logs -f bot
```

### 4. Verify the Bot is Running

Check the logs for successful startup:

```bash
docker-compose logs -f bot
```

You should see messages indicating:
- Database pool initialized
- Discord client connected
- Bot is ready

## Docker Commands

### Start the bot
```bash
docker-compose up -d
```

### Stop the bot
```bash
docker-compose down
```

### View logs
```bash
docker-compose logs -f bot
```

### Restart the bot
```bash
docker-compose restart bot
```

### Rebuild after code changes
```bash
docker-compose up -d --build
```

### View resource usage
```bash
docker stats dungardos-bot
```

## Production Deployment

For production deployment, make these changes to `docker-compose.yml`:

### 1. Remove Development Volume Mount

Comment out or remove the volumes section to use the built image instead of live code:

```yaml
# volumes:
#   # Mount code for development (comment out for production)
#   - .:/app
```

### 2. Set Restart Policy

The compose file already includes `restart: unless-stopped` which will:
- Automatically restart on failure
- Start on system boot
- Not restart if manually stopped

### 3. Configure Resource Limits (Optional)

Add resource limits to prevent excessive resource usage:

```yaml
services:
  bot:
    # ... existing config ...
    deploy:
      resources:
        limits:
          cpus: '1.0'
          memory: 2G
        reservations:
          cpus: '0.5'
          memory: 512M
```

## Environment Variables Reference

### Required Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `POSTGRES_URI` | Neon PostgreSQL connection string | `postgresql://user:pass@host.neon.tech/db?sslmode=require` |
| `BOT_TOKEN` | Discord bot token | `MTIzNDU2Nzg5...` |
| `ANTHROPIC_API_KEY` | Anthropic API key for Claude | `sk-ant-api03-...` |

### Optional Variables

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | - | OpenAI API key (if using OpenAI models) |
| `CLOUDFLARE_API_TOKEN` | - | Cloudflare API token for Vectorize |
| `CLOUDFLARE_ACCOUNT_ID` | - | Cloudflare account ID |
| `USE_LOCAL_EMBEDDINGS` | `true` | Use local embedding model vs Cloudflare API |
| `ENABLE_SERVER_VECTORIZE` | `true` | Enable server-wide vectorize indexing |
| `QUIET_MODE` | `false` | Disable bot responses (debug mode) |
| `TOKENIZERS_PARALLELISM` | `false` | Tokenizer parallelism (keep false) |

## Troubleshooting

### Bot won't start

Check logs for errors:
```bash
docker-compose logs bot
```

Common issues:
- Missing environment variables (BOT_TOKEN, POSTGRES_URI, etc.)
- Database connection failed (check POSTGRES_URI)
- Discord token invalid (regenerate from Discord Developer Portal)

### Database connection errors

1. Verify your Neon connection string is correct
2. Check that your IP is allowed (Neon allows all by default)
3. Ensure SSL mode is enabled (`?sslmode=require`)
4. Test connection manually:
   ```bash
   psql "$POSTGRES_URI"
   ```

### Out of memory errors

The bot loads ML models for local embeddings (~500MB). If running on a constrained system:

1. Disable local embeddings:
   ```bash
   USE_LOCAL_EMBEDDINGS=false
   ```

2. Configure Cloudflare Vectorize instead (requires CLOUDFLARE_API_TOKEN and CLOUDFLARE_ACCOUNT_ID)

### Bot is not responding to commands

1. Check the bot has appropriate Discord permissions:
   - Read Messages
   - Send Messages
   - Read Message History
   - Add Reactions

2. Verify Message Content Intent is enabled in Discord Developer Portal

3. Check QUIET_MODE is not enabled

## Updating the Bot

```bash
# Pull latest code
git pull

# Rebuild and restart
docker-compose up -d --build

# Watch logs to verify successful restart
docker-compose logs -f bot
```

## Backup and Restore

### Backup

The bot stores all data in PostgreSQL (Neon). Use Neon's built-in backup features or export:

```bash
pg_dump "$POSTGRES_URI" > backup.sql
```

### Restore

```bash
psql "$POSTGRES_URI" < backup.sql
```

## Monitoring

### View Bot Status
```bash
docker-compose ps
```

### Resource Usage
```bash
docker stats dungardos-bot
```

### Application Logs
```bash
# Follow logs
docker-compose logs -f bot

# Last 100 lines
docker-compose logs --tail=100 bot

# Logs from last hour
docker-compose logs --since 1h bot
```

## Support

For issues or questions:
- Check the main README.md
- Review CLAUDE.md for architectural details
- Check Discord bot permissions
- Verify environment variables are set correctly
