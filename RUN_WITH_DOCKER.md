# Run the Energy Scheduling Assistant with Docker

The whole application (nine agents, forecasting, optimization, reports, project documentation and
sample datasets) runs in one container. Nothing else needs to be installed except Docker.

## 1. Install Docker

- Windows / Mac: install **Docker Desktop** from https://www.docker.com/products/docker-desktop and start it.
- Linux: install Docker Engine and the Compose plugin (`sudo apt install docker.io docker-compose-v2`).

Give Docker at least **2 GB of memory** (Docker Desktop → Settings → Resources).

## 2. Start the application

Unzip the project, open a terminal in the unzipped folder (the one that contains `Dockerfile`) and run:

```bash
docker compose up -d --build
```

The first build downloads Python and the libraries and takes about 3–5 minutes. Later starts take a few seconds.

Open **http://localhost:8501** in a browser.

## 3. Everyday commands

| What | Command |
|---|---|
| Stop | `docker compose down` |
| Start again | `docker compose up -d` |
| See the logs | `docker compose logs -f` |
| Check it is healthy | `docker ps` (status shows `healthy`) |
| Rebuild after changing the code | `docker compose up -d --build` |
| Delete the saved run history as well | `docker compose down -v` |

Run history, approvals and audit records are stored in the Docker volume `energy-data`, so they are kept
when the container is stopped, restarted or rebuilt.

## 4. Without Docker Compose

```bash
docker build -t energy-scheduling-assistant:1.0 .
docker run -d -p 8501:8501 -v energy-data:/app/data/app --name energy-scheduling-assistant energy-scheduling-assistant:1.0
```

## 5. Using a different port

If port 8501 is already in use, change the left number in `docker-compose.yml`, for example `"8080:8501"`,
and open http://localhost:8080.

## 6. Running the tests inside the container

```bash
docker compose exec -u app app python -m pip install --user pytest
docker compose exec -u app app python -m pytest -q
```
