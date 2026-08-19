# Orika deployment

## Runtime boundary

Orika runs as an isolated Compose project named `orika`. It owns the `orika-network` bridge
network and the `orika-data` volume. The approved Toraxia deployment publishes an isolated Nginx
proxy container on HTTPS port `8001`, immediately after NeoCity's host port `8000`. The Flask
application is reachable only inside the Orika network.
The default image deliberately uses CPU-only PyTorch so it remains portable and does not install
several gigabytes of CUDA libraries on an unverified host. GPU support requires a separately
validated image and a confirmed compatible GPU/runtime on Toraxia.

## Approved production inputs

- Direct URL: `https://178.238.226.71:8001` using the existing Let's Encrypt IP certificate.
- Host port `8001`, confirmed free before deployment.
- The custom blast-hole model `best.pt`, versioned in this repository. A clean Docker volume is
  initialized automatically from that model. Existing volume models are preserved so training
  results are not overwritten during restarts or rebuilds.
- Public access without application or reverse-proxy authentication, explicitly approved for
  this deployment.

No application secrets are currently required. Do not store SSH keys, registry credentials, or
TLS private keys in this directory or in Compose environment files.

## Local validation

```text
docker compose config
docker compose build
docker compose up -d
docker compose ps
```

Verify `http://127.0.0.1:5000/` and `http://127.0.0.1:5000/status`, then run detection against the
two files in `static/`. The expected verified results at confidence `0.15` are 84 accepted
barrenos for `demo1.jpg` and 448 for `demo2.jpg`, with no filter rejections.

## Production shape

Use `docker-compose.prod.yml` and the dedicated remote directory `/home/sistemas/orika`. The proxy
mounts the host certificate tree read-only and reloads itself hourly so renewed short-lived IP
certificates are adopted without changing the host Nginx configuration or its renewal job.
Verify the HTTPS endpoint from outside the server without disabling certificate validation.

The deployment must not use `docker compose down` outside the Orika directory, `--remove-orphans`
against another Compose project, or shared NeoCity names, networks, ports, or volumes.
