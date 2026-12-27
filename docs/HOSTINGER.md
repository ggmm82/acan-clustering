# Hostinger deployment

Use **compose.hostinger.yaml attached to a verified release**, not the source
template. It contains the exact ACAN image digest tested by CI and needs no build
on the VPS. Both prereleases and stable releases attach this file.

## Prerequisites

Use the Hostinger Docker Manager/Traefik setup already used by RigHaven. It must
have the `websecure` entrypoint, `letsencrypt` certificate resolver, and access to
the Compose project's Docker network. This Compose reuses that reverse proxy;
it does not create another Traefik or publish port 4000 on the VPS.

This deployment has no authentication. Each page receives a distinct session
identifier; training jobs are keyed by both the browser session and that page
identifier. Dataset, model and prediction stores are local to the page, so two
tabs can train on different datasets independently.

## Install

1. Download `compose.hostinger.yaml` and `runtime-manifest.json` from the same
   successful release. Import the Compose into Hostinger Docker Manager, or
   upload it to a dedicated directory on the VPS.
2. Set `ACAN_PROJECT_NAME=acan` and `TRAEFIK_HOST` to the same Hostinger server
   hostname suffix used by RigHaven, for example `srv-123456.hstgr.cloud`.
   With that example the application URL is `https://acan.srv-123456.hstgr.cloud`.
   DNS must route that hostname to the VPS and ports 80/443 must reach Traefik.
3. Set these values in Hostinger's environment editor, or copy
   `config/hostinger.env.example` to `.env` next to the downloaded Compose for
   CLI deployment. No username, password or authentication hash is required.
4. Make the GHCR package readable by the VPS (public package or an appropriate
   registry login configured on the VPS/Hostinger). A GitHub release being public
   does not automatically make its GHCR package public.
5. Deploy via Docker Manager, or use:

   ```sh
   docker compose -f compose.hostinger.yaml config --quiet
   docker compose -f compose.hostinger.yaml up -d
   docker compose -f compose.hostinger.yaml ps
   docker compose -f compose.hostinger.yaml logs --tail 50
   ```

Open the HTTPS URL and use Dati → Modello → Previsione.
The image healthcheck calls the internal `/healthz` endpoint. The browser session
cookie is marked Secure in this deployment, so use HTTPS.

## Operations

- ACAN 14.1 executes both tabular discovery and generative streaming on CPU via
  OpenBLAS/NumPy/SciPy (a GPU is not required). The worker automatically scales
  its concept capacity, hierarchy depth, conditional operator resolution, and
  BLAS thread count (`OPENBLAS_NUM_THREADS`) to the container's cgroup RAM and
  CPU limits (`ACAN_LM_MEMORY` and `ACAN_LM_CPUS`, overridable via
  `ACAN_LM_THREADS`), and supports zero-copy checkpoint I/O and additive
  multi-corpus queue continuation (`warm_start`).
- For corpora of 10–50M tokens, allocate at least **4–8 vCPU** and **8–16 GiB
  RAM** (`ACAN_LM_CPUS=4`, `ACAN_LM_MEMORY=8g` or higher) so the concept graph
  and conditional operator $W_c$ can scale smoothly without memory pressure.
- No Docker socket, privileged container, Redis or separate database is needed
  by ACAN. A single Gunicorn worker owns the in-memory tabular jobs; the
  separate `generative` service persists streaming checkpoints and models on the
  named volume `acan-lm-data`.
- Export model JSON and results before upgrades. Tabular browser sessions are
  local to the tab; for generative projects, keep the worker's named data volume
  and exact image pinned, and pause active training before redeploying.
- Upgrade by deploying the sealed Compose of a newer release while preserving
  the project name and environment values. Roll back with the older release's
  Compose. Do not edit its image to a mutable `latest` tag.
- If Traefik is not connected to the application's project network, connect it
  using the same Hostinger network arrangement as RigHaven. A custom shared
  network must also be explicitly attached to both services.

CI checks the Compose interpolation, sealed digest and checksum. The actual VPS,
DNS, certificate issuance and Hostinger routing must be validated after deployment;
repository CI does not have access to that infrastructure.

For the **Generativo** tab, deploy the single sealed
`compose.generative.hostinger.yaml` attached to the verified release instead of
the frontend-only Compose. It includes both images and the persistent worker
volume, with no Docker profile. Set `ACAN_LM_CPUS` and `ACAN_LM_MEMORY` to match
the host CPU cores and available RAM (see the hardware sizing table in
[acan/MODEL.md](../acan/MODEL.md)), set the private `ACAN_LM_SERVICE_TOKEN`
environment variable, and retain the same project name so the existing data
volume is reused. Download the raw YAML asset; rich-text copy/paste can
introduce invalid non-breaking spaces in the indentation.

### `ACAN_LM_SERVICE_TOKEN is missing a value`

The generative Compose deliberately requires one private internal service key.
Set `ACAN_LM_SERVICE_TOKEN` in the project's environment/`.env` to a random value
of at least 32 characters. The same variable is passed to both services. Reuse
the existing value when updating a working stack. If the editor offers only YAML,
replace both `${ACAN_LM_SERVICE_TOKEN:?Set a private service token}` expressions
with the same quoted private value, and keep that deployment file private. This
is service-to-service authorization, not a human login. Do not post the value in
issues, PRs or chat. A missing-value error happens before images are pulled.
Pause/save any active training before redeploying and retain project/volume names.
