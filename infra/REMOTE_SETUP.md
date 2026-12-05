# Lab GPU server setup

## Authentication prerequisite

The canonical host is `satyam@143.248.201.62` on port `22`. Start it through VS Code Remote SSH and enter the password only in VS Code's secure prompt. Do not store passwords, private keys, or access tokens in this repository.

Direct noninteractive shell access is not assumed. Remote bootstrap commands should be run from the authenticated VS Code terminal unless key-based access is configured later.

## Server root contract

The canonical server project root is `/rhome/satyam/projects/georeuse-vla`. The bootstrap script rejects `/`, the account home directory itself, and relative paths. Every GeoReuse dataset, checkpoint, cache, environment, run, log, temporary file, and source checkout must remain beneath `/rhome/satyam`.

```text
<server-root>/
  repo/          synced source tree
  data/          benchmark datasets
  checkpoints/   model weights
  runs/          immutable run outputs
  artifacts/     summarized portable outputs
  logs/          scheduler and bootstrap logs
  envs/          environment prefixes/exports
  third_party/   pinned external repositories
  cache/
    huggingface/
    torch/
    triton/
  tmp/           project-scoped temporary files
```

## Bootstrap

Run the complete setup from a local VS Code terminal:

```bash
./scripts/setup_gpu_server.sh
```

Enter the password only in the terminal prompt. The script opens a temporary SSH control connection, bootstraps the directory tree, syncs source, runs the server doctor, fetches its JSON output, and closes the control connection.

The scripts are idempotent and do not delete remote files. `sync_to_server.sh` excludes data, checkpoints, runs, artifacts, caches, and secrets.

## Inventory to record

- hostname and OS;
- GPU model/count/VRAM and driver;
- CPU and RAM;
- filesystem capacities and quotas;
- CUDA toolkit and container runtime;
- Slurm/PBS/LSF availability and partitions/queues;
- Conda/Micromamba/uv availability;
- outbound network policy;
- approved locations for checkpoints, datasets, caches, and run outputs.

Save the doctor output under `artifacts/server-doctor.json` and copy it back to the local control workspace.
