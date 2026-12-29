---
name: pcss-cluster
description: Connect to the PCSS Eagle HPC cluster over SSH, run commands there and copy files to the grant's project_data. Use whenever a task needs Eagle (ssh.hpc.pcss.pl), Slurm jobs, cluster storage, or when a connection to the cluster fails.
---

# Connect to PCSS Eagle

Eagle's login host is **`ssh.hpc.pcss.pl`**. It replaced `eagle.man.poznan.pl`
in December 2026. Jobs run through Slurm; the login host is only for editing,
submitting and copying files.

## Settings

The connect scripts read `.env.test`, or `.env` when there is no `.env.test`, from the
repo root. Copy `.env.example` to `.env` and fill it in. `.env` is git-ignored;
never commit it or print its values.

| Variable          | Meaning                                                                 |
| ----------------- | ----------------------------------------------------------------------- |
| `USERNAME`        | Cluster login.                                                          |
| `CLUSTER_ADDRESS` | `ssh.hpc.pcss.pl`.                                                      |
| `SERVICE_ID`      | Grant ID, e.g. `pl1234-01`. Grant storage is `~/<SERVICE_ID>/project_data`. |
| `SSH_KEY_FILE`    | Optional path to the private key, e.g. `~/.ssh/id_ed25519_pcss`.        |
| `SSH_KEY`         | Optional key contents, used only without `SSH_KEY_FILE`. Avoid.         |
| `CLUSTER_IP`      | Optional IP, used only when `CLUSTER_ADDRESS` does not resolve.         |

The key must be an ed25519 key whose public half is registered at
<https://pcss.plcloud.pl/> (top-right icon → **Edit profile** → **SSH public
key**). Never read, print, copy or upload the private key.

## Run a command

Run the scripts with Git Bash (`bash`), also on Windows:

```bash
bash scripts/connect_to_cluster.sh hostname            # check the connection
bash scripts/connect_to_cluster.sh squeue --me         # your Slurm jobs
bash scripts/connect_to_cluster.sh 'ls ~ && df -h ~'   # quote a command line with && or |
```

In PowerShell, `scripts\connect_to_cluster.ps1` does the same with the same
`.env`. If running scripts is disabled, start it with
`powershell -ExecutionPolicy Bypass -File scripts\connect_to_cluster.ps1 hostname`.

Without arguments it opens an interactive shell, which an agent cannot use:
always pass a command. The first login after a while can take 20–30 seconds,
so allow at least a minute before treating it as hung.

Read-only commands (`hostname`, `squeue`, `sinfo`, `ls`, `df`, `cat`) are fine
to run. Ask the user before anything that changes the cluster: `sbatch`,
`scancel`, `rm`, `mv`, writing files or uploading.

## Copy files

There is no upload script yet. For small files, pipe them through the connect
script, for example
`bash scripts/connect_to_cluster.sh 'cat > ~/<SERVICE_ID>/project_data/<path>' < file`.
The login host has internet access, so download public data and models there
directly instead of uploading them. Home is only about 1 GB, so large data
always goes under `~/<SERVICE_ID>/project_data`.

## Unlocking the key

The scripts never ask for the passphrase, so a passphrase-protected key must be
loaded into ssh-agent first.

- **Windows:** the scripts call Windows' own `ssh.exe`/`scp.exe`, which use the
  Windows `ssh-agent` service. Check with
  `/c/Windows/System32/OpenSSH/ssh-add.exe -l`. If the key is missing, ask the
  user to run `ssh-add "$HOME\.ssh\id_ed25519_pcss"` in PowerShell; it asks for
  the passphrase, so the agent cannot do it. The service itself is enabled once
  in an administrator PowerShell with
  `Set-Service ssh-agent -StartupType Automatic; Start-Service ssh-agent`.
- **Linux, macOS, WSL:** `eval "$(ssh-agent -s)"` and
  `ssh-add ~/.ssh/id_ed25519_pcss` in the same shell.

Git Bash's own `ssh` cannot reach the Windows agent. Use the scripts, or
`/c/Windows/System32/OpenSSH/ssh.exe`, rather than plain `ssh` in Git Bash.

## Troubleshooting

| Symptom | Cause and fix |
| ------- | ------------- |
| `Could not resolve hostname ssh.hpc.pcss.pl` | The network's name server does not know the host (seen on the PUT network). Set `CLUSTER_IP` in `.env`; the scripts then connect to the IP but still check the host key for `ssh.hpc.pcss.pl`. Look up the IP elsewhere with `nslookup ssh.hpc.pcss.pl`. |
| Connection to `eagle.man.poznan.pl` times out | Old address. Use `ssh.hpc.pcss.pl`. |
| `Permission denied (publickey)` | The key is not registered in the portal, or is not unlocked in ssh-agent (see above). |
| `Host key verification failed` | The server's key differs from the one in `~/.ssh/known_hosts`. Stop and tell the user; do not remove the entry yourself. |
| A notice says login access to Eagle is disabled | It can stay up after access returns. If your command's output follows it, you are logged in. |
