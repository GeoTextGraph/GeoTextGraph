# Open an SSH session on the PCSS Eagle login host, or run one command there.
#
#   .\scripts\connect_to_cluster.ps1                   # interactive shell
#   .\scripts\connect_to_cluster.ps1 squeue --me       # run a command
#   .\scripts\connect_to_cluster.ps1 'ls ~ && df -h ~' # quote a command line with && or |
#
# If running scripts is disabled on this computer, use:
#   powershell -ExecutionPolicy Bypass -File scripts\connect_to_cluster.ps1 hostname
#
# Reads USERNAME and CLUSTER_ADDRESS, and optionally SSH_KEY_FILE, SSH_KEY and
# CLUSTER_IP, from .env.test, or from .env when there is no .env.test, like
# scripts/connect_to_cluster.sh. See .agents/skills/pcss-cluster/SKILL.md.
# Works in Windows PowerShell 5.1 and PowerShell 7.

$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$envFile = Join-Path $root '.env.test'
if (-not (Test-Path -LiteralPath $envFile)) { $envFile = Join-Path $root '.env' }
if (-not (Test-Path -LiteralPath $envFile)) {
    Write-Error "neither .env.test nor .env found in $root (copy .env.example to .env and fill it in)"
}

# Read KEY=value lines like a shell would: values may be quoted, a quoted value
# may span several lines (SSH_KEY), and text after # outside quotes is a comment.
function Read-EnvFile([string]$path) {
    $settings = @{}
    $lines = [System.IO.File]::ReadAllLines($path)
    for ($i = 0; $i -lt $lines.Count; $i++) {
        $line = $lines[$i].TrimEnd("`r")
        if ($line -notmatch '^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$') { continue }
        $name, $rest = $Matches[1], $Matches[2]
        if ($rest.StartsWith('"') -or $rest.StartsWith("'")) {
            $quote = $rest[0]
            $text = $rest.Substring(1)
            while ($text.IndexOf($quote) -lt 0 -and $i + 1 -lt $lines.Count) {
                $i++
                $text += "`n" + $lines[$i].TrimEnd("`r")
            }
            $end = $text.IndexOf($quote)
            if ($end -ge 0) { $text = $text.Substring(0, $end) }
            $settings[$name] = $text
        } else {
            $settings[$name] = ($rest -replace '\s+#.*$', '').Trim()
        }
    }
    return $settings
}

$settings = Read-EnvFile $envFile
foreach ($required in 'USERNAME', 'CLUSTER_ADDRESS') {
    if (-not $settings[$required]) { Write-Error "$required is not set in $envFile" }
}
$address = $settings['CLUSTER_ADDRESS']

# Windows' own OpenSSH uses the key unlocked in the Windows ssh-agent service.
$ssh = Join-Path $env:SystemRoot 'System32\OpenSSH\ssh.exe'
if (-not (Test-Path -LiteralPath $ssh)) { $ssh = 'ssh' }
$sshOptions = @('-o', 'ServerAliveInterval=60')

# The key: SSH_KEY_FILE (a path), else SSH_KEY (the key's contents), else
# ssh-agent and the default keys.
$temporaryKey = $null
try {
    if ($settings['SSH_KEY_FILE']) {
        $keyFile = $settings['SSH_KEY_FILE'] -replace '^~', $HOME
        if (-not (Test-Path -LiteralPath $keyFile)) {
            Write-Error "SSH_KEY_FILE $($settings['SSH_KEY_FILE']) does not exist"
        }
        $sshOptions += @('-i', $keyFile, '-o', 'IdentitiesOnly=yes')
    } elseif ($settings['SSH_KEY']) {
        # OpenSSH refuses a key file that other users can read, so only the
        # current user gets access. The file is removed when the script ends.
        $temporaryKey = [System.IO.Path]::GetTempFileName()
        $me = [System.Security.Principal.WindowsIdentity]::GetCurrent().Name
        icacls $temporaryKey /inheritance:r /grant:r "${me}:(R,W)" | Out-Null
        [System.IO.File]::WriteAllText($temporaryKey, $settings['SSH_KEY'].Replace("`r", '') + "`n")
        $sshOptions += @('-i', $temporaryKey, '-o', 'IdentitiesOnly=yes')
    }

    # Some networks' name servers do not know the login host. CLUSTER_IP is used
    # only then; the host key is still checked against CLUSTER_ADDRESS.
    if ($settings['CLUSTER_IP']) {
        try {
            [System.Net.Dns]::GetHostAddresses($address) | Out-Null
        } catch {
            [Console]::Error.WriteLine("$address does not resolve here; connecting to $($settings['CLUSTER_IP'])")
            $sshOptions += @('-o', "HostName=$($settings['CLUSTER_IP'])", '-o', "HostKeyAlias=$address")
        }
    }

    & $ssh @sshOptions "$($settings['USERNAME'])@$address" @args
    $code = $LASTEXITCODE
} finally {
    if ($temporaryKey) { Remove-Item -LiteralPath $temporaryKey -Force -ErrorAction SilentlyContinue }
}
exit $code
