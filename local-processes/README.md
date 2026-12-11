# Local build and VM processes

This directory holds personal, host-specific processes that are intentionally
separate from upstream product scripts. Cherry-pick it as a unit when useful.
Do not put private keys or credentials here.

## Windows CUDA VM build

The host runner starts or reuses the configured Libvirt domain, discovers its
current IPv4 address, verifies the mapped source revision and virtiofs tag,
attaches a temporary qcow2 scratch disk, invokes the Windows build script over
SSH, exports binaries and logs to the host-backed artifact folder, then detaches
and removes the scratch disk.

Run a read-only preflight first:

```sh
python3 local-processes/build_vm.py \
  --profile local-processes/profiles/llama-cpp-turboquant.json --dry-run
```

Run the build only when no other agent is using the VM:

```sh
python3 local-processes/build_vm.py \
  --profile local-processes/profiles/llama-cpp-turboquant.json
```

The profile pins the SSH host-key fingerprint and identity-file path. The runner
does not accept or save an unknown key automatically. For a bridged VM without
QEMU guest agent, it falls back to Libvirt's DHCP-lease and ARP address sources.
It caches the last verified address under the host scratch root and re-verifies
both the pinned key and guest hostname/commit before using it. If discovery and
the cached address both fail, configure the guest agent or a DHCP reservation;
the runner does not scan the subnet.

The qcow2 scratch image is a transient data disk, not an overlay of the VM's raw
system disk. It lives under `/mnt/build/local-processes`; the runner checks free
space and grants the `qemu` group access only to its scratch directory/file.
Windows initializes the new disk only after matching its unique serial. Build
trees, temp files, and logs go there; only the requested executables, DLLs, and a
manifest are copied to the host-backed artifact directory. On a successful run,
the runner detaches and removes the scratch image. If export or detach fails, it
keeps the image and prints its path for recovery.

Project profiles declare the host source root, guest mapping, VM, toolchain,
scratch size, build targets, and artifact paths. Add a new profile rather than
editing the runner for each repository. The current `win11` profile expects the
`turboquant` virtiofs tag to map to this repository and an 8 GiB scratch disk;
the runner refuses to start if host free space cannot cover the configured
scratch size plus its reserve.
The current domain has no QEMU guest-agent channel, so IP discovery uses lease/ARP
fallback. If ARP is stale, configure the guest agent or a DHCP reservation rather
than hard-coding a changing address.

## Starting the RPC server on the peer

`windows/rpc-server-task.bat` is the launcher to use from SSH. It exists because
three Windows behaviours bite in sequence, and each one costs an SSH session:

1. **`start "" /b` shares the SSH session's console.** `rpc-server.bat` runs a
   PowerShell child that holds the server. When the session tears down, Windows
   closes that console under the child, and sshd waits on the session's process
   tree. The peer then accepts the TCP connection on port 22 but never sends a
   banner, so every SSH command fails with "Connection timed out during banner
   exchange" while ping and RDP keep working. The RPC server is not running either.
   A **scheduled task** fixes it: the task scheduler owns the process, so it has no
   console and no parent in the SSH session.

   ```cmd
   schtasks /create /tn llama-rpc-server /tr F:\llama-build\rpc-server-task.bat /sc once /st 23:13 /f
   schtasks /run /tn llama-rpc-server
   ```

   The start time has to be a literal `HH:MM`: `%TIME:10%` does not survive the
   ssh -> cmd -> schtasks quoting, and a time in the past is refused. Compute it on
   the peer with `Get-Date` instead.

2. **`schtasks /tr` with a quoted path and an argument does not survive the
   quoting.** It fails with `ERROR: Invalid argument/option - '--tq-native=1"'`.
   Point the task at the wrapper batch file, which has no arguments, and copy the
   wrapper over with scp.

3. **`call` splits a batch parameter at `=`.** `call rpc-server.bat --tq-native=1`
   reaches the batch as `--tq-native` and `1`, and the option is rejected with
   `unknown option: --tq-native`. Quote it: `call rpc-server.bat "--tq-native=1"`.

Writing the wrapper with `echo` has its own trap: `echo ... --tq-native=1>> file`
is a redirection, and the `1` is consumed as the redirect handle. Copy the file
instead.

After the peer is restarted, check that the server is really up:

```cmd
netstat -ano | findstr :50052
```

