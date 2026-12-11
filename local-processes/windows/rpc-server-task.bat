@echo off
rem The RPC server, started by the llama-rpc-server scheduled task on the peer.
rem
rem Why a wrapper instead of pointing the task at rpc-server.bat directly:
rem "schtasks /tr" with a quoted path and an argument does not survive the
rem ssh -> cmd -> schtasks quoting, and it fails with
rem "ERROR: Invalid argument/option - '--tq-native=1"'".
rem
rem Why the argument is quoted: "call" splits a batch parameter at "=", so an
rem unquoted "--tq-native=1" reaches rpc-server.bat as "--tq-native" and "1",
rem and the option is rejected with "unknown option: --tq-native".
rem
rem Why a scheduled task and not "start /b": "/b" shares the SSH session's
rem console. rpc-server.bat runs a PowerShell child that holds the server, and
rem when the session tears down Windows closes that console under the child,
rem which wedges sshd on the peer - the TCP connection is accepted but no
rem banner ever arrives. The task scheduler owns the process, so it has no
rem console and no parent in the SSH session.
rem
rem GGML_TQ_NATIVE is set by rpc-server.bat itself: the decision is made by
rem the server process, so it has to be set here, not on the client.
cd /d F:\llama-build
call rpc-server.bat "--tq-native=1"
