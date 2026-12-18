+++
title = 'Werewolf over gRPC'
date = '2026-11-11'
draft = false
topic = 'Systems'
tags = ['distributed-systems', 'grpc', 'asyncio', 'mtls', 'python']
summary = 'Multiplayer Werewolf over async gRPC streams, with mutual TLS tying each player to a certificate and Linux user.'
role = ''
team = 1
github = 'https://github.com/imello17/werewolf-grpc'
website = ''
link = ''
+++

## Overview

A text-based Werewolf (Mafia) game built as a small distributed system. Each player is a separate OS process,
optionally a separate Linux user, connected to a moderator server over **gRPC bidirectional streaming on HTTP/2**:
one long-lived stream per player carries chat, votes, night actions and game events.

The interesting part isn't the game; it's the communication layer underneath it, and making that layer survive
slow, idle, misbehaving and malicious clients.

## What I did

- **A communications library** (`comms.py`) that wraps gRPC behind a small API: send to one player, multicast to
  a group (for example the wolves' private night chat), or broadcast to everyone. The game server and client never
  touch a gRPC symbol directly; all traffic rides a single `Play()` RPC defined in a `.proto` contract.
- **Thread-per-stream → async I/O.** The first version gave each player stream its own thread from a fixed pool.
  Another developer found that enough idle connections could exhaust the pool and lock real players out. I
  rewrote the library on `grpc.aio` and `asyncio`: one event loop, one coroutine per stream.
- **Robustness limits:**
  - A player must join within 10 seconds.
  - Names must be unique and validated.
  - Messages over 4 KB are rejected, and chat is limited to one line per 0.25 s.
  - Each player has a bounded outbound queue, so a client that falls behind is disconnected instead of growing
    memory.
  - HTTP/2 keepalive pings detect dead TCP connections.
  - A disconnected player is removed cleanly, and their role is revealed.
- **Mutual TLS.** A small CA script issues a certificate per player. The in-game name comes from the certificate,
  and each private key is readable only by its own Linux user.
- **Game logic:** night and day phases, wolf voting, and two extra roles: a doctor who can protect a player and a
  jester who wins by being voted out.
- **Tooling:** a scripted 7-player demo game played by bots over mTLS, and a stress test that reproduces the
  idle-stream starvation bug against a running server.

## Results

With TLS enabled, the attacks the plaintext version allows are shut down:

- Sniffing the wolves' night chat on the wire now shows only ciphertext.
- Connecting without a certificate, or with one from a different CA, fails the TLS handshake.
- Joining with a valid certificate but claiming someone else's name is rejected with `PERMISSION_DENIED`.
- One Linux user can't use another player's key, because each key file is readable only by its owner.
- A flood of idle streams without certificates is rejected before the game logic ever runs.

The stress test reproduces the idle-stream starvation scenario: it opens many idle streams, checks whether a real
player can still join, and samples the server's OS thread count.

## What I'd do next

- Certificate revocation: today a leaked player key stays valid until it expires.
- Per-identity stream limits, since a player with a valid certificate can still open many streams (each one is at
  least attributable to them).
