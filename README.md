# drums-agentenv

Drums desktops for AgentEnv. Your task set keeps running through AgentEnv as it does today. Only the desktop (the
computer env) moves to Drums, where it is restored from a snapshot of a running desktop instead of booted.

## Quickstart

You need a Linux machine where your AgentEnv project already runs on local Docker, Python 3.11.4 or later, the
endpoint URL from your Drums contact, and a key from the API keys page at console.drums.run (it starts with
`drums_sk_`).

**1. Install**, into the environment that runs `agent-env`:

```sh
pip install drums-agentenv
```

**2. Log in.** Paste the key when asked. It isn't shown, and it is saved for your user only
(`~/.config/drums-agentenv/credentials.json`, mode 600) after the endpoint accepts it. Login then checks this
machine, the host and one desktop, and says what to fix.

```sh
drums-agentenv login --url https://drums.example.com
```

**3. Run** tasks as you do today, with `--env-sandbox drums`:

```sh
agent-env task run --id @local/~/YOUR-FOLDER/benchlab-solve-mb-10 --env-sandbox drums
```

If anything fails later, `drums-agentenv doctor` makes the same checks as login, with the saved key.

`--env-sandbox drums` moves only the desktops. Your agent, graders and other containers stay on local Docker. No
`.agentenv/config.toml` change is needed to run on Drums.

`--k N` runs the task N times, but AgentEnv's local runner runs 2 at a time unless your config sets more workers. To
run up to 128 at once, put this in `.agentenv/config.toml` (if it already has a `[runner]`, set `workers` there):

```toml
[runner]
impl = "agent_env.runner.local_runner:LocalRunner"

[runner.config]
workers = 128
```

Instead of logging in, you can set both in the environment, which wins over the saved login:

```sh
export DRUMS_URL=https://drums.example.com
read -rs DRUMS_TOKEN && export DRUMS_TOKEN     # paste the key; not echoed or kept in history
```

A `[sandbox.providers.drums.config]` section in `.agentenv/config.toml` wins over both.

## What a host serves

A host serves the computers it has templates for, a template for each task's settings. `drums-agentenv templates`
lists them, and `drums-agentenv quickstart --no-run` lists which of your tasks are ready on the host. Any other task
stops at its desktop step with a message that names the computer it needs. Run it on local Docker:
`--env-sandbox local`.

## If something fails

Every failure says what happened and what to do next. The common ones:

- **The key is refused**: run `drums-agentenv login` again with the whole `drums_sk_` key, or make a new one on the
  API keys page at console.drums.run. If `DRUMS_TOKEN` is set, it wins over the saved key.
- **The host can't be reached**: it may be stopped. Ask your Drums contact to start it.
- **Docker isn't running**: start it (`sudo systemctl start docker`). AgentEnv still runs your agent and graders in
  local Docker.
- **The AgentEnv version is untested**: `login` and `doctor` name the installed version and the tested ones
  (0.9.1497, 0.9.1683, 0.9.1714). `pip install agentenv-framework==0.9.1714` installs the latest tested one.
- **The host is full**: a new desktop waits up to 120 s for room (`busy_wait_s` in the provider config), then fails
  with how many desktops the host is running. If it is still waiting after 15 s, it says so, once for the whole run.
  Run fewer at once (a lower `--k`, or `--max-concurrency` on `agent-env eval run`), or wait for running tasks to
  finish.
- **A container can't reach the host**: a proxy or firewall on this machine blocks containers' outbound HTTPS to the
  endpoint. Allow it. `login` and `doctor` check this from a throwaway container.
- **The task's computer isn't served, or the host lacks a template**: the message names the computer and what the host
  serves. Run the task with `--env-sandbox local`, or ask your Drums contact.

## Commands

| | |
|---|---|
| `drums-agentenv login` | checks the key against the endpoint and saves both for this user, then makes the checks `doctor` makes (`--no-checks` skips them; `logout` forgets the login) |
| `drums-agentenv doctor` | this machine (Python, AgentEnv, Docker), the key, the host and its templates, then one desktop: create, driver port from here and from a container, reset, delete |
| `drums-agentenv quickstart` | everything `doctor` checks, which of your tasks are ready on the host, one task end to end |
| `drums-agentenv compare` | the same tasks on local Docker and on Drums, side by side |
| `drums-agentenv templates` | the templates on the endpoint, the images they serve and the environment each one bakes in |
| `drums-agentenv push-image [IMAGE]` | your computer image to ready templates |
| `drums-agentenv import-status NAME` | where an import is |
| `drums-agentenv bench all\|eval\|load\|variants` | an eval pass, a rollout load and forked variants, on your machine, on AgentEnv sandboxes |

They find the endpoint and key in this order: `--url`/`--token`, the `drums` section of `.agentenv/config.toml`,
`DRUMS_URL`/`DRUMS_TOKEN`, the saved login. That is the order the provider uses too.

## Compare with local Docker

```sh
drums-agentenv compare --ready 10 --scripted                 # 10 ready tasks that call no model
drums-agentenv compare TASK-ID TASK-ID -- --agent-model MODEL  # after --: passed to every agent-env task run
```

`compare` runs each task with `agent-env task run`, first all on local Docker, then all on Drums, 4 at a time on each
(`--concurrency`). It prints one column per provider: tasks, passed, graded but not passed, infra failures, desktop
ready p50 and p99, and wall-clock. Tasks that call a model call it on both providers, so they cost twice. Logs and
per-run results go to `./drums-compare-TIME/summary.json`.

## Benchmark on your machine

`drums-agentenv bench` measures AgentEnv sandboxes on your machine with the tasks of the Cua Driver Bench bundle. You
need what the bundle's README sets up (Docker, a registry on localhost:5000, AgentEnv, the bundle and its task pack),
the endpoint URL from your Drums contact, and a key from the API keys page at console.drums.run.

```sh
pip install drums-agentenv                             # into the environment that runs agent-env
drums-agentenv login --url https://drums.example.com   # once; paste the key when asked
cd ~/YOUR-FOLDER                                       # the bundle's folder
agent-env run . --task benchlab-solve-mb-10            # once, so AgentEnv has the bundle's desktop

drums-agentenv bench all --stacks drums,local          # the three below, then one table with every row
```

Or one at a time:

```sh
drums-agentenv bench eval --stacks drums,local      # 3 scripted tasks x 334 runs, 100 at once, via agent-env
drums-agentenv bench load --stacks drums,local      # 2,000 short rollouts, 100 at once: create, 10 steps, delete
drums-agentenv bench variants --stacks drums,local  # one task state taken to 16 variants, each verified
```

The comments above are the defaults, and `--help` shows every option. `--stacks` lists the stacks to compare by their
AgentEnv sandbox names: `drums`, `local` for local Docker, or any your `.agentenv/config.toml` declares (default:
`drums`). Each stack runs and gets its own rows. It is not `agent-env`'s `--env-sandbox`, where a comma means a
fallback chain: bench refuses `--env-sandbox` and points to `--stacks`. Each command runs every arm that applies:

- `eval`: one pass per stack, with agents and graders on local Docker.
- `load`: fresh desktops on each stack, then on `drums` one desktop per worker, reset in place between rollouts.
- `variants`: 16 fresh desktops (`scratch`) on each stack, and one desktop forked into 16 (`fork`) on a stack that can
  fork, such as `drums`. Elsewhere the table says "no fork on this stack".

`--arm` runs a subset: `bench load --arm fresh`, `bench variants --arm scratch`. `--runs 3` runs three rounds. Each
round runs every stack and arm once, in the first round's order rotated by one per round, with reset in place always
last and 60 s between runs (`--gap-s`). The order is printed before the first run. For a quick look, lower the counts:
`--n 20 --concurrency 10` for load, `--k 2` for eval.

Each command prints one table, a row per stack and arm, with median [min-max] over the rounds, and writes the raw
records (one line per rollout, trial or variant), `summary.json` (with the order) and `table.md` to
`~/drums-bench/COMMAND-STACKS-TIME/`. Every failure is counted and classed as setup (before the desktop was ready) or
infrastructure (after), never dropped. A stack name AgentEnv doesn't know, or Docker not answering when the run needs
it, stops the command before anything starts.

- `variants` checks each variant in the bench's grader container, on local Docker. It reads IR-01's values from your
  bundle's task pack, and stops before anything starts if they aren't the ones its 16 variants were written for.
- `eval` reads your `.agentenv/config.toml` and never writes it: each run uses a copy, chosen with `AGENT_ENV_CONFIG`,
  where `[sandbox] default` is that run's stack, `agent_default` is `local`, and the runner is AgentEnv's LocalRunner
  with 128 workers.
- `load` starts every rollout at once, from one process. Rollouts that start together tend to stay in step and queue
  for that process's CPU, so one run's ready times can be well above another's. Compare medians over `--runs 3`.

## Agents in a container

AgentEnv runs the agent in a container on this machine and gives it the desktop's MCP URL. Port URLs from a Drums
endpoint (`https://...`) are used as they are. Port URLs on loopback (a drumsd on this machine, or an ssh tunnel to
one) become `host.docker.internal`, and the provider relays each desktop port from the Docker bridge (172.17.0.1) to
127.0.0.1 while the desktop lives. `container_reach` in the provider config (or `DRUMS_CONTAINER_REACH`) is `auto`
(the default), `relay`, `rewrite` or `off`.

## Bring your own image

Skip this if your Drums contact loaded your image. Run each task you need once on Drums: each run stops at the desktop
step and records the environment its desktop needs. Then upload the image:

```sh
agent-env task run --id TASK-ID --env-sandbox drums      # once per task: stops at the desktop, records it
drums-agentenv push-image                                # uploads the recorded image, makes its templates
```

`push-image` waits until every template is ready, about 18 s each. Bringing your own image needs a Drums licence.

## How a Drums desktop differs from a container

- **The environment is baked in.** A desktop is restored, not started, so the variables its apps read at start
  (`AGENTENV_APP_SETTINGS` and the `AGENTENV_SETTING_*` values) are part of the template. Each distinct environment
  gets its own template.
- **No network in the desktop.** Files and URLs your task writes are fetched by the provider and pushed in.
- **The clock jumps forward on restore**, and connections open when the snapshot was taken are closed. AgentEnv's
  clients reconnect.
- **The control token works per deploy.** The provider admits each deploy's token after every create and reset.
- A create above the template's size (4 vCPU, 4 GiB) is logged, and the template's size applies. `private_network` is
  refused, and a network policy is honoured only when it is closed.

## Your own drumsd

Against a drumsd you run yourself, with no Drums edge in front of it, set what the endpoint would have served:

```toml
[sandbox.providers.drums.config]
url = "http://127.0.0.1:7070"
token = "env:DRUMS_TOKEN"
port_url = "http://127.0.0.1:{host_port}"   # how this machine reaches a desktop's forwarded ports
[sandbox.providers.drums.config.templates]
"agentenv-ubuntu-24.04" = "osworld-ubuntu"
```

## Use it without AgentEnv

```python
import asyncio
from drums_agentenv import AsyncDrums, create_many

async def main():
    async with AsyncDrums() as api:                      # DRUMS_URL/DRUMS_TOKEN, else the saved login
        desks, errors = await create_many(api, 50, template="osworld-ubuntu")
        d = desks[0]
        png = await d.screenshot()
        r = await d.exec("uname -a")
        await d.reset()                                  # back to the snapshot, same id
        kids = await d.fork(4)                           # 4 copies of the current state
        await asyncio.gather(*[x.delete() for x in desks + kids])

asyncio.run(main())
```

Copyright 2026 Drums Labs, Inc. Licensed under the Apache License 2.0: see `LICENSE` and `NOTICE`.
