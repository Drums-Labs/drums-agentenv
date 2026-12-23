# Changelog

## 0.3.2

- `compare` counted a task with more than one grader as not passed, whatever its scores: AgentEnv 0.9.1714 ends such a
  run with "graded, no single headline", which is no verdict. A run like that now passes when every grader scored 1,
  read from the scores AgentEnv stores. `quickstart` had the same mistake, and reads the graders' score lines.
- `bench eval` had it too, and up to AgentEnv 0.9.1683 it counted every completed run as passed, because `eval run`
  prints PASSED for those. The graders' scores now decide in both cases.
- A grader that crashes or times out is an infra failure on every AgentEnv version. With 0.9.1714, `compare` counted it
  as graded, not passed, and `bench eval` did on every version.
- A result that can't be read is counted as "couldn't read the result", never as not passed.
- README: the bench section says where the key comes from.

## 0.3.1

- `login` asks for the key again when nothing was pasted at the prompt, up to 3 times in all. It also asks again when
  the paste has spaces in it (a command copied by mistake), and never sends such a value or an empty key to the host.
  Before, an empty paste ended login, and a pasted command went to the host and came back as a refused key.
- The prompt and the messages for a missing or refused key name `drums_sk_` keys and say where to make one: the API
  keys page at console.drums.run. Without a terminal, a missing key says to set `DRUMS_TOKEN` or pipe the key in.
- README: where the key comes from, and that `agent-env task run --k N` runs 2 at a time unless the project's config
  sets more workers, with the setting for 128.

## 0.3.0

- `drums-agentenv bench all|eval|load|variants` measures AgentEnv sandboxes on your machine, from the Cua Driver Bench
  bundle's folder. `--stacks` takes a comma list of the stacks to compare, by AgentEnv sandbox name (`drums,local`),
  and each command runs every arm that applies on every stack listed, so one command gives every row of its table.
- bench refuses `--env-sandbox` in one line that points to `--stacks`: in `agent-env`, a comma in `--env-sandbox`
  means a fallback chain, not stacks to compare.
- `eval`: the three scripted BenchLab solve tasks, 334 runs each, 100 at once, through `agent-env eval run`, once per
  stack, with agents and graders on local Docker. The project config is read, never written: each run uses a copy,
  chosen with `AGENT_ENV_CONFIG`.
- `load`: 2,000 rollouts, 100 at once, each a desktop created, 10 steps of screenshot, one scripted input and a 3 s
  pause, then deleted, on every stack; then the same on `drums` with one desktop per worker, reset in place between
  rollouts.
- `variants`: IR-01 taken to its 4th step, then 16 variants, each checked by the task's own verifier: 16 fresh
  desktops on every stack, and one desktop forked into 16 on a stack that can fork. Where a stack can't fork, the
  table says "no fork on this stack".
- `variants` reads IR-01's values from the bundle's own task pack and checks the filled-in variants against the file
  as written before any run. The package ships the variants with placeholders, and nothing from the bundle.
- `all`: `eval`, then `load`, then `variants`, with the same options, and one table with every row.
- `--arm` (a comma list) runs a subset of `load`'s and `variants`' arms. `--runs N` runs N rounds: each runs every
  stack and arm once, in the first round's order rotated by one per round, with reset in place always last and 60 s
  between runs (`--gap-s`). The order is printed before the first run and kept in `summary.json`.
- Before anything starts, a command refuses a stack name AgentEnv doesn't know (it calls local Docker `local`), and
  stops when the run needs Docker (`local`, `eval`, `variants`) and Docker doesn't answer.
- Each command prints one table, a row per stack and arm, with median [min-max] over the runs and every failure
  counted by class, none dropped, and writes the raw records (one line per rollout, trial or variant), `summary.json`
  and `table.md`. Counts print with thousands separators (1,002 trials).

## 0.2.2

- A full host's waiting line ("the host is full (N desktops running): waiting up to 2 min for a free slot") now comes
  only once a create has been refused for 15 s, and once for all of a process's runs. A burst the host clears within
  seconds prints nothing. drumsd sets memory aside for each create in flight, so a burst of many creates at once can
  be refused for a second or two on a host with room to spare. With `--env-sandbox drums`, AgentEnv builds a
  provider, and so a client, for each run, and 0.2.1 printed the line once for each refused run. A host that stays
  full still says so by 15 s, and a create still fails with "The Drums host is full" after `busy_wait_s` (120 s).

## 0.2.1

- `drums-agentenv login` asks for the key without showing it (or reads `DRUMS_TOKEN` or stdin when not at a
  terminal), checks it against the endpoint, and saves both for this user in
  `~/.config/drums-agentenv/credentials.json` (mode 600; `XDG_CONFIG_HOME` is respected). `logout` forgets them.
  Then it makes the checks `doctor` makes (this machine, the host and its templates, one desktop) and ends with
  `all checks passed` or what to fix; the key stays saved either way. `--no-checks` only checks and saves the key.
- `--env-sandbox drums` works with no `[sandbox.providers.drums]` section: the provider and every command take the
  endpoint and key from the project config, else `DRUMS_URL`/`DRUMS_TOKEN`, else the saved login. A saved key is only
  sent to the endpoint it was saved for.
- `doctor`, `quickstart` and `login` print the installed AgentEnv version and say when it isn't one this provider was
  tested with (0.9.1497, 0.9.1683, 0.9.1714). Older than 0.9.1497 is refused with what to install.
- A task whose computer the host doesn't serve stops before any desktop is asked for, naming the computer it needs,
  the ones the host serves, and `--env-sandbox local`. Push-image advice is kept for a served computer whose settings
  have no template.
- A full host (drumsd's 429 `overloaded`) is retried for up to `busy_wait_s` (120 s), then fails with how many
  desktops the host is running and what to lower. Its first refusal prints why the run waits ("the host is full (N
  desktops running): waiting up to 2 min for a free slot"), once per wait for all of a process's runs. An endpoint's
  own rate limit is not reported as a full host.
- Plain messages, each with the next step, for a refused key, an unreachable host, Docker not running, a container
  that can't reach the endpoint, and a template the host lacks. `doctor` now checks Docker itself.
- An endpoint that hasn't answered yet is retried once, quickly, then reported as unreachable: within about 15 s for a
  stopped host, about a second for a refused connection (it was about two minutes). Connects get 6 s each. Once the
  endpoint has answered, a connection blip gets every retry, as before.
- App settings in a template's environment match whatever their key order.
- An agent in AgentEnv's container (Claude Code, Codex CLI) reaches the desktop's MCP port with no host changes. Port
  URLs on loopback become `host.docker.internal`, and on Docker Engine (Linux) the provider relays each desktop port
  from the Docker bridge to 127.0.0.1 until the desktop is deleted. `https://` port URLs are unchanged, and so is
  the URL for an agent outside a container. `container_reach` (`auto`, `relay`, `rewrite`, `off`) overrides it.
- `drums-agentenv quickstart`: checks Python, agentenv-framework and the `agent-env` on PATH, then the key, endpoint
  and templates, then one desktop from here and from a container. It lists which of your task ids are ready on the
  host, and runs one scripted task end to end with pass or fail and its time. A task that has never run on this
  machine isn't in AgentEnv's store, so it takes the next scripted one, graded ones first; when none is there, it
  says what to run, as a warning. A task no step grades ran end to end, with no pass or fail: a warning, not FAIL.
- `drums-agentenv compare`: the same tasks on local Docker and on Drums through `agent-env task run`, with passed,
  infra failures, desktop ready p50/p99 and wall-clock side by side. It checks AgentEnv's store first: `--ready N`
  takes the first N ready tasks that are there and says how many it skipped, and a named task that isn't there stops
  it with what to run, instead of a row of infra failures. `--ready` takes graded tasks first, and a task no step
  grades (a check task: AgentEnv's `unscored`) is counted as "no grader", not as graded and not passed.
- `quickstart` and `compare` read a run's result in the words of every tested AgentEnv version. 0.9.1497 and
  0.9.1683 print no result line: a run that ends `Run COMPLETED` passed when every grader scored at least 1,
  and `Run FAILED` after a step outside the agent is an infra failure. Output with no result this version can
  read is said to be that (a warning in `quickstart`, "result not read" in `compare`), not a failure.
- `doctor` also checks the driver port from a container.
- `token = "env:NAME"` in the config is read by the CLI too.

## 0.2.0

- `drums-agentenv doctor` checks key, endpoint, templates, then one desktop end to end (create, driver, root channel,
  reset, delete). Every failure prints what to do.
- `drums-agentenv push-image` uploads your computer image and makes one template per recorded environment.
  `templates` and `import-status` show what the endpoint has.
- The provider reads its settings from the endpoint (image to template map, port URLs, control channel). Your config
  needs only `url` and `token`; anything you set there wins.
- A deploy of an image with no template records the environment it needs and says to run `push-image`.
- Works with AgentEnv's default local image store (images under `localhost:5000/...`).
- Errors name the fix: a refused key, an unknown template, a gone desktop, capacity, an unreachable endpoint.

## 0.1.0

- First version: AgentEnv sandbox provider `drums` (create, reset in place, fork, exec, screenshot, delete).
