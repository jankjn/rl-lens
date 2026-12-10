# RL Lens

A standalone Python SDK for instrumenting post-training frameworks with the
[RL semantic conventions](src/rl_lens/rl-semantic-conventions.md). The SDK owns span names,
standard attributes, process-local OTel providers, OTLP JSONL export, W3C
propagation, source Links, and operation timing. It does not import Relax, Ray,
PyTorch, Megatron, SGLang, or a framework's argument parser.

## Installation

RL Lens is an independent repository and PyPI distribution, `rl-lens`, with the
Python import package `rl_lens`. It is not bundled with Relax.

Until the first public PyPI release, clone this repository and install locally:

```bash
python -m pip install -e '.[otel]'
```

After a release is published to your package index:

```bash
python -m pip install 'rl-lens[otel]'
```

The base package has no mandatory third-party dependencies. The optional `otel`
extra installs the exporter dependencies. Without OTel, instrumentation is best
effort and the application still runs; disabling it avoids OTel imports and file
creation entirely. Python 3.10+ is required.

For development, run `python -m pip install -e '.[otel,test]'` and `pytest`.
See [RELEASING.md](RELEASING.md) for wheel/sdist validation and publishing.

## Generate a rollout span

The entrypoint supplies a run ID with `initialize_run(run_id)`. This validates
and writes environment configuration without initializing a provider. Tracing is
disabled by default; the default exporter is `otlp`. Set `RL_LENS_ENABLED=true`
to enable recording and choose `file`, `otlp`, or `both` with `RL_LENS_EXPORTER`.

```python
import os
from rl_lens import RLTracer, get_runtime_envs, initialize_run

os.environ["RL_LENS_ENABLED"] = "true"
initialize_run(run_id)
worker_env = get_runtime_envs()  # Pass through Ray runtime_env["env_vars"].

# In either the driver or a worker receiving worker_env:
telemetry = RLTracer()

with telemetry.rollout_generate(
    step=step,
    model_name="policy",
    mode="single_turn",
    purpose="training",
) as rollout:
    results = generate_rollouts()
    rollout.freeze_end()  # Exclude observation-only result formatting.
    rollout.set("rl.batch.size", len(results))
```

The method supplies `rl.rollout.generate`, a new batch ID, run/step identity,
timing attributes and producer role. Unknown values are omitted. Specify
`batch_id=` when the framework already owns the identity. Normal completion
leaves status UNSET; escaping exceptions, including cancellation, mark ERROR and
propagate unchanged. File export writes OTLP JSONL asynchronously under
`<system temporary directory>/rl-lens-traces/<run_id>/`. OTLP HTTP/protobuf export
uses a batch processor and standard `OTEL_EXPORTER_OTLP_*` settings.
`get_runtime_envs()` includes SDK settings and standard `OTEL_*` variables,
including Resource attributes, headers and batch processor settings. It returns a copy
without changing the environment. See [the Ray example](examples/ray_integration.py):
`python examples/ray_integration.py --run-id example-run`.

Methods return live `Stage` objects. Use `with` inside either synchronous or
asynchronous code. Each Stage can be entered only once. Later entries return
the same object without changing the current Stage or ending the first scope.
Enter and exit each Stage in the same task or thread. Create a new Stage for
each operation, including parallel operations. Long-lived or resumable operations can
retain a stage and call `end()` explicitly once they reach a terminal result; do
not end it on a resumable pause. `freeze_end()` records the business boundary before deferred result work.
Pass `end_on_exit=False` to restore the current context when leaving `with`
without ending the Stage. Exceptions still mark ERROR and propagate; the caller
then owns `end()`, including after deferred result collection.
Pass `collapse_same_name=True` to skip a span when its direct parent Stage has the
same operation name, keeping the parent current. The default is `False`; explicit
root or remote parents are not collapsed.
Record JSON-compatible results with `span.data(key, value)`; tensor extraction and
device synchronization are the caller's responsibility.

## Export configuration

The SDK records all enabled operations with `ALWAYS_ON`; `OTEL_TRACES_SAMPLER`
and `OTEL_TRACES_SAMPLER_ARG` do not change this policy. Each span allows up to
100,000 source Links and 128 attributes, without attribute value truncation.

`service.name` uses `OTEL_SERVICE_NAME`, then `service.name` from
`OTEL_RESOURCE_ATTRIBUTES`, then the SDK default `rl-training`. To provide an
application default while allowing an environment override, set it before the
first span and before propagating worker configuration:

```python
os.environ.setdefault("OTEL_SERVICE_NAME", "relax")
initialize_run(run_id)
worker_env = get_runtime_envs()
```

Resources retain `host.name`, `process.pid` and a unique `service.instance.id`.
`rl.run.id` identifies the training run separately from the service name.

Set `RL_LENS_JOB_ENV` to comma-separated environment variable names to derive a
platform task identity as the string Resource attribute `rl.job.id`:

```bash
export RL_LENS_JOB_ENV=PLATFORM,JOB_ID
export PLATFORM=qs
export JOB_ID=2434400
# rl.job.id = PLATFORM,JOB_ID:qs,2434400
```

File and OTLP batching use standard `OTEL_BSP_MAX_QUEUE_SIZE`,
`OTEL_BSP_MAX_EXPORT_BATCH_SIZE`, `OTEL_BSP_SCHEDULE_DELAY` and
`OTEL_BSP_EXPORT_TIMEOUT` configuration. Exporter request timeouts use
`OTEL_EXPORTER_OTLP_TRACES_TIMEOUT` or `OTEL_EXPORTER_OTLP_TIMEOUT`;
`OTEL_BSP_EXPORT_TIMEOUT` does not impose an HTTP request deadline in this Python SDK.

File export uses the official `FileSpanExporter` with a `BatchSpanProcessor`.
Set `OTEL_EXPORTER_FILE_DIR` to an output root directory. Files are written as
`<root>/<run_id>/<host>-<pid>-<instance>.jsonl`, retaining separate worker files.
This is an RL Lens extension, not a standard OTel variable. Empty or unset uses
`<system temporary directory>/rl-lens-traces` as the root. Directories are created
automatically and `~` is expanded. `get_runtime_envs()` forwards this setting to
workers.

Each file line contains one OTLP JSON batch (`resourceSpans[].scopeSpans[].spans[]`),
preserving the original file schema. Unicode may be escaped as `\uXXXX`.
Both exporters enqueue completed spans for background export; `end()` does not
wait for writing. Call `flush()` before collecting files or stopping a worker.
An abrupt process exit or a full batch queue can lose pending spans.

### Start snapshots for long-running spans

By default, start snapshots are enabled for `rl.rollout.step`,
`rl.rollout.generate`, `rl.rollout.sample`, `rl.actor.step`, and
`rl.actor.train_step`. Set `RL_LENS_LIVE_SPANS` to a comma-separated list of
exact span names to replace these defaults, or set it to an empty string to
disable snapshots. `get_runtime_envs()` forwards an explicitly set list to workers.

```bash
export RL_LENS_ENABLED=true
export RL_LENS_LIVE_SPANS=rl.rollout.generate,rl.actor.train_step,rl.critic.train_step
```

With `otlp` or `both`, a separate batch processor sends start snapshots to the
same OTLP endpoint on a 200 ms schedule. Each snapshot keeps the real span's
trace, span and parent IDs, uses the start time as its end time, and carries
`rl.span.snapshot=started`. Completed spans follow the regular export path with
their real timing and results. With `both`, the JSONL file contains only completed
spans. The receiver should reconcile records by `(traceId, spanId)`, giving the
completed span precedence regardless of arrival order.

To add start snapshots to an existing OTel provider, register the public
processor alongside the provider's completed-span processor. Give each
processor its own exporter instance. The provider manages both processors'
flush and shutdown.

```python
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter

from rl_lens import LiveSnapshotProcessor

provider.add_span_processor(
    LiveSnapshotProcessor(OTLPSpanExporter(), span_names={"your.long_operation"})
)
```

## Process span attributes

```python
from rl_lens import Stage, set_process_attribute

set_process_attribute("worker.rank", 3)
with Stage("custom.operation", attributes={"worker.rank": 0}):
    pass  # Explicit attributes override process defaults.
```

Defaults apply to future SDK spans in the current process. Updating a default
does not change existing spans or provider Resource attributes. Set a value to
`None` to remove it. Register defaults separately in each worker process; this
function does not initialize a provider.

## Semantic methods

All methods accept `step`, `inherit_step`, `parent`, `parent_headers`, `links`, `attributes`,
`role`, `group`, `start_time`, `active`, and the common model/batch/purpose fields.
`attributes` is an escape hatch for additional semantic or framework-specific data.
Explicit attributes override convenience defaults. `role` and `group` set
`rl.process.role` and `rl.process.group` for the process recording the span.
Call `set_process_role("actor_rank", group="actor")` once in each process to
register both defaults. Omitting `role` uses the registered role (or `framework`);
omitting `group` uses the registered group, or leaves it unset if none was registered.
Explicit span parameters override matching attributes; attributes override
process defaults. Each field is resolved independently. Neither field is
inherited from a parent span or reused after the PID changes. `process_role()` and
`process_group()` return the current defaults. Calling `set_process_role(role)`
without a group clears the previously registered group.

| Method                                                                            | Operation-specific arguments         |
| --------------------------------------------------------------------------------- | ------------------------------------ |
| `rollout_step()`, `actor_step()` | `step` (required) |
| `rollout_generate()`                                                              | `mode`                               |
| `rollout_sample()`                                                                | `sample_index`, `group_index`, `session_id`, `group_id`, `type`, `purpose` |
| `reward_batch()`, `reward_score()`                                                | `reward_name`, `reward_type`         |
| `actor_log_probs()`, `reference_log_probs()`, `teacher_log_probs()` | Common arguments                     |
| `advantage_compute()`                                                             | `estimator`                          |
| `actor_train()`, `critic_train()`                                                 | `algorithm`                          |
| `train_step(model_role)`                                                                | Common arguments                     |
| `train_rank(model_role)`                                                                | Common arguments                     |
| `weight_sync()`                                                                   | Common arguments                     |
| `actor_publish_weights()`                                                         | `transfer_id`                        |
| `rollout_load_weights()`                                                          | `transfer_id`, `target_id`           |
| `data_filter()`                                                                   | `filter_name`                        |
| `data_transfer()`                                                                 | `target`, `target_step_id`           |
| `agent_run()`                                                                     | `agent_name`, `session_id`, `group_id`           |
| `service_operation(operation)`                                                    | `service_role`                       |
| `span(name)`                                                                      | Custom operations                    |

`rollout_generate()` and `reward_batch()` allocate a batch ID when omitted.
Other stages accept an existing identity or let adapters populate it when their
actual members become known. Required business fields and result schemas are
documented in the semantic conventions; the SDK cannot infer membership, model
versions, or completed GPU work from a framework's objects.

## Ownership and propagation

Stages default to the current Stage as parent. Use `parent=None` for an
independent operation, `parent=` for an explicit owner, and `links=` for provenance.

```python
with telemetry.rollout_generate(step=step) as rollout:
    with telemetry.rollout_sample(
        parent=rollout,
        sample_index=sample_index,
    ) as sample:
        answer = generate_one()
    with telemetry.reward_batch(parent=rollout) as batch:
        with telemetry.reward_score(
            parent=batch,
            reward_name="correctness",
            reward_type="rule",
            links=[sample.context()],
        ) as score:
            value = evaluate(answer)
```

Pass only configuration and primitive carriers across processes:

```python
worker_env = get_runtime_envs()
# Pass worker_env through the framework's process environment propagation.
trace_headers = rollout.headers()
# On the remote worker:
from rl_lens import set_process_attribute

remote = RLTracer()  # Worker received get_runtime_envs() through its environment.
set_process_attribute("rl.parallel.global.rank", rank)
set_process_attribute("rl.parallel.global.world_size", world_size)
with remote.train_rank("actor", parent_headers=trace_headers):
    train()
```

`current_headers()` returns the current Stage's W3C headers, or `{}` when absent.
`current_stage()` uses a task-local ContextVar;
threads/RPCs must propagate their owner explicitly. `set_process_role(role)` sets
a PID-scoped producer identity, so forked workers must register their own role.

Samples inherit their parent's stable batch/model attributes but omit the parent's
`rl.step.id` by default, since they can resume in a later step. Adapters record those
memberships when known.

Reward scores inherit their explicit parent's batch identity, scoring scheme,
and stable attributes, and set `rl.sample.timing=operation`. Member spans do not
copy the parent's batch size. Explicit fields and `attributes` override inherited
defaults. Across processes, W3C headers carry parentage only; pass the required
business attributes separately.

Providers and tracers are initialized once per process and never replace the
global OTel provider. Run, exporter and Resource configuration are read at first
use; changing them later requires a new process. `TraceConfig.is_enabled()` reads
only the enable switches, and cached tracers honor `RL_LENS_ENABLED` and
`OTEL_SDK_DISABLED` on every call. Disabled calls require no run configuration. Span IDs use OS-backed randomness independently of training seeds.
File and remote OTLP exports use background batch processors.
Call `flush()` before worker shutdown to drain pending exports.
`RL_LENS_ENABLED=false` or `OTEL_SDK_DISABLED=true` disables recording; observer
failures emit best-effort diagnostics without replacing business exceptions.

## Relax integration and boundaries

Relax consumes RL Lens as an external dependency. Install the same SDK version
in the driver and every worker; uploading only Relax through Ray's `--working-dir`
does not distribute this repository. Framework adapters prepare the SDK environment
and pass `get_runtime_envs()` to workers. Workers create tracers with `RLTracer()`.
Set `OTEL_SERVICE_NAME=relax` to identify the framework;
SDK spans use the `rl_lens` instrumentation scope with the bundled semantic
convention `VERSION` as its version.

Relax's `rl_*_trace.py` adapters extract Sample/Session identities, track
prefetch admission, read CPU/GPU results, and observe existing Ray completion
signals. These are framework-specific responsibilities. The SDK neither starts
workers nor changes scheduling or communication. Existing Agentic recordings,
fault-event logs and metrics integrations retain their own collectors; they can
continue to use the same exported trace identities.

## Design references

- [verl rollout tracing](https://verl.readthedocs.io/en/latest/advance/rollout_trace.html):
  operation wrappers and contextual trajectory attributes lower call-site cost.
- [Megatron observability](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/observability/index.html)
  and [NeMo Lens](https://docs.nvidia.com/nemo/lens/nightly):
  shared instrumentation primitives live outside the training framework, with
  framework adapters owning domain data and optional instrumentation.

The `rl.*` conventions describe post-training operations and attributes. They are
a development proposal, not official OpenTelemetry semantic conventions.


## Numeric steps and decorators

`RLTracer` provides semantic operation methods, and `stage(name, ...)` creates
custom operations. Both use the process environment for configuration.

Stage parents default to `current_stage()`. Pass `parent=None` for a root or
`parent_headers` to restore a remote parent. `step` sets numeric `rl.step.id`.
`iteration_context(value)` supplies a task-local default when `step` is
omitted. `iteration_attributes()` returns that default as span attributes;
`inherit_step=False` disables automatic step fields without changing
parentage.

```python
from rl_lens import RLTracer, traced

tracer = RLTracer()

with tracer.actor_train(step=3, algorithm="grpo"):
    ...

@traced(tracer.actor_log_probs, step="rollout_id")
def compute_log_prob(rollout_id: int):
    ...

@traced("custom.prepare", step="rollout_id")
async def prepare(rollout_id: int):
    ...
```

Use `parent_headers="trace_headers"` to extract a remote parent from a function parameter.

`traced` supports synchronous and asynchronous functions, resolving the named
step argument from positional/keyword arguments or defaults and passing it to
the stage factory as `step`. Unsupported
generators and invalid tracing configuration are reported and left unwrapped.
Observer failures degrade without retrying application code or replacing its
exceptions and async cancellation. `TraceConfig.from_env()` remains a strict
parser; `initialize_run()` reports invalid configuration without changing env.
