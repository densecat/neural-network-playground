# Worker Protocol

This document describes the message protocol between the main thread and the
training Web Worker in Neural Network Playground.

## Overview

Communication uses two channels:

- **Comlink RPC** (main → worker): request/response commands for setup,
  one-shot updates, point reads, demand sync, WebGPU toggling, and stream-port
  installation.
- **MessageChannel** (bidirectional): high-frequency streaming messages during
  training.  The main thread holds `port1`; the worker holds `port2`.

## Sequence Diagram

```
Main thread                          Worker (training.worker.ts)
    |                                          |
    |-- Comlink: initialize(configs) --------> |
    |<- { snapshot, runId } ------------------|
    |                                          |
    |-- Comlink: setStreamPort(port2) -------> |
    |   (port1 kept by workerBridge.ts)        |
    |                                          |
    |-- port1: startTraining { stepsPerFrame } |
    |<- port1: status { status: 'running' } ---|
    |                                          |
    |<- port1: snapshot { runId, snapshotId, scalars, ... } (repeat)
    |                                          |
    |-- port1: frameAck { runId, snapshotId } >|   (releases back-pressure gate)
    |<- port1: snapshot ... -------------------|
    |                                          |
    |-- port1: stopTraining ----------------> |
    |<- port1: status { status: 'paused', pauseReason? } |
    |                                          |
    |-- Comlink: reset() --------------------> |
    |<- { snapshot, runId } ------------------|
```

## Comlink API

`training.worker.ts` exposes this Comlink surface as `TrainingWorkerApi`.
Legacy loop-control RPCs (`setRunning`, `isRunning`, `trainAndSnapshot`, and
`getSnapshot`) are not part of the current contract; continuous training runs
through the MessageChannel commands below.

| Method | Returns | Notes |
|---|---|---|
| `initialize(network, training, data, features)` | `{ snapshot, runId }` | Normalizes and validates config, rebuilds data/network, allocates fresh transport state. |
| `updateConfig(network, training, data, features, rebuild)` | `{ snapshot, runId }` | Normalizes and validates config; rebuilds only when required or requested. |
| `step(iterations = 1)` | `NetworkSnapshot` | Legacy synchronous stepping. |
| `stepExperimentV2(iterations = 1, visuals = 'cadence')` | `Promise<WorkerExperimentResultV2>` | The Step button requests `'current'` to publish visible plots for the same model as the full evaluation. Other callers can use the configured plot cadence. |
| `reset()` | `{ snapshot, runId }` | Stops streaming, rebuilds data/network, returns a fresh snapshot. |
| `captureCheckpointV2(request)` | `WorkerExperimentResultV2` | Captures the current model and paired evaluation in the worker and returns lightweight timeline metadata. |
| `restoreCheckpointV2(request)` | `WorkerExperimentResultV2` | Stops streaming and applies a checkpoint in the current generation. |
| `branchCheckpointV2(request)` | `WorkerExperimentResultV2` | Keeps the previous live model as a checkpoint and applies a reproducible checkpoint in the current generation. An optional `trainingSteps` budget limits subsequent optimizer updates. |
| `getDatasetPointsV2(runId, datasetKey)` | `WorkerDatasetPointsV2` | Returns the matching run ID, dataset revision, and both point splits in one response. The worker rejects a request for another generation or dataset key. |
| `getPredictionTrace(request)` | `PredictionTraceResponse` | One-shot point inspection for a train/test/custom sample. Returns bounded per-layer prediction trace metadata, not streamed frame-buffer data. |
| `getBackpropExplanation()` | `BackpropExplanationResponse` | One-shot preview of the current mini-batch backprop update. Returns bounded scalar `BackpropExplanation` layer summaries only; it does not train, snapshot, stream, checkpoint, or expose raw activations/gradients. Throws at the epoch reshuffle boundary instead of mutating shuffle state. |
| `getLossLandscapeProbe(options?)` | `LossLandscapeProbeResponse` | One-shot local loss-surface probe using the current worker model and transformed training data. Returns `runId`, `step`, `epoch`, and compact serializable metadata with at most a `7x7` grid and 64 samples. The worker converts engine `Float32Array` losses to a plain `number[]`; it does not train, snapshot, stream, checkpoint, touch frame buffers, or expose raw inputs, targets, weights, biases, checkpoints, gradients, or activations. |
| `updateDemand(demand)` | `void` | Validates with `normalizeVisualizationDemand`; invalid demand throws. Valid demand also marks expensive work due immediately. |
| `setWebGpuEnabled(enabled)` | `void` | Toggles the optional WebGPU grid path; disabling disposes the predictor and marks grids stale. |
| `setStreamPort(port)` | `void` | Installs the worker side of the MessageChannel and replays the SAB handshake if buffers already exist. |

## Messages: Worker → Main

All worker-to-main messages are validated by `isWorkerToMainMessage` before
being processed by `workerBridge.ts`.

### `snapshot`

Posted during active training at the rate controlled by `stepsPerFrame`.
Back-pressure: only one snapshot is in-flight at a time; the worker skips
posting while awaiting a `frameAck`.

| Field | Type | Description |
|---|---|---|
| `type` | `'snapshot'` | Discriminator |
| `runId` | `number` | Monotonically increasing; identifies the network build |
| `snapshotId` | `number` | Per-run counter; allows out-of-order drop |
| `scalars` | `SnapshotScalars` | Lightweight numeric summary (loss, accuracy, epoch, …) |
| `outputGrid` | `Float32Array?` | Flat decision-boundary heatmap (transferred) |
| `neuronGrids` | `Float32Array?` | Concatenated per-neuron grids (transferred) |
| `neuronGridLayout` | `{ count, gridSize }?` | Describes `neuronGrids` shape |
| `weights` | `Float32Array?` | Flat weight buffer (transferred) |
| `biases` | `Float32Array?` | Flat bias buffer (transferred) |
| `weightLayout` | `{ layerSizes }?` | Describes `weights` shape |
| `layerStats` | `LayerStats[]?` | Per-layer statistics (only when `needLayerStats`) |
| `activationHistogramBins` | `Float32Array?` | Bounded activation histogram counts, flattened by layer (only when `needActivationHistograms` and cadence permits) |
| `activationHistogramLayout` | `{ binCount, layers }?` | Per-layer histogram ranges and summary counts |
| `activationHistogramVersion` | `number?` | Worker-side freshness counter for histogram payloads |
| `multiclassClassGrid` | `Uint8Array?` | Bounded class-index decision-boundary grid for the approved 3-class worker path (only when `needDecisionBoundary` and cadence permits) |
| `multiclassConfidenceGrid` | `Float32Array?` | Winning-class confidence grid paired with `multiclassClassGrid`; values are finite and within `[0, 1]` |
| `multiclassBoundaryLayout` | `{ gridSize, classCount: 3, classLabels: [0, 1, 2] }?` | Describes the bounded multiclass boundary payload |
| `multiclassBoundaryVersion` | `number?` | Worker-side freshness counter for multiclass boundary payloads |
| `historyPoint` | `HistoryPoint` | One point appended to the loss-history chart |
| `confusionMatrix` | `ConfusionMatrixData?` | Only when `needConfusionMatrix` |
| `confusionMatrixVersion` | `number?` | Worker-side freshness counter for binary confusion payloads |
| `multiclassConfusionMatrix` | `{ classCount: 3, classLabels: [0, 1, 2], counts: number[9] }?` | Reserved bounded 3x3 actual-by-predicted count payload for the approved multiclass path |
| `multiclassConfusionMatrixVersion` | `number?` | Worker-side freshness counter for multiclass confusion payloads |
| `checkpointTimeline` | `CheckpointTimeline?` | Lightweight runtime-only checkpoint metadata; heavy checkpoint payloads remain in the worker |
| `sharedSeq` | `number?` | Present when grid payloads were published to SharedArrayBuffers instead of inline fields |

When SharedArrayBuffer transport is available, the worker first posts a
`sharedBuffers` handshake containing permanent SABs and layout metadata.
Subsequent snapshots may omit `outputGrid` and `neuronGrids`, set `sharedSeq`,
and let `workerBridge.ts` copy the latest consistent seqlock-protected data
into the frame buffer.

Multiclass boundary payloads are currently inline transferables only. They reuse
the existing `needDecisionBoundary` and `gridInterval` demand/cadence controls
and do not add SharedArrayBuffer flags. If any multiclass boundary field is
present, all four fields must be present and valid: the class grid is a
`Uint8Array` of length `gridSize * gridSize` with values `0..2`, the confidence
grid is a `Float32Array` of the same length with values in `[0, 1]`, the layout
must be exactly the approved 3-class labels `[0, 1, 2]`, and the version must be
a non-negative integer. Cadence-reuse snapshots omit these fields and retain the
main-thread frame-buffer cache. Fresh multiclass payloads still send explicit
empty scalar `outputGrid` and `neuronGrids` arrays so stale binary/scalar grids
are cleared.

Multiclass confusion matrix fields are protocol-reserved until a later worker
packing slice emits them. If present, `multiclassConfusionMatrix` and
`multiclassConfusionMatrixVersion` must appear together and must not be paired
with the binary `confusionMatrix` field on the same snapshot. The matrix shape
is bounded to `classCount: 3`, class labels `[0, 1, 2]`, and exactly 9
non-negative integer counts in row-major actual-class by predicted-class order.
The version must be a non-negative integer. Frame-buffer counters, bridge
plumbing, UI preference, and persistence behavior are intentionally deferred to
later slices.

### `arenaSnapshot`

Wave 7 live arena prototypes may publish scalar-only, side-tagged arena
summaries. The first approved runtime slice keeps these summaries bounded and
does not include heavy arrays, grids, checkpoints, raw activations, or model
parameters.

| Field | Type | Description |
|---|---|---|
| `type` | `'arenaSnapshot'` | Discriminator |
| `runId` | `number` | Monotonically increasing live-arena run identity |
| `snapshotId` | `number` | Per-arena-run scalar snapshot counter |
| `summaries` | `ArenaModelSummary[]` | Exactly two side-tagged summaries for sides `A` and `B` |

Each `ArenaModelSummary` includes:

- `side`: `A` or `B`
- `label`
- `status`: `idle`, `running`, or `paused`
- optional `pauseReason`
- `step`
- `epoch`
- `trainLoss`
- `testLoss`
- optional train/test accuracy

The scalar-only arena path is intentionally separate from decision-boundary,
activation-histogram, checkpoint, and parameter transports. Any paired heavy
visualization or persistent arena state requires a separate design update and
approval.

### `status`

Posted immediately on `startTraining` (-> `'running'`) and `stopTraining`
(-> `'paused'`). Automatic runtime stops may include `pauseReason`; manual
main-thread pauses currently set their reason locally in `useTraining.ts`.

| Field | Type | Description |
|---|---|---|
| `type` | `'status'` | Discriminator |
| `runId` | `number` | Current run ID |
| `modelRevision` | `number` | Worker revision when status was issued. Older statuses cannot supersede a committed Step, Restore or Branch. |
| `status` | `'idle' \| 'running' \| 'paused'` | New training status |
| `pauseReason` | `PauseReason \| null?` | Optional reason for a paused/idle status. P0B worker runtime uses `'diverged'` for non-finite loss. |

### `error`

Posted by `postError()` inside the worker on uncaught exceptions, malformed
commands, and transport/runtime failures. Non-finite training/test loss is an
automatic paused status with `pauseReason: 'diverged'`, not an error message.

| Field | Type | Description |
|---|---|---|
| `type` | `'error'` | Discriminator |
| `runId` | `number` | Run ID at time of error (may be stale) |
| `message` | `string` | Human-readable description |

**Errors bypass the `frameAck` back-pressure gate.** They are dispatched
immediately via `_onSnapshot` without waiting for the render-loop tick,
ensuring failures surface to the UI regardless of training state.
Snapshots, by contrast, are queued as `_pendingSnapshot` and applied on the
next `requestAnimationFrame` tick after a `frameAck` is received.

## Messages: Main → Worker

All main-to-worker commands are validated by `isMainToWorkerCommand` before
being processed by the worker's `handleStreamCommand`.

### `startTraining`

| Field | Type | Description |
|---|---|---|
| `type` | `'startTraining'` | Discriminator |
| `stepsPerFrame` | `number` | Training steps executed per worker tick |

### `stopTraining`

| Field | Type | Description |
|---|---|---|
| `type` | `'stopTraining'` | Discriminator |

### `updateDemand`

| Field | Type | Description |
|---|---|---|
| `type` | `'updateDemand'` | Discriminator |
| `demand` | `VisualizationDemand` | New demand flags (which visuals to compute) |

`updateDemand` is runtime-validated by `isMainToWorkerCommand`, which delegates
to `normalizeVisualizationDemand`. Every boolean demand flag must be present,
and `testEvalInterval`, `trainEvalInterval`, and `gridInterval` must be finite
positive integers. `activationHistogramInterval` must also be a finite positive
integer. The worker applies the same normalization on the Comlink `updateDemand`
RPC and throws `Invalid visualization demand.` if validation fails.

Applying valid demand resets the cadence counters to their interval values and
marks grids stale. This makes the next snapshot recompute newly requested data
instead of waiting for the previous cadence schedule to expire.

Activation histograms are runtime inspection data only. They are computed when
`needActivationHistograms` is true, throttled by `activationHistogramInterval`,
and published as bounded bin counts rather than raw per-sample activations.
The main thread stores those bins in the frame buffer, outside React state.

### Checkpoint Timeline Metadata

Training checkpoints are runtime-only. Snapshot messages may include
`checkpointTimeline`, a lightweight list of checkpoint summaries:

- `id`
- `step`
- `epoch`
- `trainDataLoss`
- `testDataLoss`
- optional train/test accuracy
- `trajectoryGuarantee` for versioned checkpoints
- display `label`

The metadata also includes `maxCheckpoints`, `evictedCount`,
`liveCheckpointId`, and `restoredCheckpointId`. An active `branch` references
the source and previous live checkpoints and can include a `targetStep`.
The worker retains both referenced checkpoints within the bounded timeline
while the branch is active. At the target step, both Play and Step publish
the final evaluation and requested plots and retain one endpoint checkpoint.
Restoring the previous model leaves that endpoint available in the timeline.
Checkpoint payloads stay inside the worker for the duration of the session.

Checkpoint schema version 3 saves the shuffled indices, next batch offset,
and shuffle generator state alongside the model parameters and optimizer.
The restored model step also resumes the recipe’s learning-rate schedule.
This reproduces the sequence of batches and parameter updates under the same
recipe, including across epoch boundaries. Live loss trends, evaluation
history, and automatic-stop tracking start a new segment. Schema version 2
continues to support parameter and optimizer restoration with its original
limited trajectory guarantee.

### `updateSpeed`

| Field | Type | Description |
|---|---|---|
| `type` | `'updateSpeed'` | Discriminator |
| `stepsPerFrame` | `number` | New steps-per-tick value (hot-update without restart) |

### `frameAck`

| Field | Type | Description |
|---|---|---|
| `type` | `'frameAck'` | Discriminator |
| `runId` | `number` | Positive generation identifier from the consumed snapshot |
| `snapshotId` | `number` | Positive per-generation identifier from that same snapshot |

Sent after consuming or discarding a frame. An untagged acknowledgement is invalid.

## Back-pressure Contract

1. A training tick reserves one live-frame lease before asynchronous projection.
   A completed producer records its exact snapshot ID on the lease before posting.
2. Training may advance while the lease is held, but another live producer cannot begin.
3. Only the matching `(runId, snapshotId)` releases it. A delayed ACK for a paused
   refresh, a prior generation, or a previous Play session cannot release a newer frame.
4. Stop invalidates both the lease and pending tick ownership. When a requested grid
   is still stale, a manual stop publishes it before sending the paused status.
5. Errors bypass back-pressure. A direct Step fences earlier visual revisions;
   same-generation Restore and Branch also fence earlier scientific evidence, checking
   the live signal, paired evaluation, and each artifact independently.

## Frame Version Behavior

Heavy typed-array payloads live in `worker/frameBuffer.ts`, outside React state.
`workerBridge.ts` writes only fields present on each streamed snapshot, so
cadence-gated frames retain previously cached arrays. Each domain has a version
counter:

| Counter | Incremented when |
|---|---|
| `frameVersion` | Any heavy frame-buffer domain changes |
| `outputGridVersion` | `outputGrid` is written |
| `neuronGridsVersion` | `neuronGrids` or `neuronGridLayout` is written |
| `paramsVersion` | `weights`, `biases`, or `weightLayout` is written |
| `layerStatsVersion` | `layerStats` is written |
| `confusionMatrixVersion` | `confusionMatrix` is written |
| `activationHistogramsVersion` | `activationHistogramBins` or `activationHistogramLayout` is written |
| `multiclassBoundaryVersion` | `multiclassClassGrid`, `multiclassConfidenceGrid`, or `multiclassBoundaryLayout` is written or cleared |

React components subscribe to the narrow version counter for the domain they
read, then imperatively read the current frame buffer during render/memo/paint.
Where a hook body reads mutable frame-buffer state, the version value is read
explicitly in that body so the dependency both documents and drives the
recomputation.

`arenaSummariesVersion` increments when scalar-only live arena summaries are
written to the frame buffer. The summaries contain bounded scalar metadata only;
large per-model arrays remain outside React state and outside this scalar
domain.
