# Worker protocol

The training worker (`apps/web/src/worker/training.worker.ts`) owns the model,
data and evaluation. The page talks to it over two channels:

- **Comlink calls** for commands and one-off reads.
- **A MessageChannel** for the live stream while training.

Message types, validators and `WORKER_PROTOCOL_VERSION` live in
`packages/shared/src/workerProtocol.ts`. That file and its tests are the
authority; this page is a map.

## Comlink calls

| Method | Purpose |
|---|---|
| `initializeExperimentV2` | Validate a prepared recipe, verify its identities, build data and model |
| `stepExperimentV2` | Run optimizer steps, optionally publishing plots for the resulting model |
| `resetExperimentV2` | Rebuild the current recipe as a fresh generation |
| `forceEvaluationV2` | Run a full train/test evaluation now |
| `captureRunArtifact` | Produce one saved-run record |
| `captureCheckpointV2`, `restoreCheckpointV2`, `branchCheckpointV2` | Session checkpoints; payloads stay in the worker |
| `getMetricHistoryV2`, `getDatasetPointsV2` | Read histories and data points |
| `getPredictionTraceV2`, `getBackpropExplanationV2`, `getObjectiveLandscapeV2` | One-off inspection that never changes the model |
| `updateDemand` | Say which visuals are on screen, so only those are computed |
| `setWebGpuEnabled` | Allow or forbid the optional GPU grid path |
| `setStreamPort` | Install the worker end of the MessageChannel |

## Stream messages

Page to worker: `startTraining`, `stopTraining`, `updateSpeed`, `updateDemand`,
`frameAck`.

Worker to page: `snapshot`, `status`, `error`, `sharedBuffers`, and the V2
`evidence` and protocol-error messages. `workerBridge.ts` validates each one
before use.

## Rules

- **One snapshot in flight.** The worker skips posting until it receives a
  `frameAck` with that snapshot's `runId` and `snapshotId`; training continues
  meanwhile. Any other acknowledgement is ignored. Stopping clears the gate.
  Errors are never held back.
- **Runs and revisions.** Every message carries its run. The page drops
  messages from another run and snapshots older than the current one. After a
  Step, Restore or Branch it also drops late snapshots and statuses from
  before it. Restore and Branch drop earlier evidence too.
- **The GPU never stalls training.** Device setup, including a warm-up read
  limited to 5 s, runs in the background while the CPU draws the plots. Each
  later read has 250 ms and holds back only the next frame. On a timeout or
  error the worker drops the GPU path and uses the CPU until the next reset or
  restore.
- **Heavy arrays stay out of React.** Grids, weights and histograms go to
  `worker/frameBuffer.ts`. Each domain has a version counter; components
  subscribe to the counter they need and read the buffer when they paint.
- **Partial frames are normal.** A snapshot holds only the fields due at that
  cadence. Missing fields keep their previous values.
- **Shared memory is optional.** `sharedBuffers` hands over SharedArrayBuffers
  when the page is cross-origin isolated. Elsewhere, including GitHub Pages,
  arrays are transferred inline.
- **Non-finite loss** pauses training with `pauseReason: 'diverged'`.
- **Checkpoints.** Schema version 3 stores the shuffle state, so a branch
  replays the same batches. Version 2 restores parameters and optimizer only.
