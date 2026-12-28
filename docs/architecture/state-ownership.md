# State ownership contract

Signal Atelier retains the V2 document, experiment URL, engine and worker
protocols, checkpoints, and saved-run formats. Its current presentation contract
is [product-shell.md](product-shell.md); historical receipts below remain dated.

## Ownership

| Owner | Authoritative responsibility |
|---|---|
| `usePlaygroundStore` | Shareable V2 recipe and document view; preparation/import/URL compatibility; temporary demand delivery cache. |
| `useTrainingStore` | Volatile runtime, worker-authored evidence references, data points and invalidation versions, configuration synchronization/errors, trained recipe identity, checkpoint metadata, pause reasons, and speed. |
| `metricHistoryBuffer` | Bounded metric series, independently invalidated by the training store. |
| Worker | Model, optimizer, scientific artifacts, and checkpoint payloads. |
| `frameBuffer` | Accepted main-thread typed arrays and provenance; not a second scientific authority. |
| `useLayoutStore` | Versioned local navigation, guidance, code format, and lesson invitation preferences; legacy preference migration and session export requests. |
| Theme store | System/Light/Dark preference and resolved theme; no experiment or runtime state. |
| `useRecipeDraft` | App-owned session candidate, base identity, raw numeric text, dirty/validation/submission state, and atomic Apply/Cancel. |
| `useAtelierViewport` | Effective available viewport, including document zoom and virtual keyboard; no scientific state. |
| `experimentMemoryStore` | Saved, rejected, legacy/incompatible, and exact pending artifacts plus persistence bookkeeping. |
| Feature hooks/components | Request lifecycle, focus/hover/selection, dialog state, comparison selection, and active lesson execution. |

No layout, theme, modal, draft, comparison, or lesson-execution state enters the
persisted experiment document. Old layout storage is read without deletion.

## Production composition and adapters

`AtelierShell` owns training, saving, the selected neuron, and the prediction
overlay preference across navigation. Its mounted `NetworkWorkspace` and `PredictionEvidence`
adapters subscribe to graph and boundary frames. The adapters pass those
models to the corresponding visualizations.
App alone derives demand from actual visibility, including the compact focused
network region, and `useTraining` alone sends the cached demand to the worker.

Inspection store/frame-buffer/worker access stays in
`useInspectionPanelController`; its React-free display model feeds the view.
Boundary state access stays in `useDecisionBoundaryModel`; its pure derivation
feeds a canvas responsible only for painting and size. The canvas network
renderers remain supported and share geometry, tokens, and selection semantics.

Transport and Saved runs share one save controller. Capture obtains one artifact;
persistence Retry and Download pending evidence reuse it exactly. Native locking
and digest checks preserve independent-tab saves, renames, and deletions.

A recipe commit has one preparation/publication/configuration acknowledgement
lifecycle. Draft Apply uses expected-base identity and `setup` source. Submitted
failures use synchronization recovery; unsubmitted preparation errors retain the
draft. Staged imports validate before preview and prepare on explicit Apply.
An unmounted import releases only its own failed pending transaction.

## Maintenance guards

`nn-forge/dependency-boundaries` in `scripts/eslint-architecture.mjs` rejects
engine/shared imports of UI, engine imports of shared, production imports of
tests/prototypes, and new controller-owner modules. It checks static imports,
re-exports, type imports, literal `import()` and literal `require()`; nonliteral
computed imports are outside resolution. Integration tests verify runtime owner
counts and demand behavior.

Type-only controller interfaces are permitted. Existing RunHistoryPanel save and
NetworkGraph renderer selection wrappers are exact documented exceptions, not
permission to add owners. Production explicit
`any` is an error; malformed-input test exceptions do not exempt runtime fault
injection code. Maintenance tooling is not shipped.

Replaced shell components and styles were retired only after import-closure and
compatibility checks. Deprecated layout setters and duplicate live fields were removed after consumer
checks. The migration reader still accepts old persisted names, and explanation
actions now navigate and focus the current destination and tab controls.
