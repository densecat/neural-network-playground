# Signal Atelier product shell

NN·FORGE has one experiment document and one training runtime. `AtelierShell`
shows Play, and the Lab beside it or in its place. New visitors arrive at
Play with a paused starting experiment. See [state ownership](state-ownership.md) and the
[design contract](signal-atelier-design.md).

## Navigation

| Place | Holds |
|---|---|
| Play | The dots, the network, what it believes, neuron details, the play bar |
| Lab → Setup | One form: data, network, training |
| Lab → Numbers | Exact metrics, learning chart, prediction controls, errors and confusion, current run |
| Lab → Under the hood | Network drawing options, Trace, Activations, Gradients |
| Lab → Saved | Session checkpoints, saved runs, two-run comparison |
| Lab → Code | Setup export, import and link; generated code |
| Share (top bar) | Opens Lab → Code |
| ⋯ menu | Lessons, Shortcuts and help, theme |

One dialog owns focus at a time. Escape closes the innermost dismissible
surface; closing restores focus to its trigger. The worker-recovery overlay
remains a separate blocking recovery state. Navigation never starts, pauses, or
resets the experiment.

## Local preferences and compatibility

`useLayoutStore` stores the destination, open Lab section, Setup part, Inspect tab
and code format under `nn-playground-layout-v2`. Navigation stored by 2.0 is
translated on read: Setup and Inspect open their Lab section, Learning progress
and Errors open Numbers, Saved runs opens Saved, and Network and Prediction open
Play. The older `nn-playground-layout` key is read and never deleted.

Deprecated layout names are accepted only by the migration reader. Live layout
state and explanation actions use the current destination and tab interfaces. The V2 experiment fragment remains exclusively a shareable experiment
document; shell navigation and theme never enter it. Modal state, comparison
selection, draft values, export requests, and active lesson execution are not
persisted in experiment data. Saved-list position and comparison selection remain
stable while navigating within the current mounted session.

System, Light, and Dark are handled separately by the theme store and a
before-paint initializer. System follows live device changes. Explicit choices
survive reload when storage is available; unavailable storage leaves the current
session usable. Canvas and DOM use the same theme tokens without resetting the
worker or changing evidence identity.

## One recipe draft and one configuration transaction

`App` owns `useRecipeDraft`. The Setup form edits one candidate,
including raw incomplete numeric text. Whole-candidate validation uses canonical
schema limits. Invalid combinations have field and cross-field errors; values
are never silently clamped. Apply is unavailable while unchanged, invalid, or
submitting. Cancel discards all unsubmitted edits.

Apply submits one complete recipe through the existing worker synchronization
path with source `setup` and an expected-base recipe identity. Success requires
the matching accepted worker configuration; training remains paused. An old
draft cannot overwrite a newer imported, lesson, or saved recipe. Preparation
failures retain edits; submitted failures retain the synchronization retry path.
An import whose dialog unmounts still releases its own failed preparation
transaction, without clearing a newer operation.

The + and − above a layer and the Change panel on Play edit the active recipe directly, through
`commitRecipeEdit` with source `network`. Each press builds on the newest
candidate, so the last of a quick series wins. A direct edit starts a fresh model
and, unlike Apply, resumes training if it was running. With unapplied Setup
changes it opens the same Apply / Discard / Stay dialog first.

`store/editHistory.ts` keeps the recipe before and after each direct edit (at most
50) for undo and redo. Any other change of recipe, such as Apply, a lesson, a link
or a rolled-back edit, ends the history, so undo never lands in another experiment.

Leaving dirty Setup opens Apply / Discard / Stay and page unload is guarded.
Dataset, activation, layer, and preset shortcuts stage changes in this same
draft. Imported JSON is separately staged, validated, summarized, and applied
explicitly; it uses the same publication and worker-acknowledgement boundary.

## Controllers and visualization demand

`App` owns the single production training, save, boundary, and network-selection
controllers. The shell receives display content and commands. Expensive plots
mount only while visible; navigating away does not dispose of the runtime.

```text
active destination + Lab section + task + whether Play is on screen
    → App derives VisualizationDemand
    → usePlaygroundStore delivery cache
    → useTraining sends demand
    → worker produces requested scientific artifacts
```

App is the sole production demand writer. Inspection never writes demand on
mount. Where the Lab takes the place of Play, neurons do not request activation
grids. A hidden
inspector cannot keep those requests alive. Each plotted artifact retains its
own recipe, generation, revision, and step provenance.

Graph-local pan/zoom and scrolling preserve target size for the largest networks.
Structural summaries and keyboard neuron buttons provide access beyond Canvas.
Selecting or closing an inspector restores the relevant selection focus.

## Scientific utilities and local evidence

Saved runs retain their existing format and 20-record limit. Save, rename, and
delete retain cross-tab locking and refresh. A failed save retains the exact
artifact; Retry and Download pending evidence use it without recapture. A new
capture is blocked until it is resolved. Applying a saved recipe creates a fresh
model, while Download evidence preserves the stored observation.

Comparison requires exactly two explicit records. Loss ranking requires matching
dataset and objective identities. Stored EMA, evaluation, and objective histories
retain their separate meanings and consistent chart legends.

Trace, activation statistics, backpropagation, and parameter probes use the
existing worker requests with duplicate/stale response guards. One-off requests
require a paused model and expose Pause while running. Checkpoint selection only
previews metadata; explicit paused Restore restores parameters and optimizer
state. Checkpoints are session-only; future shuffles may differ.

## Lessons and terminology

The library retains all ten canonical lessons and their presets. The active
lesson controller survives target navigation, and completion observes its actual
model session. Instructions point to Setup and Apply changes. Desktop lessons
use a side panel; compact lessons leave the target control reachable.

`concepts/conceptCatalog.ts` is the React-free vocabulary authority. The nine
concepts are available through Shortcuts and help; contextual help and training
explanations reuse them. Do not duplicate scientific definitions in new tooltips or onboarding copy.

## Loading and maintained boundaries

Education, workspace utilities, code exports, inspection, and results plots have
meaningful lazy boundaries. Sharing a lazy chunk does not mount hidden panels.
Engine, worker protocol, frame-buffer semantics, V2 schema, URL format, saved-run
format, and checkpoint format remain unchanged. The replaced Build/Run shell,
unused panels, and old shell styles are retired after consumer checks.

Runtime tokens live in `styles/atelier.css`. `styles/components.css` contains
shared feature styling. Avoid reintroducing old shell overrides or hardcoded
Canvas/SVG theme colors. The full feature and release gates live in the
[Atelier acceptance checklist](../qa/signal-atelier-acceptance.md).
