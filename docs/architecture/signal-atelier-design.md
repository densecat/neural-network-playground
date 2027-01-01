# Signal Atelier design contract

The complete September 12, 2026 NN·FORGE vision is an interactive scientific workspace. The primary composition is one screen, Play: the dots → the network → what it believes, with a play bar underneath. Everything an expert needs is in one Lab panel. Generated reference images set composition and hierarchy; all displayed values come from accepted engine artifacts.

Runtime `apps/web/src/styles/atelier.css` is the canonical token source. Theme preferences are System, Light and Dark, initialized before paint and synchronized with device changes only in System mode. A storage failure keeps the current session choice usable.

| Role | Light | Dark |
|---|---|---|
| Canvas | #F7F6F2 | #17191B |
| Control surface | #EFEEE9 | #202326 |
| Main text | #202225 | #EEEDE8 |
| Supporting text | #666970 | #BCC0C2 |
| Rules | #D7D7D2 | #43484D |
| Accent | #D64C28 | #EF653F |
| Primary action | #C74424 / white | #EF653F / #17191B |

Use installed Inter for text and Space Grotesk for numeric evidence. Body 16px, labels 14px, page headings 32px; spacing 4/8/12/16/24/32/48. Surfaces stay flat, controls lightly rounded, neuron activation maps square. Class and signed-weight colors retain their meanings between themes and have labels or line styles.

Play has one question as its headline, one line that says how learning is going, and plain words; each plain phrase names its exact term in a tip. The Lab keeps the exact terms. Play stays at or below 24 controls and 100 words with the starting experiment.

| Usable width | Play | Lab |
|---|---|---|
| From 1200px | The dots, the network, what it believes, side by side | Opens beside Play and scrolls on its own |
| 760–1199px | Network left, what it believes right (it shows the same dots) | Takes the place of Play |
| Below 760px | What it believes above the network | Takes the place of Play |

An active lesson counts as a narrower screen: Play uses the two-picture layout and the Lab takes its place. Controls have 44px targets, safe-area padding, visible keyboard focus, and respect reduced motion and forced colors.

Each hidden layer has − and + above it, in the label row, so they stay under the pointer while neurons come and go. Where layers are close together the word "neurons" gives way to the number, and on the narrowest screens the buttons stack. At 1 and 16 neurons a button is marked unavailable but keeps focus.

Change opens a panel with the dot shapes, messiness, inputs and layers. It takes the left column on wide screens, a row above the network on tablets, and the place of the prediction on phones, where the tiles scroll sideways. It closes with the same button or Escape, and when a neuron is selected. Input pictures run from each input's lowest value (blue) to its highest (orange).

The play bar holds play, step, reset, speed, one large score, a small loss curve, the number of tries and a status line. Every value has a fixed width, so learning moves nothing.

One modal owns focus at a time. Escape dismisses the innermost dismissible surface. Essential errors persist beside their actions; transient status is reserved for acknowledgements. Setup changes have a shared Apply changes / Cancel footer and a guarded exit. Numeric drafts may be incomplete; canonical candidate validation determines whether they can apply. Share opens Lab → Code only after that guard succeeds, and the chosen code format is kept.

Every visual acceptance capture must use deterministic recipes and real engine output. Reference accuracy values must never become fixture UI data. Review light/dark captures at 1440/1280/1024/768/390/360px, breakpoint boundaries, landscape and 200% zoom before creating screenshot baselines.

Responsive rules use the `atelier` root container so browser/document zoom also
changes composition. `useAtelierViewport` exposes the usable width/height for
compact mounting and virtual-keyboard-aware forms. The play bar
sticks to the bottom of the screen, and stays in normal flow when the viewport is
600px tall or less. Setup flows with the Lab. Its Apply/Cancel
footer sticks to the bottom only when the container is at least 760px wide and
the viewport is more than 600px tall, with scroll margins so it never covers a
focused field; otherwise it stays in normal flow. Large graphs keep local pan,
zoom, and a bounded structural summary instead of shrinking neuron targets. The
graph grows with its largest layer and refits on resize until the user pans or
zooms; Fit restores that. Zoom buttons appear only when the whole network is not
in view at its fitted size. At a zoom limit the wheel scrolls the page.

At 1440x900 and 390x844 all of Play, with the starting experiment, fits without
scrolling. At 900px and narrower an active
lesson sits above the workspace, and resizing never hides its current step.
Pausing publishes a final frame, so the map and weights match the reported step.

The approved source gallery contains 20 states. Their complete feature mapping
and release checklist are maintained in `docs/qa/signal-atelier-acceptance.md`.
