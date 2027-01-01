# NN·FORGE plan, 2.1 to 2.5

Status: draft for approval. Nothing here is built yet. Delete this folder once 2.5 ships.

## The idea

**One living network.** One main screen where you watch a network learn, change it with your hands, and ask it why. Everything else is one step away or gone.

![Mock-up of the main screen: the dots on the left, a living network in the middle, what it believes on the right, and a play bar with a replay strip below](main.webp)

This is a mock-up of where 2.5 ends up. The dots, colours, weights and percentages come from a real run of our engine: today's dots and today's two layers of four, learning with Adam at 0.03. The layout is the proposal.

| In the picture | Arrives in |
|---|---|
| One screen, large network, one big number, plain words, Lab | 2.1 |
| The + buttons and the row of dot shapes | 2.2 |
| "Click any dot to see why it thinks so" | 2.3 |
| Challenges | 2.4 |
| The strip of small pictures and "drag to rewind" | 2.5 |

### Rules for every version

1. **Show it before you say it.** If a picture can carry it, cut the sentence.
2. **Touch the thing itself.** Change the network on the network, not in a form about the network.
3. **Everyday words first, exact numbers one click deeper.** The nerdy part stays, in its own place.
4. **Every screen leaves a question open**, and the next click answers it.
5. **One in, one out.** A new feature replaces an old one. We never raise the download limits to make room.
6. **Only true pictures.** Everything drawn comes from the real running network. This is what we already do well.

## What is wrong today

| Finding | Measured today |
|---|---|
| The first thing a visitor sees learns too slowly | 25 seconds of training to reach 95%. After the first 5 seconds it was still at 44.7%, no better than guessing |
| Too many places to look | 3 sections, 4 tabs, 9 sub-tabs and a menu with 4 more windows |
| Too much on the main screen | 44 controls and 237 words at 1440 × 900, and it needs scrolling (1,229 px tall) |
| You cannot touch the network | Changing dots or layers means leaving it, filling in a form and pressing Apply |
| "How does it know?" is the dullest page | Inspect starts as a form with a sample number on a mostly empty page |
| It talks like a lab report | "Batch loss · EMA", "Moderate capacity", "Deterministic data split" |
| One lesson cannot succeed | The spiral lesson's network stayed at 63 to 64% in all six runs of 8,000 steps |

## Three decisions I made for you

Each one can be changed. Tell me before the version that uses it starts.

| Decision | What the plan assumes | Used from |
|---|---|---|
| Expert tools | Keep them all, together in one **Lab** panel. Nothing scientific is deleted. | 2.1 |
| Starting experiment | The bare web address opens a version that learns in seconds. Shared links keep their own settings. | 2.1 |
| The ten text lessons | Eight visual challenges replace them. | 2.4 |

## Where everything goes

| Today | What happens | New place |
|---|---|---|
| Network tab | Becomes the main screen | Play |
| Play, Step, Reset, Speed | Keep | Bar at the bottom of Play |
| Test accuracy, test loss, step, epoch | Accuracy (or error for number-guessing) stays large, steps become "tries" | Play. Loss and epoch in Lab |
| Four metric tiles under the network | Remove from Play | Lab → Numbers |
| Setup: Dataset, Network, Training | One form, no sub-tabs. The common edits move onto the network in 2.2 | Lab → Setup |
| Results: Prediction | Merge with the main picture, since it is the same picture | Play |
| Results: Learning progress | Small curve on Play, full chart in Lab | Play and Lab → Numbers |
| Results: Errors & confusion | Move | Lab → Numbers |
| Inspect: Trace | Replaced by clicking a dot in 2.3 | Lab until 2.3, then Play |
| Inspect: Activations, Gradients, landscape | Move | Lab → Under the hood |
| Neuron details panel | Replaced by clicking a neuron in 2.3 | Play |
| Weights/Activations switch, edge filters, legend, zoom buttons | Edge filters and view switch move. Zoom appears only when the network does not fit | Lab → Under the hood |
| Capacity badge, architecture summary, hints | Remove the visible text. Keep a description for screen readers | – |
| Saved runs and comparison | Move, same storage | Lab → Saved |
| Session checkpoints | Move, then also power rewind in 2.5 | Lab → Saved |
| Export / import, code | Move | Lab → Code |
| Share setup | Keep, renamed Share | Top bar |
| Lessons | Stay reachable from the ⋯ menu until challenges replace them in 2.4 | ⋯ menu |
| Guidance density (More / Standard / Compact) | Remove. One good explanation instead of three lengths | – |
| "Start small" notice and first exercise | Remove. The new starting experiment does this job | – |
| Theme, shortcuts, help, word list | Keep | ⋯ menu |

The Lab is one panel with five sections: Setup, Numbers, Under the hood, Saved, Code. On a wide screen it opens beside the network, so you can see the effect. On a phone it fills the screen.

### Plain words

| Today | Becomes |
|---|---|
| Circle experiment · Shape a network. Watch it learn. | Can it fence in the blue dots? |
| Data | The dots |
| Prediction | What it believes |
| Test accuracy | right on dots it never saw |
| Test loss, on the curve | How wrong it is |
| Step 600 | 600 tries |
| Class 0, Class 1 | Blue, Orange (plus a shape or label, never colour alone) |
| Bias, in the vote | Head start |

The Lab keeps the exact terms. Each plain phrase names its exact term in its help tip, so people learn the real word.

---

## 2.1 One screen that visibly learns

**What you will notice:** you open the site, press play, and within about three seconds a fence starts closing around the blue dots. The main view fits on one screen. The clutter is gone.

### The new starting experiment

Same dots, same two layers of four neurons, same speed setting. Only the learning method changes, to Adam at 0.01. I timed this in the real app, from pressing play to 95% on unseen dots:

| Setting | Time | Tries |
|---|---|---|
| Today (SGD, 0.03) | 25 seconds | 7,510 |
| **Proposed (Adam, 0.01), same random start** | **3.4 seconds** | **1,010** |
| Proposed, five other random starts | 2.8 to 5.8 seconds | 800 to 1,710 |
| Faster option (Adam, 0.03), six starts | 0.9 to 3.8 seconds | 250 to 1,055 |

I chose 0.01 over 0.03 because the fence should form slowly enough to watch. The faster one can be over in a second.

### Work

Sizes are small (S), medium (M) and large (L), compared with each other.

| # | Item | Main files | Size |
|---|---|---|---|
| 1 | Add a separate starter recipe, used for the bare address and "Start over". Leave `DEFAULT_EXPERIMENT_DOCUMENT` alone, because saved formats and many tests rely on it | `packages/shared/src/constants.ts`, `apps/web/src/store/usePlaygroundStore.ts` | S |
| 2 | Split the shell into a Play screen and a Lab panel. Delete the workspace tabs and sub-tabs | `App.tsx`, new `components/play/`, new `components/lab/` | L |
| 3 | Translate old stored navigation, so a returning visitor who last used Results or Setup lands somewhere sensible | `store/useLayoutStore.ts` | S |
| 4 | Make the network the largest thing. Zoom the dots and belief pictures to where the dots are: the circle fills only the middle half of its plot today | `AtelierNetwork.tsx`, `NetworkGraphCanvas.tsx`, `networkGraphPainter.ts`, `DecisionBoundaryCanvas.tsx` | M |
| 5 | Bottom bar: play, step, reset, speed, one number, small curve | `AtelierTransport.tsx`, `store/metricHistoryBuffer.ts` | M |
| 6 | A question as the headline for each of the 11 dot shapes, such as "Can it untangle a spiral?", and one live line under it: "Just guessing", "Getting warmer", "Stuck", "Got it". The line follows fixed rules on the real accuracy and loss | `explanations/trainingExplanations.ts`, new small text file | S |
| 7 | Plain words everywhere outside the Lab | all of the above | S |
| 8 | Move the expert views into the five Lab sections, and point the old lessons at the new places | `components/controls/*`, `lessons/lessonRegistry.ts` | M |
| 9 | Phone layout: belief picture on top, network below, play bar at the bottom | `styles/atelier.css` | M |
| 10 | Fix the known Safari overflow at 200% zoom while moving Prediction and Errors & confusion | Lab → Numbers | S |

<img src="phone.webp" alt="Mock-up of the phone screen: belief picture on top, network below it, play bar at the bottom" width="300">

### Done when

- On the bare address, the starter passes 95% within 1,500 tries in a real browser test.
- The whole of Play fits without scrolling at 1440 × 900 and 390 × 844 with the starter.
- Play has at most 24 controls (44 today, both counts including the neurons) and at most 100 words (237 today).
- Every item in "Where everything goes" can still be reached, and has a test at its new place.
- Nothing jumps around while it learns.
- An old shared link, an old saved run and old stored settings each open correctly in a test.
- The total download is no larger than after the cleanup (223,061 bytes compressed).

**Not in 2.1:** direct editing, click-a-dot, challenges, rewind.

**Main risk:** the shell change breaks many browser tests at once, because they click tabs that no longer exist. Each one gets rewritten for where the feature went. None is skipped or dropped without a replacement.

---

## 2.2 Hands on the network

**What you will notice:** press + and a neuron appears. Tap the spiral and the dots change. No form, no Apply.

### Work

| # | Item | Main files | Size |
|---|---|---|---|
| 1 | Add and remove neurons (1 to 16) and layers (0 to 6) on the network | `NetworkGraphCanvas.tsx`, `store/recipeEdits.ts` | M |
| 2 | Pick from all 11 dot shapes with small previews, plus a messiness slider (noise) | `AtelierNetwork.tsx`, `DatasetPreviewCanvas.tsx` | M |
| 3 | Switch inputs on and off at the left edge, each with a small picture of what it sees | `store/recipeEdits.ts`, `networkGraphPainter.ts` | M |
| 4 | Undo and redo for these edits | `store/commitRecipeEdit.ts`, new small history store | S |
| 5 | Fast clicking: join quick edits together so the last one always wins | `store/commitRecipeEdit.ts`, `hooks/useTraining.ts` | M |

The functions behind these edits already exist and are tested. I kept them during the cleanup for this reason.

**Checked when 2.2 started:** true for the recipe changes themselves (layer sizes, dots, noise, inputs) and for publishing them, where a newer edit already replaces an older one. Not covered: limits on neurons and layers, undo, and carrying on after an edit. Apply leaves training paused, so "keeps running" was new work.

**Built:** all five items. Neurons change on the network. Dots, messiness, inputs and layers sit behind one Change button, because Play may show at most 24 controls. Undo and Redo appear after the first change. Still open: a check by touch on a real phone, and the release.

**A choice to know about:** every edit starts the network from scratch, as Apply does now. If it was running, it keeps running. Letting a network keep what it learned while it grows would be lovely, but it needs new engine work, so it is a later idea.

### Done when

- Adding a neuron, removing a layer, changing the dots and switching an input each take one or two clicks, by mouse, touch or keyboard.
- Twenty fast clicks always end on the last choice, with no error.
- Undo brings back the exact earlier recipe.
- All buttons are at least 44 px and usable at the largest network, 6 layers of 16.
- Editing while the Lab Setup form has unsaved changes never loses either one silently.

**Not in 2.2:** drawing your own dots, dragging wires, keeping learned weights.

---

## 2.3 How does it know?

**What you will notice:** click a dot and it lights a path through the network. Each neuron votes blue or orange, and you see who won the argument. This is the heart of the app.

![Mock-up after clicking a dot: the active path lights up, each neuron shows its vote, and a panel explains the result](why.webp)

### Work

| # | Item | Main files | Size |
|---|---|---|---|
| 1 | Click any dot, or any empty spot, and get its path. The engine can already trace a point, but the app may only ask about numbered samples, so the request needs a "this spot" option | `packages/shared/src/workerProtocol.ts`, `worker/training.worker.ts` | M |
| 2 | Light the path from left to right in about half a second. Instant for people who prefer less motion | `networkGraphPainter.ts` | M |
| 3 | Show votes: how hard each last-layer neuron pushes towards blue or orange, plus the head start. They must add up to the network's real answer | new `explanations/votes.ts` | M |
| 4 | Drag the dot and watch the votes change | `useInspectionPanelController.ts`, replaced by a smaller controller | M |
| 5 | Click a neuron: a large view of what it looks for, who feeds it and who listens to it | replaces `NetworkSelectionDeck.tsx` | M |
| 6 | Switch a neuron off and see what the network forgets. Nothing learned is lost | `packages/engine/src/network.ts`, worker | M |
| 7 | "Show the maths": the real sum with the real numbers, one click deeper | same panel | S |
| 8 | Remove the old Trace form and the old neuron panel | `components/controls/inspection/` | S |

**Behaviour:** clicking a dot pauses the training, and closing the panel continues it if it was running. For three colours, votes are for the colour you clicked. For number-guessing shapes, votes push the answer up or down.

### Done when

- The votes plus the head start equal the engine's own result in a test, for two colours, three colours and number-guessing.
- Dragging stays smooth: only the newest position is ever waiting, and an old answer never replaces a newer one.
- Switching a neuron off and on again gives back exactly the same picture and accuracy.
- Everything also works with the keyboard and reads sensibly in a screen reader.
- A first-time visitor finds it without instructions. Best checked with two or three real people.

**Not in 2.3:** explaining how learning itself works backwards through the network. Gradients stay in the Lab.

---

## 2.4 Challenges

**What you will notice:** short puzzles with a goal you can see. You learn the idea by getting stuck and then unstuck.

I ran the engine on these set-ups, with six random starts each. At normal speed the app does about 300 tries a second, so most take a few seconds. "Solved" means 95% on unseen dots, or 90% for the first one.

| Challenge | The surprise | What I measured |
|---|---|---|
| **One straight cut.** Split two clouds with no hidden neurons | One line can be enough | Solved in 25 to 75 tries |
| **The impossible line.** Now the four-corner pattern (XOR) | One line can never do it. You need more neurons | No hidden neurons: never above 63%. Two layers of four: 225 to 1,250 tries |
| **Smallest fence.** Close the circle with as few neurons as you can | Three is the limit, because three lines make the smallest fence | 3 neurons: 500 to 3,600 tries. 2 neurons: stuck at 88 to 89% |
| **No neurons allowed.** Close the circle with none at all | Better inputs can replace neurons | With squared inputs: 125 to 275 tries |
| **One magic input.** Solve the four corners with no neurons | One right question beats a bigger brain | With x·y and a faster rate: 50 to 400 tries |
| **Rings in rings.** Beat the rings with a tiny network | Combine both tricks | Squared inputs and 3 neurons: 700 to 1,600 tries. Six neurons without them: stuck at 77 to 87% |
| **Break it.** Make learning fail using only the speed of learning | Learning too fast is worse than slow | Still to be measured |
| **The spiral.** The final boss | Better inputs help more than extra neurons | Two layers of eight: stuck at 64 to 65%. The same network with wave, squared and x·y inputs: 600 to 975 tries |

### Work

| # | Item | Main files | Size |
|---|---|---|---|
| 1 | Challenge list as plain data: starting point, goal, what you may change, up to two hints | new `challenges/challengeRegistry.ts` | M |
| 2 | A slim goal bar on Play: goal, progress, hint, next. The network stays the star | new `components/play/ChallengeBar.tsx` | M |
| 3 | Picker with each challenge's picture, and a solved mark kept in this browser | new component, new storage key | S |
| 4 | A test that proves each challenge can be solved, and that the obvious wrong answer fails | engine test | M |
| 5 | Remove the lessons and their panel. Keep the word list | `lessons/`, `GuidedLessonPanel.tsx` | S |

Regression, three colours, noise and regularization had lessons and get no challenge yet. The dots and settings themselves stay available in Play and the Lab. They are good candidates for later.

### Done when

- All eight can be solved by hand in a browser test, starting from their own start button.
- The start values are ones known to work, so nobody loses to bad luck.
- Leaving a challenge brings back your own experiment.
- The download is no larger than before, since the lessons leave.

**Not in 2.4:** scores, accounts, leaderboards, timers.

---

## 2.5 Rewind, share, polish

**What you will notice:** when it is done, drag the curve back and watch the idea form again. Then send someone the picture.

### Work

| # | Item | Main files | Size |
|---|---|---|---|
| 1 | Record small pictures while learning. Keep at most 60, dropping every second one when full, so early moments always survive | new `store/replayBuffer.ts`, `worker/frameBuffer.ts` | M |
| 2 | Drag the curve to rewind the whole network: neurons, wires and belief | `AtelierTransport.tsx`, `networkGraphPainter.ts` | L |
| 3 | "Continue from here", using the nearest of the up to 8 saved moments that already exist | `CheckpointPanel.tsx`, `hooks/useTraining.ts` | M |
| 4 | Share a link plus a picture, made in the browser. Nothing is uploaded | `ConfigPanel.tsx` | M |
| 5 | Final polish: small moments of delight, dark theme, phone, empty and error states | all | M |
| 6 | Second cleanup of whatever 2.1 to 2.4 replaced | all | S |

**Memory:** 60 pictures of the starter need under 1 MB. The largest network needs about 9 to 10 MB. Both are fine, and the test will hold us to a 12 MB limit.

### Done when

- Rewinding never changes the live network, and letting go returns to now.
- The screen always says when you are looking at the past.
- Recording does not slow training beyond the existing speed limits.
- A shared link opens the same experiment on another device.

**Not in 2.5:** video or GIF export, accounts, cloud saving.

---

## What must never break

- Old shared links, saved runs and exported files keep opening. Their formats do not change.
- Same recipe and same random seed give the same result.
- Everything runs in the browser. Nothing is sent anywhere.
- Keyboard, screen reader, 44 px targets, reduced motion, light and dark all keep working.
- Download limits stay as they are: 152,245 bytes for the first load and 234,161 in total, compressed. After the cleanup there are about 11,000 bytes spare in total, so each version has to delete what it replaces.

Two written design rules change in 2.1: the play controls move from the top to the bottom of the screen, and the tab layout goes away. `docs/architecture/signal-atelier-design.md` and `product-shell.md` get updated in the same change.

## Order of work

0. **Merge the cleanup first**, on its own. It changes nothing you can see.
1. One branch and one pull request per version. A merge to `main` publishes the site automatically, so a half-finished version never goes there.
2. Inside each version, build the frame first and then the parts that can go side by side:

| Version | First | Then side by side | Last |
|---|---|---|---|
| 2.1 | Items 1 to 3 | Network (4, 6), bottom bar (5), Lab (8, 10) | Words, phone, full check |
| 2.2 | Fast-edit handling (5) | Neurons and layers (1), dots (2), inputs (3) | Undo, full check |
| 2.3 | "This spot" request (1) and vote maths (3) | Path and drag (2, 4), neuron view (5, 7), switch-off (6) | Remove old form, full check |
| 2.4 | Challenge data and its test (1, 4) | Goal bar (2), picker (3) | Remove lessons, full check |
| 2.5 | Recording (1) | Rewind (2, 3), share (4) | Polish and second cleanup |

3. Every version ends the same way: all tests in Chromium and Safari's engine, size and speed limits, light and dark screenshots at desktop and phone, then version number, short changelog and a GitHub release. You try it before it is merged.

Each version is worth having by itself, so we can stop or change direction after any of them.

## Small leftovers

- **Release check before merging.** The full release check only runs after a merge today. In 2.1, let it also be started by hand on a branch.
- **Old branches.** Eight old branches are fully merged and three hold work of their own. I will not delete any without your word.
- **Older training code in the engine.** Many tests still use it. Decide in the 2.5 cleanup.

## Good ideas for later

Draw your own dots. Let a network grow without forgetting. Two networks racing side by side. A short film of the learning. These wait until 2.5 is out.

## How the numbers were made

- **Starting experiment:** timed in the built app in Chromium at the default speed (5×), on this cloud machine. Your computer may be a little faster or slower.
- **Challenges and the spiral lesson:** measured by running the project's engine directly, with shuffled data and six random starts, checking every 25 tries, for 5,000 to 9,000 tries each. The app shuffles in its own order, so exact counts will differ a little there.
- **Controls, words and height:** counted in the running app at 1440 × 900.

The tests in each "Done when" list have the final say.
