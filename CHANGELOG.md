# Changelog

## Unreleased

### Fixed

- Saving in two Safari tabs at the same moment no longer lets one tab overwrite the other's saved run.
- The spiral lesson no longer gets stuck near guessing. Its preset now uses a wider network that learns the spiral, usually within 1,000 tries, and the last step says to press Play and wait for "Got it."

## 2.1.0

One screen that visibly learns.

### New

- **Play**, one main screen: the dots, the network and what it believes, under a question such as "Can it fence in the blue dots?". It fits a laptop or a phone without scrolling.
- A new starting experiment that passes 95% on unseen dots within 1,500 tries, so you can watch it happen.
- One plain line that says how learning is going, from "Just guessing." to "Got it."
- **Lab**, one panel for every expert tool: Setup, Numbers, Under the hood, Saved and Code. On a wide screen it opens beside the network.

### Changed

- The play controls moved to the bottom of the screen, with one score and one small curve.
- Lessons, help and themes are in the ⋯ menu.
- Setup, Network, Results and Inspect are no longer separate tabs. Everything in them is on Play or in the Lab.

### Fixed

- The Numbers controls in the Lab no longer jump around while the network trains.
- Safari: the page no longer overflows at 200% zoom.
- Weak contrast in the confusion matrix and the code format buttons, and a code box that could not be scrolled by keyboard.
- Saved-run tables adapt to the width they have.

Links, saved runs and settings from 2.0 still work. A shared link keeps its own settings.
