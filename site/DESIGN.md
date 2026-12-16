---
name: RL_Lab
description: Research site for an LLM-taught PPO study, set as a night railway timetable.
colors:
  station-ink: "#0b0f14"
  paper: "#eceae4"
  signal-grey: "#9aa1a9"
  rule: "#222b35"
  rule-strong: "#3a4552"
  wall: "#2c3642"
  line-reflexion: "#3987e5"
  line-llm: "#d95926"
  line-oracle: "#199e70"
  line-rnd: "#c98500"
  line-count: "#d55181"
  line-ppo: "#0ca30c"
  object-red: "#e5534b"
  object-green: "#57ab5a"
  object-blue: "#6cb6ff"
  object-purple: "#b083f0"
  object-yellow: "#daaa3f"
  object-grey: "#adbac7"
typography:
  display:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "clamp(40px, 5.4vw, 64px)"
    fontWeight: 600
    lineHeight: 1.02
    letterSpacing: "-0.01em"
  headline:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "clamp(32px, 3.6vw, 44px)"
    fontWeight: 600
    lineHeight: 1.08
  title:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "26px"
    fontWeight: 600
    lineHeight: 1.12
  label:
    fontFamily: "Barlow Condensed, Arial Narrow, sans-serif"
    fontSize: "17px"
    fontWeight: 600
    lineHeight: 1
    fontFeature: "tnum"
  body:
    fontFamily: "Source Serif 4, Georgia, serif"
    fontSize: "19px"
    fontWeight: 400
    lineHeight: 1.6
  code:
    fontFamily: "Overpass Mono, ui-monospace, monospace"
    fontSize: "15px"
    fontWeight: 400
    lineHeight: 1.7
rounded:
  control: "2px"
  bullet: "50%"
spacing:
  pad-phone: "20px"
  pad-tablet: "32px"
  pad-desktop: "48px"
  gutter: "24px"
  section: "64px"
  measure: "68ch"
components:
  button:
    backgroundColor: "{colors.station-ink}"
    textColor: "{colors.paper}"
    typography: "{typography.label}"
    rounded: "{rounded.control}"
    padding: "10px 14px"
    height: "40px"
  button-selected:
    backgroundColor: "{colors.paper}"
    textColor: "{colors.station-ink}"
  line-bullet:
    rounded: "{rounded.bullet}"
    size: "14px"
  code-block:
    backgroundColor: "{colors.station-ink}"
    textColor: "{colors.paper}"
    typography: "{typography.code}"
    padding: "20px 22px"
---

# Design System: RL_Lab

## Overview

**Creative North Star: Night Kursbuch.** The page reads like a railway timetable printed for night service: each method is a line with its own colour, a plan is a route with stops, and results are arrival tables read to two decimals. It is dark and exact without being a "hacker" dashboard: no neon, no glow, no terminal cosplay. Authority comes from rule weight, tabular figures and the fact that every number traces back to a committed file.

Key characteristics:

- Blue-black station ink, paper-white type and a single grey; colour appears only where it identifies a method line or a MiniGrid object.
- Hierarchy by rule weight (hairline, 1px, 3px timetable bar) and by type, never by fills, gradients or shadows.
- A condensed wayfinding grotesk for the frame, a sturdy reading serif for the column, a monospace only for code, paths, run ids and hashes.
- Figures are keyboard-complete and each has a text equivalent; numbers are rendered at build time from the same file the paper reads.

## Colors

### Neutral

- **Station Ink** (`#0b0f14`): the only ground. Every surface, control and code block sits on it.
- **Paper** (`#eceae4`): all primary text, headings, the 3px timetable bars and the selected state of controls.
- **Signal Grey** (`#9aa1a9`): secondary text, column heads, captions, evidence paths and unselected navigation.
- **Rule** (`#222b35`) and **Rule Strong** (`#3a4552`): hairlines between table rows and section dividers; Rule Strong also outlines controls.
- **Wall** (`#2c3642`): MiniGrid walls inside the demo grid only.

### Method lines

Six line colours, validated on Station Ink for colour-vision deficiency (adjacent ΔE ≥ 8.4) and contrast (≥ 3:1): **Reflexion Blue** (`#3987e5`), **LLM Vermilion** (`#d95926`), **Oracle Green** (`#199e70`), **RND Amber** (`#c98500`), **Count Rose** (`#d55181`), **PPO Green** (`#0ca30c`). They are applied through `data-line` on the element, which sets `--c`.

### Grid objects

The six MiniGrid object colours (`object-*`) are drawn inside the demo grid and nowhere else.

**The Line Colour Rule.** A colour on this page always names a method or a grid object. If an element is coloured and you cannot say which line it belongs to, remove the colour.

## Typography

### Hierarchy

- **Display** (Barlow Condensed 600, 40 to 64px fluid, 1.02): the page title only.
- **Headline** (Barlow Condensed 600, 32 to 44px fluid): section headings.
- **Title** (Barlow Condensed 600, 26px): sub-section headings, finding claims and table titles.
- **Label** (Barlow Condensed 500 to 600, 14 to 20px, tabular figures): navigation, controls, table cells, figure numbers.
- **Body** (Source Serif 4, 18px phone / 19px desktop, 1.6, 68ch measure): the reading column.
- **Code** (Overpass Mono, 15px in blocks, 0.84em inline): commands, file paths, run ids and commit hashes.

**The Two Voices Rule.** The frame speaks in Barlow Condensed and the argument in Source Serif 4. A sentence that makes a claim is set in the serif; a number in a table, a label or a control is set in the condensed face with tabular figures.

## Layout

A 1340px column with 20/32/48px side padding at phone/tablet/desktop. The masthead uses a 12-column grid (title and answer on 7, arrival table on 5 from 1100px). Sections are separated by 88px and a 1px Rule Strong divider; the masthead closes with a 3px Paper bar. Prose holds a 68ch measure. Findings are timetable rows: one column on phones, claim over body and figure from 768px, claim, body and figure side by side from 1100px. The top bar is sticky and becomes two rows below 900px, with the section links scrolling horizontally.

## Elevation & Depth

Flat. There are no shadows, no blur and no tonal layers; depth is never implied. Separation is drawn with rules. The only patterned fill is the 45° hatch that marks unseen cells in the demo grid and the distillation window on the learning curves.

**The Rule Weight Rule.** Hairline for rows, 1px for dividers and outlines, 3px for the bar that opens a table, a list of findings, a code block or the masthead. Nothing else carries hierarchy.

## Shapes

Square by default. Controls take a 2px radius so they read as printed keys rather than pills. Line bullets are rings (a 4px border on a 14px circle, 3px on 12px in dense lists), the same mark used on the method map stops.

## Components

- **Arrival table.** Methods as line-bullet rows with IQM, 95% CI and an interval glyph on a 0 to 1 scale; opened by a 3px Paper bar, rows split by hairlines. On phones the glyph narrows so the interval stays on one line.
- **Finding row.** Claim (Title), reading (Body), and a figure block: line-bullet `dt`/`dd` pairs in Label type with a monospace evidence path linking to the committed file.
- **Buttons, segmented controls, tabs, selects.** Station Ink with a 1px Rule Strong outline, 40px tall, Label type; hover lifts the outline to Paper; selected inverts to Paper on Ink. Disabled drops to 45% opacity.
- **Route strip.** The teacher's plan as stops on a line in the method's colour; the stop advances with the agent. Reflexion lessons appear beneath as numbered service notices.
- **Training log.** One lane per call stream, ticks for planner calls and rings for reflections, with a detail panel whose head carries the lane's line bullet.
- **Code block.** Station Ink, 1px Rule Strong outline with a 3px Paper top bar, Overpass Mono at 15px, comments aligned to one column.
- **Focus.** A 2px Paper outline offset by 3px on every focusable element.

## Do's and Don'ts

- Do link every finding and figure to the committed file it comes from.
- Do render numbers from `results/` at build time; a missing number fails the build.
- Do keep every method present as a grey context line when another is selected.
- Do give every figure a keyboard path and a text equivalent.
- Don't use gradients, glows, shadows, blur or neon accents.
- Don't use a method colour for decoration, emphasis or status.
- Don't set prose in the condensed face or numbers in the serif inside tables.
- Don't round controls beyond 2px or use pills.
