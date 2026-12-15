# Classroom — the lunar-maps project, one phase at a time

The lab notes (`../notes.md`) record what was done. This folder teaches it. The goal is to
know the data, the analysis and the physics well enough to defend every number in the
notes without opening them.

Each lesson has four parts:

1. **Lesson.** The idea of the phase in a page: the physics, the data, and what it found.
2. **Numbers to carry.** A short list worth knowing by heart, each with its order of
   magnitude and where it comes from.
3. **Back of the envelope.** Calculations to do on paper, or in five lines of Python.
   Each one checks a number that the project got from MCNP or from the data.
4. **Write it yourself.** Short scripts against the real archives on the data drive,
   using `wara.planetary`. Each one should take 10–40 lines. Try it before looking at
   the hint.
5. **Quiz.** Questions to answer out loud. Some check facts, and most check that you
   understand why.

The worked answers are in `answers/`, one file per lesson. Read them after you try.

| # | Lesson | Phase | Status |
|---|---|---|---|
| 00 | [How the Moon glows](00_how_the_moon_glows.md) | physics primer | ready |
| 01 | [The data and their traps](01_phase0_data.md) | 0 | ready |
| 02 | [Reducing the RDR ourselves](02_phaseA_reduction.md) | A | ready |
| 03 | [Th and K from the lines](03_phaseB_th_k.md) | B | ready |
| 04 | [The instrument, modelled](04_phaseC_instrument.md) | C | ready |
| 05 | [Temperature, ice and the emulator](05_phaseD_temperature_emulator.md) | D | ready |
| 06 | [Unmixing the whole spectrum](06_phaseE_unmixing.md) | E | ready |
| 07 | [Revisit: two Th scales in one fit](07_revisit_two_th_scales.md) | E, revisited | ready |
| 08 | [Revisit: auditing what the model was given](08_revisit_auditing_inputs.md) | A–E, revisited | ready |

**Before you start.** You need wara with the `lunar` and `3d` extras, and the data
root on F: (`wara.planetary.datadir.data_root()`). Phases A–C also need the mission
cache: run `python analysis/lunar/build_mission.py` once (about 3 minutes).

**Suggested pace.** One lesson per sitting, about an hour. Do lesson 00 first: every
later lesson assumes its vocabulary.
