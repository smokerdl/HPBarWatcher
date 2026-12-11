# ES Full-Fill Candidate Overlap Diagnostic

Date: 2026-12-11
Branch: `debug/es-overlap-candidates-20261211`
Base commit: `9895926dcc94cc8544c4f9887b2cb2105ca3e1ec` (`main`)

## Symptom and root cause

Two control screenshots were supplied for the same HUD position and character:

- `Снимок экрана 2026-12-11 224922.png` — HP 100%, ES 100%, Mana 100%; rejected.
- `Снимок экрана 2026-12-11 225007.png` — HP 100%, ES 0%, Mana 100%; accepted.

The full-ES screenshot produced three validated windows for the same physical pair of bars:

| HUD X | Mean error | Max channel error |
|---:|---:|---:|
| 17 | 9.074797 | 29 |
| 18 | 9.126829 | 29 |
| 19 | 9.202439 | 35 |

The old ambiguity calculation compared the first two raw scan windows. Their score margin was `0.0520325`, below the unchanged `0.08` limit. These windows were not independent HUD candidates: all three overlapped the same two bar bodies almost completely. The ES-empty control screenshot had already been accepted with a distinct-window margin of `0.0918699`.

## Fix

The detector now groups validated candidates by the shared pixel coverage of the HP and Mana body strips. A candidate joins the best-scoring representative's group only when at least 97% of the two body strips overlap.

- The two five-row bar bodies are measured separately; the empty vertical gap between them is excluded.
- Adjacent horizontal scan offsets of the same bars are collapsed into one spatial candidate group.
- A vertical displacement is not collapsed as a duplicate.
- Ambiguity is measured between distinct group representatives, not overlapping scan windows.
- The early-stop rule uses the same group representatives. When only one group exists, it stops once remaining lower bounds cannot fall inside the unchanged ambiguity margin.

No colour palette, max-channel/mean-error limit, 0.08 ambiguity threshold, resolution scaling, fill tolerance, coordinate tolerance, Mana validation, or overlap rejection rule was changed.

## Verification

### Supplied screenshots

| Capture | Result | HP | ES | Mana | Candidate groups |
|---|---|---:|---:|---:|---:|
| 2026-12-11 224922 (full ES) | Detected | 100% | 100% | 100% | 1 |
| 2026-12-11 225007 (empty ES) | Detected | 100% | 0% | 100% | 1 |
| 2026-12-04 092926 (previous full-ES issue) | Detected | 100% | 100% | 100% | 1 |

The committed regression test contains only a compressed 10-row pixel sample from the two bars plus deterministic noise. It does not include the full desktop/game screenshots.

### Automated tests

`142 passed, 277 subtests passed`.

### 18,720-case integration matrix

The same nine historical HUD sources and the same 2,080 cases per source were run against this experimental detector.

| Metric | Result |
|---|---:|
| Tested | 18,720 |
| Detected | 10,428 |
| Rejected | 8,292 |
| Correct within ±1 px | 10,428 |
| Wrong accepts | **0** |
| Wrong positions | **0** |
| Fill errors greater than 1 px | **0** |
| Maximum absolute fill error | 1 px |
| Accepted overlapping cases | 1,608; all correct |

The output was compared case-by-case with the previous full-ES-fix matrix from 2026-12-04. All 18,720 case keys matched and **zero case outcomes or measured resource/position values changed**. The previously established matrix safety result is therefore preserved.

### Detector timing

Ten repeated detections of the 119×46 full-ES control image measured mean 49.582 ms, median 48.648 ms, P95 58.905 ms. This is a measurement of the experimental detector on that image, not a live-game polling guarantee.

## Scope and release boundary

- Experimental branch only; not pushed to GitHub.
- `main` remains at `9895926dcc94cc8544c4f9887b2cb2105ca3e1ec` and is clean.
- Main EXE was not rebuilt or changed during this diagnostic.
- The new test EXE still requires the user's in-game confirmation before any transfer to `main`.

## Input image fingerprints

| Capture | Size | Bytes | SHA-256 |
|---|---:|---:|---|
| 2026-12-11 224922 | 119×46 | 10,031 | `0DDC150123EB88845C102AB21C302A933361E529289C5F215B65E382973DC391` |
| 2026-12-11 225007 | 124×49 | 11,001 | `A62DB44B9894C0D9EC9367F8A766C6660DC3A26B020E25E0179A96FA24AA5524` |
| 2026-12-04 092926 | 144×68 | 26,639 | `65BF280E0061179760EA8FD8D725148F80D24B52E50C0ACED56A812845D0C57E` |
