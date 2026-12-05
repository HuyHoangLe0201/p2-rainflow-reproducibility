# Rainflow gate and replay benchmarks

Python library for selecting a switching continuation under per-device rainflow budgets. The benchmark archive includes inverter models, inputs, schedules and scripts to reproduce the numerical results.

## Connect your model

Run from the repository root or install the local package with Python 3.10 or later using `python -m pip install .`. The gate uses the Python standard library. The simulator dependencies below apply to the benchmark scripts.

~~~python
from rainflow_gate import Outcome, select

def replay(state, actions, outcome):
    # Example model. Each pair bounds the complete suffix including cooldown.
    charge = {"hold": (2, 2), "track": (4, 1)}[actions[0]]
    return Outcome(charge, feasible=True)

decision = select(
    ("hold",), ("track",), state=None, settled=(1, 1),
    budgets=(4, 4), outcomes=("nominal",), replay=replay,
)
assert decision.actions == ("hold",)
~~~

Pass the current state and rainflow memory to your replay function. Use the same device order for settled charge, budgets and additional charge. The adapter checks all step, service and terminal constraints for each declared outcome and reports a conservative additional charge per device. Include open cycles in terminal settlement. Supply the complete outcome set for the desired guarantee. Calling the gate with a missing or rejected proposal returns the retained suffix when that suffix remains certified. An invalid retained suffix raises an error. The gate uses one fixed action sequence across the declared outcomes.

~~~powershell
python -m unittest discover -s tests
~~~

## Reproduce all seven benchmark figures

Use Windows x86-64, CPython 3.10.19 and pdfLaTeX with TikZ, geometry and amsmath (tested with TeX Live 2026). Run in PowerShell from a short working path. Check out the desired release commit before creating the environment.

~~~powershell
git clone --branch p2-cep-checked-2026-12-05 https://github.com/HuyHoangLe0201/p2-rainflow-reproducibility.git p2
Set-Location p2
if ((python --version) -ne "Python 3.10.19") { throw "Select CPython 3.10.19." }
python -I -m venv .venv
$Python = (Resolve-Path .venv/Scripts/python.exe).Path
& $Python -I -m pip --isolated install --only-binary=:all: --require-hashes -r P2_Reviewer_Reproducibility/requirements-lock-win64.txt
& $Python -I -m pip check
$run = Join-Path $env:TEMP ("p2-figures-" + [guid]::NewGuid())
& $Python -I -B figure_replay/reproduce.py $run
~~~

The output contains seven_figures.pdf, seven inline LaTeX figure environments and the synthetic, steady and transition JSON records. Each complete figure environment and caption is checked against its SHA-256 digest from the verified benchmark (UTF-8, LF). The standalone PDF uses a different document class.

Figures 1 and 2 are mechanism diagrams. Figures 3 and 6 replay the selected actions; the adapted Peng action sequence is regenerated and its digest checked. Figure 4 ranks the expanded pooled catalogue. Figure 5 checks each device against both archived modulation outcomes.

Figure 7 replays the thermal and hard-budget schedules from their initial states on the 200 and 100 microsecond grids. On the fine grid each command is held for two steps and 100 half-steps preserve the 10 ms edge window. The first half-step after 26.6038 s fails the tracking guard (mask 16). The next boundary is recorded for electrical diagnosis only. To run just this experiment after the setup above:

~~~powershell
& $Python -I -B figure_replay/transition.py P2_Reviewer_Reproducibility (Join-Path $env:TEMP "p2-transition.json")
~~~
## Schedule catalogues

| Dataset | Contents |
| --- | --- |
| [Original catalogue](P2_Reviewer_Reproducibility/output/research/P2_MissionRF_BoundaryScan_20261120/results.json) | 27 candidate policies per synthetic duty, with tracking, temperature, work and per-device rainflow charge |
| [Expanded catalogue](P2_Reviewer_Reproducibility/expanded_results.json) | All 64 candidates for the main duty, including the original 27 |
| [30 s FCH2Rail mapping](P2_Reviewer_Reproducibility/P2_PublicRail_FCH2Rail_20261122/results.json) and [36 s mapping](P2_Reviewer_Reproducibility/followup_20261126/fch36/results.json) | Catalogue and results for each mapped demand |
| [Measured-current catalogue expansion](P2_Reviewer_Reproducibility/joint_schedule/replay/result.json) | 86 candidates on the bench-derived duty, including all original and adaptive schedules |
| [Recorded switch vectors](P2_Reviewer_Reproducibility/output/research/P2_MissionRF_BoundaryScan_20261120/brake_+200bp_actions.npz) | Stored vectors for the three selectors in the main duty. The replay scripts regenerate the switching schedules. |

The catalogues distinguish policy combinations from unique switching sequences. See the [model, scripts and data layout](P2_Reviewer_Reproducibility/README.md) for the service rule, additional tests and archived results.

## Reproduce the results

Use Windows x86-64 and CPython **3.10.19**. We verified the Anaconda build with the pinned wheels and hashes below. Start with that interpreter on the PowerShell path and clone from a short working directory.

```powershell
git clone --branch p2-cep-checked-2026-12-05 https://github.com/HuyHoangLe0201/p2-rainflow-reproducibility.git
Set-Location p2-rainflow-reproducibility
$base = (Get-Command python -CommandType Application | Select-Object -First 1).Source
if ((& $base --version) -ne "Python 3.10.19") { throw "Select CPython 3.10.19." }
& $base -I -m venv .venv
$Python = (Resolve-Path .\.venv\Scripts\python.exe).Path
Set-Location P2_Reviewer_Reproducibility
& $Python -I -m pip --isolated install --only-binary=:all: --require-hashes -r requirements-lock-win64.txt
& $Python -I -m pip check
$run = Join-Path $env:TEMP ("p2-" + [guid]::NewGuid())
New-Item -ItemType Directory -Path $run | Out-Null
$env:NUMBA_CACHE_DIR = Join-Path $run 'numba'
```

Keep this PowerShell session for the following commands. Results and the Numba compilation cache go into the new directory above.

```powershell
& $Python -I -B verify_package.py --output (Join-Path $run 'verification')
& $Python -I -B budget_thresholds.py . --output (Join-Path $run 'thresholds.json')
& $Python -I -B verify_referee_cases.py . (Join-Path $run 'audit.json')
& $Python -I -B figures/build_color_result_figures.py . (Join-Path $run 'figures')
```

The verifier checks the file hashes and replays the 150,000 switching vectors in the main duty. The two archive checks recompute budget thresholds, verify the original backup test and check the FCH2Rail comparison. At the +2% braking-current demand, 9 of the 15 service-matched policies meet the budget. For the two FCH2Rail mappings, the corresponding counts are 0/15 and 0/10. The last command generates the two colour result figures as vector TikZ from the archived data.

### Terminal-accounting comparison

Run the following command from the same PowerShell session and directory.

~~~powershell
& $Python -I -B settled_only_audit.py . (Join-Path $run 'settled-only-audit.json') --workers 3
~~~

The check regenerates all 27 policies for the duty with 2% higher braking current and verifies the switching digests and per-device terminal charges against the archived catalogue. It keeps the same temperature and service limits, budget, tracking ranking and tie order. A settled-only check admits 15 matched policies representing five distinct switching sequences. Full terminal accounting admits nine policies representing three sequences. The settled-only check selects the temperature-constrained baseline, which has a terminal charge of about 6.925 against a budget of about 6.738. See [the archived comparison](P2_Reviewer_Reproducibility/settled-only-audit.json).

The main-duty handoff checked by verify_package.py and the separate retimed-duty handoff are different experiments. For the latter, see [the three replacement cases](P2_Reviewer_Reproducibility/followup_20261126/), including the missing proposal and incorrect executed prefix. The [outside-catalogue proposal check](P2_Reviewer_Reproducibility/major_revision_results.json) uses the retimed duty.

### Peng energy-balancing comparator

Use the same PowerShell session and directory to regenerate the 38 runs.

~~~powershell
& $Python -I -B peng_ete_benchmark.py . (Join-Path $run 'peng-benchmark.json') --workers 3
& $Python -I -B peng_ete_benchmark.py . (Join-Path $run 'peng-audit.json') --audit-from (Join-Path $run 'peng-benchmark.json')
~~~

This benchmark implements the loss-window estimator and normalised transistor energy penalty of [Peng et al.](https://doi.org/10.1049/pel2.12182) on the common P2 plant and current predictor. It preserves the common electrical guards and evaluates every completed sequence against the same 0.5% service tolerances and fixed rainflow budget. The published weight ratio is tested with a stated window and denominator offset for this plant. The experiment also varies these settings. The zero-energy-weight control must reproduce the archived action hash and per-device charges.

The [full results](P2_Reviewer_Reproducibility/peng-benchmark.json) retain failures and unmatched runs. The [selected-sequence audit](P2_Reviewer_Reproducibility/peng-audit.json) regenerates the lowest-charge and lowest-error service-matched Peng sequences, checks their remaining-charge identities and validates terminal rainflow on all 30 devices with the independent batch counter.

### Pooled-catalogue audit

Run the following standard-library check from the same PowerShell session and directory.

~~~powershell
& $Python -I -B pool_audit.py . (Join-Path $run 'pool-audit.json')
~~~

The audit rebuilds the service and budget decisions from the recorded phasewise current errors, signed work and device charges. It combines all 29 completed, positive-weight Peng settings using the common guards with each of the original and expanded catalogues. It repeats selection using the fixed thermal reference and a reference recomputed from each pool. The [result](P2_Reviewer_Reproducibility/pool-audit.json) contains the counts of settings and distinct switching sequences for the benchmark.

### FCH2Rail validation on the source clock

The source-time trials replay 0–194 s and a previously unused interval at 662–882 s. Both come from the same DLR simulated trajectory. The original power-to-current mapping, 27 switching configurations and decision boundaries are retained. The simulations also test three previously fixed Peng settings. The source-time runs can take appreciably longer than the compressed runs. They save summary records and action digests.

~~~powershell
& $Python -I -B fch_native.py . native194 (Join-Path $run 'native194.json') --workers 4
& $Python -I -B fch_native.py . heldout220 (Join-Path $run 'heldout220.json') --workers 4
& $Python -I -B verify_native.py (Join-Path $run 'native194.json') (Join-Path $run 'heldout220.json')
~~~

The standard-library verifier also checks the archived [194 s results](P2_Reviewer_Reproducibility/native194.json) and [held-out 220 s results](P2_Reviewer_Reproducibility/heldout220.json) without rerunning the full simulation. It reconstructs service matching and the original, pooled and rebased selections.

### Locked FCH2Rail comparison and missing-update test

The 248 s test uses source seconds 882 to 1130 from the DLR simulated trajectory. Its [locked protocol](P2_Reviewer_Reproducibility/locked_rail/rail_protocol.json) fixes the mapping scales from the 194 s development window, the numerical budget of 40 per device, the 27 three-block policies, the three Peng configurations and the service rules. The supervisor receives no updates at 60 and 120 s if an admissible initial schedule exists.

From the same environment and working directory:

~~~powershell
$trial = Join-Path $run 'locked-rail'
& $Python -I -B locked_rail/run_locked_rail.py . locked_rail/rail_protocol.json $trial --workers 4
& $Python -I -B locked_rail/verify_locked_rail.py . locked_rail/rail_protocol.json $trial --enclose (Join-Path $run 'locked-rail-enclosure.json')
~~~

The first command generates the full catalogue and replays the retained schedule if there is one. The verifier reconstructs service matching, selector ranking and the budget decision from [the catalogue and manager events](P2_Reviewer_Reproducibility/locked_rail/locked_rail_result.json). It checks the [saved switching vectors](P2_Reviewer_Reproducibility/locked_rail/witness_actions.npz) against the archive hashes. Use `locked_rail` instead of `$trial` (and omit `--enclose`) to check the archived results without regenerating the schedules. The [RF enclosures](P2_Reviewer_Reproducibility/locked_rail/locked_rail_enclosure.json) bound the terminal counting operation on recorded numerical temperature samples.

### Budget transfer to the reverse traversal

The paired FCH2Rail test uses 882–1130 s to set the allowance and 8391–8639 s to test it on the reverse traversal of the same interstation link. The [frozen protocol](P2_Reviewer_Reproducibility/rail_transfer/transfer_protocol.json) fixes the wheel-power conversion, the 21 candidates, the shared service rules and both missing-update times. The included traction and electrical braking force curves are unchanged from the same CC BY 4.0 DLR dataset as the route trajectory.

Run from the same environment and working directory.

~~~powershell
$railSource = Resolve-Path P2_PublicRail_FCH2Rail_20261122
$railSpec = Resolve-Path rail_transfer/transfer_protocol.json
$dev = Join-Path $run 'rail-development'
$test = Join-Path $run 'rail-holdout'
& $Python -I -B rail_transfer/run_transfer.py . $railSource $railSpec development $dev --workers 4
& $Python -I -B rail_transfer/run_transfer.py . $railSource $railSpec holdout $test --workers 4 --budget (Join-Path $dev 'budget_lock.json') --development (Join-Path $dev 'result.json')
& $Python -I -B rail_transfer/verify_transfer.py . $railSource $railSpec $dev $test --enclosure (Join-Path $run 'rail-enclosure.json')
~~~

The holdout runner checks the development result hash before using its [frozen budget](P2_Reviewer_Reproducibility/rail_transfer/development/budget_lock.json). To verify the archived runs, set `$dev` to `rail_transfer/development` and `$test` to `rail_transfer/holdout` and run only the verifier. The optional enclosure check replays the thermal witness and regenerates the lowest-charge matched sequence if needed. The archived bounds cover the terminal count on the recorded numerical temperatures. The data map and the budget are benchmark assumptions.

### Shanghai metro measurement check and independent duty

The published test-car traces come from [Gong et al., Figures 7 and 8](https://doi.org/10.3390/en7117305). The [digitised table](P2_Reviewer_Reproducibility/metro_measurement/metro_trace.csv) is derived from the published plots. It records the voltage and current that were compared with the power reconstructed from speed. The chopper channel records the upper pulse envelope. The [measurement comparison](P2_Reviewer_Reproducibility/metro_measurement/metro_measurement_check.json) keeps the DC input energy and the reconstructed wheel energy separate.

The [frozen protocol](P2_Reviewer_Reproducibility/metro_measurement/metro_protocol.json) transfers the FCH2Rail outbound budget to the speed-based duty, preserving the 45 s source clock and adding 5 s of terminal rest. The preset service check and library apply to the replayed candidates. Both updates are omitted at the fixed decision boundaries if an initial backup is available.

Run in the environment and directory described above.

~~~powershell
$metro = Resolve-Path metro_measurement
$metroRun = Join-Path $run 'metro'
& $Python -I -B metro_measurement/run_metro.py . $metro $metroRun --workers 4
& $Python -I -B metro_measurement/verify_metro.py . $metro $metroRun --enclosure (Join-Path $run 'metro-enclosure.json')
~~~

To verify the [archived result](P2_Reviewer_Reproducibility/metro_measurement/replay/result.json), use `metro_measurement/replay` as the third argument to the verifier. The optional enclosure check replays the saved witnesses. To regenerate the digitisation, save the [original Figure 7](https://mdpi-res.com/energies/energies-07-07305/article_deploy/html/images/energies-07-07305-g007.png) and [original Figure 8](https://mdpi-res.com/energies/energies-07-07305/article_deploy/html/images/energies-07-07305-g008.png) as `shanghai-fig7.png` and `shanghai-fig8.png` in a separate working directory. Copy `metro_protocol.json` there, then run `digitize_metro.py` with that directory as its argument in an environment with NumPy and Pillow. The images are checked against the source hashes.

### Madrid braking with a common DC port

The [frozen protocol](P2_Reviewer_Reproducibility/madrid_dc/madrid_protocol.json) uses the 50 s braking trace of [Cascetta et al., Figure 6 and Table 2](https://doi.org/10.1016/j.measurement.2021.109793). The [digitised samples](P2_Reviewer_Reproducibility/madrid_dc/madrid-fig6-trace.csv) retain the filtered voltage, cabinet current and averaged rheostat current. The test integrates power at the traction-inverter DC link in both the digitised field data and the model. It transfers the FCH2Rail development allowance to the simulated braking-only duty and withholds the two updates at 10 and 30 s if an initial schedule is available.

Run in the same environment and working directory.

~~~powershell
$madrid = Resolve-Path madrid_dc
$madridRun = Join-Path $run 'madrid'
& $Python -I -B madrid_dc/run_madrid.py . $madrid $madridRun --workers 4
& $Python -I -B madrid_dc/verify_madrid.py . $madrid $madridRun --enclosure (Join-Path $run 'madrid-enclosure.json')
~~~

Use `madrid_dc/replay` as the third argument to verify the [archived run](P2_Reviewer_Reproducibility/madrid_dc/replay/result.json). The optional enclosure repeats the DC-port calculation and bounds the terminal rainflow count on the numerical temperature samples. To regenerate the trace, download the [published Figure 6](https://ars.els-cdn.com/content/image/1-s2.0-S0263224121007454-gr6_lrg.jpg) as `madrid-fig6-large.jpg` in a separate directory and run `digitize_madrid.py <directory> 6` with NumPy and Pillow available. The script checks the image hash.

### Held-out Madrid braking event and backup replacement

The [locked protocol](P2_Reviewer_Reproducibility/madrid_holdout/protocol.json) selects the 50 s braking event in Fig. 7 and the first row of Table 1 of [Cascetta et al.](https://doi.org/10.1016/j.measurement.2021.109793). This is a separate event from Fig. 6 in the same Madrid Line 10B measurement campaign. The [digitised samples](P2_Reviewer_Reproducibility/madrid_holdout/madrid-fig7-trace.csv) drive the declared two-inverter benchmark. The fixed allowance comes from the FCH2Rail outbound development case. The 0.5% service comparison applies in braking. A separate absolute phase-current check uses the model's 0.49 A zero-drop deadband after 0.5 s of the added rest. The 36 policies share the executed first block. The test compares schedule selection at the fixed allowance and separately tests whether a certified replacement at 10 s can complete after the update at 30 s is missed.

Run in the pinned environment from `P2_Reviewer_Reproducibility`.

~~~powershell
$madridHoldoutRun = Join-Path $run 'madrid-holdout'
& $Python -I -B madrid_holdout/run_holdout.py . $madridHoldoutRun --workers 4
& $Python -I -B madrid_holdout/verify_holdout.py $madridHoldoutRun
~~~

Use `madrid_holdout/replay` as the verifier argument to audit the [archived scores and actions](P2_Reviewer_Reproducibility/madrid_holdout/replay). The verifier checks the 36 rows, the service and budget decisions, the distinct accepted action sequence, and the dropout log. To regenerate the digitisation, save the [original Fig. 7 image](https://ars.els-cdn.com/content/image/1-s2.0-S0263224121007454-gr7_lrg.jpg) as `madrid-fig7-large.jpg` in a separate directory and run `madrid_dc/digitize_madrid.py <directory> 7` with NumPy and Pillow. The runner checks the frozen resulting trace hash.

### Madrid energy audit and E464 braking replay

The [Madrid audit](P2_Reviewer_Reproducibility/e464/madrid-energy-audit.json) decomposes the Fig. 7 digitised energy into the cabinet and rheostat contributions. It checks a coarser integration grid and whether a single multiplicative correction of the rheostat current can recover both table integrals. The old replay is kept for evidence about backup replacement with the declared load surrogate.

The [E464 protocol](P2_Reviewer_Reproducibility/e464/protocol.json) uses the Susa–Torino event in [Delle Femine et al., Fig. 4(a)](https://doi.org/10.18280/i2m.230501). The [digitised data](P2_Reviewer_Reproducibility/e464/e464-fig4-trace.csv) derive from that source (CC BY 4.0). The script compares the plotted braking power with the balance of the separately digitised pantograph and resistor powers. The source derives the plotted braking trace from the power components. The comparison checks extraction and electrical balance. The current request uses the declared generic inverter benchmark. The rainflow allowance comes from the earlier FCH2Rail outbound development replay.

Run from `P2_Reviewer_Reproducibility` with the pinned Python environment.

~~~powershell
$e464Run = Join-Path $run 'e464'
& $Python -I -B e464/audit_madrid.py madrid_holdout/madrid-fig7-trace.csv (Join-Path $run 'madrid-energy-audit.json')
& $Python -I -B e464/run_e464.py . $e464Run --workers 4
& $Python -I -B e464/verify_e464.py $e464Run
& $Python -B e464/check_e464_dc.py . $e464Run (Join-Path $run 'e464-dc-audit.json')
~~~

Use `e464/replay` as the verifier argument to audit the [saved results and switching actions](P2_Reviewer_Reproducibility/e464/replay). To regenerate the digitised trace, download the [original Fig. 4 image](https://iieta.org/sites/default/files/medias/2024-10/4_39.png) and run `e464/digitize_e464.py <figure> <output CSV>` with NumPy and Pillow. The protocol records the source image and digitised CSV hashes.

### EMU motor-current envelope with an independent budget

The [protocol](P2_Reviewer_Reproducibility/motor_current/protocol.json) uses a 118 s window of normal deceleration from [Yu et al., Fig. 3(e)](https://doi.org/10.1093/tse/tdaf020). The [digitisation](P2_Reviewer_Reproducibility/motor_current/yu-fig3e-current.csv) uses the green motor-current channel as input and reserves the red channel for an amplitude check at distinguishable active points. The figure is from Yu et al. under CC BY 4.0. Field measurements are slow current magnitudes. The model's phase waveform, amplitude convention, frequency and regeneration mode are declared benchmark settings. The [budget](P2_Reviewer_Reproducibility/motor_current/budget-lock.json) is the midpoint between the minimum and thermal-optimal charges in the separate E464 development record. The thermal, hard and soft selectors score the same 36 schedules with the 0.5% service rule.

Run from `P2_Reviewer_Reproducibility` using the pinned environment.

~~~powershell
$motorRun = Join-Path $run 'motor-current'
& $Python -I -B motor_current/run_motor_current.py . $motorRun --workers 4
& $Python -I -B motor_current/verify_motor_current.py e464/replay/result.json $motorRun
& $Python -I -B motor_current/check_initialisation.py . $motorRun (Join-Path $run 'motor-admission.json')
~~~

Use `motor_current/replay` as the final verifier argument to audit the [archived results](P2_Reviewer_Reproducibility/motor_current/replay). For digitisation, download the [CC BY author article PDF](https://tse.csu.edu.cn/cn/issue/p_20251218000295/p_20251218000314/files/881F5814A563BC4DAB7CE8810D9936AE.pdf). Extract the unique embedded 1208 by 735 raster on page 4 as JPEG (image xref 96 in the archived publisher PDF). Run `motor_current/digitize_yu.py <JPEG> <output CSV>` in an environment with Pillow and NumPy. The protocol preserves both source-image and CSV hashes. Missing red pixels are recorded as NaN and excluded from the paired amplitude check.

### Paired measured phase-current acquisitions

The [protocol](P2_Reviewer_Reproducibility/phase_current/protocol.json) uses [Fedele et al., Fig. 11(c,d)](https://doi.org/10.1109/JESTPE.2022.3181515). Both acquisitions are steady motoring points from the same scaled rail-traction rig and NPC-based multi-source inverter. Panel (c) is the development input; panel (d) is the evaluation input. The case extends fitted fundamental current references to identical modeled 30 s duties with 5 s electrical rest. The conventional 3L-NPC model and its existing thermal and service rules apply to both. The battery interface and actual bench loss and temperature dynamics are outside this benchmark.

The evaluator fits the first half of phase A. It reports the error on the remaining phase A samples and on the separately plotted measured phase B. A single amplitude scale determined from the development acquisition applies to both cases. To regenerate the archived CSV files, obtain the [publisher PDF via EPFL](https://infoscience.epfl.ch/bitstreams/f932bef6-03a8-4be9-bdad-01ed4e7119ea/download) and run `phase_current/digitize_fedele.py <PDF> <directory>` with PyMuPDF and NumPy. The script recovers the plotted paths. The source figures and raw instrumentation files are not bundled.

Run from `P2_Reviewer_Reproducibility` using the pinned Python environment and a fresh output directory.

~~~powershell
$pair = New-Item -ItemType Directory (Join-Path $run 'phase-current')
& $Python -B phase_current/run_phase_pair.py . development (Join-Path $pair.FullName 'development') --workers 4
$dev = Join-Path $pair.FullName 'development/result.json'
$budget = Join-Path $pair.FullName 'budget-lock.json'
& $Python -B phase_current/run_phase_pair.py . lock $budget --development $dev
& $Python -B phase_current/run_phase_pair.py . holdout (Join-Path $pair.FullName 'holdout') --development $dev --budget-file $budget --workers 4
& $Python -I -B phase_current/verify_phase_pair.py $pair.FullName
~~~

Use `phase_current/replay` as the verifier argument for the [archived development and holdout](P2_Reviewer_Reproducibility/phase_current/replay). The lock ties the numerical allowance to the exact development result. The evaluator compares thermal, hard and fixed soft selection on a single holdout library at the 0.5% service setting.

### Offline schedule generation on the measured phase-current replay

The [protocol](P2_Reviewer_Reproducibility/joint_schedule/protocol.json) extends the library for Fig. 11(d) after the original replay was examined. It fixes the archived development budget (158.209823 after rounding), original thermal service reference, electrical limits and soft penalty. It varies two controller balancing weights offline and uses current error, signed traction work and terminal rainflow together to refine the search. Every new candidate enters the same library for all three selectors.

Of 86 schedules, 41 distinct sequences match the original service rule and three meet the budget. The hard gate changes the thermal choice. The soft selector also stays within budget and chooses a different sequence. The 0.5% current rule without the 0.05 A increment leaves 0 of 28 matches within budget. Re-anchoring service to the best tracker in the expanded library with the increment leaves 0 of 16 matches within budget. These are comparisons on the same bench-derived replay.

From `P2_Reviewer_Reproducibility`, use the pinned environment and a fresh output path. The generator uses the archived development, budget and measured-phase replay inputs.

~~~powershell
$joint = Join-Path $run 'joint-schedule'
& $Python -I -B joint_schedule/run_joint.py . $joint --workers 4
& $Python -I -B joint_schedule/verify_joint.py phase_current/replay/holdout/result.json $joint
~~~

Use `joint_schedule/replay` as the verifier's second argument to check the [archived catalogue and switching witnesses](P2_Reviewer_Reproducibility/joint_schedule/replay). The verifier checks the common selection and both tolerance diagnostics. The runner replays every selected sequence and calculates arithmetic charge bounds on simulated temperature samples.

The two benchmark figures for this case use the [archived 0.1 s replay samples](P2_Reviewer_Reproducibility/joint_schedule/figures/phase_curves.json) and the common catalogue above. Regenerate both TikZ figures from the same working directory.

~~~powershell
$curves = Join-Path $run 'phase-curves.json'
& $Python -I -B joint_schedule/figures/collect_phase_curves.py . $curves
& $Python -I -B joint_schedule/figures/build_phase_figures.py joint_schedule/replay/result.json $curves (Join-Path $run 'phase-tikz')
~~~

The collector checks the switching hashes, the shared prefix, the traction metrics and all 30 terminal charges against the archived results. The first figure shows the intersection of the current and rainflow limits, with the signed work check identified separately. The second figure distinguishes rainflow already settled during replay from the terminal count. The first sampled budget exceedance for the thermal selection is at 27.4 s, during motoring.

### Held-out dynamic traction–braking bench replay

The [protocol](P2_Reviewer_Reproducibility/dynamic_bench/dynamic_protocol.json) was committed before running the converter. It uses the full 120 s driving cycle in [Fedele et al., Fig. 13](https://doi.org/10.1109/TTE.2022.3175097). The motor-side power supplies the request. The independently extracted DC-source curves provide a consistency comparison. The published instrumentation details do not establish independent metering of the two sides. The rig acquisition is separate from the steady-current cases above. Both come from the same research programme. The protocol transfers the earlier phase-current allowance unchanged and fixes the reference rule, both 0.5% electrical-service tolerances with no RMS increment, the 36 policies, and dropout times.

Of the 36 policies, 30 complete the replay and 13 distinct sequences match service. All 13 are under budget, so the hard selector retains the thermal optimum. The supervisor accepts a distinct certified continuation at 40 s in the separate dropout test and completes after the missing proposal at 80 s.

Obtain the exact [author manuscript from the University of Birmingham](https://pure-oai.bham.ac.uk/ws/portalfiles/portal/169590307/NPC_based_Multi_Source_Inverters_for_Multimode_DC_Rail_Traction_Systems.pdf). Use a Python environment with PyMuPDF and NumPy for vector extraction. The runner checks both the protocol and the resulting numeric trace by hash. Run the converter commands below with the pinned Python environment in `P2_Reviewer_Reproducibility`.

~~~powershell
$publishedPdf = (Resolve-Path '<path-to-downloaded-pdf>').Path
$trace = Join-Path $run 'fedele-fig13.csv'
$result = Join-Path $run 'dynamic-bench'
# Set $DigitizerPython to a Python executable with PyMuPDF and NumPy.
& $DigitizerPython -I -B dynamic_bench/digitize_drive.py $publishedPdf $trace
& $Python -I -B dynamic_bench/run_dynamic.py . $trace $result --workers 4
& $Python -I -B dynamic_bench/verify_dynamic.py . $trace $result
& $Python -I -B dynamic_bench/check_power.py . $trace $result (Join-Path $run 'dynamic-power-check.json')
~~~

Use `dynamic_bench/replay` as the result-directory argument to audit the [archived results and action sequences](P2_Reviewer_Reproducibility/dynamic_bench/replay) directly. The power check reconstructs signed motor-port electrical energy from the simulated switching actions after the conduction drops. It is a diagnostic on the chosen schedules. The electrical comparisons concern the motor and source powers. Junction-temperature histories and a physical life allocation require separate validation.

### Warsaw bench case-temperature replay

The [source archive](https://zenodo.org/records/20395811) by Peroutka et al. reports a full-SiC two-level converter driven through a Warsaw metro mission profile. The converter electrical trace, second bench acquisition and six module thermocouple locations are joined using the authors' export convention and a clock offset estimated on the development speed traces. The [protocol](P2_Reviewer_Reproducibility/warsaw_thermal/warsaw_protocol.json) and [frozen calibration and budgets](P2_Reviewer_Reproducibility/warsaw_thermal/budget-lock.json) precede the holdout comparison.

The budget is computed from each module's measured case-temperature cycles in source seconds 364–488. Source seconds 488–621 are used for the holdout comparison. The predicted case temperatures agree with the recorded holdout histories to within 1.13 K root-mean-square error for every module. All 25 candidate schedules meet the declared peak case-temperature ceiling. At the 0.5% ripple and signed-work criterion, the single matched schedule exceeds the case-temperature budget. The gate refuses initialisation and emits no control command. No initial certified backup is available for the missing-update test.

This is a separate carrier-averaged case-temperature model for the source two-level SiC hardware. Signed shaft work is common to the candidates by construction. The relative ripple comes from the exact piecewise-linear ripple under equal averaged voltage, with common inductance and carrier-frequency scales. The measurements and empirical allowance concern module cases. They do not constitute a junction fatigue allocation.

Download `Mission profile RAW data.zip` from the [record](https://zenodo.org/records/20395811) (CC BY 4.0). Use the pinned environment from `P2_Reviewer_Reproducibility` and install the additional spreadsheet reader. Replace the ZIP placeholder with the downloaded path.

~~~powershell
& $Python -I -m pip --isolated install --only-binary=:all: openpyxl==3.1.5 et-xmlfile==2.0.0
& $Python -I -m pip check
$zip = (Resolve-Path '<path-to-Mission-profile-RAW-data.zip>').Path
$warsaw = Join-Path $run 'warsaw-holdout'
& $Python -I -B warsaw_thermal/warsaw.py . $zip warsaw_thermal/budget-lock.json --output $warsaw
& $Python -B warsaw_thermal/verify_warsaw.py $zip warsaw_thermal/budget-lock.json $warsaw
~~~

To recalculate the development-only fit and budget, run the first Python script without `--output` and with a new JSON path in place of the archived lock. The archived reference lock uses CPython 3.12.6, NumPy 2.2.4, SciPy 1.15.2 and openpyxl 3.1.5. The holdout is replayed with the pinned CPython 3.10.19 environment and the archived lock. The verifier independently recounts rainflow for the observed reference and held-out temperature histories.

To replay the 64 policies and run the charge and sensitivity checks, follow the [extended commands](P2_Reviewer_Reproducibility/README.md#extended-numerical-evidence-27-november-2026). The [additional replay commands](P2_Reviewer_Reproducibility/README.md#glm-referee-follow-up-26-november-2026) cover the common backup, prefix rejection and 36 s mapping.

## Supporting checks

- [Electrothermal package checks](P2_Reviewer_Reproducibility/DeCuong_4Bai/P2_kiemtoan/results.json), [source saturation](P2_Reviewer_Reproducibility/output/research/P2_SourceSaturation_20261115.json), [gain–budget sweep](P2_Reviewer_Reproducibility/output/research/P2_GainBudgetTradeoff_20261115.json), and [paired rainflow summaries](P2_Reviewer_Reproducibility/rf_mechanism_20261119/P2_RF_attribution_20261119.json). The source-redistribution diagnostics use a separate thermal model. The paired summary records the cycle endpoints and source-file hashes. Full-state trajectories for these diagnostics are outside the repository.
- [Binary64 input-conversion audit](P2_Reviewer_Reproducibility/output/research/P2_MissionRF_Fine1e-20_20261122/), including the input grid, switch decisions and exact rounding thresholds. Use each case's specified conversion route when reproducing it.
- [Recorded-sample charge enclosures](P2_Reviewer_Reproducibility/rf_enclosure_results.json), [thermal/modulation stress results](P2_Reviewer_Reproducibility/major_revision_results.json) and [desktop timings](P2_Reviewer_Reproducibility/pc_benchmark_results.json). These checks concern the declared model and recorded samples. Physical lifetime and deployment timing require separate validation.

## Data sources

The unmodified FCH2Rail trajectory is from Sebastian Herwartz-Polster and Florian Kühlkamp, German Aerospace Center (DLR). [Zenodo dataset](https://doi.org/10.5281/zenodo.6359030) · [CC BY 4.0 licence](https://creativecommons.org/licenses/by/4.0/)

The bundled rainflow implementation retains its [original licence](P2_Reviewer_Reproducibility/DeCuong_4Bai/P2_sim/vendor/RAINFLOW_LICENSE.txt).


## Common schedule across thermal scenarios

From the repository root, with the pinned Python environment set up as above, run:

~~~powershell
$thermal = Join-Path $env:TEMP ("thermal-gate-" + [guid]::NewGuid())
& $Python -I -B P2_Reviewer_Reproducibility/thermal_scenarios/replay_gate.py P2_Reviewer_Reproducibility $thermal
~~~

The experiment rechecks five distinct schedules that met the original service rule. It keeps the same schedule through each of five thermal scenarios, including the nominal model. The terminal bounds apply to the recorded temperature samples. The reported common bound for each device is the maximum of its interval endpoints across scenarios. This is a finite scenario check with a fixed demand, reference and budget. The folder contains the protocol and per-device results.

The same directory includes an additional desktop handoff benchmark with latency quantiles and raw action-array storage. With the replay environment active:

~~~powershell
& $Python -I -B P2_Reviewer_Reproducibility/thermal_scenarios/timing.py P2_Reviewer_Reproducibility (Join-Path $env:TEMP "thermal-handoff-timing.json")
~~~

Timing varies with the host. The measurements cover the specified replacement and prefix-rejection operations, excluding construction of the charge bounds. Action-array bytes exclude Python containers, the ledger and other process memory.

To compare a fixed schedule with case-informed selection from the same frozen library:

~~~powershell
& $Python -I -B P2_Reviewer_Reproducibility/thermal_scenarios/information_bound.py (Join-Path $env:TEMP "thermal-information-bound.json")
~~~

The case-informed calculation lets the selector know the thermal case before the first action. It can choose any complete sequence in the frozen library. The script checks the resulting budget floors from the stored terminal charge intervals.
