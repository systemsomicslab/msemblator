# MS-FINDER structure search for the ensemble formula

`process_folder` keeps only the ensemble formula's FGT block and sets
`ISSELECTED: True`, even if MS-FINDER ranked it below its own top five.
Existing scores, mass and fragment annotations are retained unchanged.

For an absent formula (including a missing FGT), the minimal record is:

```text
NAME: C6H12O6
ISSELECTED: True
```

This is based on MS-FINDER's reader, not an approximation of a scored formula
result. `PredictProcess.executeProcess` calls `FormulaResultReader`, then
`StructureFinderMainProcess` for each `IsSelected` result. The reader constructs
the formula with `OrganicElementsReader` on `NAME`, including exact mass and
isotope abundances. `FormulaResult` initializes empty product-ion, neutral-loss
and annotated-ion lists. Other scalar fields default to zero. Thus no fabricated
mass, score, fragment assignment or library evidence is needed. A blank formula
is skipped, not inferred from the next MSP field.
An absent formula outside MS-FINDER's supported organic elements
(C, H, N, O, P, S, F, Cl, Br, I, Si) is skipped with an explicit diagnostic
instead of letting the upstream parser silently discard unsupported atoms such
as B or Na. Other spectra still proceed to structure search.

Upstream implementation in [MsdialWorkbench](https://github.com/systemsomicslab/MsdialWorkbench):

- `src/MSFINDER/MsfinderConsoleAppCore/Process/PredictProcess.cs`,
  `executeProcess` (FGT input and selected-formula structure-search dispatch).
- `src/Common/CommonStandard/FormulaGenerator/Parser/FormulaResultParcer.cs`,
  `FormulaResultReader` (`NAME`, `ISSELECTED`, optional fields and EOF handling).
- `src/Common/CommonStandard/FormulaGenerator/DataObj/FormulaResult.cs`
  (default empty lists).
- MS-FINDER 3.61's legacy equivalents in
  `src/MSDIAL4/MolecularFormulaFinderStandard/File manage/FormulaResultParcer.cs`
  and `src/MSDIAL4/MolecularFormulaFinderStandard/Formula/FormulaResult.cs`.

This changes structure candidate availability, not formula ranker scores or
MS-FINDER tolerances. An injected formula is not guaranteed to have structures
in the configured database. Existing trained rankers learned the previous
missing-candidate behavior; the model owner should consider retraining.
