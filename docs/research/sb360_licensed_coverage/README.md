# SB360 licensed-corpus coverage: note on the inputs

`coverage.md` and `coverage.parquet` are of the run that `manifest_all.json` names. This note is of 2026-12-17 (ADR-146).
**No new run was made.** The library reads StatsBomb 360 records in another way now:

- **A record can show the picture of another event.** The typed reader finds the event that owns the picture. It leaves a
  record out when no event fits. On these 30 matches (86,520 records, 85,509 of them with players):
  - in each record that the reader keeps, the actor stands at the place of the event, so no record was turned;
  - the reader leaves out 1,629 records (1.9%). 1,560 belong to a ball receipt, which is no action, and 69 to a carry.
    813 of them have a keeper more than 20 m from the halfway line, and in 788 of the 813 that keeper stands at the wrong
    end. So the old reader gave these records the wrong direction.
  - of the kept records 41,511 have such a keeper, and in 571 (1.4%) the keeper stands at the wrong end. The cause is not
    known. The old reader read these records in the same way.
- **What this does to the tables.** At most 69 of the 53,106 actions lose their frame. The lines of the keeper action
  types do not change: no carry is in them.
- **Each StatsBomb place moves** by 0.39 m in x and 0.38 m in y. The tables count which values exist, and not how large
  they are.
