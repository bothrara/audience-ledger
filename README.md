# audience-ledger

Marketing teams buy lists of people from data suppliers. Three things must be right before a letter or an email goes out: records from
different suppliers have to be matched to the same person, everybody who opted out must be left alone, and each supplier's contract must be kept.

This pipeline (PySpark and Delta Lake) does all three and can explain every name on the list.

**All people, suppliers and requests are simulated.** The simulator keeps the true person behind every record, and only `evaluate.py` and the tests read that.

## Results

584,550 records about 106,676 people: four suppliers with three monthly deliveries each, a bank's customer file and 12,541 opt-out requests.

**Matching.** Precision is the share of joined record pairs that belong to one person. Recall is the share of true pairs that were joined.

| | Precision | Recall |
|---|---|---|
| Exact name and address, or name and email | 99.4% | 55.3% |
| Fellegi-Sunter model with two groups: same person, stranger | 0.0% | 99.9% |
| + a group for people who share a home | 6.4% | 95.9% |
| + a group for unrelated people with the same name | 86.1% | 98.1% |
| **+ vague records may join a person but not connect two** | **97.8%** | **92.3%** |

The textbook model fails here because consumer files are full of couples and of John Smiths. Both agree on several fields without being the same
person, and one wrong link is enough to chain thousands of people together. Two extra groups in the model and a careful grouping step fix that.

**The list.** One campaign by mail and email, for people who are not customers yet:

| | Exact matching | This pipeline |
|---|---|---|
| Contacts made after the person opted out | 1,810 | **149** |
| Contacts to people who are already customers | 3,297 | **573** |
| Contacts blocked although nobody opted out | 99 | 565 |
| Contacts made | 61,876 | 47,704 |

**Contracts.** Without the rules in `contracts.yml`, 11,699 of 54,516 contacts would break a supplier's terms: expired data, a state the supplier
excludes, consent that is too old, or a channel that was never bought.

**What is left.** The 149 are mostly people who moved, where no supplier connects the old home to the new one. For them the request names one address and
the supplier file another, and only the name agrees. Blocking everybody with the same name would block far more strangers than it helps.

## How it works

```mermaid
flowchart LR
  A[supplier files, customers, opt-outs] --> B[clean names and addresses]
  B --> C[compare records that share a key]
  C --> D[probability of same person]
  D -->|at least 0.90| E[persons]
  D -->|at least 0.20| F[opt-out blocks person]
  E --> G[campaign: contact or reason]
  F --> G
  H[contracts.yml] --> G
  G --> I{5 checks from the source records}
```

* **No labels**: EM learns how often each field agrees inside each group. Agreement by chance is measured on 3 million random pairs. A field that should
  agree only by chance in a group, such as the first names of a couple, is fixed at that rate. Otherwise the groups drift into each other.
* **Two limits**: joining two people by mistake is bad, and missing an opt-out is worse. So a request blocks a person at a much lower probability than
  the one needed to join records. Requests never take part in the grouping. In this data the lower limit avoids 17 contacts after an opt-out and costs 291 prospects.
* **Fathers and sons**: records without a birth year can link two people with one name at one address. Such a record keeps only its best link.
* **Contracts as data**: suppliers, channels, days and states are in one YAML file. The final check reads the finished list again and compares it with the
  source records and the contracts. One violation stops the run.
* **Why**: `--why` prints every record held about a person, what was decided, and the request or contract behind it.

```
email: not sent, opt-out: email_unsubscribe (request opt_outs|2026-11-01|7746|0, match 0.62)
mail: sent to 415 N HILL LN 75100, from northstar|2026-11-01|3299|0, allowed until 2026-12-16
```

## Deleting a person

`--forget` carries out privacy deletion requests. Removing rows is the easy part. These places also held personal data:

* **Old table versions.** Delta keeps them until `VACUUM`.
* **The Delta log.** It stores the smallest and largest value of each column, which can be somebody's name or email. Statistics are switched off here.
* **The supplier files**, which are rewritten without those lines.
* **Next month's delivery**, which brings the same people back. Keyed hashes of their email, phone and home are kept, and every load drops a match. The hashes use
  the sound of the last name, so a new spelling mistake does not bring a person back.

A test writes everything on disk into one string and looks for the deleted emails.

## Run it

Needs Python 3.11+ and Java 17 or newer.

```bash
pip install -e ".[dev]"
pytest -q
export AUDIENCE_KEY=some-secret
python -m audience.simulate
python -m audience.pipeline                # about a minute on a laptop
python -m audience.pipeline --why PERSON_ID
python -m audience.pipeline --forget
python -m audience.evaluate --fresh
```

## Limits

* The data is simulated. I chose the mistakes and how common they are, so the scores would be different on real files.
* While building it I looked at wrong matches in this same data set and fixed two causes. So I also ran it once on a second set it had never seen:
  97.7% precision, 92.3% recall, and 126 contacts after an opt-out against 1,795 with exact matching (`results/fresh.json`).
* Names and addresses are cleaned with small lookup tables. A real system would use the postal service's address files.
* Every run matches all records again. Person ids can change between runs, so the campaign table keeps the supplier record behind each contact.
* The rules in `contracts.yml` are invented. They are not legal advice.

Built with Claude Code.
