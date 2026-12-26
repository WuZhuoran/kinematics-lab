# Consent process

Status: Proposed. The forms are drafts. Have the school or club, and where
needed a legal adviser, check them against local law before the first use.

Nobody is recorded without a signed form, including the developer. This page
explains how the [data policy](../../DATA_POLICY.md) is put into practice.

| Form | For |
| --- | --- |
| [Adult participant](adult-form.md) | Anyone aged 18 or older |
| [Minor participant](minor-form.md) | Anyone younger, with a parent or guardian and the school or club |

Record adult volunteers first. Phases 0 to 2 need no recordings of minors.

## How long data is kept

**Adults: one year from the day the form is signed**
([#106](https://github.com/WuZhuoran/kinematics-lab/issues/106)). That date goes on
the form and into `retention_until` in the consent register. Everything recorded
under the consent is deleted by then: video, poses, angles and results. To keep
data longer, ask the person to sign a new form before the date passes.

**Minors: not decided yet.** Decide the period before the first recording of a
minor.

## Who does what

- The **data steward** keeps the signed forms and the consent register, and
  handles withdrawals. The maintainer has this role until someone else is named.
- The **operator** records sessions and needs only the consent ID.

## Before recording

1. Write the deletion date on the form, one year after the signing date. Explain
   the project and hand over the form. Give the person time to decide.
2. Check that recording is agreed, that each use is answered, and that the form
   is signed and dated. For a minor, check that the parent or guardian and the
   school or club have both signed.
3. Give the form the next free ID: `C-0001`, `C-0002` and so on. For a minor,
   also number the guardian's signature `G-…` and the school's `S-…`.
4. Store the signed form away from the recordings, on paper or in an encrypted
   folder. It is the only place that links an ID to a name.
5. Add a row to the consent register. Leave a use out if it was not agreed.

## The consent register

The register is the file `consent/consent_register.csv` in the data directory,
which is `~/kinlab` on the Jetson. It is never committed to Git. Open it in a
text editor or a spreadsheet and keep the header as it is:

```text
consent_id,subject_is_minor,uses,retention_until,guardian_consent_id,school_consent_id,withdrawn_on
C-0001,no,recording analysis,2028-02-15,,,
C-0002,yes,recording analysis,2028-02-15,G-0002,S-0002,
```

| Column | Value |
| --- | --- |
| `consent_id` | ID written on the form |
| `subject_is_minor` | `yes` or `no` |
| `uses` | Agreed uses, separated by spaces: `recording`, `analysis`, `training`, `sharing` |
| `retention_until` | Last day the data may be kept, as `YYYY-MM-DD` |
| `guardian_consent_id`, `school_consent_id` | Both required for a minor, otherwise empty |
| `withdrawn_on` | Date consent was withdrawn, otherwise empty |

Don't add names, birth dates, contact details or notes about a person.

## When someone withdraws

1. Write the date in `withdrawn_on`. New recordings with this ID must stop.
2. Find the person's sessions by the consent ID in their `manifest.json`.
3. Delete those sessions with their raw and derived data, and any copies.
4. Note the session IDs and the deletion date with the signed form. If a model
   was trained on the data, list it there too, so it can be reviewed.
5. Tell the person when it is done.
