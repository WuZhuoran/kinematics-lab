---
name: request-decision
description: Ask the Kinematics Lab maintainer for a decision through a Decision issue with options, a recommendation, trade-offs and resources, then record the answer in the repository. Use when work needs a choice an agent must not make alone, such as hardware purchases, data permissions, metric definitions or contract changes.
---

# Request a decision

Open a Decision issue when a choice needs the maintainer and the work can wait
for an answer. If the current session can't continue without it, ask in the
chat too, and still open the issue so the answer is tracked. Use Discussions
for questions that don't have concrete options yet.

## Ask

1. **Check for an existing request.**

   ```sh
   gh issue list -R WuZhuoran/kinematics-lab --state all --label status:needs-decision --search "<keywords>"
   ```

2. **Write the body** with the headings of the
   [Decision form](../../ISSUE_TEMPLATE/decision.yml), so issues look the same
   whether a person or an agent opens them:

   ```markdown
   ### Question
   ### Context
   ### Options
   #### A: <name>
   - **What it means:**
   - **Pros:**
   - **Cons and risks:**
   - **Consequences:** what becomes easier or harder, and how hard it is to reverse
   - **Resources needed:** hardware, cost, time, people, accounts, data or consent
   #### B: <name>
   ### Recommendation
   ### Where the outcome will be recorded
   ### Trace
   ```

   - Give two to four real options. Include deferring the decision when that
     is realistic, and say what deferring costs.
   - Separate measured facts from assumptions, and link experiment issues for
     measurements.
   - Recommend one option and say why, and what would change the
     recommendation.
   - Say what is blocked and by when an answer is needed.
   - Keep participant names, footage and credentials out.

3. **Open the issue and add it to the board.**

   ```sh
   gh issue create -R WuZhuoran/kinematics-lab --title "[Decision] <question>" \
     --label type:change --label status:needs-decision --body-file decision.md
   gh project item-add 1 --owner WuZhuoran --url <issue-url>
   ```

4. **Link the blocked work.** For each issue that waits for the answer, add a
   **Blocked by** link to the decision issue:

   ```sh
   id=$(gh api repos/WuZhuoran/kinematics-lab/issues/<decision> --jq .id)
   gh api --method POST repos/WuZhuoran/kinematics-lab/issues/<blocked>/dependencies/blocked_by -F issue_id="$id"
   ```

5. **Continue with other work.** Don't implement any option before the answer.

## Record the answer

1. **Find answered requests.** The maintainer replies `Decision: <option>`.

   ```sh
   gh issue list -R WuZhuoran/kinematics-lab --label status:needs-decision
   gh issue view <decision> -R WuZhuoran/kinematics-lab --comments
   ```

   If the reply asks a question or changes the options, answer it in the
   issue instead of choosing yourself.

2. **Remove the label** so the issue leaves the maintainer's queue:
   `gh issue edit <decision> -R WuZhuoran/kinematics-lab --remove-label status:needs-decision`.

3. **Record the outcome in a pull request** that says `Closes #<decision>`:
   - For a hard-to-reverse choice, write a decision record with the
     `write-adr` skill. Set `Status: Accepted` and `Decided in: #<decision>`,
     and keep the options that weren't chosen under **Context**.
   - Otherwise, update the document or configuration the decision changes,
     such as the hardware inventory or a model manifest, and mention the
     issue there.

4. **Close the loop.** If a discussion led to the decision, post the outcome
   and the pull request link there and close it. Merging the pull request
   closes the decision issue and unblocks the linked issues.
