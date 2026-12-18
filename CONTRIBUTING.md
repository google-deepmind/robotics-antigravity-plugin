# Contributing to Robotics Antigravity Plugin

Thank you for your interest in the Robotics Antigravity Plugin!

## Contribution Policy

We welcome pull requests from **robot OEMs and hardware maintainers** adding
**hardware bring-up skills** for publicly released physical robots, as well as
bug fixes and improvements to existing bring-up skills. Please do not submit or share
non-public or unreleased hardware details.

For other contributions (general manipulation skills, simulation workflows, or
broader changes), please
[open an issue](https://github.com/google-deepmind/robotics-antigravity-plugin/issues)
or start a thread in
[GitHub Discussions](https://github.com/google-deepmind/robotics-antigravity-plugin/discussions)
first so we can align on scope.

## Before You Begin

### Sign the Contributor License Agreement (CLA)

Contributions to this project require a signed Google
[Contributor License Agreement](https://cla.developers.google.com/about) (CLA).
You (or your employer) retain the copyright to your contribution; the CLA simply
grants Google permission to use and redistribute it as part of the project.

If you or your employer have already signed a Google CLA (Individual or
Corporate) for another project, you do not need to sign it again. Check your
status or sign at <https://cla.developers.google.com/>.

### Reference Examples

Before creating a new bring-up skill, review our reference implementations and
safety baseline:

-   [`plugins/robotics_planning_and_control/skills/so101-bringup/`](plugins/robotics_planning_and_control/skills/so101-bringup/)
    (USB / serial arm example)
-   [`plugins/robotics_planning_and_control/skills/i2rt-yam-bringup/`](plugins/robotics_planning_and_control/skills/i2rt-yam-bringup/)
    (CAN bus arm example)
-   [`plugins/robotics_planning_and_control/rules/physical_robot_safety.md`](plugins/robotics_planning_and_control/rules/physical_robot_safety.md)
    (physical robot safety rules)

## Guidelines for Bring-Up Skills

-   **Folder layout:** Place your skill at
    `plugins/robotics_planning_and_control/skills/<vendor>-<robot>-bringup/`
    with `SKILL.md` (aim for 50 to 500 lines; 800 max) plus optional `scripts/`
    and `references/` directories. Match the folder name to the `name` field in
    YAML frontmatter. *(Note: This layout may change later as we consolidate
    individual bring-up skills under a unified `robot-bringup` router skill.)*
-   **Clear triggering:** In the `SKILL.md` frontmatter `description` (aim for
    300 to 350 characters; 500 max), name the exact OEM and robot model, state
    both when to use the skill and when not to use it, and note OS or bus
    requirements. Keep CLI flags and file paths out of frontmatter.
-   **Staged bring-up and smoke test:** Organize bring-up into clear,
    verifiable stages that fit your hardware (for example, SDK setup, torque-off
    discovery and any embodiment-specific calibration, and optional camera
    checks), and end with a simple, safe smoke test (like a gentle wave) to
    verify end-to-end motion.
-   **Enforce safety in code:** Put physical safety limits for your bring-up
    scope (such as joint speed caps, torque-off discovery/calibration, and safe
    park-before-close teardown on exit or `Ctrl-C`) directly in your bring-up
    scripts rather than prose alone, following
    [`physical_robot_safety.md`](plugins/robotics_planning_and_control/rules/physical_robot_safety.md).
-   **Cross-OS support:** Support Linux, macOS, and Windows (unless the official
    robot SDK does not support an OS, which must be stated clearly), and
    document any OS-specific driver, USB/CAN, or permission steps.
-   **Clean-machine setup:** Test from a fresh Python environment to catch setup
    friction early. Keep manual human steps minimal (always with torque OFF),
    and install public SDKs at runtime rather than bundling third-party source
    code or binaries.
-   **Mocked unit tests:** Include unit tests using mocked robot interfaces for
    your bring-up scripts so CI can catch regressions on every release without
    physical hardware.
-   **License and third-party assets:** All contributed code is licensed under
    [Apache License 2.0](LICENSE); include the standard Apache 2.0 license
    header on all Python and shell scripts. Do not copy GPL/AGPL or proprietary
    SDK code into scripts, and only include URDFs or meshes you have rights to
    redistribute under Apache 2.0 (otherwise fetch public assets at runtime
    under their own license).

## Bring Your Own Test (BYOT)

Because maintainers do not have every robot on hand, every bring-up PR must
include mocked unit tests and real-hardware test evidence showing that the skill
reliably improves bring-up:

1.  **Without vs. with the skill:** Run the same natural prompt (e.g., *"I
    connected my `<Robot>`, please bring it up"*) from a fresh Python
    environment **without** your skill (baseline) and **with** your skill.
    **Safety warning:** Because the baseline run lacks your skill's safety
    guardrails, stay next to the robot, monitor it closely throughout the run,
    and keep an emergency stop or power cutoff within reach.
2.  **Multiple runs across OSes:** Test across Linux, macOS, and Windows (unless
    an OS is unsupported by the official SDK), with 2 to 3 clean attempts
    covering different setup states (for example, fresh setup vs. reusing
    existing calibration) rather than a single run.
3.  **Metrics:** Include the exact prompt, OS/Python/SDK versions, pass ratio,
    wall-clock time, and token usage (if available).
4.  **Scrubbed trajectories and rollout video:** Upload a short rollout video
    (showing the smoke test and safe park) and zipped compact conversation logs
    (`transcript.jsonl`) for both baseline and with-skill runs to a Google Drive
    folder set to **Anyone with the link (Viewer)**, and paste the link in your
    PR. This avoids GitHub's 10 MB video upload limit and keeps large logs out
    of the repository.
5.  **Scope and maintainer contact:** State supported OSes, hardware variants,
    and known limitations, and list an OEM GitHub handle so we can track
    ongoing hardware validation ("Last Tested" date).

> **Privacy check before sharing:** Your PR and Google Drive link are public.
> Before uploading, redact API keys and tokens (such as `GEMINI_API_KEY`,
> `AIza...`, `sk-...`, `ghp_...`, and `Bearer` tokens), replace local home
> paths (`/Users/name` or `/home/name`) with `~`, remove internal IPs,
> hostnames, and sensitive camera frames, and keep videos focused on the robot
> workspace (no faces, voices, or other PII). You can ask your Antigravity agent
> to scrub and zip the logs, then inspect the files yourself before sharing. You
> may revoke access or delete the folder once the PR is closed.

### PR Description Template

```markdown
## Summary
- **OEM / Robot:** <Vendor & Robot Name> (publicly released)
- **Skill path:** `plugins/robotics_planning_and_control/skills/<vendor>-<robot>-bringup/`
- **Maintainer contact:** @<github-handle>
- **Environments tested:** <Linux / macOS / Windows versions, Python version, SDK version>

## BYOT Results (Without Skill vs. With Skill)
- **Starting prompt:** "I connected my <Robot>, please bring it up."

| Run | OS | Passed | Median Time | Notes |
| :--- | :--- | :--- | :--- | :--- |
| Without skill (baseline) | <OS> | 0 / 3 | N/A | <Main failure or friction point> |
| With skill (this PR) | <OS> | 3 / 3 | ~6 min | <Clean setup, calibration, and smoke test> |

## Artifacts
- **Google Drive folder (Anyone with the link, Viewer):** <link to scrubbed baseline + with-skill trajectories (.zip) and rollout video(s)>
- **Optional highlight clip (<10 MB):** <optional direct PR upload>

## Checklist
- [ ] Google CLA signed
- [ ] Publicly released hardware only; no non-public or unreleased details
- [ ] Apache 2.0 headers on all scripts; no GPL/AGPL code, proprietary SDK code, or bundled third-party binaries
- [ ] Frontmatter description clearly scopes triggering to this robot (<= 500 chars)
- [ ] Bring-up safety limits (speed caps, torque-off calibration, safe park on exit) enforced in scripts
- [ ] Unit tests with mocked robot interfaces included
- [ ] Tested across Linux, macOS, and Windows (or SDK OS limitation documented)
- [ ] Trajectories scrubbed of secrets and PII, rollout video is workspace-only, and public Google Drive link is attached above
```

## Review and Release Process

1.  **Maintainer review:** We review your skill instructions, helper scripts,
    safety checks, BYOT results, rollout video, and scrubbed trajectories.
2.  **Automated and security checks:** Before merge, we run packaging hygiene,
    license checks, mocked unit tests, triggering and non-interference checks,
    and security checks for credential exfiltration, unexpected network calls,
    and untrusted or malicious packages.
3.  **Release and ongoing validation:** Once merged, your skill enters our
    release pipeline. Third-party OEM skills include a user-facing notice
    stating they are vendor-contributed and should be reviewed and used at the
    user's own risk. Mocked unit tests run on every release, and as the OEM
    maintainer you own ongoing real-hardware validation; we will tag your listed
    contact when major updates need a re-check, and skills that become outdated
    or unmaintained will be flagged with a user warning until updated.

## Other Ways to Help

-   **Bugs and ideas:**
    [Open an issue](https://github.com/google-deepmind/robotics-antigravity-plugin/issues)
    for hardware, simulation, or documentation bugs and feature requests.
-   **Share examples:** Post demos, prompts, or repos in
    [GitHub Discussions](https://github.com/google-deepmind/robotics-antigravity-plugin/discussions)
    or join us on [Discord](https://discord.gg/kScuEFk44z).

## Community Guidelines

This project follows
[Google's Open Source Community Guidelines](https://opensource.google/conduct/).
