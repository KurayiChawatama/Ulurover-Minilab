# Contributor Guide

This guide describes the Git and GitHub workflow for maintaining the ULUROVER Minilab repository.

## Repository terms

- **Fork**: your personal GitHub copy.
- **Clone**: a local copy on your computer.
- **`origin`**: normally your fork.
- **`upstream`**: the main project repository.
- **Branch**: an independent line of work.
- **Pull request**: a request to merge your branch into the project.

Main repository: `https://github.com/KurayiChawatama/Ulurover-Minilab`

## Fork and clone

1. Open the main repository on GitHub.
2. Select **Fork**, choose your account, and select **Create fork**.
3. On your fork, select **Code**, copy the HTTPS URL, and clone it:

`git clone https://github.com/YOUR-GITHUB-USERNAME/Ulurover-Minilab.git`

`cd Ulurover-Minilab`

`git remote -v`

**Screenshot placeholder — GitHub repository page and Fork button**

> Add screenshot here. Caption: Locate and select **Fork**.

**Screenshot placeholder — Fork configuration page**

> Add screenshot here. Caption: Choose your account and create the fork.

**Screenshot placeholder — HTTPS clone URL**

> Add screenshot here. Caption: Copy the URL from the **Code** menu.

## Add the upstream remote

Your fork should be `origin`. Add the main project as `upstream`:

`git remote add upstream https://github.com/KurayiChawatama/Ulurover-Minilab.git`

`git remote -v`

If it already exists, update it with:

`git remote set-url upstream https://github.com/KurayiChawatama/Ulurover-Minilab.git`

## Check before updating

Always inspect local work before switching branches or pulling:

`git status`

Commit or stash local work first. Never delete work just to make the working tree clean.

## Sync with upstream

Update local `main` before starting work:

`git switch main`

`git fetch upstream`

`git pull --ff-only upstream main`

The `--ff-only` option avoids accidental merge commits. Update your fork too:

`git push origin main`

**Screenshot placeholder — Fetching upstream**

> Add screenshot here. Caption: Fetch the latest upstream commits before working.

## Create a branch and make changes

Do not work directly on `main`:

`git switch -c descriptive-change-name`

Example: `git switch -c improve-wetlab-readme`

Review edits before committing:

`git status`

`git diff`

`git diff --check`

Run the relevant tests or checks for the files changed.

## Commit and push

Stage only related files, review the staged result, and commit:

`git add path/to/file`

`git status`

`git commit -m "Describe the change briefly"`

Push the branch to your fork:

`git push -u origin descriptive-change-name`

## Update before opening a pull request

Fetch upstream and rebase your branch onto the latest `main`:

`git fetch upstream`

`git rebase upstream/main`

After resolving conflicts, use `git add path/to/resolved-file` and `git rebase --continue`. To cancel: `git rebase --abort`.

Run checks again after rebasing.

## Open a pull request

1. Open your fork on GitHub and select **Compare & pull request**.
2. Set the base repository to `KurayiChawatama/Ulurover-Minilab`.
3. Set the base branch to `main`.
4. Use a clear title and describe the change, tests, and hardware requirements.
5. Submit the pull request for review.

**Screenshot placeholder — Pull request branch selection**

> Add screenshot here. Caption: The project `main` branch is the base; your fork branch is the compare branch.

**Screenshot placeholder — Pull request description**

> Add screenshot here. Caption: Summarize the change and validation steps.

## Keep a pull request current

`git fetch upstream`

`git rebase upstream/main`

`git push --force-with-lease`

Use `--force-with-lease`, never a blind force push.

## Project-specific notes

_Reserved for project setup, hardware safety, testing procedures, and directory-specific guidance._

## Review and merge process

_Reserved for maintainer review rules, required approvals, and merge conventions._
