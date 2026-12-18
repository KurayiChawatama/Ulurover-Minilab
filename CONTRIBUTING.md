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

![GitHub repository page showing the Fork button](./Images/Contributing/github-fork-button.png)

Caption: Locate and select **Fork**.

**Screenshot placeholder — Fork configuration page**

![GitHub fork configuration page](./Images/Contributing/github-fork-configuration.png)

Caption: Choose your account and create the fork.

**Screenshot placeholder — HTTPS clone URL**

![GitHub Code menu showing the HTTPS clone URL](./Images/Contributing/github-clone-url.png)

Caption: Copy the URL from the **Code** menu.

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

Name branches after the feature or fix they contain. Use lowercase words separated by hyphens:

- `add-weatherstation-documentation`
- `improve-wetlab-dashboard`
- `fix-sensor-data-parser`
- `add-contributor-guide`

Avoid names such as `test`, `changes`, or `my-branch`, because they do not explain the purpose of the work.

Example:

`git switch -c improve-wetlab-readme`

**Screenshot — Selecting a feature branch**

![GitHub branch selector showing a feature branch](./Images/Contributing/github-branch-selector.png)

Caption: Select the branch containing the feature changes before opening a pull request.

**Screenshot — Feature branch on GitHub**

![GitHub repository showing the feature branch](./Images/Contributing/github-feature-branch.png)

Caption: Confirm that the feature branch is selected and contains the intended changes.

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

After pushing your feature branch, open your fork on GitHub. Select **Contribute**, then choose **Open pull request**.

**Screenshot — Contribute menu**

![GitHub Contribute menu](./Images/Contributing/github-contribute-menu.png)

Caption: Open the contribution options for the selected feature branch.

**Screenshot — Open pull request option**

![GitHub Open pull request option](./Images/Contributing/github-open-pull-request.png)

Caption: Select **Open pull request** to begin the PR.

On the pull request page:

1. Set the base repository to `KurayiChawatama/Ulurover-Minilab`.
2. Set the base branch to `main`.
3. Set the compare/head repository to your fork.
4. Select the feature branch containing your changes.
5. Confirm that GitHub reports the changes can be merged and that the file list is correct.
6. Use a clear title and briefly describe what was changed. Include relevant tests and hardware requirements when applicable.
7. Submit the pull request for review.

**Screenshot — Pull request form**

![GitHub pull request form](./Images/Contributing/github-pull-request-form.png)

Caption: Confirm the base and compare branches, then complete the title and description.

## Keep a pull request current

`git fetch upstream`

`git rebase upstream/main`

`git push --force-with-lease`

Use `--force-with-lease`, never a blind force push.

## Review and merge process

Pull requests are reviewed and merged once a week during team meetings, or sooner at the captain's discretion when appropriate.

Every pull request should briefly explain what was changed so the team can review it efficiently. Contributors may be asked to clarify the implementation, provide testing information, or make follow-up changes before merging.
