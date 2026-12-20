# Create the authors' repository

Suggested name: landsat-flood-transferability.

1. Akere creates an empty **private** GitHub repository using his own account. Invite the other authors if appropriate. Do not initialize it with a README or license because this distribution contains the README and the authors have yet to approve a license.
2. Download and unzip this package to a clean folder (separate from the 621 GB R740 project). Open that folder in Git Bash or a Linux shell.
3. From the extracted folder run the commands below (replace the URL with the actual repository URL). Use the authors' usual GitHub authentication; never place credentials in the repository.

    git init -b main
    git add .
    git status --short
    git diff --cached --stat
    git commit -m "Add ISPRS flood transferability replication package"
    git remote add origin https://github.com/AKERE_ACCOUNT/landsat-flood-transferability.git
    git push -u origin main

Check the staged files before committing. The public-release candidate should only contain the provided scripts, small summary tables and approved map inputs. The separate private input ZIP, model weights, original training rasters and personal information are excluded by default. Do not copy them into the Git directory.

Then verify the repository's README instructions on a fresh clone and request co-author approval for access, licensing and distribution. The authors can make the reviewed code public before submission or share the private repository with authorized reviewers as appropriate. Cite the real release or repository URL. Full raw-data retraining depends on the original data and environment described in the documentation.
