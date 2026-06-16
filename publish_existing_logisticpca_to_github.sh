#!/usr/bin/env bash
set -e

GITHUB_USERNAME="azaidr"
GITHUB_REPO="logisticpca"
VERSION="0.3.4"
AUTHOR_NAME="Reda Abouzaid"
LICENSE_NAME="MIT"
REPO_URL="https://github.com/${GITHUB_USERNAME}/${GITHUB_REPO}"

if ! command -v brew >/dev/null 2>&1; then
  echo "Homebrew is not installed. Install Homebrew first, then rerun this script:"
  echo "/bin/bash -c \"\$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)\""
  exit 1
fi

if ! command -v gh >/dev/null 2>&1; then
  brew install gh
fi

cat > .gitignore <<'EOF_GITIGNORE'
__pycache__/
*.pyc
*.pyo
*.pyd
.Python
build/
dist/
*.egg-info/
.venv/
venv/
.env
.DS_Store
.ipynb_checkpoints/
.pytest_cache/
.coverage
EOF_GITIGNORE

cat > CITATION.cff <<'EOF_CITATION'
cff-version: 1.2.0
title: "logisticpca: Logistic Principal Component Analysis for Sparse Binary Health Data"
message: "If you use this software, please cite it as below."
type: software
authors:
  - family-names: Abouzaid
    given-names: Reda
year: 2026
version: 0.3.4
repository-code: "https://github.com/azaidr/logisticpca"
license: MIT
keywords:
  - logistic PCA
  - sparse binary data
  - diagnosis codes
  - health informatics
  - dimensionality reduction
EOF_CITATION

cat > LICENSE <<'EOF_LICENSE'
MIT License

Copyright (c) 2026 Reda Abouzaid

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files, to deal in the Software
without restriction, including without limitation the rights to use, copy,
modify, merge, publish, distribute, sublicense, and/or sell copies of the
Software, and to permit persons to whom the Software is furnished to do so,
subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
EOF_LICENSE

if [ ! -d .git ]; then
  git init
fi

git branch -M main
git add .
git commit -m "Release logisticpca 0.3.4" || true

gh auth status || gh auth login -h github.com -p https -w

if ! git remote get-url origin >/dev/null 2>&1; then
  gh repo create logisticpca --public --source=. --remote=origin --push || {
    git remote add origin "https://github.com/azaidr/logisticpca.git"
    git push -u origin main
  }
else
  git remote set-url origin "https://github.com/azaidr/logisticpca.git"
  git push -u origin main
fi

git tag -f v0.3.4
git push origin v0.3.4 --force

gh release create v0.3.4 \
  --title "logisticpca v0.3.4" \
  --notes "Release 0.3.4 of logisticpca, a Python package for Logistic Principal Component Analysis of sparse binary health data." || true

echo ""
echo "DONE"
echo "GitHub repository: https://github.com/azaidr/logisticpca"
echo "GitHub release: https://github.com/azaidr/logisticpca/releases/tag/v0.3.4"
echo ""
echo "Citation before Zenodo DOI:"
echo "Abouzaid, R. (2026). logisticpca: Logistic Principal Component Analysis for Sparse Binary Health Data (Version 0.3.4) [Computer software]. GitHub. https://github.com/azaidr/logisticpca"
