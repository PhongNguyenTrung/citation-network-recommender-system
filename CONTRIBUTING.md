# Contributing to Citation Network Recommender System

Thank you for your interest in contributing to the **Citation Network Recommender System** project! We follow standard enterprise software development practices to maintain high code quality, reproducible data pipelines, and a welcoming community.

---

## 1. Code of Conduct

All contributors are expected to uphold our [Code of Conduct](CODE_OF_CONDUCT.md). Please report unacceptable behavior in accordance with our reporting guidelines.

---

## 2. Git Branching Model & Workflow

We adopt a trunk-based development / GitHub Flow model:

1. **`main` Branch**: Production-ready, fully tested code. Direct commits to `main` are restricted.
2. **Feature Branches**: Branch out from `main` using structured naming:
   - `feat/feature-name` – New algorithmic features or pipeline modules
   - `fix/bug-description` – Bug fixes
   - `perf/optimization` – Performance / Spark execution optimizations
   - `docs/topic-name` – Documentation enhancements
   - `refactor/component` – Code refactoring without behavior change
   - `test/test-scope` – Test additions and coverage improvements

---

## 3. Conventional Commits

We strictly enforce [Conventional Commits](https://www.conventionalcommits.org/en/v1.0.0/):

Format: `<type>(<scope>): <short description>`

Common types:
- `feat`: A new feature (e.g., `feat(graph): implement personalized PageRank with seed biasing`)
- `fix`: A bug fix (e.g., `fix(als): handle cold-start papers gracefully`)
- `perf`: A code change that improves performance (e.g., `perf(spark): optimize partition count for citation join`)
- `docs`: Documentation changes only (e.g., `docs(readme): update Databricks deployment steps`)
- `refactor`: A code change that neither fixes a bug nor adds a feature (e.g., `refactor(pipeline): extract schema validator`)
- `test`: Adding or correcting tests (e.g., `test(metrics): add ndcg calculation unit tests`)
- `chore`: Maintenance tasks (e.g., `chore(deps): update PySpark to 3.5.1`)

---

## 4. Local Development Setup

### 4.1 Prerequisites
- Python 3.10 or 3.11
- Java 11 or 17 (required for Apache Spark)
- `pre-commit`

### 4.2 Installation
```bash
# Clone the repository
git clone https://github.com/PhongNguyenTrung/citation-network-recommender-system.git
cd citation-network-recommender-system

# Create virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies and pre-commit hooks
make install-dev
```

---

## 5. Coding Standards & Quality Gates

Before opening a pull request, verify that all quality gates pass:

```bash
# Format code
make format

# Lint code
make lint

# Static type checking
make typecheck

# Run tests
make test
```

---

## 6. Pull Request (PR) Process

1. Ensure your branch is rebased on top of the latest `main`.
2. Fill out all sections in the [Pull Request Template](.github/pull_request_template.md).
3. Ensure all CI checks (linting, tests, secret scan) pass cleanly.
4. Request review from code owners. At least 1 approving review is required before merging.
5. Merging is performed via **Squash and Merge** or **Rebase and Merge** to maintain a clean history.
