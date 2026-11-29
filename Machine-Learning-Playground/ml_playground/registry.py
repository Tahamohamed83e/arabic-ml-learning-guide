"""Dataset and project registry for the Machine Learning Playground.

Every project has exactly one real dataset.  Sources are explicit: OpenML
dataset pages, UCI originals mirrored by OpenML, or scikit-learn loaders.
The Kaggle API is deliberately not assumed to exist.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

REPO_ROOT_NAME = "Machine-Learning-Playground"


@dataclass(frozen=True)
class DatasetSpec:
    """Metadata required to download and describe one project dataset."""

    project_id: str
    algorithm: str
    category: str
    source_kind: str  # "sklearn" or "openml"
    loader: str
    openml_name: str | None = None
    openml_version: int | None = None
    target_description: str = ""
    why: str = ""
    notes: str = ""
    sample_rows: int | None = None
    public_url: str = ""

    @property
    def display_name(self) -> str:
        """Return a short human-readable dataset name."""
        if self.source_kind == "openml":
            return f"OpenML: {self.openml_name} (v{self.openml_version})"
        return f"scikit-learn: {self.loader}"


SPECS: tuple[DatasetSpec, ...] = (
    DatasetSpec(
        project_id="r01_linear_regression",
        algorithm="Linear Regression",
        category="regression",
        source_kind="sklearn",
        loader="load_diabetes",
        target_description="Quantitative measure of diabetes progression after one year (larger = worse).",
        why="Ten standardized clinical predictors and a continuous target make the linear assumption visible, testable and easy to diagnose with residual plots.",
        notes="Real clinical dataset distributed with scikit-learn (originally from the UCI diabetes study).",
        public_url="https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_diabetes.html",
    ),
    DatasetSpec(
        project_id="r02_polynomial_regression",
        algorithm="Polynomial Regression",
        category="regression",
        source_kind="sklearn",
        loader="fetch_california_housing",
        target_description="Median house value in California districts, in units of 100,000 USD.",
        why="Clear nonlinear relationships between location/income/age features and house value; polynomial terms and interaction effects are easy to motivate.",
        notes="20,640 districts; the EDA samples rows for pairplots to keep computation reasonable.",
        sample_rows=5000,
        public_url="https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html",
    ),
    DatasetSpec(
        project_id="r03_ridge_regression",
        algorithm="Ridge Regression",
        category="regression",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="auto93",
        openml_version=1,
        target_description="Midrange price of a 1993 car model, in thousands of USD (OpenML target 'class').",
        why="Only 93 observations but 21 correlated predictors (engine size, horsepower, weight, MPG...); multicollinearity makes L2 shrinkage instructive.",
        notes="The OpenML description confirms that the target is midrange price; original source: Consumer Reports 1993 / UCI auto data.",
        public_url="https://www.openml.org/d/569",
    ),
    DatasetSpec(
        project_id="r04_lasso_regression",
        algorithm="Lasso Regression",
        category="regression",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="bodyfat",
        openml_version=1,
        target_description="Body fat percentage estimated by underwater weighing (OpenML target 'class').",
        why="Anatomical measurements are highly correlated; L1 penalisation demonstrates automatic feature selection on a small real dataset.",
        public_url="https://www.openml.org/d/560",
    ),
    DatasetSpec(
        project_id="r05_elasticnet_regression",
        algorithm="ElasticNet Regression",
        category="regression",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="wine-quality-red",
        openml_version=1,
        target_description="Sensory quality score of red wine, integer 3-8 (categorical in OpenML, converted to numeric here).",
        why="Eleven physicochemical measurements with moderate redundancy; the L1/L2 mix is a practical compromise for correlated predictors.",
        public_url="https://www.openml.org/d/336",
    ),
    DatasetSpec(
        project_id="c01_logistic_regression",
        algorithm="Logistic Regression",
        category="classification",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="diabetes",
        openml_version=1,
        target_description="Whether a Pima Indian patient tested positive for diabetes.",
        why="A classic binary clinical dataset where probabilities, recall and precision have real consequences and class imbalance is mild but relevant.",
        public_url="https://www.openml.org/d/37",
    ),
    DatasetSpec(
        project_id="c02_knn",
        algorithm="K-Nearest Neighbors",
        category="classification",
        source_kind="sklearn",
        loader="load_iris",
        target_description="Iris species: setosa, versicolor or virginica.",
        why="Four interpretable measurements and three well-separated classes make the distance-based decision boundary and the effect of K easy to see.",
        public_url="https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_iris.html",
    ),
    DatasetSpec(
        project_id="c03_svm",
        algorithm="Support Vector Machine",
        category="classification",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="wdbc",
        openml_version=1,
        target_description="Breast tumor diagnosis: malignant or benign, from digitised image features.",
        why="30 continuous features with a mostly linearly separable margin; RBF-kernel comparison shows how nonlinear boundaries can improve recall.",
        public_url="https://www.openml.org/d/15",
    ),
    DatasetSpec(
        project_id="c04_decision_tree",
        algorithm="Decision Tree",
        category="classification",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="car",
        openml_version=2,
        target_description="Car acceptability class: unacceptable, acceptable, good or very good (binaryClass in OpenML).",
        why="All-categorical attributes are natural for split-based trees; the printed tree is a genuinely interpretable rule set for students.",
        public_url="https://www.openml.org/d/40975",
    ),
    DatasetSpec(
        project_id="c05_random_forest",
        algorithm="Random Forest",
        category="classification",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="spambase",
        openml_version=1,
        target_description="Whether an email is spam, from word/frequency and character-frequency features.",
        why="57 numerical features and non-linear interactions; bagging is useful and feature importance has a clear email-filtering interpretation.",
        public_url="https://www.openml.org/d/44",
    ),
    DatasetSpec(
        project_id="c06_naive_bayes",
        algorithm="Naive Bayes",
        category="classification",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="vote",
        openml_version=1,
        target_description="US congressional voting record: democrat or republican.",
        why="The dataset is mostly binary categorical, matching the categorical Bernoulli/binomial Naive Bayes formulation and showing conditional-independence errors honestly.",
        public_url="https://www.openml.org/d/116",
    ),
    DatasetSpec(
        project_id="c07_gradient_boosting",
        algorithm="Gradient Boosting",
        category="classification",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="credit-g",
        openml_version=1,
        target_description="Whether a German credit applicant is classified as good or bad risk.",
        why="Mixed numerical/categorical features, moderate size (1,000 rows) and asymmetric error costs make boosting plus PR-AUC a realistic case study.",
        public_url="https://www.openml.org/d/31",
    ),
    DatasetSpec(
        project_id="k01_kmeans",
        algorithm="K-Means",
        category="clustering",
        source_kind="sklearn",
        loader="load_wine",
        target_description="Cultivar label, used ONLY as external validation, never during fitting.",
        why="Three wine cultivars with 13 continuous chemical measurements; the true grouping provides an honest check of unsupervised structure.",
        public_url="https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_wine.html",
    ),
    DatasetSpec(
        project_id="k02_dbscan",
        algorithm="DBSCAN",
        category="clustering",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="seeds",
        openml_version=1,
        target_description="Wheat cultivar label, used ONLY as external validation.",
        why="Small, compact numerical clusters let eps/min_samples be tuned by silhouette and noise behaviour discussed explicitly.",
        public_url="https://www.openml.org/d/149",
    ),
    DatasetSpec(
        project_id="k03_hierarchical",
        algorithm="Hierarchical Clustering",
        category="clustering",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="banknote-authentication",
        openml_version=1,
        target_description="Authentic/forged banknote label, used ONLY as external validation.",
        why="Four continuous banknote measurements with two natural groups; dendrograms and cut-height choices are easy to inspect.",
        public_url="https://www.openml.org/d/310",
    ),
    DatasetSpec(
        project_id="d01_pca",
        algorithm="PCA",
        category="dimensionality_reduction",
        source_kind="sklearn",
        loader="load_digits",
        target_description="Digit class (0-9), used for visualisation/neighbourhood assessment only.",
        why="64 pixel features contain correlated structure; explained variance and 2D projections are directly interpretable.",
        public_url="https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html",
    ),
    DatasetSpec(
        project_id="d02_tsne",
        algorithm="t-SNE",
        category="dimensionality_reduction",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="pendigits",
        openml_version=1,
        target_description="Pen-digit class (0-9), used for visual assessment only.",
        why="16 stroke coordinates from handwritten digits; t-SNE's local-neighbourhood focus and perplexity trade-off are visible in the projection.",
        sample_rows=4000,
        public_url="https://www.openml.org/d/32",
    ),
    DatasetSpec(
        project_id="d03_umap",
        algorithm="UMAP",
        category="dimensionality_reduction",
        source_kind="openml",
        loader="fetch_openml",
        openml_name="mfeat-factors",
        openml_version=1,
        target_description="Handwritten digit class (0-9), used for visual assessment only.",
        why="216 factor features per digit; UMAP's balance of local and global structure can be compared with trustworthiness and a 2D plot.",
        public_url="https://www.openml.org/d/12",
    ),
)

BY_ID = {spec.project_id: spec for spec in SPECS}


def get_spec(project_id: str) -> DatasetSpec:
    """Return the registry entry for ``project_id``."""
    try:
        return BY_ID[project_id]
    except KeyError as exc:
        raise KeyError(f"Unknown project_id: {project_id}") from exc


def iter_specs(category: str | None = None) -> Iterable[DatasetSpec]:
    """Iterate over all specs, optionally filtered by category."""
    for spec in SPECS:
        if category is None or spec.category == category:
            yield spec
