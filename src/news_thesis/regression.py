"""Regression families consolidated from the final length/sentiment notebooks.

Binary logit models absolute sentiment (non-neutral); multinomial logit models
polarity; OLS models body words. Historical controls are year and section, with
outlet indicators for pooled models. These are observational associations.
"""

import numpy as np
import pandas as pd

SECTION_MAPPING = {"Politik": "Politics", "Wirtschaft": "Economy", "News": "Mixed",
                   "Panorama": "Mixed", "Vermischtes": "Mixed",
                   "Politik und Wirtschaft": "Politics and Economy"}


def fit_model(frame, *, task="Headline", family="nonneutral", controls=False,
              include_agency=False, outlet=None):
    """Fit one explicit specification with deterministic categorical references.

    Unknown agency flags are dropped only when agency is included as a control.
    ``result.study_metadata`` records exclusions and reference categories.
    """
    import statsmodels.api as sm

    if task not in {"Headline", "Abstract"} or family not in {"nonneutral", "sentiment", "length"}:
        raise ValueError("Unknown task or model family.")
    outcome = "Body Words" if family == "length" else task + " Sentiment"
    required = [outcome, "Plus", "News Website"]
    if include_agency:
        required.append("News Agency")
    if controls:
        required += ["DateTime", "Section"]
    missing = set(required) - set(frame.columns)
    if missing:
        raise ValueError("Missing regression columns: " + ", ".join(sorted(missing)))
    data = frame.copy()
    if outlet is not None:
        data = data.loc[data["News Website"].eq(outlet)].copy()
    candidate_n = len(data)
    data = data.dropna(subset=required)
    if data.empty:
        raise ValueError("No complete observations for this specification.")
    if not set(data.Plus) <= {0, 1} or data.Plus.nunique() < 2:
        raise ValueError("Both Plus and Standard observations are required.")
    if include_agency and not set(data["News Agency"]) <= {0, 1}:
        raise ValueError("Agency controls must be explicitly coded 0 or 1.")
    y = pd.to_numeric(data[outcome], errors="raise")
    if not np.isfinite(y).all():
        raise ValueError("The outcome contains nonfinite values.")
    if family != "length" and not set(y) <= {-1, 0, 1}:
        raise ValueError("Sentiment outcomes must be -1, 0, or 1.")
    if family == "nonneutral":
        y = y.abs()
    if family != "length" and y.nunique() < 2:
        raise ValueError("The outcome must contain at least two classes.")
    x = data[["Plus"]].astype(float)
    reference = {}
    factors = {}
    if outlet is None and data["News Website"].nunique() > 1:
        factors["outlet"] = data["News Website"]
    if controls:
        factors["year"] = pd.to_datetime(data["DateTime"], errors="raise").dt.year.astype(str)
        sections = data["Section"].map(SECTION_MAPPING)
        if sections.isna().any():
            raise ValueError("Unknown section; extend SECTION_MAPPING explicitly before fitting.")
        factors["section"] = sections
    for name, values in factors.items():
        levels = sorted(values.unique())
        # The historical section reference was Economy where available.
        if name == "section" and "Economy" in levels:
            levels = ["Economy"] + [level for level in levels if level != "Economy"]
        reference[name] = str(levels[0])
        categorical = pd.Series(pd.Categorical(values, categories=levels), index=data.index)
        x = pd.concat([x, pd.get_dummies(categorical, prefix=name, drop_first=True).astype(float)], axis=1)
    if include_agency:
        x["News Agency"] = data["News Agency"].astype(float)
        if x["News Agency"].nunique() < 2:
            raise ValueError("Agency status has no variation in this subset.")
    x = sm.add_constant(x, has_constant="add")
    if len(x) <= x.shape[1] or np.linalg.matrix_rank(x.to_numpy()) < x.shape[1]:
        raise ValueError("Regression design is underdetermined or contains collinear controls.")
    outcome_labels = sorted(int(v) for v in y.unique()) if family == "sentiment" else None
    if family == "sentiment":
        y = pd.Series(pd.Categorical(y, categories=outcome_labels).codes, index=data.index, name=outcome)
    if family == "length":
        result = sm.OLS(y, x).fit()
    else:
        result = (sm.Logit(y, x) if family == "nonneutral" else sm.MNLogit(y, x)).fit(disp=False, maxiter=200)
        if not result.mle_retvals.get("converged", False):
            raise ValueError("The model did not converge; inspect class counts and separation.")
    result.study_metadata = {"family": family, "task": task if family != "length" else None,
                             "outlet": outlet, "controls": controls, "include_agency": include_agency,
                             "candidate_n": candidate_n, "included_n": int(result.nobs),
                             "excluded_n": candidate_n - int(result.nobs), "reference_categories": reference}
    if family == "sentiment":
        result.study_metadata["outcome_encoding"] = {str(k): v for k, v in enumerate(outcome_labels)}
    return result


def coefficient_table(result):
    """Return coefficients and uncertainty as data, without creating a report."""
    params = result.params
    if isinstance(params, pd.DataFrame):
        rows = []
        mapping = result.study_metadata["outcome_encoding"]
        for column in params.columns:
            category_index = int(column) + 1
            category = mapping[str(category_index)]
            baseline = mapping["0"]
            interval = result.conf_int().xs(str(category_index), level=0)
            for term in params.index:
                rows.append({"outcome": str(category), "reference": str(baseline), "term": term,
                             "coefficient": float(params.loc[term, column]),
                             "std_error": float(result.bse.loc[term, column]),
                             "p_value": float(result.pvalues.loc[term, column]),
                             "ci_low": float(interval.loc[term].iloc[0]),
                             "ci_high": float(interval.loc[term].iloc[1]), "n": int(result.nobs)})
        return pd.DataFrame(rows)
    interval = result.conf_int()
    return pd.DataFrame({"term": params.index, "coefficient": params.to_numpy(),
                         "std_error": result.bse.to_numpy(), "p_value": result.pvalues.to_numpy(),
                         "ci_low": interval.iloc[:, 0].to_numpy(), "ci_high": interval.iloc[:, 1].to_numpy(),
                         "n": int(result.nobs)})
